/* Copyright 2023 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/backends/gpu/hlo/transforms/softmax_rewriter_triton.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_pipeline.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/reduction_dimension_grouper.h"
#include "xla/backends/gpu/hlo/transforms/reduction_splitter.h"
#include "xla/backends/gpu/hlo/transforms/tree_reduction_rewriter.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::mlir::MLIRContext;

using hlo_query::IsBroadcastOfParameter;
using hlo_query::IsBroadcastOfScalarConstant;

inline bool HasOneUse(const HloInstruction* instr) {
  return instr->user_count() == 1;
}

// A scalar constant is a splat without a broadcast. It appears where the other
// operand is a scalar too.
bool IsSplat(const HloInstruction& instr) {
  return hlo_query::IsScalarConstant(&instr) ||
         IsBroadcastOfScalarConstant(instr) || IsBroadcastOfParameter(instr);
}

// Chooses which operand to use for fusion processing. Taking in a unary or
// binary instruction, returns the first non-splat operand. If none is
// present, returns any operand.
HloInstruction* ChooseOperandForFusionProcessing(HloInstruction* instr) {
  CHECK_GT(instr->operand_count(), 0);
  CHECK_LE(instr->operand_count(), 2);

  if (instr->operand_count() > 1 && IsSplat(*instr->operand(0))) {
    return instr->mutable_operand(1);
  }
  return instr->mutable_operand(0);
}

bool IsTriviallyFusible(HloInstruction* instr,
                        const se::GpuComputeCapability& gpu_version,
                        int num_allowed_users = 1) {
  // Checks whether an op is trivially fusible. An op is said to be trivially
  // fusible if it does not increase the amount of memory read/written by the
  // resulting fusion, is compatible with any chosen tiling, and can be
  // codegen'd using Triton. The op is allowed to have up to num_allowed_users
  // users.
  if (instr->user_count() > num_allowed_users) {
    return false;
  }

  if (HloPredicateIsOp<HloOpcode::kBitcast>(instr)) {
    return true;
  }

  if (instr->IsElementwise() && instr->operand_count() == 1) {
    return static_cast<bool>(
        IsTritonSupportedInstructionForFusion(*instr, gpu_version));
  }

  // Elementwise binary ops are trivially fusible if the operands are the same,
  // or if exactly one of the operands is a splat constant.
  if (instr->IsElementwiseBinary()) {
    const HloInstruction* operand_0 = instr->operand(0);
    const HloInstruction* operand_1 = instr->operand(1);

    // Elementwise binary ops should be fused if both operands are the same and
    // if the operand is triton supported.
    if (operand_0 == operand_1) {
      return static_cast<bool>(
          IsTritonSupportedInstructionForFusion(*instr, gpu_version));
    }

    // For simplicity we only fuse elementwise binary ops with splat operands
    // if they contain one non-splat operand.
    if (IsSplat(*operand_0) ^ IsSplat(*operand_1)) {
      return static_cast<bool>(
          IsTritonSupportedInstructionForFusion(*instr, gpu_version));
    }
  }

  return false;
}

// Returns true if a trivially connected producer of 'consumer' with opcode
// 'opcode' exists. If such an instruction is found, the value of 'producer' is
// set to it. The definition of "trivial" operations is as given in
// 'IsTriviallyFusible'.
bool TrivialEdge(HloInstruction** producer, HloInstruction* consumer,
                 HloOpcode opcode,
                 const se::GpuComputeCapability& gpu_version) {
  while (consumer->opcode() != opcode) {
    if (IsTriviallyFusible(consumer, gpu_version)) {
      consumer = ChooseOperandForFusionProcessing(consumer);
    } else {
      return false;
    }
  }

  *producer = consumer;
  return true;
}

// Returns the broadcast that an operand of `root` is trivially connected to,
// and the other operand of `root`. Operand 1 is tried first, so that a root
// with a broadcast on both sides keeps matching the one it matched before
// operand 0 was considered.
std::optional<std::pair<HloInstruction*, HloInstruction*>>
MatchBroadcastOperand(HloInstruction* root,
                      const se::GpuComputeCapability& gpu_version) {
  for (int i : {1, 0}) {
    HloInstruction* broadcast;
    if (TrivialEdge(&broadcast, root->mutable_operand(i), HloOpcode::kBroadcast,
                    gpu_version)) {
      return std::make_pair(broadcast, root->mutable_operand(1 - i));
    }
  }
  return std::nullopt;
}

bool IsTriviallyConnectedProducerOf(
    HloInstruction* producer, HloInstruction* consumer,
    const se::GpuComputeCapability& gpu_version) {
  if (producer == consumer) {
    return true;
  }

  HloInstruction* found_producer = consumer;
  while (
      TrivialEdge(&found_producer, consumer, producer->opcode(), gpu_version)) {
    if (found_producer == producer) {
      return true;
    }

    if (!IsTriviallyFusible(found_producer, gpu_version)) {
      return false;
    }

    consumer = found_producer->mutable_operand(0);
  }

  return false;
}

// Creates a fusion corresponding to the input diamond. The resulting
// fusion instruction is added to the module, but is not yet inserted into the
// graph as a replacement of the original instructions.
//
// TODO(b/347956491): this awkward abstraction is needed to work around
// limitations of HloFusionAdaptor, which underpins the implementation of
// TilingSpace. We need to come up with a better solution.
absl::StatusOr<HloFusionInstruction*> MakeFusionForDiamond(
    const DiamondDescriptor& diamond) {
  auto [root, producer] = diamond;

  std::string suggested_name = "triton_softmax";
  HloComputation::Builder builder(absl::StrCat(suggested_name, "_computation"));
  // Original instruction -> fused one.
  absl::flat_hash_map<const HloInstruction*, HloInstruction*>
      old_to_new_mapping;

  int param = 0;
  old_to_new_mapping[producer] =
      builder.AddInstruction(HloInstruction::CreateParameter(
          param, producer->shape(), absl::StrCat("parameter_", param)));
  param++;

  std::vector<HloInstruction*> parameters = {producer};

  std::function<void(HloInstruction*)> create_computation =
      [&](HloInstruction* instr) -> void {
    if (old_to_new_mapping.contains(instr)) {
      return;
    }
    std::vector<HloInstruction*> new_operands;
    for (HloInstruction* operand : instr->mutable_operands()) {
      create_computation(operand);
      new_operands.push_back(old_to_new_mapping[operand]);
    }
    if (HloPredicateIsOp<HloOpcode::kParameter>(instr)) {
      old_to_new_mapping[instr] =
          builder.AddInstruction(HloInstruction::CreateParameter(
              param, instr->shape(), absl::StrCat("parameter_", param)));
      parameters.push_back(instr);
      param++;
    } else {
      old_to_new_mapping[instr] = builder.AddInstruction(
          instr->CloneWithNewOperands(instr->shape(), new_operands));
    }
  };
  create_computation(root);

  HloComputation* computation =
      root->GetModule()->AddComputationAndUnifyNamesAndIds(builder.Build(),
                                                           /*is_entry=*/false);

  HloInstruction* normalization_fusion =
      root->parent()->AddInstruction(HloInstruction::CreateFusion(
          root->shape(), HloInstruction::FusionKind::kCustom, parameters,
          computation));

  normalization_fusion->GetModule()->SetAndUniquifyInstrName(
      normalization_fusion, "triton_softmax");
  ABSL_ASSIGN_OR_RETURN(
      auto gpu_config,
      normalization_fusion->backend_config<GpuBackendConfig>());
  FusionBackendConfig& backend_config =
      *gpu_config.mutable_fusion_backend_config();
  backend_config.set_kind(kTritonFusionKind);
  ABSL_RETURN_IF_ERROR(normalization_fusion->set_backend_config(gpu_config));
  return xla::Cast<HloFusionInstruction>(normalization_fusion);
}

// Runs an HLO pipeline to convert the `module` to the stage as it would look
// like in the main XLA:GPU compilation pipeline if the normalization diamond
// were not fused by SoftmaxRewriterTriton.
//
// Before the FusionPipeline, this function runs passes that are relevant to the
// instructions in the normalization diamond and are placed between
// SoftmaxRewriterTriton and PriorityFusion in the main compilation pipeline:
// passes that rewrite and split reductions.
absl::Status RunFusionPipeline(
    HloModule* module, const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context) {
  HloPassPipeline reduction_pipeline("reduction_pipeline");
  // Passes that run after SoftmaxRewriterTriton and before PriorityFusion and
  // transform reductions.
  reduction_pipeline.AddPass<ReductionDimensionGrouper>();
  reduction_pipeline.AddPass<HloPassFix<ReductionSplitter>>(
      device_info,
      /*ignore_small_reduce_dims=*/false);
  reduction_pipeline.AddPass<HloPassFix<TreeReductionRewriter>>(device_info);

  ABSL_RETURN_IF_ERROR(reduction_pipeline.Run(module).status());

  HloPassPipeline fusion_pipeline =
      FusionPipeline(module->config().debug_options(), shape_size, alias_info,
                     /*thread_pool=*/nullptr, device_info, mlir_context);
  // The main pipeline wraps the ops that are left unfused before scheduling.
  // Do the same here, so that every kernel is a fusion.
  fusion_pipeline.AddPass<FusionWrapper>(device_info);
  return fusion_pipeline.Run(module).status();
}

// Returns a run time estimate for instructions in the `fusion` if they were
// fused without SoftmaxRewriterTriton.
//
// This can help us understand how effective `ReductionSplitter` and
// `PriorityFusion` are for this fusion.
//
// In the bigger module, the instructions in the normalization diamond will be
// fused with other instructions around it, so it's not an exact estimate, but
// should be a good enough approximation.
absl::StatusOr<absl::Duration>
EstimateOptimizedHloRunTimeWithoutSoftMaxRewriterTriton(
    const HloFusionInstruction* fusion,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context) {
  auto new_module = ExtractComputationIntoNewModule(
      *fusion->fused_instructions_computation());

  // After this call, the `new_module` will have instruction fused without
  // SoftmaxRewriterTriton.
  ABSL_RETURN_IF_ERROR(RunFusionPipeline(new_module.get(), device_info,
                                         shape_size, alias_info, mlir_context));

  VLOG(3) << "priority fusion module: " << new_module->ToString();

  HloComputation* entry_computation = new_module->entry_computation();
  GpuHloCostAnalysis::Options cost_analysis_options{
      shape_size,
      /*per_second_rates=*/{},
      /*min_latencies_seconds=*/{},
      /*count_multiple_input_accesses=*/true};
  GpuHloCostAnalysis cost_analysis(cost_analysis_options, device_info);
  ABSL_RETURN_IF_ERROR(entry_computation->Accept(&cost_analysis));

  absl::Duration total_run_time = absl::ZeroDuration();

  GpuPerformanceModelOwning gpu_performance_model(device_info);
  for (const HloInstruction* instr : entry_computation->instructions()) {
    total_run_time += gpu_performance_model.Get()
                          .EstimateRunTimeForInstruction(instr, &cost_analysis)
                          .exec_time;
    // RunFusionPipeline has wrapped every op that becomes a kernel in a fusion.
    if (HloPredicateIsOp<HloOpcode::kFusion>(instr)) {
      total_run_time += GpuPerformanceModelBase::kKernelLaunchOverhead;
    }
  }

  return total_run_time;
}

// Returns an empty `FusionDecision` if the normalization diamond should be
// fused together. In that case, also chooses and tests the best block level
// parameters. Otherwise, returns a `FusionDecision` with an explanation why the
// normalization diamond should not be fused.
//
// If `use_cost_model_to_evaluate_fusions` is set to `true`, the function will
// also use the Cost Model to estimate the run time of the fused and unfused
// versions of the normalization diamond. If the fused version is slower,
// returns a `FusionDecision` to indicate that the function should not happen.
absl::StatusOr<FusionDecision>
DecideIfShouldFuseAndMaybeSetBlockLevelParameters(
    HloFusionInstruction* normalization_fusion,
    GpuPerformanceModelWithIndexingAnalysis& indexing_performance_model,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context,
    bool use_cost_model_to_evaluate_fusions,
    tsl::thread::ThreadPool* thread_pool = nullptr) {
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(normalization_fusion);

  ABSL_ASSIGN_OR_RETURN(
      TiledRunTimeDataOrError tiled_runtime_data_or,
      indexing_performance_model
          .TryFindBestTilingForFusionAsync(
              *fusion_adaptor,
              thread_pool ? thread_pool->AsExecutor() : nullptr)
          .Await());

  if (const auto* fusion_decision =
          std::get_if<FusionDecision>(&tiled_runtime_data_or)) {
    return FusionDecision::Forbid(
        absl::StrCat("Failed to find a tiling: ", fusion_decision->Explain()));
  }

  TiledRunTimeData tiled_runtime_data =
      std::get<TiledRunTimeData>(std::move(tiled_runtime_data_or));

  if (use_cost_model_to_evaluate_fusions) {
    ABSL_ASSIGN_OR_RETURN(
        absl::Duration run_time_without_softmax_rewriter,
        EstimateOptimizedHloRunTimeWithoutSoftMaxRewriterTriton(
            normalization_fusion, device_info, shape_size, alias_info,
            mlir_context));

    const absl::Duration run_time_with_softmax_rewriter =
        tiled_runtime_data.runtime_data.exec_time +
        GpuPerformanceModelBase::kKernelLaunchOverhead;

    VLOG(2) << "run time estimate if normalization diamond fused together: "
            << run_time_with_softmax_rewriter;
    VLOG(2)
        << "run time estimate if normalization diamond is not fused together: "
        << run_time_without_softmax_rewriter;

    if (run_time_without_softmax_rewriter < run_time_with_softmax_rewriter) {
      return FusionDecision::Forbid(
          "Run time estimate for without applying the custom normalization "
          "rewrite is faster.");
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      auto backend_config,
      normalization_fusion->backend_config<GpuBackendConfig>());
  *backend_config.mutable_fusion_backend_config()
       ->mutable_block_level_fusion_config() =
      tiled_runtime_data.block_level_parameters.ToBlockLevelFusionConfig();
  ABSL_RETURN_IF_ERROR(
      normalization_fusion->set_backend_config(backend_config));
  VLOG(2) << "Fusing with backend config: " << backend_config.DebugString();

  return FusionDecision::Allow();
}

absl::StatusOr<bool> MaybeFuseDiamondImpl(
    const DiamondDescriptor& diamond,
    GpuPerformanceModelWithIndexingAnalysis& indexing_performance_model,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context,
    bool use_cost_model_to_evaluate_fusions,
    tsl::thread::ThreadPool* thread_pool = nullptr) {
  ABSL_ASSIGN_OR_RETURN(HloFusionInstruction * normalization_fusion,
                        MakeFusionForDiamond(diamond));
  HloInstruction* root = diamond.root;

  VLOG(2) << "MaybeFuseDiamondImpl: " << normalization_fusion->ToString();

  ABSL_ASSIGN_OR_RETURN(FusionDecision fusion_decision,
                        DecideIfShouldFuseAndMaybeSetBlockLevelParameters(
                            normalization_fusion, indexing_performance_model,
                            device_info, shape_size, alias_info, mlir_context,
                            use_cost_model_to_evaluate_fusions, thread_pool));

  if (fusion_decision.IsForbidden()) {
    VLOG(2) << "Not fusing: " << fusion_decision.Explain();
    normalization_fusion->DetachFromOperandsAndUsers();
    ABSL_RETURN_IF_ERROR(normalization_fusion->parent()->RemoveInstruction(
        normalization_fusion));
    return false;
  }

  if (root->IsRoot()) {
    root->parent()->set_root_instruction(normalization_fusion);
    ABSL_RETURN_IF_ERROR(
        root->parent()->RemoveInstructionAndUnusedOperands(root));
  } else {
    ABSL_RETURN_IF_ERROR(
        root->parent()->ReplaceInstruction(root, normalization_fusion));
  }
  return true;
}

// Returns `true` if the diamond passed as a parameter can be tiled correctly.
absl::StatusOr<bool> CanTileDiamond(const DiamondDescriptor& diamond,
                                    mlir::MLIRContext* mlir_context) {
  ABSL_ASSIGN_OR_RETURN(HloFusionInstruction * normalization_fusion,
                        MakeFusionForDiamond(diamond));
  std::optional<mlir::MLIRContext> local_mlir_context;
  if (mlir_context == nullptr) {
    local_mlir_context.emplace(mlir::MLIRContext::Threading::DISABLED);
    local_mlir_context->disableMultithreading();
    mlir_context = &*local_mlir_context;
  }
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(normalization_fusion);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> tiling_space,
                        TilingSpace::Create(*fusion_adaptor, mlir_context));
  absl::StatusOr<TiledHloComputation> tiled_computation_or =
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space));
  // We don't have concrete tile sizes here and don't validate Triton
  // constraints here.
  if (!tiled_computation_or.ok()) {
    VLOG(2) << absl::StrCat("TiledHloComputation::Tile failed: ",
                            tiled_computation_or.status());
  }
  bool can_tile = tiled_computation_or.ok();

  ABSL_RETURN_IF_ERROR(diamond.root->GetModule()->RemoveEmbeddedComputation(
      normalization_fusion->called_computation()));
  ABSL_RETURN_IF_ERROR(
      diamond.root->parent()->RemoveInstruction(normalization_fusion));

  return can_tile;
}

// Whether `broadcast` expands the result of `reduce` along exactly the
// dimension that `reduce` reduces.
bool BroadcastsAlongReducedDimension(const HloInstruction& broadcast,
                                     const HloInstruction& reduce) {
  const Shape& reduce_operand_shape = reduce.operand(0)->shape();
  const int64_t reduced_dimension = reduce.dimensions(0);
  if (ShapeUtil::EqualIgnoringElementType(broadcast.shape(),
                                          reduce_operand_shape)) {
    return !absl::c_linear_search(broadcast.dimensions(), reduced_dimension);
  }
  CHECK(broadcast.shape().has_layout());
  CHECK(reduce_operand_shape.has_layout());

  // Bitcasts on the way changed the shape, e.g. the reduce operand is
  // [8,16,32] and the broadcast is [1,8,16,32]. The reduced dimension then has
  // another index in the broadcast, or is split into several dimensions.
  // Bitcasts do not move data, so it is found by the number of elements before
  // it and by its size in physical layout. In the example, 8 elements come
  // before the dimension of size 16 in both shapes.
  //
  // The loop finds the dimensions that the broadcast expands. They have to be
  // adjacent, and the number of elements before them and their total size have
  // to match the reduced dimension. Dimensions of size 1 hold no data and are
  // skipped.
  int64_t elements_before_reduced = 1;
  for (int64_t i = 0; i < reduce_operand_shape.dimensions().size(); ++i) {
    const int64_t logical_dim =
        LayoutUtil::Major(reduce_operand_shape.layout(), i);
    if (logical_dim == reduced_dimension) {
      break;
    }
    elements_before_reduced *= reduce_operand_shape.dimensions(logical_dim);
  }
  const int64_t reduced_size =
      reduce_operand_shape.dimensions(reduced_dimension);

  int64_t elements_before_expanded = 1;
  int64_t expanded_size = 1;
  bool is_after_expanded = false;
  for (int64_t i = 0; i < broadcast.shape().dimensions().size(); ++i) {
    const int64_t logical_dim =
        LayoutUtil::Major(broadcast.shape().layout(), i);
    const int64_t size = broadcast.shape().dimensions(logical_dim);
    if (size == 1) {
      continue;
    }
    if (!absl::c_linear_search(broadcast.dimensions(), logical_dim)) {
      if (is_after_expanded) {
        return false;
      }
      expanded_size *= size;
    } else if (expanded_size == 1) {
      elements_before_expanded *= size;
    } else {
      is_after_expanded = true;
    }
  }
  return elements_before_expanded == elements_before_reduced &&
         expanded_size == reduced_size;
}

FusionDecision ShouldFuseReduction(const HloInstruction& reduce,
                                   const se::GpuComputeCapability& cc) {
  if (CodegenDecision is_supported = IsTritonSupportedInstruction(reduce, cc);
      !is_supported) {
    return FusionDecision::Forbid(is_supported.Explain());
  }

  if (reduce.dimensions().size() != 1) {
    return FusionDecision::Forbid(
        "The reductions in the diamond must reduce 1 dimension.");
  }

  // Ensure that the reduction's identity is either a constant or a supported
  // convert of a constant.
  const HloInstruction* identity = reduce.operand(1);
  bool should_fuse_identity =
      HloPredicateIsOp<HloOpcode::kConstant>(identity) ||
      (HloPredicateIsOp<HloOpcode::kConvert>(identity) &&
       identity->operand(0)->opcode() == HloOpcode::kConstant &&
       IsTritonSupportedInstruction(*identity, cc));
  if (!should_fuse_identity) {
    return FusionDecision::Forbid(
        "Reduction identity is not a constant or a supported convert of a "
        "constant.");
  }

  return FusionDecision::Allow();
}

DiamondMatchingDecision MatchesTritonCompatibleClosedReductionDiamondImpl(
    HloInstruction* instr, const se::GpuComputeCapability& cc) {
  if (!instr->IsElementwiseBinary()) {
    return FusionDecision::Forbid("Root is not elementwise binary.");
  }

  if (!IsTritonSupportedInstructionForFusion(*instr, cc)) {
    return FusionDecision::Forbid(
        "Root is not supported for Triton instruction.");
  }

  HloInstruction* producer;
  HloInstruction* reduce;

  // The fusion clones the root, so the operand order is kept.
  const auto broadcast_and_producer_operand = MatchBroadcastOperand(instr, cc);
  if (!broadcast_and_producer_operand.has_value()) {
    return FusionDecision::Forbid(
        "Could not find a trivial connection from root to a broadcast.");
  }
  const auto [broadcast, producer_operand] = *broadcast_and_producer_operand;

  if (!TrivialEdge(&reduce, broadcast->mutable_operand(0), HloOpcode::kReduce,
                   cc)) {
    return FusionDecision::Forbid(
        "Could not find a trivial connection from matched broadcast to a "
        "reduction.");
  }

  if (FusionDecision should_fuse_reduction = ShouldFuseReduction(*reduce, cc);
      !should_fuse_reduction) {
    VLOG(2) << should_fuse_reduction.Explain();
    return should_fuse_reduction;
  }

  // Ensure that the reduction's identity is either a constant or a supported
  // convert of a constant.
  const HloInstruction* identity = reduce->operand(1);
  bool should_fuse_identity =
      HloPredicateIsOp<HloOpcode::kConstant>(identity) ||
      (HloPredicateIsOp<HloOpcode::kConvert>(identity) &&
       identity->operand(0)->opcode() == HloOpcode::kConstant &&
       IsTritonSupportedInstruction(*identity, cc));
  if (!should_fuse_identity) {
    return FusionDecision::Forbid(
        "Reduction identity is not a constant or a supported convert of a "
        "constant.");
  }

  if (!HasOneUse(broadcast) || !HasOneUse(reduce)) {
    return FusionDecision::Forbid("More than one use of broadcast or reduce.");
  }

  producer = reduce->mutable_operand(0);

  if (!BroadcastsAlongReducedDimension(*broadcast, *reduce)) {
    return FusionDecision::Forbid(
        "Broadcast is not along the reduction dimension.");
  }

  while (IsTriviallyFusible(producer, cc)) {
    producer = ChooseOperandForFusionProcessing(producer);
  }

  if (!IsTriviallyConnectedProducerOf(producer, producer_operand, cc)) {
    return FusionDecision::Forbid("Producer is not trivially connected.");
  }

  if (producer != producer_operand && producer_operand->user_count() != 1) {
    return FusionDecision::Forbid("Unsupported root-producer connection.");
  }

  VLOG(2) << "Matched Softmax diamond with: ";
  VLOG(2) << "root: " << instr->ToString();
  VLOG(2) << "producer: " << producer->ToString();
  VLOG(2) << "broadcast: " << broadcast->ToString();
  VLOG(2) << "reduce: " << reduce->ToString();

  return producer;
}

// A row reduction region generalizes the normalization diamond: it holds any
// number of reductions of the rows of a tensor together with the elementwise
// instructions that produce the rows, that combine the reduced values, and
// that use the reduced values on the rows again. Examples are the forward and
// backward passes of RMSNorm, which reuse the reciprocal norm several times,
// and a masked log-softmax, which needs the maximum and the sum of each row.
//
// Triton computes such a region for one row at a time, so every operand is
// read once however many reductions there are. The native emitters need one
// kernel per reduction and one for the instructions after it.
//
// The fusion of a region writes its result to memory, and it does not take
// part in the multi-output fusion of the native emitters. A region therefore
// replaces exactly the kernels of its instructions if no user of its root can
// be fused. If the only user of the root can be fused, the native emitters
// keep the result in registers; it then is the root of a region if writing it
// and reading it back moves fewer bytes than the reduction kernels read that
// the region replaces. Other results are not the root of a region.
//
// The role of an instruction follows from its shape: the rows have the shape
// of the root, and the reductions are along the minor dimension. All shapes
// have the default layout, so that a row is contiguous in every operand.
enum class RegionRole {
  kRow,                 // Elementwise, has the shape of the rows.
  kReduced,             // Elementwise, has the shape of the reduced rows.
  kReductionBroadcast,  // Expands a reduced value along the rows.
  kOperandBroadcast,    // Any other broadcast, its operand is an operand.
  kReduce,
  kConstant,  // Scalar constant, possibly converted.
};

struct RowReductionRegion {
  HloInstruction* root = nullptr;
  absl::flat_hash_map<const HloInstruction*, RegionRole> roles;
};

// Bounds the time to match, to tile and to compile one region.
constexpr int64_t kMaxRegionSize = 128;

// Returns whether the fusion passes could fuse `instr` with its producer, so
// that the result of the producer is not written to memory.
bool IsFusibleConsumer(const HloInstruction& instr) {
  if (!instr.IsFusible()) {
    return false;
  }
  if (instr.IsElementwise()) {
    return true;
  }
  switch (instr.opcode()) {
    case HloOpcode::kFusion:
      return instr.fusion_kind() != HloInstruction::FusionKind::kCustom ||
             IsGenericTritonFusion(instr);
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kConcatenate:
    case HloOpcode::kCopy:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kGather:
    case HloOpcode::kPad:
    case HloOpcode::kReduce:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kScatter:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return true;
    default:
      return false;
  }
}

// How the fusion passes treat the result of an instruction.
enum class ResultUse {
  // No user can be fused with the instruction, e.g. the users are GEMMs,
  // tuples or loops. The result is written to memory, and no kernel shares the
  // computation of the instruction with another one.
  kWrittenToMemory,
  // The only user can be fused with the instruction, which then keeps the
  // result in registers.
  kFusedIntoSingleUser,
  // Several users, and some of them can be fused with the instruction. The
  // fusion passes may duplicate the instruction, or compute it together with
  // some of the users in a multi-output fusion.
  kShared,
};

// Bitcasts are fused into their users first, so they do not count as users
// themselves.
ResultUse ClassifyResultUse(const HloInstruction* instr) {
  if (instr == instr->parent()->root_instruction()) {
    return ResultUse::kWrittenToMemory;
  }
  int64_t num_fusible_users = 0;
  int64_t num_other_users = 0;
  absl::flat_hash_set<const HloInstruction*> visited = {instr};
  std::vector<const HloInstruction*> worklist = {instr};
  while (!worklist.empty()) {
    const HloInstruction* current = worklist.back();
    worklist.pop_back();
    for (const HloInstruction* user : current->users()) {
      if (user->opcode() == HloOpcode::kBitcast &&
          user != user->parent()->root_instruction()) {
        if (visited.insert(user).second) {
          worklist.push_back(user);
        }
      } else if (IsFusibleConsumer(*user)) {
        ++num_fusible_users;
      } else {
        ++num_other_users;
      }
    }
  }
  if (num_fusible_users == 0) {
    return ResultUse::kWrittenToMemory;
  }
  return num_fusible_users == 1 && num_other_users == 0
             ? ResultUse::kFusedIntoSingleUser
             : ResultUse::kShared;
}

bool IsScalarConstant(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kConstant &&
         ShapeUtil::IsScalar(instr->shape());
}

class RowReductionRegionMatcher {
 public:
  RowReductionRegionMatcher(HloInstruction* root,
                            const se::GpuComputeCapability& cc)
      : root_(root), cc_(cc) {}

  std::optional<RowReductionRegion> Match() {
    if (root_->HasControlDependencies() || root_->HasSideEffect()) {
      return std::nullopt;
    }
    const Shape& row_shape = root_->shape();
    if (!root_->IsElementwise() || root_->operand_count() == 0 ||
        !row_shape.IsArray() || row_shape.is_unbounded_dynamic() ||
        row_shape.dimensions().size() < 2 || !row_shape.has_layout() ||
        !IsTritonSupportedInstructionForFusion(*root_, cc_)) {
      return std::nullopt;
    }
    const ResultUse result_use = ClassifyResultUse(root_);
    if (result_use == ResultUse::kShared ||
        !LayoutUtil::IsMonotonicWithDim0Major(row_shape.layout())) {
      return std::nullopt;
    }
    reduced_dimension_ = row_shape.dimensions().size() - 1;
    if (row_shape.dimensions(reduced_dimension_) <= 1) {
      return std::nullopt;
    }
    row_dimensions_.assign(row_shape.dimensions().begin(),
                           row_shape.dimensions().end());
    reduced_dimensions_ = row_dimensions_;
    reduced_dimensions_.erase(reduced_dimensions_.begin() + reduced_dimension_);

    RowReductionRegion region;
    region.root = root_;
    absl::flat_hash_set<const HloInstruction*> excluded;
    while (true) {
      if (!Collect(excluded, region.roles)) {
        return std::nullopt;
      }
      if (!ExcludeEscapingRows(region.roles, excluded) &&
          !ExcludeCostlyDuplicates(region.roles, excluded)) {
        break;
      }
    }
    const bool has_reduction =
        absl::c_any_of(region.roles, [](const auto& instr_and_role) {
          return instr_and_role.second == RegionRole::kReduce;
        });
    if (!has_reduction) {
      return std::nullopt;
    }
    for (const HloInstruction* operand : Operands(root_, region.roles, {})) {
      if (!HasDefaultLayout(operand->shape()) || SplitsNativeFusion(operand)) {
        return std::nullopt;
      }
    }
    if (result_use == ResultUse::kFusedIntoSingleUser &&
        BytesReadByReplacedReductions(region.roles) <=
            2 * ShapeUtil::ByteSizeOfElements(row_shape)) {
      return std::nullopt;
    }
    return region;
  }

 private:
  using Roles = absl::flat_hash_map<const HloInstruction*, RegionRole>;

  static bool HasDefaultLayout(const Shape& shape) {
    return shape.IsArray() && !shape.is_unbounded_dynamic() &&
           shape.has_layout() &&
           LayoutUtil::IsMonotonicWithDim0Major(shape.layout());
  }

  bool HasDimensions(const HloInstruction* instr,
                     absl::Span<const int64_t> dimensions) const {
    return HasDefaultLayout(instr->shape()) &&
           absl::MakeConstSpan(instr->shape().dimensions()) == dimensions;
  }

  // An elementwise operand of the region is an instruction that Triton cannot
  // generate. The native emitters would have fused it with the instructions of
  // the region, so that its result stays in registers. As an operand of a
  // Triton fusion it is written to memory and read back.
  bool SplitsNativeFusion(const HloInstruction* instr) const {
    return instr->IsElementwise() && instr->operand_count() > 0 &&
           !IsTritonSupportedInstructionForFusion(*instr, cc_);
  }

  bool IsReductionBroadcast(const HloInstruction* broadcast) const {
    if (!HasDimensions(broadcast, row_dimensions_) ||
        !HasDimensions(broadcast->operand(0), reduced_dimensions_) ||
        broadcast->dimensions().size() != reduced_dimensions_.size()) {
      return false;
    }
    for (int64_t i = 0; i < broadcast->dimensions().size(); ++i) {
      if (broadcast->dimensions(i) != (i < reduced_dimension_ ? i : i + 1)) {
        return false;
      }
    }
    return true;
  }

  // Returns the role that `instr` has in the region if it is part of it.
  std::optional<RegionRole> Classify(const HloInstruction* instr) const {
    if (instr->HasSideEffect() || instr->HasControlDependencies()) {
      return std::nullopt;
    }
    if (instr->opcode() == HloOpcode::kBroadcast) {
      if (!IsTritonSupportedInstructionForFusion(*instr, cc_)) {
        return std::nullopt;
      }
      if (IsReductionBroadcast(instr)) {
        return RegionRole::kReductionBroadcast;
      }
      if (HasDimensions(instr, row_dimensions_) ||
          HasDimensions(instr, reduced_dimensions_)) {
        return RegionRole::kOperandBroadcast;
      }
      return std::nullopt;
    }
    if (instr->opcode() == HloOpcode::kReduce) {
      if (instr->operand_count() != 2 ||
          !HasDimensions(instr, reduced_dimensions_) ||
          !HasDimensions(instr->operand(0), row_dimensions_) ||
          !ShouldFuseReduction(*instr, cc_) ||
          instr->dimensions(0) != reduced_dimension_) {
        return std::nullopt;
      }
      return RegionRole::kReduce;
    }
    if (!instr->IsElementwise() || instr->operand_count() == 0 ||
        !IsTritonSupportedInstructionForFusion(*instr, cc_)) {
      return std::nullopt;
    }
    if (HasDimensions(instr, row_dimensions_)) {
      return RegionRole::kRow;
    }
    if (HasDimensions(instr, reduced_dimensions_)) {
      return RegionRole::kReduced;
    }
    return std::nullopt;
  }

  // Collects the instructions that the root reaches through instructions of
  // the region, without `excluded`. Returns false if the region is too large.
  bool Collect(const absl::flat_hash_set<const HloInstruction*>& excluded,
               Roles& roles) const {
    roles.clear();
    roles[root_] = RegionRole::kRow;
    std::vector<const HloInstruction*> worklist = {root_};
    auto add = [&](const HloInstruction* instr, RegionRole role) {
      if (roles.emplace(instr, role).second) {
        worklist.push_back(instr);
      }
    };
    auto add_constant = [&](const HloInstruction* instr) {
      if (excluded.contains(instr) ||
          !IsTritonSupportedInstructionForFusion(*instr, cc_)) {
        return;
      }
      if (IsScalarConstant(instr)) {
        add(instr, RegionRole::kConstant);
      } else if (instr->opcode() == HloOpcode::kConvert &&
                 IsScalarConstant(instr->operand(0))) {
        add(instr, RegionRole::kConstant);
      }
    };
    while (!worklist.empty()) {
      const HloInstruction* instr = worklist.back();
      worklist.pop_back();
      switch (roles.at(instr)) {
        case RegionRole::kConstant:
          if (instr->opcode() == HloOpcode::kConvert) {
            add_constant(instr->operand(0));
          }
          break;
        case RegionRole::kOperandBroadcast:
          add_constant(instr->operand(0));
          break;
        case RegionRole::kReduce:
          add_constant(instr->operand(1));
          [[fallthrough]];
        case RegionRole::kRow:
        case RegionRole::kReduced:
        case RegionRole::kReductionBroadcast:
          for (int64_t i = 0; i < instr->operand_count(); ++i) {
            const HloInstruction* operand = instr->operand(i);
            if (roles.at(instr) == RegionRole::kReduce && i > 0) {
              break;
            }
            if (excluded.contains(operand)) {
              continue;
            }
            if (std::optional<RegionRole> role = Classify(operand)) {
              add(operand, *role);
            }
          }
          break;
      }
      if (roles.size() > kMaxRegionSize) {
        return false;
      }
    }
    // The identity of a reduction has to be part of the fusion.
    for (const auto& [instr, role] : roles) {
      if (role == RegionRole::kReduce && !roles.contains(instr->operand(1))) {
        return false;
      }
    }
    return true;
  }

  static bool IsUsedOutside(const HloInstruction* instr, const Roles& roles) {
    return instr == instr->parent()->root_instruction() ||
           absl::c_any_of(instr->users(), [&](const HloInstruction* user) {
             return !roles.contains(user);
           });
  }

  // The fusion has one result, so instructions on the rows that have another
  // user become operands of the region. Returns whether there were any.
  bool ExcludeEscapingRows(
      const Roles& roles,
      absl::flat_hash_set<const HloInstruction*>& excluded) const {
    bool changed = false;
    for (const auto& [instr, role] : roles) {
      if (role == RegionRole::kRow && instr != root_ &&
          IsUsedOutside(instr, roles)) {
        changed |= excluded.insert(instr).second;
      }
    }
    return changed;
  }

  // Returns the operands of the region that `from` reaches without going
  // through `stops`.
  absl::flat_hash_set<const HloInstruction*> Operands(
      const HloInstruction* from, const Roles& roles,
      const absl::flat_hash_set<const HloInstruction*>& stops) const {
    absl::flat_hash_set<const HloInstruction*> operands;
    absl::flat_hash_set<const HloInstruction*> visited = {from};
    std::vector<const HloInstruction*> worklist = {from};
    while (!worklist.empty()) {
      const HloInstruction* instr = worklist.back();
      worklist.pop_back();
      for (const HloInstruction* operand : instr->operands()) {
        if (!roles.contains(operand)) {
          operands.insert(operand);
        } else if (!stops.contains(operand) && visited.insert(operand).second) {
          worklist.push_back(operand);
        }
      }
    }
    return operands;
  }

  // Returns the number of bytes that the native reduction kernels read which
  // are not needed once the region is fused.
  //
  // Each reduction of the region is a kernel that reads the operands of the
  // region it depends on. Reductions that do not depend on each other can
  // share a kernel, so every operand counts once per level of dependent
  // reductions. A reduction whose result is used outside of the region is
  // still needed there.
  int64_t BytesReadByReplacedReductions(const Roles& roles) const {
    absl::flat_hash_map<const HloInstruction*, int64_t> levels;
    std::function<int64_t(const HloInstruction*)> level_of =
        [&](const HloInstruction* instr) -> int64_t {
      if (auto it = levels.find(instr); it != levels.end()) {
        return it->second;
      }
      int64_t level = 0;
      for (const HloInstruction* operand : instr->operands()) {
        if (roles.contains(operand)) {
          level = std::max(level, level_of(operand));
        }
      }
      if (roles.at(instr) == RegionRole::kReduce) {
        ++level;
      }
      levels[instr] = level;
      return level;
    };
    // The values on the way from a reduction to the rows.
    auto is_reduced_value = [&](const HloInstruction* instr) {
      auto it = roles.find(instr);
      return it != roles.end() &&
             (it->second == RegionRole::kReduce ||
              it->second == RegionRole::kReduced ||
              it->second == RegionRole::kReductionBroadcast);
    };
    auto is_needed_outside = [&](const HloInstruction* reduce) {
      absl::flat_hash_set<const HloInstruction*> visited = {reduce};
      std::vector<const HloInstruction*> worklist = {reduce};
      while (!worklist.empty()) {
        const HloInstruction* instr = worklist.back();
        worklist.pop_back();
        if (IsUsedOutside(instr, roles)) {
          return true;
        }
        for (const HloInstruction* user : instr->users()) {
          if (is_reduced_value(user) && visited.insert(user).second) {
            worklist.push_back(user);
          }
        }
      }
      return false;
    };
    absl::flat_hash_map<int64_t, absl::flat_hash_set<const HloInstruction*>>
        operands_per_level;
    for (const auto& [instr, role] : roles) {
      if (role == RegionRole::kReduce && !is_needed_outside(instr)) {
        operands_per_level[level_of(instr)].merge(Operands(instr, roles, {}));
      }
    }
    int64_t bytes = 0;
    for (const auto& [level, operands] : operands_per_level) {
      for (const HloInstruction* operand : operands) {
        if (operand->shape().IsArray()) {
          bytes += ShapeUtil::ByteSizeOfElements(operand->shape());
        }
      }
    }
    return bytes;
  }

  // Reduced values that have a user outside of the region stay outside as
  // well, so the region computes them a second time. That is free if the
  // region reads the rows they are computed from anyway. Otherwise it is
  // cheaper to read the reduced value, which then becomes an operand of the
  // region. Returns whether there was such a value.
  bool ExcludeCostlyDuplicates(
      const Roles& roles,
      absl::flat_hash_set<const HloInstruction*>& excluded) const {
    absl::flat_hash_set<const HloInstruction*> duplicates;
    for (const auto& [instr, role] : roles) {
      if ((role == RegionRole::kReduced || role == RegionRole::kReduce ||
           role == RegionRole::kReductionBroadcast) &&
          IsUsedOutside(instr, roles)) {
        duplicates.insert(instr);
      }
    }
    if (duplicates.empty()) {
      return false;
    }
    const absl::flat_hash_set<const HloInstruction*> read_anyway =
        Operands(root_, roles, duplicates);
    const int64_t reduced_elements = Product(reduced_dimensions_);
    bool changed = false;
    for (const HloInstruction* duplicate : duplicates) {
      for (const HloInstruction* operand : Operands(duplicate, roles, {})) {
        const bool is_small =
            operand->shape().IsArray() &&
            !operand->shape().is_unbounded_dynamic() &&
            ShapeUtil::ElementsIn(operand->shape()) <= reduced_elements;
        if (!is_small && !read_anyway.contains(operand)) {
          changed |= excluded.insert(duplicate).second;
          break;
        }
      }
    }
    return changed;
  }

  HloInstruction* root_;
  const se::GpuComputeCapability& cc_;
  int64_t reduced_dimension_ = 0;
  std::vector<int64_t> row_dimensions_;
  std::vector<int64_t> reduced_dimensions_;
};

// Creates a fusion for the instructions of `region`. Every other instruction
// that they use becomes an operand. As for diamonds, the fusion is added to
// the computation but does not replace the root yet.
absl::StatusOr<HloFusionInstruction*> MakeFusionForRegion(
    const RowReductionRegion& region) {
  HloInstruction* root = region.root;
  HloComputation::Builder builder("triton_row_reduction_computation");
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> old_to_new;
  std::vector<HloInstruction*> operands;

  std::function<HloInstruction*(HloInstruction*)> clone =
      [&](HloInstruction* instr) -> HloInstruction* {
    if (auto it = old_to_new.find(instr); it != old_to_new.end()) {
      return it->second;
    }
    HloInstruction* result;
    if (!region.roles.contains(instr)) {
      result = builder.AddInstruction(HloInstruction::CreateParameter(
          operands.size(), instr->shape(),
          absl::StrCat("parameter_", operands.size())));
      operands.push_back(instr);
    } else {
      std::vector<HloInstruction*> new_operands;
      new_operands.reserve(instr->operand_count());
      for (HloInstruction* operand : instr->mutable_operands()) {
        new_operands.push_back(clone(operand));
      }
      result = builder.AddInstruction(
          instr->CloneWithNewOperands(instr->shape(), new_operands));
    }
    old_to_new[instr] = result;
    return result;
  };
  clone(root);

  HloComputation* computation =
      root->GetModule()->AddComputationAndUnifyNamesAndIds(builder.Build(),
                                                           /*is_entry=*/false);
  HloInstruction* fusion =
      root->parent()->AddInstruction(HloInstruction::CreateFusion(
          root->shape(), HloInstruction::FusionKind::kCustom, operands,
          computation));
  fusion->GetModule()->SetAndUniquifyInstrName(fusion, "triton_row_reduction");
  ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                        fusion->backend_config<GpuBackendConfig>());
  gpu_config.mutable_fusion_backend_config()->set_kind(kTritonFusionKind);
  ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_config));
  return xla::Cast<HloFusionInstruction>(fusion);
}

// Finds the row reduction regions of `computation`. Regions are found from
// the users towards the operands, so that each region is as large as possible.
std::vector<RowReductionRegion> FindRowReductionRegions(
    HloComputation* computation, const se::GpuComputeCapability& cc) {
  std::vector<RowReductionRegion> regions;
  std::vector<HloInstruction*> post_order =
      computation->MakeInstructionPostOrder();
  if (absl::c_none_of(post_order, HloPredicateIsOp<HloOpcode::kReduce>)) {
    return regions;
  }
  // Instructions of a region must not become the root of another one: a root
  // is replaced by its fusion.
  absl::flat_hash_set<const HloInstruction*> in_region;
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    HloInstruction* instr = *it;
    if (in_region.contains(instr)) {
      continue;
    }
    std::optional<RowReductionRegion> region =
        RowReductionRegionMatcher(instr, cc).Match();
    if (!region.has_value()) {
      continue;
    }
    for (const auto& [member, role] : region->roles) {
      in_region.insert(member);
    }
    regions.push_back(std::move(*region));
  }
  return regions;
}

// The decision for a region only depends on what the region computes, so
// repeated layers and unrolled steps share it.
struct RegionDecisionCache {
  // Holds the backend config of the fusion if the region should be fused.
  absl::flat_hash_map<std::string, std::optional<GpuBackendConfig>> decisions;
};

absl::StatusOr<bool> MaybeFuseRegion(
    const RowReductionRegion& region,
    GpuPerformanceModelWithIndexingAnalysis& indexing_performance_model,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    const GpuAliasInfo* alias_info, MLIRContext* mlir_context,
    bool use_cost_model_to_evaluate_fusions,
    tsl::thread::ThreadPool* thread_pool, RegionDecisionCache& cache) {
  ABSL_ASSIGN_OR_RETURN(HloFusionInstruction * fusion,
                        MakeFusionForRegion(region));
  HloInstruction* root = region.root;
  HloComputation* fused_computation = fusion->called_computation();

  std::string key = fused_computation->ToString(HloPrintOptions::Fingerprint());
  auto it = cache.decisions.find(key);
  if (it == cache.decisions.end()) {
    ABSL_ASSIGN_OR_RETURN(FusionDecision decision,
                          DecideIfShouldFuseAndMaybeSetBlockLevelParameters(
                              fusion, indexing_performance_model, device_info,
                              shape_size, alias_info, mlir_context,
                              use_cost_model_to_evaluate_fusions, thread_pool));
    std::optional<GpuBackendConfig> config;
    if (decision.CanFuse()) {
      ABSL_ASSIGN_OR_RETURN(config, fusion->backend_config<GpuBackendConfig>());
    } else {
      VLOG(2) << "Not fusing the row reduction region of " << root->name()
              << ": " << decision.Explain();
    }
    it = cache.decisions.emplace(std::move(key), std::move(config)).first;
  } else if (it->second.has_value()) {
    ABSL_RETURN_IF_ERROR(fusion->set_backend_config(*it->second));
  }

  if (!it->second.has_value()) {
    HloComputation* parent = fusion->parent();
    fusion->DetachFromOperandsAndUsers();
    ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(fusion));
    ABSL_RETURN_IF_ERROR(
        root->GetModule()->RemoveEmbeddedComputation(fused_computation));
    return false;
  }

  VLOG(2) << "Fusing the row reduction region of " << root->name() << " with "
          << region.roles.size() << " instructions";
  if (root->IsRoot()) {
    root->parent()->set_root_instruction(fusion);
    ABSL_RETURN_IF_ERROR(
        root->parent()->RemoveInstructionAndUnusedOperands(root));
  } else {
    ABSL_RETURN_IF_ERROR(root->parent()->ReplaceInstruction(root, fusion));
  }
  return true;
}

}  // anonymous namespace

DiamondMatchingDecision
SoftmaxRewriterTriton::MatchesTritonCompatibleClosedReductionDiamond(
    HloInstruction* instr) const {
  return MatchesTritonCompatibleClosedReductionDiamondImpl(
      instr, device_info_.gpu_compute_capability());
}

absl::StatusOr<std::vector<DiamondDescriptor>>
SoftmaxRewriterTriton::FindAllFusibleNormalizationDiamonds(
    HloModule& module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) const {
  const se::GpuComputeCapability& cc = device_info_.gpu_compute_capability();
  std::vector<DiamondDescriptor> matched_diamonds;

  for (HloComputation* comp :
       module.MakeNonfusionComputations(execution_threads)) {
    if (!comp->caller_instructions(HloOpcode::kCustomCall).empty()) {
      continue;
    }
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      auto producer =
          MatchesTritonCompatibleClosedReductionDiamondImpl(instr, cc);
      if (std::holds_alternative<HloInstruction*>(producer)) {
        DiamondDescriptor diamond{
            /*root=*/instr, /*producer=*/std::get<HloInstruction*>(producer)};
        // We filter out the diamonds that cannot be tiled correctly.
        ABSL_ASSIGN_OR_RETURN(bool can_tile_diamond,
                              CanTileDiamond(diamond, mlir_context_));
        if (can_tile_diamond) {
          matched_diamonds.push_back(diamond);
        } else {
          VLOG(2) << "Cannot tile the diamond pattern described by "
                  << "instructions " << instr->ToString() << " and "
                  << std::get<HloInstruction*>(producer)->ToString() << ".";
          continue;
        }
      } else {
        VLOG(2) << "Cannot match the diamond pattern for instruction "
                << instr->ToString()
                << ". Reason: " << std::get<FusionDecision>(producer).Explain();
      }
    }
  }

  return matched_diamonds;
}

absl::StatusOr<bool> SoftmaxRewriterTriton::MaybeFuseNormalizationDiamond(
    const DiamondDescriptor& diamond) {
  HloFusionAnalysisCache fusion_analysis_cache(device_info_);
  GpuPerformanceModelWithIndexingAnalysis indexing_performance_model(
      &device_info_, &fusion_analysis_cache, shape_size_, mlir_context_,
      diamond.root->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
      mlir_context_pool_);

  return MaybeFuseDiamondImpl(diamond, indexing_performance_model, device_info_,
                              shape_size_, alias_info_, mlir_context_,
                              use_cost_model_to_evaluate_fusions_,
                              thread_pool_);
}

absl::StatusOr<bool> SoftmaxRewriterTriton::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_RETURN_IF_ERROR(EnsureTritonSupportsComputeCapability(
      device_info_.gpu_compute_capability()));

  ABSL_ASSIGN_OR_RETURN(
      std::vector<DiamondDescriptor> diamonds,
      FindAllFusibleNormalizationDiamonds(*module, execution_threads));

  HloFusionAnalysisCache fusion_analysis_cache(device_info_);
  GpuPerformanceModelWithIndexingAnalysis indexing_performance_model(
      &device_info_, &fusion_analysis_cache, shape_size_, mlir_context_,
      module->config()
          .debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
      mlir_context_pool_);

  bool changed = false;
  // The diamonds must be emitted in reverse order, to make sure that producer
  // instructions are emitted correctly when the root of diamond n is exactly
  // the producer of diamond n+1.
  for (auto diamond = diamonds.rbegin(); diamond != diamonds.rend();
       ++diamond) {
    auto fused_statusor = MaybeFuseDiamondImpl(
        *diamond, indexing_performance_model, device_info_, shape_size_,
        alias_info_, mlir_context_, use_cost_model_to_evaluate_fusions_,
        thread_pool_);
    if (!fused_statusor.ok()) {
      VLOG(2) << "MaybeFuseNormalizationDiamond failed: "
              << fused_statusor.status();
      return fused_statusor.status();
    }
    changed |= fused_statusor.value();
  }

  // The diamonds above are the subset of the row reduction regions that the
  // rewriter has always fused. Fuse the remaining ones.
  if (!fuse_row_reduction_regions_) {
    return changed;
  }
  RegionDecisionCache decision_cache;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (!computation->caller_instructions(HloOpcode::kCustomCall).empty()) {
      continue;
    }
    for (const RowReductionRegion& region : FindRowReductionRegions(
             computation, device_info_.gpu_compute_capability())) {
      ABSL_ASSIGN_OR_RETURN(
          bool fused,
          MaybeFuseRegion(region, indexing_performance_model, device_info_,
                          shape_size_, alias_info_, mlir_context_,
                          use_cost_model_to_evaluate_fusions_, thread_pool_,
                          decision_cache));
      changed |= fused;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla

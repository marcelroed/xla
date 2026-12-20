/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/config_assigner_pass.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/const_init.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "tsl/platform/cpu_info.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/autotuner/factory.h"
#include "xla/backends/gpu/core/autotuner/gpu_default_backend_policy.h"
#include "xla/backends/gpu/core/autotuner/gpu_profiler.h"
#include "xla/backends/gpu/core/autotuner/legacy_cache.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/comparison_util.h"
#include "xla/core/autotuner/autotune_cache_store.h"
#include "xla/core/autotuner/autotuner.h"
#include "xla/core/autotuner/autotuner_cache_interface.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/autotuner/codegen_orchestrator.h"
#include "xla/core/autotuner/config_assigner.h"
#include "xla/core/autotuner/directory_store.h"
#include "xla/core/autotuner/hlo_extractor.h"
#include "xla/core/autotuner/in_memory_store.h"
#include "xla/core/autotuner/profiler.h"
#include "xla/core/autotuner/tiered_cache.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/compiler.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

using AutotuneDecision = Decision;

inline bool FastAutotuneEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("XLA_DISABLE_FAST_AUTOTUNE");
    return v == nullptr || std::string_view(v) != "1";
  }();
  return enabled;
}

static absl::Mutex config_assigner_autotune_mu(absl::kConstInit);

// Returns a process-wide full-width thread pool when `FastAutotuneEnabled()` is
// active and the caller's pool is null or narrower than `MaxParallelism()`.
// Because `ConfigAssignerPass::RunImpl` holds `config_assigner_autotune_mu`, at
// most one pass uses this pool at a time, eliminating 2-thread starvation under
// multi-module compilation without oversubscribing CPU cores.
tsl::thread::ThreadPool* MaybeUpgradeAutotuneThreadPool(
    tsl::thread::ThreadPool* thread_pool) {
  if (!FastAutotuneEnabled()) {
    return thread_pool;
  }
  const int max_parallelism = std::max(1, tsl::port::MaxParallelism());
  if (thread_pool != nullptr && thread_pool->NumThreads() >= max_parallelism) {
    return thread_pool;
  }
  static auto* full_pool = new tsl::thread::ThreadPool(
      tsl::Env::Default(), "gpu_autotune_pool", max_parallelism);
  return full_pool;
}

int64_t TotalFusionIoBytes(const HloFusionInstruction& fusion) {
  auto shape_bytes = [](const Shape& shape) {
    int64_t bytes = 0;
    ShapeUtil::ForEachLeafShape(
        shape, [&](const Shape& subshape, const ShapeIndex&) {
          if (subshape.IsArray()) {
            bytes += ShapeUtil::ByteSizeOf(subshape);
          }
        });
    return bytes;
  };
  int64_t total_io_bytes = shape_bytes(fusion.shape());
  for (const HloInstruction* operand : fusion.operands()) {
    total_io_bytes += shape_bytes(operand->shape());
  }
  return total_io_bytes;
}

int BucketBatch(int64_t b) { return b <= 1 ? 0 : 1; }

int BucketDim(int64_t d) {
  if (d <= 64) return 0;
  if (d <= 256) return 1;
  if (d <= 1024) return 2;
  return 3;
}

std::string FormatLayout(const Shape& shape) {
  if (!shape.has_layout()) {
    return "none";
  }
  return absl::StrJoin(shape.layout().minor_to_major(), ",");
}

std::string FormatAccAlg(const PrecisionConfig& pc) {
  return absl::StrCat(static_cast<int>(pc.algorithm()), ":",
                      absl::StrJoin(pc.operand_precision(), ","));
}

std::string FormatDotDnums(const DotDimensionNumbers& dnums) {
  return absl::StrCat(
      "lb=", absl::StrJoin(dnums.lhs_batch_dimensions(), ","),
      ";rb=", absl::StrJoin(dnums.rhs_batch_dimensions(), ","),
      ";lc=", absl::StrJoin(dnums.lhs_contracting_dimensions(), ","),
      ";rc=", absl::StrJoin(dnums.rhs_contracting_dimensions(), ","));
}

bool ExtractGemmDims(const Shape& lhs_shape, const Shape& rhs_shape,
                     const DotDimensionNumbers& dnums, int64_t& b, int64_t& m,
                     int64_t& n, int64_t& k) {
  if (!lhs_shape.IsArray() || !rhs_shape.IsArray()) {
    return false;
  }
  b = 1;
  for (int64_t dim : dnums.lhs_batch_dimensions()) {
    if (dim < 0 || dim >= static_cast<int64_t>(lhs_shape.dimensions().size())) {
      return false;
    }
    b *= lhs_shape.dimensions(dim);
  }
  k = 1;
  for (int64_t dim : dnums.lhs_contracting_dimensions()) {
    if (dim < 0 || dim >= static_cast<int64_t>(lhs_shape.dimensions().size())) {
      return false;
    }
    k *= lhs_shape.dimensions(dim);
  }
  const int64_t denom = b * k;
  if (denom <= 0) {
    return false;
  }
  m = ShapeUtil::ElementsIn(lhs_shape) / denom;
  n = ShapeUtil::ElementsIn(rhs_shape) / denom;
  return m > 0 && n > 0;
}

std::string FormatCanonicalLayouts(const Shape& lhs_shape,
                                   const Shape& rhs_shape,
                                   const Shape& out_shape,
                                   const DotDimensionNumbers& dnums) {
  const bool lhs_k_minor =
      lhs_shape.has_layout() && !lhs_shape.layout().minor_to_major().empty() &&
      absl::c_linear_search(dnums.lhs_contracting_dimensions(),
                            lhs_shape.layout().minor_to_major(0));
  const bool rhs_k_minor =
      rhs_shape.has_layout() && !rhs_shape.layout().minor_to_major().empty() &&
      absl::c_linear_search(dnums.rhs_contracting_dimensions(),
                            rhs_shape.layout().minor_to_major(0));
  const int64_t lhs_non_contracting_rank =
      static_cast<int64_t>(lhs_shape.dimensions().size()) -
      dnums.lhs_batch_dimensions_size() -
      dnums.lhs_contracting_dimensions_size();
  const int64_t out_n_start =
      dnums.lhs_batch_dimensions_size() + lhs_non_contracting_rank;
  const bool out_n_minor =
      out_shape.has_layout() && !out_shape.layout().minor_to_major().empty() &&
      out_shape.layout().minor_to_major(0) >= out_n_start;
  return absl::StrCat(lhs_k_minor ? "1" : "0", rhs_k_minor ? "1" : "0",
                      out_n_minor ? "1" : "0");
}

// Structural signature of a GEMM fusion computation capturing graph topology,
// opcodes, shapes, and layouts, while ignoring scalar constant numeric values
// (preserving only 0/1 distinction since those can affect cuBLASLt rewriting).
std::optional<std::string> ComputeFusionStructureSignature(
    const HloComputation* comp) {
  absl::flat_hash_map<const HloInstruction*, int> id_map;
  std::string sig;
  int next_id = 0;
  for (const HloInstruction* inst : comp->MakeInstructionPostOrder()) {
    if (!inst->called_computations().empty()) {
      return std::nullopt;
    }
    const int id = next_id++;
    id_map[inst] = id;
    absl::StrAppend(&sig, static_cast<int>(inst->opcode()), "(");
    for (int64_t i = 0; i < inst->operand_count(); ++i) {
      if (i > 0) {
        absl::StrAppend(&sig, ",");
      }
      absl::StrAppend(&sig, id_map[inst->operand(i)]);
    }
    absl::StrAppend(&sig, "):");
    switch (inst->opcode()) {
      case HloOpcode::kParameter:
        absl::StrAppend(&sig, "p", inst->parameter_number(), ":");
        break;
      case HloOpcode::kConstant:
        if (ShapeUtil::IsScalar(inst->shape())) {
          const Literal& lit = inst->literal();
          const bool is_zero = lit.IsZero({});
          const bool is_one = lit.IsAll(static_cast<int8_t>(1));
          absl::StrAppend(&sig, "sc", is_zero ? "0" : (is_one ? "1" : "x"),
                          ":");
        } else {
          absl::StrAppend(&sig, "tc:");
        }
        break;
      case HloOpcode::kBroadcast:
      case HloOpcode::kTranspose:
        absl::StrAppend(&sig, "d=", absl::StrJoin(inst->dimensions(), ","),
                        ":");
        break;
      case HloOpcode::kSlice:
        absl::StrAppend(&sig, "sl=", absl::StrJoin(inst->slice_starts(), ","),
                        "/", absl::StrJoin(inst->slice_limits(), ","), "/",
                        absl::StrJoin(inst->slice_strides(), ","), ":");
        break;
      case HloOpcode::kGetTupleElement:
        absl::StrAppend(&sig, "gte=", inst->tuple_index(), ":");
        break;
      case HloOpcode::kConcatenate:
        absl::StrAppend(&sig, "cd=", inst->concatenate_dimension(), ":");
        break;
      case HloOpcode::kCompare:
        absl::StrAppend(&sig, "cmp=",
                        static_cast<int>(inst->comparison_direction()), ":");
        break;
      default:
        break;
    }
    absl::StrAppend(&sig, ShapeUtil::HumanStringWithLayout(inst->shape()), ";");
  }
  return sig;
}

std::optional<ConfigAssigner::SimilarityInfo> ComputeSimilarityInfo(
    const HloInstruction& instr) {
  // 1. Standalone cuBLASLt matmul custom calls.
  if (instr.opcode() == HloOpcode::kCustomCall &&
      (IsCublasLtMatmul(instr) || IsCublasLtMatmulF8(instr))) {
    if (instr.operand_count() < 2 || !instr.shape().IsTuple() ||
        instr.shape().tuple_shapes().size() < 2) {
      return std::nullopt;
    }
    auto gpu_config = instr.backend_config<GpuBackendConfig>();
    if (!gpu_config.ok()) {
      return std::nullopt;
    }
    const GemmBackendConfig& gemm_cfg = gpu_config->gemm_backend_config();
    const Shape& lhs_shape = instr.operand(0)->shape();
    const Shape& rhs_shape = instr.operand(1)->shape();
    const Shape& out_shape = instr.shape().tuple_shapes(0);
    int64_t b = 0, m = 0, n = 0, k = 0;
    if (!ExtractGemmDims(lhs_shape, rhs_shape, gemm_cfg.dot_dimension_numbers(),
                         b, m, n, k)) {
      return std::nullopt;
    }
    const bool beta_nonzero = (gemm_cfg.beta() != 0.0);
    const int64_t workspace_bytes =
        ShapeUtil::ByteSizeOf(instr.shape().tuple_shapes().back());
    const std::string acc_alg = FormatAccAlg(gemm_cfg.precision_config());
    const std::string dtypes =
        absl::StrCat(static_cast<int>(lhs_shape.element_type()), ",",
                     static_cast<int>(rhs_shape.element_type()), ",",
                     static_cast<int>(out_shape.element_type()));

    std::string exact_key = absl::StrCat(
        "clt|", instr.custom_call_target(), "|", b, "x", m, "x", n, "x", k, "|",
        dtypes, "|", acc_alg, "|", FormatLayout(lhs_shape), "/",
        FormatLayout(rhs_shape), "/", FormatLayout(out_shape), "|",
        FormatDotDnums(gemm_cfg.dot_dimension_numbers()),
        "|ep=", static_cast<int>(gemm_cfg.epilogue()),
        "|b=", beta_nonzero ? 1 : 0, "|op=", instr.operand_count(),
        "|ws=", workspace_bytes, "|sm=", gemm_cfg.scale_mode(),
        "|da=", gemm_cfg.damax_output() ? 1 : 0,
        "|gx=", gemm_cfg.has_grad_x() ? (gemm_cfg.grad_x() ? 2 : 1) : 0,
        "|gy=", gemm_cfg.has_grad_y() ? (gemm_cfg.grad_y() ? 2 : 1) : 0,
        "|ds=",
        gemm_cfg.has_has_d_scale() ? (gemm_cfg.has_d_scale() ? 2 : 1) : 0,
        "|ts=", instr.shape().tuple_shapes().size());
    if (gemm_cfg.has_lhs_stride()) {
      absl::StrAppend(&exact_key, "|ls=", gemm_cfg.lhs_stride());
    }
    if (gemm_cfg.has_rhs_stride()) {
      absl::StrAppend(&exact_key, "|rs=", gemm_cfg.rhs_stride());
    }
    for (int64_t i = 2; i < instr.operand_count(); ++i) {
      absl::StrAppend(
          &exact_key, "|e", i, "=",
          static_cast<int>(instr.operand(i)->shape().element_type()), ":",
          FormatLayout(instr.operand(i)->shape()));
    }

    // Use Tier-A exact dedup only for standalone cuBLASLt custom calls:
    // cuBLASLt kernels are precompiled (0 LLVM/MLIR/nvJitLink compile cost), so
    // profiling top-k algorithms for every unique shape is fast while avoiding
    // lossy Tier-B rank-0 heuristic shortcuts across different GEMM shapes.
    return ConfigAssigner::SimilarityInfo{std::move(exact_key),
                                          /*bucket_key=*/""};
  }

  // 2. Single-dot GEMM fusions.
  if (instr.opcode() == HloOpcode::kFusion && instr.shape().IsArray()) {
    auto gpu_config = instr.backend_config<GpuBackendConfig>();
    if (!gpu_config.ok()) {
      return std::nullopt;
    }
    const std::string& kind = gpu_config->fusion_backend_config().kind();
    if (kind != kTritonGemmFusionKind && kind != kCuDnnFusionKind &&
        kind != kCustomFusionKind) {
      return std::nullopt;
    }
    const HloComputation* fused_comp = instr.fused_instructions_computation();
    const HloDotInstruction* dot = nullptr;
    for (const HloInstruction* inst : fused_comp->instructions()) {
      if (inst->opcode() == HloOpcode::kScaledDot ||
          inst->opcode() == HloOpcode::kRaggedDot ||
          inst->opcode() == HloOpcode::kConvolution) {
        return std::nullopt;
      }
      if (inst->opcode() == HloOpcode::kDot) {
        if (dot != nullptr) {
          return std::nullopt;  // Multi-dot fusion.
        }
        dot = Cast<HloDotInstruction>(inst);
      }
    }
    if (dot == nullptr) {
      return std::nullopt;
    }
    const Shape& lhs_shape = dot->operand(0)->shape();
    const Shape& rhs_shape = dot->operand(1)->shape();
    const Shape& out_shape = dot->shape();
    int64_t b = 0, m = 0, n = 0, k = 0;
    if (!ExtractGemmDims(lhs_shape, rhs_shape, dot->dot_dimension_numbers(), b,
                         m, n, k)) {
      return std::nullopt;
    }
    auto is_trivial_operand = [](const HloInstruction* op) {
      return op->opcode() == HloOpcode::kParameter ||
             (op->opcode() == HloOpcode::kBitcast &&
              op->operand(0)->opcode() == HloOpcode::kParameter);
    };
    const bool has_prologue = !is_trivial_operand(dot->operand(0)) ||
                              !is_trivial_operand(dot->operand(1));
    const HloInstruction* root = fused_comp->root_instruction();
    const bool has_epilogue =
        !(root == dot ||
          (root->opcode() == HloOpcode::kBitcast && root->operand(0) == dot));

    std::optional<std::string> struct_sig =
        ComputeFusionStructureSignature(fused_comp);
    if (!struct_sig.has_value()) {
      return std::nullopt;
    }

    const std::string acc_alg = FormatAccAlg(dot->precision_config());
    const std::string dtypes =
        absl::StrCat(static_cast<int>(lhs_shape.element_type()), ",",
                     static_cast<int>(rhs_shape.element_type()), ",",
                     static_cast<int>(out_shape.element_type()), ",",
                     static_cast<int>(instr.shape().element_type()));

    std::string exact_key = absl::StrCat(
        "gf|", kind, "|", b, "x", m, "x", n, "x", k, "|", dtypes, "|", acc_alg,
        "|", FormatLayout(lhs_shape), "/", FormatLayout(rhs_shape), "/",
        FormatLayout(out_shape), "|",
        FormatDotDnums(dot->dot_dimension_numbers()),
        "|p=", has_prologue ? 1 : 0, "|e=", has_epilogue ? 1 : 0,
        "|sig=", *struct_sig);

    const bool div_16 = (m % 16 == 0) && (n % 16 == 0) && (k % 16 == 0);
    std::string bucket_key = absl::StrCat(
        "gf|", kind, "|dt=", dtypes, "|alg=", acc_alg, "|lay=",
        FormatCanonicalLayouts(lhs_shape, rhs_shape, out_shape,
                               dot->dot_dimension_numbers()),
        "|p=", has_prologue ? 1 : 0, "|e=", has_epilogue ? 1 : 0,
        "|B=", BucketBatch(b), "|M=", BucketDim(m), "|N=", BucketDim(n),
        "|K=", BucketDim(k), "|d16=", div_16 ? 1 : 0);

    return ConfigAssigner::SimilarityInfo{std::move(exact_key),
                                          std::move(bucket_key)};
  }

  return std::nullopt;
}

// Register spilling is currently not allowed for GEMM/Conv fusions, but allowed
// for non-GEMM fusions. Register spilling configurations can be expensive to
// run and might lead to increased memory usage and potential compile-time
// regressions. These are allowed on non-GEMM fusions because sometimes these
// are the only viable configurations to try.
AutotuneDecision AllowRegSpillsForGpuInstruction(
    const HloInstruction& instruction, autotuner::Backend backend) {
  // Fission backends create loop fusions for the decomposed prologue and
  // epilogue of the GEMM fusion. These fusions are allowed to spill as they
  // have limited configs and can still be faster.
  if (backend == autotuner::Backend::CUBLASLT_FISSION ||
      backend == autotuner::Backend::CUDNN_FISSION) {
    return AutotuneDecision::Allow();
  }
  if (instruction.opcode() == HloOpcode::kCustomCall) {
    if (IsCublasLtGemm(instruction) ||
        IsCustomCallToDnnConvolution(instruction)) {
      return AutotuneDecision::Forbid(
          "Register spilling is not allowed for GEMM/Conv custom calls");
    }
  }
  if (instruction.opcode() == HloOpcode::kFusion) {
    auto gpu_config = instruction.backend_config<GpuBackendConfig>();
    if (gpu_config.ok()) {
      const FusionBackendConfig& backend_config =
          gpu_config->fusion_backend_config();
      if (backend_config.kind() == kTritonGemmFusionKind ||
          backend_config.kind() == kCuDnnFusionKind ||
          backend_config.kind() == kCustomFusionKind) {
        return AutotuneDecision::Forbid(
            "Register spilling is not allowed for GEMM/Conv fusions");
      }
    }
  }
  return AutotuneDecision::Allow();
}

AutotuneDecision ShouldAssignConfigToCustomCall(
    bool do_not_autotune_cublas, bool do_not_autotune_cudnn,
    const HloInstruction& instruction) {
  auto gpu_config = instruction.backend_config<GpuBackendConfig>();
  if (IsCublasLtGemm(instruction)) {
    if (do_not_autotune_cublas) {
      return AutotuneDecision::Forbid("Autotuning cuBLAS is disabled");
    }
    if (gpu_config.ok()) {
      // Grouped matmul stores the selected algorithm in the nested
      // grouped_gemm_backend_config, not the top-level gemm_backend_config.
      const GemmBackendConfig& gemm_config =
          IsCublasLtGroupedMatmul(instruction)
              ? gpu_config->grouped_gemm_backend_config().gemm_backend_config()
              : gpu_config->gemm_backend_config();
      if (gemm_config.has_selected_algorithm()) {
        return AutotuneDecision::Forbid(
            "cuBLAS GEMM already has a selected algorithm");
      }
    }
    return AutotuneDecision::Allow();
  }
  if (IsCustomCallToDnnConvolution(instruction)) {
    if (do_not_autotune_cudnn) {
      return AutotuneDecision::Forbid("Autotuning cuDNN is disabled");
    }
    if (gpu_config.ok() &&
        gpu_config->cudnn_conv_backend_config().has_algorithm()) {
      return AutotuneDecision::Forbid(
          "cuDNN convolution already has a selected algorithm");
    }
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid(
      "Instruction is not a supported custom call (GEMM or Conv)");
}

AutotuneDecision ShouldAssignConfigToGemmFusion(
    const HloInstruction& instruction) {
  auto gpu_config = instruction.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return AutotuneDecision::Forbid(absl::StrCat(
        "Failed to get GPU backend config: ", gpu_config.status().message()));
  }
  const FusionBackendConfig& backend_config =
      gpu_config->fusion_backend_config();
  if (backend_config.kind() == kTritonGemmFusionKind) {
    if (backend_config.has_triton_gemm_config()) {
      return AutotuneDecision::Forbid(
          "Triton GEMM fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (backend_config.kind() == kCuDnnFusionKind) {
    if (backend_config.has_cudnn_fusion_config() &&
        backend_config.cudnn_fusion_config().has_plan_id()) {
      return AutotuneDecision::Forbid("cuDNN fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (backend_config.kind() == kCustomFusionKind) {
    if (backend_config.has_custom_fusion_config()) {
      return AutotuneDecision::Forbid("Custom fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (IsRaggedDotTritonFusion(instruction)) {
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid(
      "Fusion kind is not supported for GEMM autotuning");
}

// Generic Triton fusions usually already have a config from the cost model.
// Autotune them only when top-k > 1 or when their block-level config is
// missing, and only with the block-level emitter, the only backend that keeps
// them as Triton fusions.
AutotuneDecision ShouldAssignConfigToTritonFusion(
    bool enable_fusion_autotuner, bool block_level_emitter_enabled,
    int top_k_configs, bool has_block_level_fusion_config) {
  if (!enable_fusion_autotuner) {
    return AutotuneDecision::Forbid("Fusion autotuner is disabled");
  }
  if (!block_level_emitter_enabled) {
    return AutotuneDecision::Forbid("Block-level emitter backend is disabled");
  }
  if (top_k_configs == 1 && has_block_level_fusion_config) {
    return AutotuneDecision::Forbid(
        "Triton fusions keep the cost model's config when autotuning over a "
        "single config");
  }
  return AutotuneDecision::Allow();
}

bool IsColumnReduction(const HloInstruction& inst) {
  if (inst.opcode() != HloOpcode::kReduce || inst.operand_count() == 0) {
    return false;
  }
  const Shape& input_shape = inst.operand(0)->shape();
  if (!input_shape.IsArray() || input_shape.dimensions().size() < 2) {
    return false;
  }
  const absl::Span<const int64_t> reduce_dims = inst.dimensions();
  if (reduce_dims.empty() ||
      reduce_dims.size() >= input_shape.dimensions().size()) {
    return false;
  }
  // Identify the physical minor-most non-degenerate dimension (size > 1).
  // A column reduction keeps that contiguous minor dimension unreduced.
  std::optional<int64_t> minor_dim;
  if (input_shape.has_layout() &&
      !input_shape.layout().minor_to_major().empty()) {
    for (int64_t dim : input_shape.layout().minor_to_major()) {
      if (input_shape.dimensions(dim) > 1) {
        minor_dim = dim;
        break;
      }
    }
  } else {
    for (int64_t dim = static_cast<int64_t>(input_shape.dimensions().size()) - 1;
         dim >= 0; --dim) {
      if (input_shape.dimensions(dim) > 1) {
        minor_dim = dim;
        break;
      }
    }
  }
  if (!minor_dim.has_value()) {
    return false;
  }
  return !absl::c_linear_search(reduce_dims, *minor_dim);
}

AutotuneDecision ShouldAssignConfigToGenericFusion(
    bool enable_fusion_autotuner,
    const absl::flat_hash_set<autotuner::Backend>& enabled_backends,
    const HloInstruction& instruction) {
  auto fusion = Cast<const HloFusionInstruction>(&instruction);
  if (fusion->fusion_kind() == HloInstruction::FusionKind::kCustom) {
    return AutotuneDecision::Forbid(
        "Custom fusions are not supported for generic fusion autotuning");
  }
  // Skip constant-only fusions (operand_count == 0): these are trivial
  // computations (e.g. broadcast-of-constant group-sizes tensors created by
  // priority_fusion) that no backend can tune and that need no profiling.
  if (fusion->operand_count() == 0) {
    return AutotuneDecision::Forbid(
        "Constant fusion (no operands) needs no autotuning");
  }
  if (absl::c_any_of(fusion->fused_instructions_computation()->instructions(),
                     HloPredicateIsOp<HloOpcode::kScatter>)) {
    return AutotuneDecision::Forbid("Fusions with Scatter are not supported");
  }
  if (enable_fusion_autotuner && FastAutotuneEnabled()) {
    // Fast autotune only considers single-output kInput column reductions
    // above 512 KiB total I/O: XLA's native emitter already emits optimal
    // vectorized warp-shuffle row reductions, shared-memory tiled transposes,
    // and kLoop small-reduction kernels, whereas Triton's block-level emitter
    // consistently wins 2x-4x on non-trivial column reductions. Multi-output
    // tuple reductions are not supported by BlockLevelEmitterBackend by
    // default.
    constexpr int64_t kMinColumnReduceFusionIoBytes = 512LL * 1024;
    if (fusion->fusion_kind() != HloInstruction::FusionKind::kInput ||
        fusion->shape().IsTuple() ||
        TotalFusionIoBytes(*fusion) < kMinColumnReduceFusionIoBytes) {
      return AutotuneDecision::Forbid(
          "Fast autotune skips non-kInput, tuple, or small generic fusions");
    }
    bool has_column_reduce = false;
    for (const HloInstruction* inst :
         fusion->fused_instructions_computation()->instructions()) {
      if (IsColumnReduction(*inst)) {
        has_column_reduce = true;
        break;
      }
    }
    if (!has_column_reduce) {
      return AutotuneDecision::Forbid(
          "Fast autotune skips non-column-reduction generic fusions");
    }
  }
  if (enable_fusion_autotuner) {
    return AutotuneDecision::Allow();
  }
  // Without the fusion autotuner (autotune level 0 or deterministic ops),
  // fusions whose default backend is enabled still get a config, picked
  // without online autotuning. The others keep the native emitters.
  std::optional<autotuner::Backend> default_backend =
      GetDefaultBackend(instruction);
  if (default_backend.has_value() &&
      enabled_backends.contains(*default_backend)) {
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid("Fusion autotuner is disabled");
}

AutotuneDecision ShouldAssignConfigToInstruction(
    bool do_not_autotune_cublas, bool do_not_autotune_cudnn,
    bool enable_fusion_autotuner,
    const absl::flat_hash_set<autotuner::Backend>& enabled_backends,
    int top_k_configs, const HloInstruction& instruction) {
  // 1. Custom calls.
  if (instruction.opcode() == HloOpcode::kCustomCall) {
    return ShouldAssignConfigToCustomCall(do_not_autotune_cublas,
                                          do_not_autotune_cudnn, instruction);
  }
  if (instruction.opcode() == HloOpcode::kFusion) {
    // 2. GEMM fusions.
    auto gpu_config = instruction.backend_config<GpuBackendConfig>();
    if (!gpu_config.ok()) {
      return AutotuneDecision::Forbid(absl::StrCat(
          "Failed to get GPU backend config: ", gpu_config.status().message()));
    }
    const FusionBackendConfig& backend_config =
        gpu_config->fusion_backend_config();
    // Ragged-dot XTile fusions are tuned by the Triton backend only;
    // BlockLevelEmitterBackend rejects them. With Triton disabled no backend
    // supports them, so leave them the default BlockLevelFusionConfig that
    // GemmRewriter assigned rather than failing to find any config.
    if (IsRaggedDotTritonFusion(instruction)) {
      if (!enabled_backends.contains(autotuner::Backend::TRITON)) {
        return AutotuneDecision::Forbid("Triton backend is disabled");
      }
      return ShouldAssignConfigToGemmFusion(instruction);
    }
    if (backend_config.kind() == kTritonGemmFusionKind ||
        backend_config.kind() == kCuDnnFusionKind ||
        backend_config.kind() == kCustomFusionKind) {
      return ShouldAssignConfigToGemmFusion(instruction);
    }
    // 3. Generic Triton-only fusions. These are expected to only be tuned by
    // the BlockLevelEmitterBackend.
    if (backend_config.kind() == kTritonFusionKind) {
      return ShouldAssignConfigToTritonFusion(
          enable_fusion_autotuner,
          enabled_backends.contains(autotuner::Backend::BLOCK_LEVEL_EMITTER),
          top_k_configs, backend_config.has_block_level_fusion_config());
    }
    // 4. Generic fusions.
    return ShouldAssignConfigToGenericFusion(enable_fusion_autotuner,
                                             enabled_backends, instruction);
  }
  return AutotuneDecision::Forbid(
      "Instruction is neither custom call nor fusion");
}

CacheMode GetCacheMode(DebugOptions::AutotuneCacheMode mode) {
  switch (mode) {
    case DebugOptions::AUTOTUNE_CACHE_MODE_READ:
      return CacheMode::kReadOnly;
    case DebugOptions::AUTOTUNE_CACHE_MODE_WRITE_ONLY:
      return CacheMode::kWriteOnly;
    case DebugOptions::AUTOTUNE_CACHE_MODE_UPDATE:
    case DebugOptions::AUTOTUNE_CACHE_MODE_UNSPECIFIED:
    default:
      return CacheMode::kReadWrite;
  }
}

std::unique_ptr<AutotunerCacheInterface> CreateAutotunerCache(
    const DebugOptions& debug_options,
    const Compiler::GpuTargetConfig& target_config,
    const std::vector<std::unique_ptr<CodegenBackend>>& backends) {
  // The autotune cache is process-wide and keyed without debug options, so it
  // may contain timing-based picks inserted by other (non-deterministic)
  // modules. Using them would make a deterministic compilation depend on what
  // else was compiled in the process first, so don't use any cache unless
  // xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops is
  // enabled.
  const bool use_cache_for_deterministic_ops =
      debug_options
          .xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops();
  if ((debug_options.xla_gpu_deterministic_ops() ||
       debug_options.xla_gpu_exclude_nondeterministic_ops()) &&
      !use_cache_for_deterministic_ops) {
    return nullptr;
  }

  // Prefer the new autotune cache fields, but fall back to their deprecated
  // xla_gpu_* counterparts so that values set by existing users still apply.
  std::string cache_dir =
      !debug_options.xla_autotune_cache_dir().empty()
          ? debug_options.xla_autotune_cache_dir()
          : debug_options.xla_gpu_per_fusion_autotune_cache_dir();
  DebugOptions::AutotuneCacheMode cache_mode =
      debug_options.xla_autotune_cache_mode() !=
              DebugOptions::AUTOTUNE_CACHE_MODE_UNSPECIFIED
          ? debug_options.xla_autotune_cache_mode()
          : debug_options.xla_gpu_experimental_autotune_cache_mode();

  if (!debug_options.xla_gpu_use_new_autotune_cache_format()) {
    return std::make_unique<LegacyCache>(std::move(cache_dir), cache_mode,
                                         target_config.device_description);
  }

  AutotuneCacheContext cache_ctx =
      AutotuneCacheContext::Create(target_config.device_description, backends);
  auto primary = std::make_unique<InMemoryStore>();
  std::unique_ptr<AutotuneCacheStore> secondary = nullptr;
  if (!cache_dir.empty()) {
    secondary = std::make_unique<DirectoryStore>(std::move(cache_dir),
                                                 GetCacheMode(cache_mode));
  }
  KeyMatchingMode matching_mode =
      debug_options.xla_autotune_cache_require_strict_codegen_match()
          ? KeyMatchingMode::kStrict
          : KeyMatchingMode::kLoose;
  return std::make_unique<TieredCache>(
      cache_ctx, matching_mode, std::move(primary), std::move(secondary));
}

}  // namespace

ConfigAssigner::Options GetConfigAssignerOptions(
    const DebugOptions& debug_options, bool is_deviceless) {
  ConfigAssigner::Options options;
  options.allow_autotuning =
      !debug_options.xla_gpu_deterministic_ops() &&
      !debug_options.xla_gpu_exclude_nondeterministic_ops() &&
      debug_options.xla_gpu_autotune_level() > 0 && !is_deviceless;

  // The flag covers GEMM tilings, so only the GEMM backends are listed to avoid
  // picking up estimates from other backends.
  if (debug_options.xla_gpu_experimental_cost_model_gemm_tiling_default() &&
      !debug_options.xla_gpu_exhaustive_tiling_search()) {
    options.backends_to_prefer_estimated_configs = {
        autotuner::Backend::TRITON,
        autotuner::Backend::CUBLASLT_FISSION,
        autotuner::Backend::HIPBLASLT_FISSION,
        autotuner::Backend::CUDNN_FISSION,
    };
  }
  // Under fast autotuning, generic fusions admitted to ConfigAssigner are
  // restricted to single-output kInput column reductions (>= 512 KiB) where
  // BlockLevelEmitterBackend's cost-model tiling consistently outperforms
  // NativeEmitter. Preferring its estimated config avoids compiling
  // NativeEmitter and GPU-profiling both backends for every column reduction,
  // while falling back gracefully to autotuning if compilation fails.
  if (options.allow_autotuning && FastAutotuneEnabled() &&
      !debug_options.xla_gpu_exhaustive_tiling_search() &&
      debug_options.xla_gpu_fusion_autotune_top_k_configs() <= 1 &&
      !absl::c_linear_search(options.backends_to_prefer_estimated_configs,
                             autotuner::Backend::BLOCK_LEVEL_EMITTER)) {
    options.backends_to_prefer_estimated_configs.push_back(
        autotuner::Backend::BLOCK_LEVEL_EMITTER);
  }

  // Like the other autotune cache fields, the new field takes precedence when
  // it is set, so that it can also override the deprecated one to false.
  options.expect_all_instructions_in_cache =
      debug_options.has_xla_fail_on_autotune_cache_miss()
          ? debug_options.xla_fail_on_autotune_cache_miss()
          : debug_options.xla_gpu_require_complete_aot_autotune_results();
  options.dump_hlos =
      debug_options.xla_gpu_dump_autotuned_gemm_fusions() ||
      debug_options.xla_dump_isolated_hlos_pre_and_post_config_assignment();
  options.use_new_cache_format =
      debug_options.xla_gpu_use_new_autotune_cache_format();
  options.compile_all_supported_configs =
      debug_options.xla_compile_all_supported_configs();
  options.force_config = debug_options.xla_force_config();

  return options;
}

CodegenOrchestrator::Options GetCodegenOrchestratorOptions(
    const DebugOptions& debug_options) {
  CodegenOrchestrator::Options options;
  if (!debug_options.xla_gpu_fail_ptx_compilation_on_register_spilling()) {
    options.allow_reg_spills_fn = [](const HloInstruction& instr,
                                     autotuner::Backend backend) {
      return static_cast<bool>(AllowRegSpillsForGpuInstruction(instr, backend));
    };
  }
  // xla_gpu_filter_kernels_spilling_registers_on_autotuning is true by default,
  // but some autotuner passes need to set it to false explicitly as there
  // aren't enough configs to guarantee that no config will spill. So we allow
  // allow_reg_spills to override the autotuner config unless this flag is
  // explicitly set to false.
  if (!debug_options
           .xla_gpu_filter_kernels_spilling_registers_on_autotuning()) {
    options.allow_reg_spills_fn = [](const HloInstruction&,
                                     autotuner::Backend) { return false; };
  }
  options.candidate_configs_file = debug_options.xla_candidate_configs_file();
  return options;
}

ProfileOptions GetProfileOptions(const DebugOptions& debug_options,
                                 bool is_buffer_check_supported) {
  ProfileOptions profile_options;
  bool check_buffers =
      is_buffer_check_supported && debug_options.xla_gpu_autotune_level() >= 4;
  if (FastAutotuneEnabled() && debug_options.xla_gpu_autotune_level() >= 3) {
    check_buffers = false;
  }
  if (check_buffers) {
    profile_options.redzone_padding_bytes =
        debug_options.xla_gpu_redzone_padding_bytes();
  } else {
    profile_options.redzone_padding_bytes = 0;
  }
  profile_options.should_init_buffers = check_buffers;
  // The cache flush buffer is only needed if candidates are profiled.
  profile_options.flush_caches =
      debug_options.xla_gpu_autotune_level() > 0 &&
      debug_options.xla_gpu_autotune_flush_l2_cache();
  if (FastAutotuneEnabled()) {
    profile_options.flush_caches = false;
  }
  profile_options.num_timed_runs =
      debug_options.xla_gpu_autotune_num_timed_runs();
  constexpr int kDefaultNumTimedRuns = 3;
  if (FastAutotuneEnabled() && debug_options.xla_gpu_autotune_level() >= 3 &&
      profile_options.num_timed_runs == kDefaultNumTimedRuns) {
    profile_options.num_timed_runs = 1;
    profile_options.adaptive_early_stopping = true;
  }
  return profile_options;
}

Autotuner::Options GetAutotunerOptions(const DebugOptions& debug_options,
                                       bool is_buffer_check_supported) {
  Autotuner::Options autotuner_options;
  if (!debug_options.xla_gpu_cublas_fallback()) {
    autotuner_options.excluded_backends.push_back(
        autotuner::Backend::CUBLASLT_FISSION);
    autotuner_options.excluded_backends.push_back(
        autotuner::Backend::HIPBLASLT_FISSION);
  }
  autotuner_options.preferred_backend =
      debug_options.xla_autotuner_preferred_backend();
  bool enable_correctness_check =
      is_buffer_check_supported && debug_options.xla_gpu_autotune_level() >= 4;
  if (FastAutotuneEnabled() && debug_options.xla_gpu_autotune_level() >= 3) {
    enable_correctness_check = false;
  }
  autotuner_options.correctness_check_options.enable_correctness_check =
      enable_correctness_check;
  autotuner_options.correctness_check_options.relative_tolerance =
      debug_options.xla_autotune_rtol();
  autotuner_options.correctness_check_options.crash_on_failure =
      debug_options.xla_gpu_crash_on_verification_failures();
  autotuner_options.dump_logs_to = debug_options.xla_dump_autotune_logs_to();
  autotuner_options.use_new_logging_format =
      debug_options.xla_gpu_use_new_autotune_cache_format();
  return autotuner_options;
}

InstructionFilterFn GetShouldAssignConfigToInstructionFn(
    const DebugOptions& debug_options,
    absl::Span<const autotuner::Backend> enabled_backends) {
  bool do_not_autotune_cublas =
      debug_options.xla_gpu_experimental_disable_binary_libraries();
  bool do_not_autotune_cudnn =
      debug_options.xla_gpu_experimental_disable_binary_libraries();

  bool enable_fusion_autotuner =
      debug_options.xla_gpu_autotune_level() != 0 &&
      !debug_options.xla_gpu_exclude_nondeterministic_ops() &&
      !debug_options.xla_gpu_deterministic_ops() &&
      debug_options.xla_gpu_experimental_enable_fusion_autotuner();
  int top_k_configs = debug_options.xla_gpu_fusion_autotune_top_k_configs();

  return [do_not_autotune_cublas, do_not_autotune_cudnn,
          enable_fusion_autotuner,
          enabled_backends = absl::flat_hash_set<autotuner::Backend>(
              enabled_backends.begin(), enabled_backends.end()),
          top_k_configs](const HloInstruction& instruction) -> bool {
    AutotuneDecision decision = ShouldAssignConfigToInstruction(
        do_not_autotune_cublas, do_not_autotune_cudnn, enable_fusion_autotuner,
        enabled_backends, top_k_configs, instruction);
    if (!decision) {
      VLOG(3) << "Not assigning configs to " << instruction.name() << ": "
              << decision.Explain();
    }
    return decision.IsAllowed();
  };
}

std::vector<autotuner::Backend> GetEnabledBackendTypes(
    const DebugOptions& debug_options,
    const se::GpuComputeCapability& gpu_version) {
  std::vector<autotuner::Backend> autotune_backends;
  for (const auto& backend : debug_options.xla_config_assigner_backends()) {
    autotune_backends.push_back(static_cast<autotuner::Backend>(backend));
  }
  // An empty list means all backends. It happens for DebugOptions that don't
  // start from DefaultDebugOptionsIgnoringFlags(), e.g. ones serialized before
  // it populated the list. Populate it like the defaults do, so that the
  // backends disabled below are removed.
  if (autotune_backends.empty()) {
    for (int i = 0; i < autotuner::Backend_descriptor()->value_count(); ++i) {
      const auto backend = static_cast<autotuner::Backend>(
          autotuner::Backend_descriptor()->value(i)->number());
      if (backend != autotuner::Backend::UNSPECIFIED_BACKEND) {
        autotune_backends.push_back(backend);
      }
    }
  }

  std::vector<autotuner::Backend> disabled_autotune_backends;
  if (debug_options.xla_gpu_experimental_disable_binary_libraries()) {
    disabled_autotune_backends.push_back(autotuner::Backend::CUBLASLT);
    disabled_autotune_backends.push_back(autotuner::Backend::CUDNN);
    disabled_autotune_backends.push_back(autotuner::Backend::CUDNN_FISSION);
    disabled_autotune_backends.push_back(autotuner::Backend::HIPBLASLT);
    disabled_autotune_backends.push_back(autotuner::Backend::MIOPEN);
    disabled_autotune_backends.push_back(autotuner::Backend::HIPBLASLT_FISSION);
  }

  if ((debug_options.xla_gpu_exclude_nondeterministic_ops() ||
       debug_options.xla_gpu_deterministic_ops()) &&
      debug_options.xla_gpu_experimental_deterministic_ops_triton() ==
          DebugOptions::DETERMINISTIC_OPS_TRITON_MODE_OFF) {
    disabled_autotune_backends.push_back(autotuner::Backend::TRITON);
  }

  if (!debug_options.xla_gpu_experimental_enable_tensor_ir()) {
    disabled_autotune_backends.push_back(autotuner::Backend::TENSOR_IR);
  }

  if (!EnsureTritonSupportsComputeCapability(gpu_version).ok()) {
    disabled_autotune_backends.push_back(autotuner::Backend::TRITON);
    disabled_autotune_backends.push_back(
        autotuner::Backend::BLOCK_LEVEL_EMITTER);
  }

  std::erase_if(autotune_backends, [&](autotuner::Backend backend) {
    return absl::c_linear_search(disabled_autotune_backends, backend);
  });
  return autotune_backends;
}

absl::StatusOr<std::vector<std::unique_ptr<CodegenBackend>>>
ConfigAssignerPass::CreateBackends(
    absl::Span<const autotuner::Backend> backend_types,
    se::StreamExecutor* stream_exec,
    se::DeviceAddressAllocator* device_allocator,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    const DebugOptions& debug_options, mlir::MLIRContext* mlir_context,
    HloCostAnalysis::ShapeSizeFunction shape_size_fn, Compiler* compiler,
    se::PlatformId platform_id, tsl::thread::ThreadPool* thread_pool,
    MlirContextPool* absl_nonnull mlir_context_pool) {
  auto& registry = stream_executor::PlatformObjectRegistry::GetGlobalRegistry();
  ABSL_ASSIGN_OR_RETURN(const GetCodegenBackends::Type& get_codegen_backends,
                        registry.FindObject<GetCodegenBackends>(platform_id));
  thread_pool = MaybeUpgradeAutotuneThreadPool(thread_pool);
  std::vector<std::unique_ptr<CodegenBackend>> backends = get_codegen_backends(
      stream_exec, device_allocator, &debug_options, compiler, target_config,
      alias_info, mlir_context, shape_size_fn, backend_types, thread_pool,
      mlir_context_pool);

  return backends;
}

absl::StatusOr<std::unique_ptr<ConfigAssignerPass>> ConfigAssignerPass::Create(
    ConfigAssignerPass::GetBackendsFn get_backends_fn,
    const DebugOptions& debug_options, se::StreamExecutor* stream_executor,
    tsl::thread::ThreadPool* thread_pool,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    mlir::MLIRContext* mlir_context,
    HloCostAnalysis::ShapeSizeFunction shape_size_fn,
    se::DeviceAddressAllocator* allocator,
    MultiProcessKeyValueStore key_value_store) {
  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<CodegenBackend>> backends,
                        get_backends_fn());

  std::vector<autotuner::Backend> enabled_backends;
  enabled_backends.reserve(backends.size());
  for (const std::unique_ptr<CodegenBackend>& backend : backends) {
    enabled_backends.push_back(backend->backend());
  }
  InstructionFilterFn should_assign_config_to =
      GetShouldAssignConfigToInstructionFn(debug_options, enabled_backends);

  bool is_deviceless = stream_executor == nullptr;
  ConfigAssigner::Options assigner_options =
      GetConfigAssignerOptions(debug_options, is_deviceless);
  assigner_options.default_backend_fn = GetDefaultBackend;
  if (FastAutotuneEnabled()) {
    assigner_options.similarity_key_fn = ComputeSimilarityInfo;
  }
  CodegenOrchestrator::Options orchestrator_options =
      GetCodegenOrchestratorOptions(debug_options);
  // Null in deterministic mode unless
  // xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops is
  // enabled.
  std::unique_ptr<AutotunerCacheInterface> cache =
      CreateAutotunerCache(debug_options, *target_config, backends);

  ABSL_ASSIGN_OR_RETURN(
      auto orchestrator,
      CodegenOrchestrator::Create(std::move(backends), orchestrator_options));

  thread_pool = MaybeUpgradeAutotuneThreadPool(thread_pool);

  std::unique_ptr<Autotuner> autotuner = nullptr;
  if (!is_deviceless) {
    // TODO(intel-tf): Enable buffer checking for SYCL once
    // BufferComparatorKernel and RedzoneAllocatorKernel are registered for
    // SYCL platform.
    bool is_buffer_check_supported = stream_executor->GetPlatform()->id() !=
                                     stream_executor::sycl::kSyclPlatformId;
    std::unique_ptr<Profiler> profiler = GpuProfiler::Create(
        stream_executor,
        GetProfileOptions(debug_options, is_buffer_check_supported), allocator);
    Autotuner::Options autotuner_options =
        GetAutotunerOptions(debug_options, is_buffer_check_supported);
    autotuner_options.cache_context = AutotuneCacheContext::Create(
        target_config->device_description, orchestrator->codegen_backends());

    std::vector<std::unique_ptr<Profiler>> profilers;
    profilers.push_back(std::move(profiler));

    ABSL_ASSIGN_OR_RETURN(autotuner,
                          Autotuner::Create(*orchestrator, std::move(profilers),
                                            autotuner_options, thread_pool));
  }

  VLOG(1) << "ConfigAssigner options: " << assigner_options.ToString();

  ABSL_ASSIGN_OR_RETURN(
      auto config_assigner,
      ConfigAssigner::Create(assigner_options, std::move(cache),
                             std::move(orchestrator), std::move(autotuner),
                             thread_pool));

  return absl::WrapUnique(new ConfigAssignerPass(
      debug_options, std::move(config_assigner),
      std::move(should_assign_config_to), std::move(key_value_store),
      debug_options.xla_gpu_shard_autotuning()));
}

absl::StatusOr<bool> ConfigAssignerPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("ConfigAssignerPass");
  VLOG(1) << "Running Config Assigner Pass";

  bool shard_autotuning =
      enable_sharding_ && key_value_store_.process_count > 1;
  {
    absl::MutexLock lock(config_assigner_autotune_mu);
    if (shard_autotuning) {
      ABSL_RETURN_IF_ERROR(config_assigner_->AssignConfigs(
          module, should_assign_config_to_, key_value_store_));
    } else {
      ABSL_RETURN_IF_ERROR(
          config_assigner_->AssignConfigs(module, should_assign_config_to_));
    }
  }
  VLOG(1) << "Config assigner cache stats: "
          << config_assigner_->GetCacheStats().ToString();
  return true;
}

}  // namespace gpu
}  // namespace xla

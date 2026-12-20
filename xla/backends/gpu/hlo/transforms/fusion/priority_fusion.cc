/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/fusion/priority_fusion.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/combined_gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_process_dump.pb.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_dfs_reachability.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/dump.h"
#include "xla/service/hlo_graph_dumper.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

using ::xla::xtile::BlockLevelParameters;

bool AllScansHaveDimSizeAtMost(const HloInstruction& instr, int64_t max_size) {
  if (instr.opcode() == HloOpcode::kScan) {
    const auto* scan = Cast<HloScanInstruction>(&instr);
    absl::StatusOr<int64_t> scan_dim_size = scan->GetScanDimSize();
    return scan_dim_size.ok() && *scan_dim_size <= max_size;
  }
  if (instr.opcode() == HloOpcode::kFusion) {
    for (const HloInstruction* fused :
         instr.fused_instructions_computation()->instructions()) {
      if (!AllScansHaveDimSizeAtMost(*fused, max_size)) {
        return false;
      }
    }
  }
  return true;
}

bool IsCheapProducerOp(const HloInstruction& instr) {
  switch (instr.opcode()) {
    case HloOpcode::kConstant:
    case HloOpcode::kParameter:
      return ShapeUtil::IsEffectiveScalar(instr.shape());
    case HloOpcode::kIota:
      return true;
    case HloOpcode::kBroadcast:
      return ShapeUtil::IsEffectiveScalar(instr.operand(0)->shape());
    case HloOpcode::kFusion:
      return absl::c_all_of(
          instr.fused_instructions_computation()->instructions(),
          [](const HloInstruction* fused) {
            return IsCheapProducerOp(*fused);
          });
    default:
      return instr.IsElementwise();
  }
}

// Returns true if `producer` computes its output from only scalar operands,
// scalar constants, iotas, broadcasts of scalars, and elementwise ops.
bool IsCheapNoMemoryProducer(const HloInstruction& producer) {
  return IsCheapProducerOp(producer) &&
         absl::c_all_of(producer.operands(), [](const HloInstruction* operand) {
           return ShapeUtil::IsEffectiveScalar(operand->shape());
         });
}

// Bitcasts are fusible if they don't change the bit width.
bool IsFusibleBitcast(const HloInstruction& instr) {
  return instr.opcode() == HloOpcode::kBitcast &&
         hlo_instruction_utils::KeepsBitwidth(instr);
}

// Returns whether `user` evaluates `user.operand(operand_index)` across
// multiple output threads in the `kLoop` emitter even though `HloCostAnalysis`
// leaves `operand_utilization` at `1.0f` for that scalar operand.
bool IsScalarOperandEvaluatedPerThread(const HloInstruction& user,
                                       int64_t operand_index) {
  if (!user.shape().IsArray() || user.shape().is_unbounded_dynamic() ||
      ShapeUtil::ElementsIn(user.shape()) <= 1) {
    return false;
  }
  if (const auto* dynamic_index = DynCast<HloDynamicIndexInstruction>(&user)) {
    return operand_index >= dynamic_index->first_index_operand_number();
  }
  return user.opcode() == HloOpcode::kPad && operand_index == 1;
}

// Returns whether `param` inside a fusion computation feeds a scalar operand
// that the `kLoop` emitter evaluates across multiple output threads.
bool ParameterFeedsPerThreadScalarOperand(const HloInstruction& param) {
  if (!param.shape().IsArray() ||
      !ShapeUtil::IsEffectiveScalar(param.shape())) {
    return false;
  }
  absl::InlinedVector<const HloInstruction*, 4> worklist = {&param};
  absl::flat_hash_set<const HloInstruction*> visited = {&param};
  while (!worklist.empty()) {
    const HloInstruction* instruction = worklist.back();
    worklist.pop_back();
    for (const HloInstruction* user : instruction->users()) {
      for (int64_t operand_index : user->OperandIndices(instruction)) {
        if (IsScalarOperandEvaluatedPerThread(*user, operand_index)) {
          return true;
        }
      }
      bool can_forward_scalar =
          user->shape().IsArray() &&
          ShapeUtil::IsEffectiveScalar(user->shape()) &&
          (user->IsElementwise() || user->opcode() == HloOpcode::kBitcast ||
           user->opcode() == HloOpcode::kReshape);
      if (can_forward_scalar && visited.insert(user).second) {
        worklist.push_back(user);
      }
    }
  }
  return false;
}

bool IsFusible(const HloInstruction& instr) {
  // Side-effecting operations are not fusible.
  if (!instr.IsFusible()) {
    return false;
  }

  // Element-wise operations are always fusible.
  if (instr.IsElementwise()) {
    return true;
  }

  // Bitcasts are fusible if they don't change the bit width.
  if (IsFusibleBitcast(instr)) {
    return true;
  }

  // Other non-elementwise ops also supported by elemental fusion.
  switch (instr.opcode()) {
    case HloOpcode::kFusion:
      return instr.fusion_kind() != HloInstruction::FusionKind::kCustom ||
             IsGenericTritonFusion(instr);
    case HloOpcode::kCopy:
    case HloOpcode::kIota:
    case HloOpcode::kConstant:
    case HloOpcode::kReduce:
    case HloOpcode::kBroadcast:
    case HloOpcode::kConcatenate:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kGather:
    case HloOpcode::kPad:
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

// Returns a GpuBackendConfig proto for a Triton fusion with the given
// BlockLevelParameters.
GpuBackendConfig GetTritonGpuBackendConfig(
    const BlockLevelParameters& block_level_parameters) {
  GpuBackendConfig gpu_backend_config;
  gpu_backend_config.mutable_fusion_backend_config()->set_kind(
      kTritonFusionKind);
  *gpu_backend_config.mutable_fusion_backend_config()
       ->mutable_block_level_fusion_config() =
      block_level_parameters.ToBlockLevelFusionConfig();
  return gpu_backend_config;
}

// Folds `future` into a `FusionDecision`, mapping a failure status onto a
// negative decision.
//
// This should only be invoked from the main thread or on a future that is
// already known to be ready.
FusionDecision AwaitFusionDecision(tsl::Future<FusionDecision> future) {
  const absl::StatusOr<FusionDecision>& decision = future.Await();
  if (!decision.ok()) {
    return FusionDecision::Forbid(decision.status().message());
  }
  return *decision;
}

// Returns the executor to evaluate tiling candidates on, or nullptr to evaluate
// them inline on the calling thread.
//
// Fanning out requires an `MlirContextPool` as well as a thread pool, because
// each candidate clones the tiling space into its own context. Contexts handed
// out by that pool are created with `mlir::MLIRContext::Threading::DISABLED`
// and therefore have no internal locking, so sharing one across concurrent
// candidates would be a data race rather than merely a bottleneck.
tsl::Executor* absl_nullable TilingSearchExecutor(
    tsl::thread::ThreadPool* absl_nullable thread_pool,
    MlirContextPool* absl_nullable mlir_context_pool) {
  if (thread_pool == nullptr || mlir_context_pool == nullptr) {
    return nullptr;
  }
  // `PriorityFusion::Run` blocks on the results, so driving it from a thread of
  // the pool it dispatches to would deadlock.
  CHECK_EQ(thread_pool->CurrentThreadId(), -1);
  return thread_pool->AsExecutor();
}

// Self-contained canonical local structural fingerprint of an HLO instruction
// (or `kFusion` computation). Depends ONLY on the instruction's local graph
// structure, shapes/layouts, attributes, and (for `kFusion`) canonical
// DFS-ordered fused computation — NEVER on upstream producers outside the
// instruction or fusion history order. Scalar floating-point constants ignore
// their literal values so unrolled steps/layers with step-dependent float
// constants (e.g. AdamW bias correction) deduplicate cleanly.
struct LocalStructKey {
  std::vector<uint64_t> tokens;
  size_t precomputed_hash = 0;

  bool operator==(const LocalStructKey& other) const {
    return precomputed_hash == other.precomputed_hash && tokens == other.tokens;
  }

  template <typename H>
  friend H AbslHashValue(H h, const LocalStructKey& k) {
    return H::combine(std::move(h), k.precomputed_hash);
  }
};

struct LocalStructInfo {
  int64_t local_id = -1;
  bool is_generic_triton = false;
  // Empty for non-fusion instructions (identity operand order). For `kFusion`,
  // `canonical_operand_order[c]` is the original operand index in
  // `instr->operands()` corresponding to canonical DFS parameter slot `c`.
  absl::InlinedVector<int32_t, 8> canonical_operand_order;
};

struct LocalStructScratch {
  LocalStructKey key;
  // Stamped local_id -> (stamp, dfs_node_id) table for O(1)-reset DFS
  // canonicalization without allocating a hash map per instruction.
  std::vector<std::pair<int32_t, int32_t>> visited;
  int32_t stamp = 0;
};

size_t ComputeTokensHash(absl::Span<const uint64_t> tokens) {
  uint64_t h = static_cast<uint64_t>(tokens.size()) * 0x9e3779b97f4a7c15ULL;
  for (uint64_t v : tokens) {
    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 27;
    v *= 0x94d049bb133111ebULL;
    v ^= v >> 31;
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  }
  return static_cast<size_t>(h);
}

void EncodeBytes(absl::string_view bytes, std::vector<uint64_t>& out) {
  out.push_back(static_cast<uint64_t>(bytes.size()));
  const size_t n = bytes.size();
  size_t offset = 0;
  while (offset < n) {
    uint64_t word = 0;
    const size_t chunk = std::min<size_t>(sizeof(uint64_t), n - offset);
    std::memcpy(&word, bytes.data() + offset, chunk);
    out.push_back(word);
    offset += chunk;
  }
}

template <typename Range>
void EncodeSpanInt64(const Range& values, std::vector<uint64_t>& out) {
  out.push_back(static_cast<uint64_t>(values.size()));
  for (auto v : values) {
    out.push_back(static_cast<uint64_t>(v));
  }
}

void EncodeShape(const Shape& shape, std::vector<uint64_t>& out) {
  out.push_back(static_cast<uint64_t>(shape.element_type()));
  if (shape.IsTuple()) {
    out.push_back(0x1001ULL);
    out.push_back(static_cast<uint64_t>(shape.tuple_shapes().size()));
    for (const Shape& sub : shape.tuple_shapes()) {
      EncodeShape(sub, out);
    }
    return;
  }
  if (!shape.IsArray()) {
    out.push_back(0x1002ULL);
    return;
  }
  const auto dims = shape.dimensions();
  out.push_back(static_cast<uint64_t>(dims.size()));
  uint64_t dynamic_mask = 0;
  for (size_t d = 0; d < dims.size(); ++d) {
    out.push_back(static_cast<uint64_t>(dims[d]));
    if (d < 64 && shape.is_dynamic_dimension(d)) {
      dynamic_mask |= (uint64_t{1} << d);
    }
  }
  out.push_back(dynamic_mask);
  if (shape.has_layout()) {
    const Layout& layout = shape.layout();
    out.push_back(1);
    EncodeSpanInt64(layout.minor_to_major(), out);
    out.push_back(static_cast<uint64_t>(layout.memory_space()));
    out.push_back(static_cast<uint64_t>(layout.element_size_in_bits()));
    out.push_back(static_cast<uint64_t>(layout.tiles().size()));
    for (const Tile& tile : layout.tiles()) {
      EncodeSpanInt64(tile.dimensions(), out);
    }
  } else {
    out.push_back(0);
  }
}

void EncodeComputationCanonical(
    const HloComputation* comp, bool canonicalize_params,
    std::vector<uint64_t>& out,
    absl::InlinedVector<int32_t, 8>* canonical_param_order,
    LocalStructScratch* scratch, bool* used_fallback = nullptr);

void EncodeOpFingerprintFallback(const HloInstruction* hlo,
                                 std::vector<uint64_t>& out) {
  static const HloPrintOptions kOpFingerprintOpts =
      HloPrintOptions::Fingerprint().set_print_original_value(false);
  out.push_back(0x2FFFULL);
  EncodeBytes(hlo->ToString(kOpFingerprintOpts), out);
  out.push_back(static_cast<uint64_t>(hlo->called_computations().size()));
  for (const HloComputation* called : hlo->called_computations()) {
    EncodeComputationCanonical(called, /*canonicalize_params=*/false, out,
                               nullptr, nullptr);
  }
}

void EncodeSingleOpAttributes(const HloInstruction* hlo, bool inside_fusion,
                              std::vector<uint64_t>& out) {
  out.push_back(static_cast<uint64_t>(hlo->opcode()));
  EncodeShape(hlo->shape(), out);
  out.push_back(static_cast<uint64_t>(hlo->operand_count()));

  if (hlo->has_result_accuracy()) {
    const ResultAccuracy& acc = hlo->result_accuracy();
    if (acc.has_tolerance()) {
      out.push_back(2);
      uint64_t atol_bits = 0;
      uint64_t rtol_bits = 0;
      const double atol = acc.tolerance().atol();
      const double rtol = acc.tolerance().rtol();
      std::memcpy(&atol_bits, &atol, sizeof(double));
      std::memcpy(&rtol_bits, &rtol, sizeof(double));
      out.push_back(atol_bits);
      out.push_back(rtol_bits);
      out.push_back(static_cast<uint64_t>(acc.tolerance().ulps()));
    } else {
      out.push_back(1);
      out.push_back(static_cast<uint64_t>(acc.mode()));
    }
  } else {
    out.push_back(0);
  }

  if (hlo->has_backend_config()) {
    out.push_back(1);
    EncodeBytes(hlo->raw_backend_config_string(), out);
  } else {
    out.push_back(0);
  }

  switch (hlo->opcode()) {
    case HloOpcode::kFusion: {
      out.push_back(static_cast<uint64_t>(hlo->fusion_kind()));
      if (inside_fusion) {
        out.push_back(0x2FFEULL);
        EncodeComputationCanonical(hlo->fused_instructions_computation(),
                                   /*canonicalize_params=*/false, out, nullptr,
                                   nullptr);
      }
      return;
    }
    case HloOpcode::kConstant: {
      if (hlo->shape().IsArray() && ShapeUtil::IsEffectiveScalar(hlo->shape())) {
        if (ShapeUtil::ElementIsFloating(hlo->shape())) {
          // Scalar float values do not affect cost modeling, tiling, Triton
          // support, or emitter selection; ignoring the value lets unrolled
          // steps (e.g. AdamW bias correction) deduplicate cleanly.
          out.push_back(0x2001ULL);
          return;
        }
        out.push_back(0x2002ULL);
        if (std::optional<int64_t> int_val =
                hlo->literal().GetFirstInteger();
            int_val.has_value()) {
          out.push_back(1);
          out.push_back(static_cast<uint64_t>(*int_val));
        } else {
          out.push_back(2);
          EncodeBytes(
              absl::string_view(
                  static_cast<const char*>(hlo->literal().untyped_data()),
                  static_cast<size_t>(hlo->literal().size_bytes())),
              out);
        }
        return;
      }
      if (hlo->shape().IsArray() && hlo->literal().size_bytes() <= 64) {
        out.push_back(0x2003ULL);
        EncodeBytes(
            absl::string_view(
                static_cast<const char*>(hlo->literal().untyped_data()),
                static_cast<size_t>(hlo->literal().size_bytes())),
            out);
        return;
      }
      static const HloPrintOptions kConstFingerprintOpts =
          HloPrintOptions::Fingerprint().set_print_original_value(false);
      out.push_back(0x2004ULL);
      EncodeBytes(hlo->ToString(kConstFingerprintOpts), out);
      return;
    }
    case HloOpcode::kBroadcast:
    case HloOpcode::kTranspose:
    case HloOpcode::kReverse:
      EncodeSpanInt64(hlo->dimensions(), out);
      return;
    case HloOpcode::kConcatenate:
      out.push_back(static_cast<uint64_t>(hlo->concatenate_dimension()));
      return;
    case HloOpcode::kGetTupleElement:
      out.push_back(static_cast<uint64_t>(hlo->tuple_index()));
      return;
    case HloOpcode::kIota:
      out.push_back(static_cast<uint64_t>(
          Cast<HloIotaInstruction>(hlo)->iota_dimension()));
      return;
    case HloOpcode::kReshape:
      out.push_back(static_cast<uint64_t>(
          Cast<HloReshapeInstruction>(hlo)->inferred_dimension()));
      return;
    case HloOpcode::kSlice:
      EncodeSpanInt64(hlo->slice_starts(), out);
      EncodeSpanInt64(hlo->slice_limits(), out);
      EncodeSpanInt64(hlo->slice_strides(), out);
      return;
    case HloOpcode::kDynamicSlice: {
      const auto* ds = Cast<HloDynamicSliceInstruction>(hlo);
      EncodeSpanInt64(ds->dynamic_slice_sizes(), out);
      if (!inside_fusion) {
        for (int64_t i = ds->first_index_operand_number();
             i < ds->operand_count(); ++i) {
          const HloInstruction* idx_op = ds->operand(i);
          if (idx_op->IsConstant() && idx_op->shape().dimensions().empty()) {
            if (std::optional<int64_t> val =
                    idx_op->literal().GetFirstInteger();
                val.has_value()) {
              out.push_back(1);
              out.push_back(static_cast<uint64_t>(*val));
              continue;
            }
          }
          out.push_back(0);
        }
      }
      return;
    }
    case HloOpcode::kDynamicUpdateSlice: {
      const auto* dus = Cast<HloDynamicUpdateSliceInstruction>(hlo);
      if (!inside_fusion) {
        for (int64_t i = dus->first_index_operand_number();
             i < dus->operand_count(); ++i) {
          const HloInstruction* idx_op = dus->operand(i);
          if (idx_op->IsConstant() && idx_op->shape().dimensions().empty()) {
            if (std::optional<int64_t> val =
                    idx_op->literal().GetFirstInteger();
                val.has_value()) {
              out.push_back(1);
              out.push_back(static_cast<uint64_t>(*val));
              continue;
            }
          }
          out.push_back(0);
        }
      }
      return;
    }
    case HloOpcode::kPad: {
      const PaddingConfig& pad = hlo->padding_config();
      out.push_back(static_cast<uint64_t>(pad.dimensions_size()));
      for (const auto& dim : pad.dimensions()) {
        out.push_back(static_cast<uint64_t>(dim.edge_padding_low()));
        out.push_back(static_cast<uint64_t>(dim.edge_padding_high()));
        out.push_back(static_cast<uint64_t>(dim.interior_padding()));
      }
      return;
    }
    case HloOpcode::kCompare: {
      const auto* cmp = Cast<HloCompareInstruction>(hlo);
      out.push_back(static_cast<uint64_t>(cmp->direction()));
      out.push_back(static_cast<uint64_t>(cmp->order()));
      return;
    }
    case HloOpcode::kReducePrecision:
      out.push_back(static_cast<uint64_t>(hlo->exponent_bits()));
      out.push_back(static_cast<uint64_t>(hlo->mantissa_bits()));
      return;
    case HloOpcode::kRng:
      out.push_back(static_cast<uint64_t>(hlo->random_distribution()));
      return;
    case HloOpcode::kReduce:
      EncodeSpanInt64(hlo->dimensions(), out);
      EncodeComputationCanonical(hlo->to_apply(), /*canonicalize_params=*/false,
                                 out, nullptr, nullptr);
      return;
    case HloOpcode::kReduceWindow: {
      const Window& w = hlo->window();
      out.push_back(static_cast<uint64_t>(w.dimensions_size()));
      for (const WindowDimension& d : w.dimensions()) {
        out.push_back(static_cast<uint64_t>(d.size()));
        out.push_back(static_cast<uint64_t>(d.stride()));
        out.push_back(static_cast<uint64_t>(d.padding_low()));
        out.push_back(static_cast<uint64_t>(d.padding_high()));
        out.push_back(static_cast<uint64_t>(d.window_dilation()));
        out.push_back(static_cast<uint64_t>(d.base_dilation()));
        out.push_back(static_cast<uint64_t>(d.window_reversal() ? 1 : 0));
      }
      EncodeComputationCanonical(hlo->to_apply(), /*canonicalize_params=*/false,
                                 out, nullptr, nullptr);
      return;
    }
    case HloOpcode::kMap:
      EncodeSpanInt64(hlo->dimensions(), out);
      EncodeComputationCanonical(hlo->to_apply(), /*canonicalize_params=*/false,
                                 out, nullptr, nullptr);
      return;
    case HloOpcode::kDot: {
      const auto* dot = Cast<HloDotInstruction>(hlo);
      if (dot->sparsity_config().ByteSizeLong() > 0 ||
          dot->block_scaling_config().ByteSizeLong() > 0) {
        EncodeOpFingerprintFallback(hlo, out);
        return;
      }
      const DotDimensionNumbers& dnums = dot->dot_dimension_numbers();
      EncodeSpanInt64(dnums.lhs_contracting_dimensions(), out);
      EncodeSpanInt64(dnums.rhs_contracting_dimensions(), out);
      EncodeSpanInt64(dnums.lhs_batch_dimensions(), out);
      EncodeSpanInt64(dnums.rhs_batch_dimensions(), out);
      const PrecisionConfig& prec = dot->precision_config();
      out.push_back(static_cast<uint64_t>(prec.algorithm()));
      out.push_back(static_cast<uint64_t>(prec.operand_precision_size()));
      for (int p : prec.operand_precision()) {
        out.push_back(static_cast<uint64_t>(p));
      }
      return;
    }
    case HloOpcode::kGather: {
      const auto* gather = Cast<HloGatherInstruction>(hlo);
      EncodeSpanInt64(gather->gather_slice_sizes(), out);
      out.push_back(gather->indices_are_sorted() ? 1 : 0);
      const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
      EncodeSpanInt64(dnums.offset_dims(), out);
      EncodeSpanInt64(dnums.collapsed_slice_dims(), out);
      EncodeSpanInt64(dnums.start_index_map(), out);
      out.push_back(static_cast<uint64_t>(dnums.index_vector_dim()));
      EncodeSpanInt64(dnums.operand_batching_dims(), out);
      EncodeSpanInt64(dnums.start_indices_batching_dims(), out);
      return;
    }
    case HloOpcode::kScatter: {
      const auto* scatter = Cast<HloScatterInstruction>(hlo);
      out.push_back(scatter->indices_are_sorted() ? 1 : 0);
      out.push_back(scatter->unique_indices() ? 1 : 0);
      const ScatterDimensionNumbers& dnums =
          scatter->scatter_dimension_numbers();
      EncodeSpanInt64(dnums.update_window_dims(), out);
      EncodeSpanInt64(dnums.inserted_window_dims(), out);
      EncodeSpanInt64(dnums.scatter_dims_to_operand_dims(), out);
      out.push_back(static_cast<uint64_t>(dnums.index_vector_dim()));
      EncodeSpanInt64(dnums.input_batching_dims(), out);
      EncodeSpanInt64(dnums.scatter_indices_batching_dims(), out);
      EncodeComputationCanonical(scatter->to_apply(),
                                 /*canonicalize_params=*/false, out, nullptr,
                                 nullptr);
      return;
    }
    case HloOpcode::kBitcast:
    case HloOpcode::kCopy:
    case HloOpcode::kTuple:
      return;
    default:
      if (hlo->IsElementwise() &&
          !HloPredicateIsOp<HloOpcode::kCustomCall, HloOpcode::kFusion,
                            HloOpcode::kStochasticConvert,
                            HloOpcode::kBatchNormInference,
                            HloOpcode::kBatchNormTraining,
                            HloOpcode::kBatchNormGrad>(hlo)) {
        return;
      }
      EncodeOpFingerprintFallback(hlo, out);
      return;
  }
}

void EncodeComputationCanonical(
    const HloComputation* comp, bool canonicalize_params,
    std::vector<uint64_t>& out,
    absl::InlinedVector<int32_t, 8>* canonical_param_order,
    LocalStructScratch* scratch, bool* used_fallback) {
  if (comp == nullptr) {
    out.push_back(0x3000ULL);
    return;
  }
  const size_t start_out_size = out.size();
  const bool use_scratch = scratch != nullptr;
  int32_t cur_stamp = 0;
  if (use_scratch) {
    cur_stamp = ++scratch->stamp;
    if (cur_stamp == 0) {
      scratch->visited.assign(scratch->visited.size(), {0, 0});
      cur_stamp = ++scratch->stamp;
    }
  }
  // Small inline list for nested subcomputations (e.g. 3-op reduce bodies) to
  // avoid heap-allocating a flat_hash_map.
  absl::InlinedVector<std::pair<const HloInstruction*, int32_t>, 8>
      small_visited;
  absl::flat_hash_map<const HloInstruction*, int32_t> fallback_visited;

  auto find_visited = [&](const HloInstruction* hlo) -> int32_t {
    if (use_scratch) {
      const int32_t lid = hlo->local_id();
      if (lid >= 0 && static_cast<size_t>(lid) < scratch->visited.size() &&
          scratch->visited[static_cast<size_t>(lid)].first == cur_stamp) {
        return scratch->visited[static_cast<size_t>(lid)].second;
      }
      return -1;
    }
    if (fallback_visited.empty()) {
      for (const auto& [ptr, id] : small_visited) {
        if (ptr == hlo) {
          return id;
        }
      }
      return -1;
    }
    auto it = fallback_visited.find(hlo);
    return it == fallback_visited.end() ? -1 : it->second;
  };

  auto mark_visited = [&](const HloInstruction* hlo, int32_t node_id) {
    if (use_scratch) {
      const int32_t lid = hlo->local_id();
      if (lid >= 0) {
        const size_t idx = static_cast<size_t>(lid);
        if (idx >= scratch->visited.size()) {
          scratch->visited.resize(idx + 1, {0, 0});
        }
        scratch->visited[idx] = {cur_stamp, node_id};
        return;
      }
    }
    if (fallback_visited.empty() && small_visited.size() < 16) {
      small_visited.emplace_back(hlo, node_id);
      return;
    }
    if (fallback_visited.empty()) {
      fallback_visited.reserve(comp->instruction_count());
      for (const auto& kv : small_visited) {
        fallback_visited.emplace(kv.first, kv.second);
      }
      small_visited.clear();
    }
    fallback_visited.emplace(hlo, node_id);
  };

  int32_t next_node_id = 0;
  bool fallback_to_fingerprint = false;
  absl::InlinedVector<const HloInstruction*, 32> dfs_stack;
  dfs_stack.push_back(comp->root_instruction());

  while (!dfs_stack.empty()) {
    const HloInstruction* hlo = dfs_stack.back();
    dfs_stack.pop_back();
    const int32_t existing_id = find_visited(hlo);
    if (existing_id >= 0) {
      out.push_back(0x3001ULL);  // Back-reference preserving exact DAG sharing.
      out.push_back(static_cast<uint64_t>(existing_id));
      continue;
    }
    if (!hlo->control_predecessors().empty() ||
        !hlo->control_successors().empty()) {
      fallback_to_fingerprint = true;
      break;
    }
    const int32_t my_id = next_node_id++;
    mark_visited(hlo, my_id);

    if (hlo->opcode() == HloOpcode::kParameter) {
      out.push_back(0x3002ULL);
      if (canonicalize_params) {
        const int32_t orig_p = static_cast<int32_t>(hlo->parameter_number());
        const int32_t canon_p =
            static_cast<int32_t>(canonical_param_order->size());
        canonical_param_order->push_back(orig_p);
        out.push_back(static_cast<uint64_t>(canon_p));
      } else {
        out.push_back(static_cast<uint64_t>(hlo->parameter_number()));
      }
      EncodeShape(hlo->shape(), out);
      continue;
    }

    out.push_back(0x3003ULL);
    EncodeSingleOpAttributes(hlo, /*inside_fusion=*/true, out);
    const auto operands = hlo->operands();
    for (int64_t i = static_cast<int64_t>(operands.size()) - 1; i >= 0; --i) {
      dfs_stack.push_back(operands[i]);
    }
  }

  if (!fallback_to_fingerprint) {
    size_t unused_param_count = 0;
    if (canonicalize_params &&
        canonical_param_order->size() <
            static_cast<size_t>(comp->num_parameters())) {
      out.push_back(0x3004ULL);
      for (int64_t p = 0; p < comp->num_parameters(); ++p) {
        const HloInstruction* param = comp->parameter_instruction(p);
        if (find_visited(param) < 0) {
          canonical_param_order->push_back(static_cast<int32_t>(p));
          EncodeShape(param->shape(), out);
          ++unused_param_count;
        }
      }
    }
    if (static_cast<size_t>(next_node_id) + unused_param_count !=
        static_cast<size_t>(comp->instruction_count())) {
      fallback_to_fingerprint = true;
    }
  }

  if (fallback_to_fingerprint) {
    if (used_fallback != nullptr) {
      *used_fallback = true;
    }
    static const HloPrintOptions kCompFingerprintOpts =
        HloPrintOptions::Fingerprint().set_print_original_value(false);
    out.resize(start_out_size);
    if (canonicalize_params) {
      canonical_param_order->clear();
    }
    out.push_back(0x3005ULL);
    EncodeBytes(comp->ToString(kCompFingerprintOpts), out);
  }
}

void EncodeInstructionLocalStructure(
    const HloInstruction* instr, LocalStructScratch& scratch,
    absl::InlinedVector<int32_t, 8>& out_canon_order,
    bool* used_fallback = nullptr) {
  if (used_fallback != nullptr) {
    *used_fallback = false;
  }
  scratch.key.tokens.clear();
  out_canon_order.clear();
  if (!instr->control_predecessors().empty() ||
      !instr->control_successors().empty()) {
    scratch.key.tokens.push_back(0x3006ULL);
    scratch.key.tokens.push_back(
        static_cast<uint64_t>(instr->control_predecessors().size()));
    scratch.key.tokens.push_back(
        static_cast<uint64_t>(instr->control_successors().size()));
  }
  EncodeSingleOpAttributes(instr, /*inside_fusion=*/false, scratch.key.tokens);
  if (instr->opcode() == HloOpcode::kFusion) {
    EncodeComputationCanonical(instr->fused_instructions_computation(),
                               /*canonicalize_params=*/true, scratch.key.tokens,
                               &out_canon_order, &scratch, used_fallback);
  } else {
    for (const HloInstruction* op : instr->operands()) {
      EncodeShape(op->shape(), scratch.key.tokens);
    }
  }
  scratch.key.precomputed_hash = ComputeTokensHash(scratch.key.tokens);
}

// Mirrors `is_bad_transpose` in `coalescing_analysis.cc` for unfused
// `kTranspose` instructions so unfused transposes can safely hit structural
// caches and the synchronous fast path without falling back to async.
bool IsUnfusedBadTranspose(const HloInstruction* instr) {
  if (ABSL_PREDICT_TRUE(instr->opcode() != HloOpcode::kTranspose)) {
    return false;
  }
  if (!TransposesMinorDimension(instr)) {
    return false;
  }
  const HloInstruction* cur = instr->operand(0);
  while (true) {
    if (cur->opcode() == HloOpcode::kBroadcast ||
        cur->opcode() == HloOpcode::kIota) {
      return false;
    }
    if (cur->operand_count() != 1) {
      return true;
    }
    if (cur->opcode() != HloOpcode::kBitcast && !cur->IsElementwise()) {
      return true;
    }
    cur = cur->operand(0);
  }
}

bool BlockLevelParametersEqual(const BlockLevelParameters& a,
                               const BlockLevelParameters& b) {
  if (a.num_warps != b.num_warps || a.num_ctas != b.num_ctas ||
      a.num_stages != b.num_stages ||
      a.global_scratch_memory_size != b.global_scratch_memory_size ||
      a.is_tma_allowed != b.is_tma_allowed ||
      a.is_warp_specialization_allowed != b.is_warp_specialization_allowed ||
      a.num_tiles_per_pid != b.num_tiles_per_pid ||
      a.waves_per_eu != b.waves_per_eu || a.mfma_size != b.mfma_size ||
      a.kpack != b.kpack || a.output_tile_sizes != b.output_tile_sizes ||
      a.sequential_tile_sizes != b.sequential_tile_sizes ||
      a.tiling.has_value() != b.tiling.has_value()) {
    return false;
  }
  if (a.tiling.has_value()) {
    return a.tiling->SerializeAsString() == b.tiling->SerializeAsString();
  }
  return true;
}

// Compact 24-byte canonical pointer-equivalence signature. For <= 22 operands
// (without tuple-producer GTE aliasing), the signature is packed into `fast_lo`
// and `fast_hi` (5 bits per operand, 11 per 64-bit word) with `overflow ==
// nullptr` (zero heap allocations and near-POD copy/move/hash/compare). Larger
// fusions or tuple-producer GTE pairs allocate `overflow` of length `fast_lo`.
struct AliasingSignature {
  static constexpr size_t kMaxFastOperands = 22;
  static constexpr uint64_t kFastProducerSentinel = 31;
  static constexpr uint64_t kOverflowHiMarker = ~uint64_t{0};
  static constexpr uint32_t kOverflowProducerSentinel = 0xFFFFFFFFu;
  static constexpr uint32_t kOverflowGteBit = 0x80000000u;

  uint64_t fast_lo = 0;
  uint64_t fast_hi = 0;
  uint32_t* overflow = nullptr;

  AliasingSignature() = default;
  ~AliasingSignature() {
    if (ABSL_PREDICT_FALSE(overflow != nullptr)) {
      delete[] overflow;
    }
  }
  AliasingSignature(const AliasingSignature& other)
      : fast_lo(other.fast_lo), fast_hi(other.fast_hi) {
    if (ABSL_PREDICT_FALSE(other.overflow != nullptr)) {
      const size_t n = static_cast<size_t>(fast_lo);
      overflow = new uint32_t[n];
      std::memcpy(overflow, other.overflow, n * sizeof(uint32_t));
    }
  }
  AliasingSignature& operator=(const AliasingSignature& other) {
    if (this == &other) {
      return *this;
    }
    if (ABSL_PREDICT_FALSE(overflow != nullptr)) {
      delete[] overflow;
      overflow = nullptr;
    }
    fast_lo = other.fast_lo;
    fast_hi = other.fast_hi;
    if (ABSL_PREDICT_FALSE(other.overflow != nullptr)) {
      const size_t n = static_cast<size_t>(fast_lo);
      overflow = new uint32_t[n];
      std::memcpy(overflow, other.overflow, n * sizeof(uint32_t));
    }
    return *this;
  }
  AliasingSignature(AliasingSignature&& other) noexcept
      : fast_lo(other.fast_lo),
        fast_hi(other.fast_hi),
        overflow(other.overflow) {
    other.overflow = nullptr;
  }
  AliasingSignature& operator=(AliasingSignature&& other) noexcept {
    if (this == &other) {
      return *this;
    }
    if (ABSL_PREDICT_FALSE(overflow != nullptr)) {
      delete[] overflow;
    }
    fast_lo = other.fast_lo;
    fast_hi = other.fast_hi;
    overflow = other.overflow;
    other.overflow = nullptr;
    return *this;
  }

  bool operator==(const AliasingSignature& other) const {
    if (fast_lo != other.fast_lo || fast_hi != other.fast_hi) {
      return false;
    }
    if (ABSL_PREDICT_TRUE(overflow == nullptr && other.overflow == nullptr)) {
      return true;
    }
    if (overflow == nullptr || other.overflow == nullptr) {
      return false;
    }
    return std::memcmp(overflow, other.overflow,
                       static_cast<size_t>(fast_lo) * sizeof(uint32_t)) == 0;
  }

  template <typename H>
  friend H AbslHashValue(H h, const AliasingSignature& s) {
    if (ABSL_PREDICT_TRUE(s.overflow == nullptr)) {
      return H::combine(std::move(h), s.fast_lo, s.fast_hi);
    }
    return H::combine(
        std::move(h), s.fast_lo, s.fast_hi,
        absl::MakeConstSpan(s.overflow, static_cast<size_t>(s.fast_lo)));
  }
};

// Encodes the canonical pointer-equivalence pattern of `instr`'s operands in
// canonical parameter order (index of the first occurrence of each pointer).
AliasingSignature ComputeOperandAliasingSignature(
    const HloInstruction* instr, absl::Span<const int32_t> canon_order) {
  const auto raw_ops = instr->operands();
  const size_t n = raw_ops.size();
  AliasingSignature result;
  if (n <= 1) {
    result.fast_lo = static_cast<uint64_t>(n) << 55;
    return result;
  }
  if (ABSL_PREDICT_TRUE(n <= AliasingSignature::kMaxFastOperands)) {
    const HloInstruction* ops[AliasingSignature::kMaxFastOperands];
    const HloInstruction* const* op_ptr = raw_ops.data();
    if (!canon_order.empty()) {
      for (size_t i = 0; i < n; ++i) {
        ops[i] = raw_ops[canon_order[i]];
      }
      op_ptr = ops;
    }
    uint64_t lo = static_cast<uint64_t>(n) << 55;
    if (ABSL_PREDICT_TRUE(n <= 11)) {
      for (size_t i = 1; i < n; ++i) {
        const HloInstruction* op_i = op_ptr[i];
        uint64_t canonical = i;
        for (size_t j = 0; j < i; ++j) {
          if (op_ptr[j] == op_i) {
            canonical = j;
            break;
          }
        }
        lo |= (canonical << (i * 5));
      }
      result.fast_lo = lo;
      return result;
    }
    uint64_t hi = 0;
    for (size_t i = 1; i < 11; ++i) {
      const HloInstruction* op_i = op_ptr[i];
      uint64_t canonical = i;
      for (size_t j = 0; j < i; ++j) {
        if (op_ptr[j] == op_i) {
          canonical = j;
          break;
        }
      }
      lo |= (canonical << (i * 5));
    }
    for (size_t i = 11; i < n; ++i) {
      const HloInstruction* op_i = op_ptr[i];
      uint64_t canonical = i;
      for (size_t j = 0; j < i; ++j) {
        if (op_ptr[j] == op_i) {
          canonical = j;
          break;
        }
      }
      hi |= (canonical << ((i - 11) * 5));
    }
    result.fast_lo = lo;
    result.fast_hi = hi;
    return result;
  }
  auto get_op = [&](size_t idx) -> const HloInstruction* {
    return canon_order.empty() ? raw_ops[idx] : raw_ops[canon_order[idx]];
  };
  result.fast_lo = n;
  result.fast_hi = AliasingSignature::kOverflowHiMarker;
  result.overflow = new uint32_t[n];
  if (n <= 32) {
    for (size_t i = 0; i < n; ++i) {
      const HloInstruction* op_i = get_op(i);
      uint32_t canonical = static_cast<uint32_t>(i);
      for (size_t j = 0; j < i; ++j) {
        if (get_op(j) == op_i) {
          canonical = static_cast<uint32_t>(j);
          break;
        }
      }
      result.overflow[i] = canonical;
    }
  } else {
    absl::flat_hash_map<const HloInstruction*, uint32_t> first_seen;
    first_seen.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const HloInstruction* op_i = get_op(i);
      auto [it, inserted] =
          first_seen.emplace(op_i, static_cast<uint32_t>(i));
      result.overflow[i] = it->second;
    }
  }
  return result;
}

// Encodes the canonical pointer-equivalence pattern across `producer`'s and
// `consumer`'s operands (each in canonical parameter order), tagging any
// consumer operand equal to `producer` with sentinel code 31 (fast path) or
// 0xFFFFFFFF (overflow path), and any `kGetTupleElement(producer, idx)` with
// `0x80000000 | idx` on the overflow path. When `out_pre_ops` is non-null and
// the fast path is taken (`total <= kMaxFastOperands` without producer GTE),
// also writes the canonical concatenated operand pointers into `out_pre_ops`.
AliasingSignature ComputePairOperandAliasingSignature(
    const HloInstruction* producer, absl::Span<const int32_t> prod_order,
    const HloInstruction* consumer, absl::Span<const int32_t> cons_order,
    const HloInstruction** out_pre_ops = nullptr) {
  const auto prod_ops = producer->operands();
  const auto cons_ops = consumer->operands();
  const size_t prod_n = prod_ops.size();
  const size_t cons_n = cons_ops.size();
  const size_t total = prod_n + cons_n;
  const bool producer_is_tuple = producer->shape().IsTuple();

  AliasingSignature result;
  if (ABSL_PREDICT_TRUE(total <= AliasingSignature::kMaxFastOperands)) {
    const HloInstruction* stack_ops[AliasingSignature::kMaxFastOperands];
    const HloInstruction** all_ops =
        out_pre_ops != nullptr ? out_pre_ops : stack_ops;
    if (prod_order.empty()) {
      if (prod_n > 0) {
        std::memcpy(all_ops, prod_ops.data(),
                    prod_n * sizeof(const HloInstruction*));
      }
    } else {
      for (size_t i = 0; i < prod_n; ++i) {
        all_ops[i] = prod_ops[prod_order[i]];
      }
    }
    if (cons_order.empty()) {
      if (cons_n > 0) {
        std::memcpy(all_ops + prod_n, cons_ops.data(),
                    cons_n * sizeof(const HloInstruction*));
      }
    } else {
      for (size_t i = 0; i < cons_n; ++i) {
        all_ops[prod_n + i] = cons_ops[cons_order[i]];
      }
    }

    bool has_producer_gte = false;
    if (ABSL_PREDICT_FALSE(producer_is_tuple)) {
      for (size_t i = prod_n; i < total; ++i) {
        const HloInstruction* c_op = all_ops[i];
        if (c_op->opcode() == HloOpcode::kGetTupleElement &&
            c_op->operand(0) == producer) {
          has_producer_gte = true;
          break;
        }
      }
    }

    if (ABSL_PREDICT_TRUE(!has_producer_gte)) {
      if (ABSL_PREDICT_TRUE(total <= 11)) {
        uint64_t lo = static_cast<uint64_t>(total) << 55;
        // `producer` cannot be its own operand, so skip `op == producer` for
        // `[0, prod_n)`, and slot 0 always has canonical index 0.
        for (size_t i = 1; i < prod_n; ++i) {
          const HloInstruction* op_i = all_ops[i];
          uint64_t canonical = i;
          for (size_t j = 0; j < i; ++j) {
            if (all_ops[j] == op_i) {
              canonical = j;
              break;
            }
          }
          lo |= (canonical << (i * 5));
        }
        for (size_t i = prod_n; i < total; ++i) {
          const HloInstruction* op_i = all_ops[i];
          uint64_t canonical = i;
          if (op_i == producer) {
            canonical = AliasingSignature::kFastProducerSentinel;
          } else {
            for (size_t j = 0; j < i; ++j) {
              if (all_ops[j] == op_i) {
                canonical = j;
                break;
              }
            }
          }
          lo |= (canonical << (i * 5));
        }
        result.fast_lo = lo;
        return result;
      }

      uint64_t lo = static_cast<uint64_t>(total) << 55;
      uint64_t hi = 0;
      for (size_t i = 1; i < prod_n; ++i) {
        const HloInstruction* op_i = all_ops[i];
        uint64_t canonical = i;
        for (size_t j = 0; j < i; ++j) {
          if (all_ops[j] == op_i) {
            canonical = j;
            break;
          }
        }
        if (i < 11) {
          lo |= (canonical << (i * 5));
        } else {
          hi |= (canonical << ((i - 11) * 5));
        }
      }
      for (size_t i = prod_n; i < total; ++i) {
        const HloInstruction* op_i = all_ops[i];
        uint64_t canonical = i;
        if (op_i == producer) {
          canonical = AliasingSignature::kFastProducerSentinel;
        } else {
          for (size_t j = 0; j < i; ++j) {
            if (all_ops[j] == op_i) {
              canonical = j;
              break;
            }
          }
        }
        if (i < 11) {
          lo |= (canonical << (i * 5));
        } else {
          hi |= (canonical << ((i - 11) * 5));
        }
      }
      result.fast_lo = lo;
      result.fast_hi = hi;
      return result;
    }

    // Tuple-producer GTE path with `total <= kMaxFastOperands`: fall through to
    // overflow encoding using `all_ops`.
    result.fast_lo = total;
    result.fast_hi = AliasingSignature::kOverflowHiMarker;
    result.overflow = new uint32_t[total];
    for (size_t i = 0; i < total; ++i) {
      const HloInstruction* op_i = all_ops[i];
      if (op_i == producer) {
        result.overflow[i] = AliasingSignature::kOverflowProducerSentinel;
      } else if (op_i->opcode() == HloOpcode::kGetTupleElement &&
                 op_i->operand(0) == producer) {
        result.overflow[i] = AliasingSignature::kOverflowGteBit |
                             static_cast<uint32_t>(op_i->tuple_index());
      } else {
        uint32_t canonical = static_cast<uint32_t>(i);
        for (size_t j = 0; j < i; ++j) {
          if (all_ops[j] == op_i) {
            canonical = static_cast<uint32_t>(j);
            break;
          }
        }
        result.overflow[i] = canonical;
      }
    }
    return result;
  }

  std::vector<const HloInstruction*> all_ops(total);
  for (size_t i = 0; i < prod_n; ++i) {
    all_ops[i] = prod_order.empty() ? prod_ops[i] : prod_ops[prod_order[i]];
  }
  for (size_t i = 0; i < cons_n; ++i) {
    all_ops[prod_n + i] =
        cons_order.empty() ? cons_ops[i] : cons_ops[cons_order[i]];
  }

  result.fast_lo = total;
  result.fast_hi = AliasingSignature::kOverflowHiMarker;
  result.overflow = new uint32_t[total];
  if (total <= 32) {
    for (size_t i = 0; i < total; ++i) {
      const HloInstruction* op_i = all_ops[i];
      if (op_i == producer) {
        result.overflow[i] = AliasingSignature::kOverflowProducerSentinel;
      } else if (producer_is_tuple &&
                 op_i->opcode() == HloOpcode::kGetTupleElement &&
                 op_i->operand(0) == producer) {
        result.overflow[i] = AliasingSignature::kOverflowGteBit |
                             static_cast<uint32_t>(op_i->tuple_index());
      } else {
        uint32_t canonical = static_cast<uint32_t>(i);
        for (size_t j = 0; j < i; ++j) {
          if (all_ops[j] == op_i) {
            canonical = static_cast<uint32_t>(j);
            break;
          }
        }
        result.overflow[i] = canonical;
      }
    }
  } else {
    absl::flat_hash_map<const HloInstruction*, uint32_t> first_seen;
    first_seen.reserve(total);
    for (size_t i = 0; i < total; ++i) {
      const HloInstruction* op_i = all_ops[i];
      if (op_i == producer) {
        result.overflow[i] = AliasingSignature::kOverflowProducerSentinel;
      } else if (producer_is_tuple &&
                 op_i->opcode() == HloOpcode::kGetTupleElement &&
                 op_i->operand(0) == producer) {
        result.overflow[i] = AliasingSignature::kOverflowGteBit |
                             static_cast<uint32_t>(op_i->tuple_index());
      } else {
        auto [it, inserted] =
            first_seen.emplace(op_i, static_cast<uint32_t>(i));
        result.overflow[i] = it->second;
      }
    }
  }
  return result;
}

struct ExactInstructionKey {
  int64_t exact_id;
  AliasingSignature operand_aliasing;
  uint8_t flags = 0;  // bit 0: IsUnfusedBadTranspose(instr)

  bool operator==(const ExactInstructionKey& other) const {
    return exact_id == other.exact_id && flags == other.flags &&
           operand_aliasing == other.operand_aliasing;
  }

  template <typename H>
  friend H AbslHashValue(H h, const ExactInstructionKey& k) {
    return H::combine(std::move(h), k.exact_id, k.flags, k.operand_aliasing);
  }
};

struct ExactFusionKey {
  int64_t producer_exact_id;
  int64_t consumer_exact_id;
  AliasingSignature pair_aliasing;
  uint8_t flags;  // bit 0: allow_mof, bit 1: is_triton,
                  // bit 2: prod_bad_transpose, bit 3: cons_bad_transpose

  bool operator==(const ExactFusionKey& other) const {
    return producer_exact_id == other.producer_exact_id &&
           consumer_exact_id == other.consumer_exact_id &&
           flags == other.flags && pair_aliasing == other.pair_aliasing;
  }

  template <typename H>
  friend H AbslHashValue(H h, const ExactFusionKey& k) {
    return H::combine(std::move(h), k.producer_exact_id, k.consumer_exact_id,
                      k.flags, k.pair_aliasing);
  }
};

// O(1) structural merge-transition key: uniquely determines the resulting
// fused computation's canonical `LocalStructInfo` (and mapping from canonical
// DFS parameter slots back to pre-fusion operand positions) without re-walking
// the fused computation on repeated layers/steps.
struct MergeTransitionKey {
  int64_t producer_local_id;
  int64_t consumer_local_id;
  AliasingSignature pair_aliasing;
  uint8_t fusion_kind;
  bool is_triton_fusion;

  bool operator==(const MergeTransitionKey& other) const {
    return producer_local_id == other.producer_local_id &&
           consumer_local_id == other.consumer_local_id &&
           fusion_kind == other.fusion_kind &&
           is_triton_fusion == other.is_triton_fusion &&
           pair_aliasing == other.pair_aliasing;
  }

  template <typename H>
  friend H AbslHashValue(H h, const MergeTransitionKey& k) {
    return H::combine(std::move(h), k.producer_local_id, k.consumer_local_id,
                      k.fusion_kind, k.is_triton_fusion, k.pair_aliasing);
  }
};

struct MergeTransitionValue {
  int64_t result_local_id = -1;
  bool is_generic_triton = false;
  // For each canonical DFS parameter slot `c` of the resulting fusion, the
  // index in the pre-fusion canonical concatenated operand list
  // `[prod_canon_ops..., cons_canon_ops...]` holding that parameter's external
  // `HloInstruction*` pointer.
  absl::InlinedVector<uint8_t, 8> canonical_to_pre_op;
  // Populated iff `is_generic_triton` is true; verified on hit so backend
  // config JSON is guaranteed identical without calling
  // `raw_backend_config_string()`.
  std::optional<BlockLevelParameters> triton_blp;
};

struct FallbackTiledId {
  int64_t producer_uid = -1;
  int64_t consumer_uid = -1;
  bool allow_mof = false;

  bool operator==(const FallbackTiledId& other) const {
    return producer_uid == other.producer_uid &&
           consumer_uid == other.consumer_uid && allow_mof == other.allow_mof;
  }

  template <typename H>
  friend H AbslHashValue(H h, const FallbackTiledId& k) {
    return H::combine(std::move(h), k.producer_uid, k.consumer_uid,
                      k.allow_mof);
  }
};

struct TiledCacheKey {
  bool is_exact = false;
  ExactFusionKey exact_key{};
  FallbackTiledId fallback_id{};

  bool operator==(const TiledCacheKey& other) const {
    if (is_exact != other.is_exact) {
      return false;
    }
    return is_exact ? (exact_key == other.exact_key)
                    : (fallback_id == other.fallback_id);
  }

  template <typename H>
  friend H AbslHashValue(H h, const TiledCacheKey& k) {
    if (k.is_exact) {
      return H::combine(std::move(h), true, k.exact_key);
    }
    return H::combine(std::move(h), false, k.fallback_id);
  }
};

// Module-wide structural cache shared across all computations in a single
// `PriorityFusion::RunImpl` invocation. Keys depend ONLY on canonical local
// HLO structure and operand-aliasing equivalence classes, so identical layers,
// unrolled inner-loop steps, and repeated computations achieve high cache hit
// rates regardless of fusion order or upstream producers.
struct PriorityFusionStructuralCache {
  // Reader/writer-locked canonical local structure interner shared across
  // parallel computation workers.
  absl::Mutex interned_local_ids_mutex;
  int64_t next_local_id ABSL_GUARDED_BY(interned_local_ids_mutex) = 0;
  absl::flat_hash_map<LocalStructKey, int64_t> interned_local_ids
      ABSL_GUARDED_BY(interned_local_ids_mutex);

  // Reader/writer-locked merge-transition cache shared across computations.
  absl::Mutex merge_transitions_mutex;
  absl::flat_hash_map<MergeTransitionKey, MergeTransitionValue>
      merge_transitions ABSL_GUARDED_BY(merge_transitions_mutex);

  // Reader/writer-locked standalone runtime cache shared across parallel
  // computation workers (used in `UpdatePerformanceModelCache` and
  // `SeedTritonRuntimeData`).
  absl::Mutex exact_instruction_runtime_cache_mutex;
  absl::flat_hash_map<ExactInstructionKey, EstimateRunTimeData>
      exact_instruction_runtime_cache
          ABSL_GUARDED_BY(exact_instruction_runtime_cache_mutex);

  // Reader/writer-locked caches shared across parallel worker threads, split
  // into separate mutexes so a miss in one cache never blocks readers of
  // unrelated caches across concurrent workers.
  absl::Mutex exact_fusion_runtime_cache_mutex;
  absl::flat_hash_map<ExactFusionKey, absl::Duration> exact_fusion_runtime_cache
      ABSL_GUARDED_BY(exact_fusion_runtime_cache_mutex);

  absl::Mutex exact_emitter_kind_cache_mutex;
  absl::flat_hash_map<ExactInstructionKey, HloFusionAnalysis::EmitterFusionKind>
      exact_emitter_kind_cache ABSL_GUARDED_BY(exact_emitter_kind_cache_mutex);
  absl::flat_hash_map<ExactFusionKey, HloFusionAnalysis::EmitterFusionKind>
      exact_fused_emitter_kind_cache
          ABSL_GUARDED_BY(exact_emitter_kind_cache_mutex);

  absl::Mutex exact_native_can_fuse_cache_mutex;
  absl::flat_hash_map<ExactFusionKey, FusionDecision>
      exact_native_can_fuse_cache
          ABSL_GUARDED_BY(exact_native_can_fuse_cache_mutex);

  absl::Mutex exact_triton_supported_cache_mutex;
  absl::flat_hash_map<int64_t, FusionDecision> exact_triton_supported_cache
      ABSL_GUARDED_BY(exact_triton_supported_cache_mutex);

  absl::Mutex exact_has_in_place_cache_mutex;
  absl::flat_hash_map<int64_t, bool> exact_has_in_place_cache
      ABSL_GUARDED_BY(exact_has_in_place_cache_mutex);

  absl::Mutex tiled_run_time_data_cache_mutex;
  absl::flat_hash_map<TiledCacheKey, tsl::Future<TiledRunTimeDataOrError>>
      tiled_run_time_data_cache
          ABSL_GUARDED_BY(tiled_run_time_data_cache_mutex);
};

// Main-thread-grown, lock-free-markable per-instruction dirty bit array so
// `InvalidateCaches` skips locking and probing `GpuPerformanceModelCache`,
// `FusionInfoCache`, and `HloFusionAnalysisCache` on instructions that were
// resolved purely from structural L1/L2 caches.
class AtomicByteArray {
 public:
  void EnsureSize(size_t needed) {
    if (needed <= size_) {
      return;
    }
    size_t new_size = std::max(needed, size_ * 2);
    if (new_size < 64) {
      new_size = 64;
    }
    auto new_data = std::make_unique<std::atomic<uint8_t>[]>(new_size);
    for (size_t i = 0; i < size_; ++i) {
      new_data[i].store(data_[i].load(std::memory_order_relaxed),
                        std::memory_order_relaxed);
    }
    for (size_t i = size_; i < new_size; ++i) {
      new_data[i].store(0, std::memory_order_relaxed);
    }
    data_ = std::move(new_data);
    size_ = new_size;
  }

  // Thread-safe during parallel `ComputePrioritiesInto` because `EnsureSize`
  // is never called concurrently.
  void MarkRelaxed(const HloInstruction* instr, uint8_t bits) {
    const int32_t lid = instr->local_id();
    if (lid >= 0 && static_cast<size_t>(lid) < size_) {
      data_[static_cast<size_t>(lid)].fetch_or(bits, std::memory_order_relaxed);
    } else {
      overflow_bits_.fetch_or(bits, std::memory_order_relaxed);
    }
  }

  // Main-thread only (outside parallel `ComputePrioritiesInto`).
  uint8_t TakeFlags(int32_t lid) {
    const uint8_t ov = overflow_bits_.load(std::memory_order_relaxed);
    if (lid >= 0 && static_cast<size_t>(lid) < size_) {
      const uint8_t val =
          data_[static_cast<size_t>(lid)].exchange(0, std::memory_order_relaxed);
      return val | ov;
    }
    return uint8_t{0xFF};
  }

 private:
  std::unique_ptr<std::atomic<uint8_t>[]> data_;
  size_t size_ = 0;
  std::atomic<uint8_t> overflow_bits_{0};
};

HloInstruction::FusionKind EmitterKindToFusionKind(
    HloFusionAnalysis::EmitterFusionKind emitter_kind) {
  switch (emitter_kind) {
    case HloFusionAnalysis::EmitterFusionKind::kLoop:
      return HloInstruction::FusionKind::kLoop;
    case HloFusionAnalysis::EmitterFusionKind::kTriton:
    case HloFusionAnalysis::EmitterFusionKind::kCustomFusion:
    case HloFusionAnalysis::EmitterFusionKind::kCuDnn:
    case HloFusionAnalysis::EmitterFusionKind::kSort:
    case HloFusionAnalysis::EmitterFusionKind::kTensorIr:
    case HloFusionAnalysis::EmitterFusionKind::kThreadBlockSpecialized:
      return HloInstruction::FusionKind::kCustom;
    case HloFusionAnalysis::EmitterFusionKind::kConcatenate:
    case HloFusionAnalysis::EmitterFusionKind::kReduction:
    case HloFusionAnalysis::EmitterFusionKind::kTranspose:
    case HloFusionAnalysis::EmitterFusionKind::kScatter:
      return HloInstruction::FusionKind::kInput;
  }
}

HloInstruction* FuseWithKind(HloInstruction* producer, HloInstruction* consumer,
                             HloInstruction::FusionKind kind,
                             bool use_multi_output_fusion) {
  VLOG(2) << "Fusing " << producer->ToString() << " into "
          << consumer->ToString();

  HloComputation* computation = consumer->parent();
  HloInstruction* fusion_instruction = consumer;

  if (HloPredicateIsNotOp<HloOpcode::kFusion>(fusion_instruction)) {
    fusion_instruction = computation->AddInstruction(
        HloInstruction::CreateFusion(consumer->shape(), kind, consumer));
    CHECK_OK(computation->ReplaceInstruction(consumer, fusion_instruction));
  } else if (kind != fusion_instruction->fusion_kind()) {
    fusion_instruction->set_fusion_kind(kind);
  }

  if (fusion_instruction->fused_instructions_computation()->execution_thread() !=
      computation->execution_thread()) {
    fusion_instruction->set_called_computations_execution_thread(
        computation->execution_thread());
  }

  if (HloPredicateIsOp<HloOpcode::kFusion>(producer)) {
    if (use_multi_output_fusion) {
      fusion_instruction->MergeFusionInstructionIntoMultiOutput(producer);
    } else {
      fusion_instruction->MergeFusionInstruction(producer);
    }
  } else {
    if (use_multi_output_fusion) {
      fusion_instruction->FuseInstructionIntoMultiOutput(producer);
      CHECK_EQ(0, producer->user_count());
      CHECK_OK(producer->parent()->RemoveInstruction(producer));
    } else {
      fusion_instruction->FuseInstruction(producer);
    }
  }

  if (fusion_instruction != consumer) {
    VLOG(2) << "       created new fusion: " << fusion_instruction->ToString();
  }

  return fusion_instruction;
}

// An implementation of FusionQueue that determines whether to fuse instructions
// according to a cost model, and chooses the next fusion candidate according to
// dynamically updated priorities. The elements in the queue are producer nodes
// that could be fused, and the priority of a producer is the benefit in
// performance when fusing it to all of its fusible users. We greedily pick the
// max-benefit producer to fuse, and update the estimated benefits of the fused
// nodes and their operands.
class PriorityFusionQueue {
  using Priority = absl::Duration;

  struct InstrRuntimeSlot {
    const HloInstruction* instr = nullptr;
    EstimateRunTimeData data = EstimateRunTimeData::Zero();
  };

  struct L1NativePairEntry {
    bool has_can_fuse = false;
    bool can_fuse_structural = false;
    bool consumer_has_in_place = false;
    bool has_fused_time = false;
    absl::Duration fused_time = absl::ZeroDuration();
    bool has_fused_emitter_kind = false;
    HloFusionAnalysis::EmitterFusionKind fused_emitter_kind =
        HloFusionAnalysis::EmitterFusionKind::kLoop;
  };

  struct L1TritonPairEntry {
    bool can_fuse = false;
    absl::Duration fused_exec_time = absl::ZeroDuration();
    std::optional<TiledRunTimeData> tiled_data;
  };

  // Lock-free L1 caches owned by this PriorityFusionQueue (accessed only on
  // the calling thread outside parallel ComputePrioritiesInto / async batches).
  struct QueueL1Cache {
    absl::flat_hash_map<LocalStructKey, int64_t> interned_local_ids;
    absl::flat_hash_map<MergeTransitionKey, MergeTransitionValue>
        merge_transitions;
    absl::flat_hash_map<ExactInstructionKey, EstimateRunTimeData>
        instruction_runtime;
    absl::flat_hash_map<ExactFusionKey, L1NativePairEntry> native_pair;
    absl::flat_hash_map<ExactFusionKey, L1TritonPairEntry> triton_pair;
    absl::flat_hash_map<ExactInstructionKey,
                        HloFusionAnalysis::EmitterFusionKind>
        emitter_kind;
    absl::flat_hash_map<int64_t, bool> triton_supported;
    absl::flat_hash_map<int64_t, bool> has_in_place;
  };

  // Zero-allocation indexed binary max-heap ordered by `(priority, unique_id)`,
  // matching `std::map<std::pair<Priority, int64_t>, HloInstruction*>` popped
  // from `std::prev(end())` with bit-for-bit identical tie-breaking.
  class IndexedPriorityQueue {
   public:
    struct Entry {
      Priority priority;
      int64_t unique_id;
      HloInstruction* instr;
    };

    void Reserve(size_t max_local_id_plus_one) {
      if (pos_vec_.size() < max_local_id_plus_one) {
        pos_vec_.resize(max_local_id_plus_one);
      }
      heap_.reserve(max_local_id_plus_one);
    }

    bool empty() const { return heap_.empty(); }

    bool Contains(const HloInstruction* instr) const {
      return FindPos(instr) >= 0;
    }

    Priority GetPriorityOrDie(const HloInstruction* instr) const {
      const int32_t pos = FindPos(instr);
      CHECK_GE(pos, 0);
      return heap_[static_cast<size_t>(pos)].priority;
    }

    // Inserts or updates `instr` with `(priority, unique_id)`. No-op in O(1)
    // when the priority and unique_id are unchanged.
    void InsertOrUpdate(HloInstruction* instr, Priority priority) {
      const int64_t uid = instr->unique_id();
      const int32_t pos = FindPos(instr);
      if (pos >= 0) {
        Entry& e = heap_[static_cast<size_t>(pos)];
        if (e.priority == priority && e.unique_id == uid) {
          return;
        }
        const bool increased = IsHigher(priority, uid, e.priority, e.unique_id);
        e.priority = priority;
        e.unique_id = uid;
        if (increased) {
          SiftUp(static_cast<size_t>(pos));
        } else {
          SiftDown(static_cast<size_t>(pos));
        }
        return;
      }
      const size_t idx = heap_.size();
      heap_.push_back(Entry{priority, uid, instr});
      SetPos(instr, static_cast<int32_t>(idx));
      SiftUp(idx);
    }

    // Appends an element without sifting; caller must call `BuildHeap()` after
    // finishing bulk insertion on an initially empty queue.
    void BulkAppend(HloInstruction* instr, Priority priority) {
      const int32_t existing = FindPos(instr);
      if (ABSL_PREDICT_FALSE(existing >= 0)) {
        heap_[static_cast<size_t>(existing)].priority = priority;
        heap_[static_cast<size_t>(existing)].unique_id = instr->unique_id();
        return;
      }
      const size_t idx = heap_.size();
      heap_.push_back(Entry{priority, instr->unique_id(), instr});
      SetPos(instr, static_cast<int32_t>(idx));
    }

    void BuildHeap() {
      const size_t n = heap_.size();
      if (n <= 1) {
        return;
      }
      for (size_t i = n / 2; i-- > 0;) {
        SiftDown(i);
      }
    }

    bool Remove(const HloInstruction* instr, int32_t known_lid = -1) {
      const int32_t pos = FindPos(instr, known_lid);
      if (pos < 0) {
        return false;
      }
      EraseAt(static_cast<size_t>(pos), known_lid);
      return true;
    }

    HloInstruction* PopMax() {
      CHECK(!heap_.empty());
      HloInstruction* top = heap_[0].instr;
      EraseAt(0);
      return top;
    }

   private:
    struct PosSlot {
      const HloInstruction* instr = nullptr;
      int32_t pos = -1;
    };

    static bool IsHigher(Priority p1, int64_t id1, Priority p2, int64_t id2) {
      return p1 != p2 ? p1 > p2 : id1 > id2;
    }

    static bool IsHigher(const Entry& a, const Entry& b) {
      return IsHigher(a.priority, a.unique_id, b.priority, b.unique_id);
    }

    int32_t FindPos(const HloInstruction* instr, int32_t known_lid = -1) const {
      const int32_t lid = known_lid >= 0 ? known_lid : instr->local_id();
      if (ABSL_PREDICT_TRUE(lid >= 0)) {
        const size_t idx = static_cast<size_t>(lid);
        if (idx < pos_vec_.size() && pos_vec_[idx].instr == instr) {
          return pos_vec_[idx].pos;
        }
        return -1;
      }
      if (ABSL_PREDICT_FALSE(!fallback_pos_.empty())) {
        auto it = fallback_pos_.find(instr);
        if (it != fallback_pos_.end()) {
          return it->second;
        }
      }
      return -1;
    }

    void SetPos(const HloInstruction* instr, int32_t pos) {
      const int32_t lid = instr->local_id();
      if (ABSL_PREDICT_TRUE(lid >= 0)) {
        const size_t idx = static_cast<size_t>(lid);
        if (ABSL_PREDICT_FALSE(idx >= pos_vec_.size())) {
          pos_vec_.resize(idx + 1);
        }
        pos_vec_[idx] = PosSlot{instr, pos};
      } else {
        fallback_pos_[instr] = pos;
      }
    }

    void ClearPos(const HloInstruction* instr, int32_t known_lid = -1) {
      const int32_t lid = known_lid >= 0 ? known_lid : instr->local_id();
      if (ABSL_PREDICT_TRUE(lid >= 0)) {
        const size_t idx = static_cast<size_t>(lid);
        if (idx < pos_vec_.size() && pos_vec_[idx].instr == instr) {
          pos_vec_[idx] = PosSlot{nullptr, -1};
        }
      }
      if (ABSL_PREDICT_FALSE(!fallback_pos_.empty())) {
        fallback_pos_.erase(instr);
      }
    }

    void EraseAt(size_t idx, int32_t known_lid = -1) {
      const HloInstruction* removed = heap_[idx].instr;
      ClearPos(removed, known_lid);
      const size_t last = heap_.size() - 1;
      if (idx == last) {
        heap_.pop_back();
        return;
      }
      const Entry moved = heap_[last];
      heap_.pop_back();
      heap_[idx] = moved;
      SetPos(moved.instr, static_cast<int32_t>(idx));
      if (idx > 0 && IsHigher(heap_[idx], heap_[(idx - 1) / 2])) {
        SiftUp(idx);
      } else {
        SiftDown(idx);
      }
    }

    void SiftUp(size_t idx) {
      const Entry item = heap_[idx];
      while (idx > 0) {
        const size_t parent = (idx - 1) / 2;
        if (!IsHigher(item, heap_[parent])) {
          break;
        }
        heap_[idx] = heap_[parent];
        SetPos(heap_[idx].instr, static_cast<int32_t>(idx));
        idx = parent;
      }
      heap_[idx] = item;
      SetPos(item.instr, static_cast<int32_t>(idx));
    }

    void SiftDown(size_t idx) {
      const size_t n = heap_.size();
      const Entry item = heap_[idx];
      while (true) {
        size_t child = 2 * idx + 1;
        if (child >= n) {
          break;
        }
        const size_t right = child + 1;
        if (right < n && IsHigher(heap_[right], heap_[child])) {
          child = right;
        }
        if (!IsHigher(heap_[child], item)) {
          break;
        }
        heap_[idx] = heap_[child];
        SetPos(heap_[idx].instr, static_cast<int32_t>(idx));
        idx = child;
      }
      heap_[idx] = item;
      SetPos(item.instr, static_cast<int32_t>(idx));
    }

    std::vector<Entry> heap_;
    std::vector<PosSlot> pos_vec_;
    absl::flat_hash_map<const HloInstruction*, int32_t> fallback_pos_;
  };

  struct PendingMergeContext {
    bool valid = false;
    MergeTransitionKey key{};
    size_t pre_ops_count = 0;
    const HloInstruction* pre_ops[AliasingSignature::kMaxFastOperands];
    const BlockLevelParameters* triton_blp = nullptr;
  };

  static constexpr uint8_t kDirtyPerfModel = 1 << 0;
  static constexpr uint8_t kDirtyFusionInfo = 1 << 1;
  static constexpr uint8_t kDirtyFusionAnalysis = 1 << 2;

  // Stack-private L1 cache used by each worker thread during parallel
  // `ComputePrioritiesInto` batches so repeated layers/steps hit lock-free
  // without contending on `structural_cache_` mutexes.
  struct WorkerL1Cache {
    absl::flat_hash_map<ExactFusionKey, L1NativePairEntry> native_pair;
    absl::flat_hash_map<ExactFusionKey, L1TritonPairEntry> triton_pair;
    absl::flat_hash_map<int64_t, bool> triton_supported;
    absl::flat_hash_map<int64_t, bool> has_in_place;
  };

 public:
  static absl::StatusOr<std::unique_ptr<PriorityFusionQueue>> Create(
      HloComputation* computation,
      const GpuHloCostAnalysis::Options& cost_analysis_options,
      const se::DeviceDescription* device_info,
      FusionProcessDumpProto* fusion_process_dump,
      tsl::thread::ThreadPool* thread_pool, mlir::MLIRContext* mlir_context,
      HloFusionAnalysisCache& fusion_analysis_cache,
      PriorityFusionStructuralCache& structural_cache,
      bool triton_heroless_fusion_enabled, const AliasInfo* alias_info,
      MlirContextPool* mlir_context_pool) {
    auto cost_analysis = std::make_unique<GpuHloCostAnalysis>(
        cost_analysis_options, *device_info);
    VLOG(2) << "Running HLO cost analysis for fusible ops in "
            << computation->name();

    auto queue = std::make_unique<PriorityFusionQueue>(
        computation, std::move(cost_analysis), cost_analysis_options,
        device_info, fusion_process_dump, thread_pool, mlir_context,
        fusion_analysis_cache, structural_cache, triton_heroless_fusion_enabled,
        alias_info, mlir_context_pool);

    std::vector<HloInstruction*> post_order =
        computation->MakeInstructionPostOrder();
    queue->InitializeLocalStructInfos(post_order);

    // Lazily visit instructions in `cost_analysis_` only on structural cache
    // misses (via `EnsureCostAnalyzed`), avoiding O(N) eager cost analysis
    // traversals across identical unrolled layers/steps whose standalone and
    // fused runtimes hit `PriorityFusionStructuralCache`.
    std::vector<HloInstruction*> instructions;
    instructions.reserve(post_order.size());
    for (auto* instruction : post_order) {
      if (HloPredicateIsOp<HloOpcode::kConstant>(instruction)) {
        continue;
      }
      if (queue->IsFusibleCached(*instruction)) {
        ABSL_RETURN_IF_ERROR(queue->UpdatePerformanceModelCache(instruction));
      }
      if (HloPredicateIsOp<HloOpcode::kParameter>(instruction) ||
          instruction->user_count() == 0 || !instruction->IsFusible() ||
          HloPredicateIsOp<HloOpcode::kTuple, HloOpcode::kGetTupleElement>(
              instruction)) {
        continue;
      }
      instructions.push_back(instruction);
    }

    ABSL_RETURN_IF_ERROR(queue->ComputeAndSetPriorities(instructions));

    return queue;
  }

  PriorityFusionQueue(HloComputation* computation,
                      std::unique_ptr<GpuHloCostAnalysis>&& cost_analysis,
                      const GpuHloCostAnalysis::Options& cost_analysis_options,
                      const se::DeviceDescription* device_info,
                      FusionProcessDumpProto* fusion_process_dump,
                      tsl::thread::ThreadPool* thread_pool,
                      mlir::MLIRContext* mlir_context,
                      HloFusionAnalysisCache& fusion_analysis_cache,
                      PriorityFusionStructuralCache& structural_cache,
                      bool triton_heroless_fusion_enabled,
                      const AliasInfo* alias_info,
                      MlirContextPool* mlir_context_pool)
      : computation_(computation),
        device_info_(device_info),
        cost_analysis_(std::move(cost_analysis)),
        combined_gpu_performance_model_(
            *device_info, fusion_analysis_cache, *mlir_context,
            cost_analysis_options.shape_size,
            computation->parent()
                ->config()
                .debug_options()
                .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
            mlir_context_pool),
        fusion_process_dump_(fusion_process_dump),
        thread_pool_(thread_pool),
        tiling_search_executor_(
            TilingSearchExecutor(thread_pool, mlir_context_pool)),
        fusion_analysis_cache_(fusion_analysis_cache),
        structural_cache_(structural_cache),
        fusion_info_cache_(*device_info_),
        triton_multi_output_fusion_enabled_(
            computation->parent()
                ->config()
                .debug_options()
                .xla_gpu_unsupported_enable_triton_multi_output_fusion()),
        reachability_(triton_multi_output_fusion_enabled_
                          ? HloDfsReachability::Build(computation)
                          : nullptr),
        triton_heroless_fusion_enabled_(triton_heroless_fusion_enabled),
        alias_info_(alias_info) {
    dump_fusion_visualization_ = computation->parent()
                                     ->config()
                                     .debug_options()
                                     .xla_dump_fusion_visualization();
    local_struct_scratch_.key.tokens.reserve(64);
  }

  absl::Status EnsureCostAnalyzed(const HloInstruction* instr) {
    const int32_t lid = instr->local_id();
    {
      absl::ReaderMutexLock lock(cost_analysis_mutex_);
      if (lid >= 0 && static_cast<size_t>(lid) < cost_analyzed_vec_.size() &&
          cost_analyzed_vec_[static_cast<size_t>(lid)] == instr) {
        return absl::OkStatus();
      }
    }
    absl::WriterMutexLock lock(cost_analysis_mutex_);
    if (lid >= 0 && static_cast<size_t>(lid) < cost_analyzed_vec_.size() &&
        cost_analyzed_vec_[static_cast<size_t>(lid)] == instr) {
      return absl::OkStatus();
    }
    ABSL_RETURN_IF_ERROR(cost_analysis_->RevisitInstruction(instr));
    if (lid >= 0) {
      const size_t idx = static_cast<size_t>(lid);
      if (idx >= cost_analyzed_vec_.size()) {
        cost_analyzed_vec_.resize(idx + 1, nullptr);
      }
      cost_analyzed_vec_[idx] = instr;
    }
    return absl::OkStatus();
  }

  absl::Status ComputeAndSetPriorities(
      absl::Span<HloInstruction* const> instructions) {
    ABSL_RETURN_IF_ERROR(ComputePrioritiesInto(instructions, priorities_buf_));

    // Bulk Floyd heapify on initial queue population (O(N) vs O(N log N)).
    if (producer_priority_queue_.empty() && instructions.size() > 16) {
      for (size_t i = 0; i < instructions.size(); ++i) {
        HloInstruction* instruction = instructions[i];
        const Priority priority = priorities_buf_[i];
        if (priority < absl::ZeroDuration()) {
          if (dump_fusion_visualization_ &&
              priority != -absl::InfiniteDuration()) {
            RegisterFusionState(
                *computation_,
                absl::StrCat("Rejected |", instruction->name(),
                             "|: Negative benefit (",
                             absl::FormatDuration(priority), ")"),
                *instruction);
          }
          continue;
        }
        producer_priority_queue_.BulkAppend(instruction, priority);
      }
      producer_priority_queue_.BuildHeap();
      return absl::OkStatus();
    }

    for (size_t i = 0; i < instructions.size(); ++i) {
      HloInstruction* instruction = instructions[i];
      const Priority priority = priorities_buf_[i];

      // If the priority is negative, it's not helpful to perform fusion on this
      // instruction.
      if (priority < absl::ZeroDuration()) {
        producer_priority_queue_.Remove(instruction, instruction->local_id());
        if (dump_fusion_visualization_ &&
            priority != -absl::InfiniteDuration()) {
          RegisterFusionState(*computation_,
                              absl::StrCat("Rejected |", instruction->name(),
                                           "|: Negative benefit (",
                                           absl::FormatDuration(priority), ")"),
                              *instruction);
        }
        continue;
      }

      producer_priority_queue_.InsertOrUpdate(instruction, priority);
    }
    return absl::OkStatus();
  }

  absl::Status ComputePrioritiesInto(
      absl::Span<HloInstruction* const> instructions,
      std::vector<Priority>& priorities) {
    priorities.clear();
    if (instructions.empty()) {
      return absl::OkStatus();
    }
    const size_t num_threads =
        thread_pool_ == nullptr
            ? 0
            : static_cast<size_t>(std::max(0, thread_pool_->NumThreads()));
    // Fast-path small batches (the common case during incremental
    // `UpdatePriorities()`) and single-threaded runs inline on the calling
    // thread. Phase 1 resolves all native and cached-Triton producers
    // synchronously using lock-free per-queue L1 caches (zero mutexes, zero
    // `tsl::Future` allocations); Phase 2 runs only the rare deferred async
    // producers (e.g. uncached Triton tiling searches) concurrently via
    // `tiling_search_executor_`.
    constexpr size_t kMinBatchForParallel = 64;
    if (instructions.size() <= kMinBatchForParallel || num_threads <= 1) {
      priorities.resize(instructions.size());
      absl::InlinedVector<std::pair<size_t, HloInstruction*>, 8> deferred;
      for (size_t i = 0; i < instructions.size(); ++i) {
        ABSL_ASSIGN_OR_RETURN(
            std::optional<Priority> fast_priority,
            TryCalculateProducerPriorityFast(instructions[i], l1_cache_,
                                             /*is_parallel_worker=*/false));
        if (fast_priority.has_value()) {
          priorities[i] = *fast_priority;
        } else {
          deferred.emplace_back(i, instructions[i]);
        }
      }
      if (deferred.empty()) {
        return absl::OkStatus();
      }
      if (deferred.size() == 1 || tiling_search_executor_ == nullptr) {
        for (const auto& [idx, instruction] : deferred) {
          ABSL_ASSIGN_OR_RETURN(
              priorities[idx],
              CalculateProducerPriorityAsync(instruction,
                                             tiling_search_executor_)
                  .Await());
        }
        return absl::OkStatus();
      }
      absl::InlinedVector<std::pair<size_t, tsl::Future<Priority>>, 8> futures;
      futures.reserve(deferred.size());
      for (const auto& [idx, instruction] : deferred) {
        futures.emplace_back(idx, CalculateProducerPriorityAsync(
                                      instruction, tiling_search_executor_));
      }
      // Always await every in-flight future before returning any error so no
      // async callback can outlive `this` (`PriorityFusionQueue`).
      absl::Status first_error;
      for (auto& [idx, future] : futures) {
        absl::StatusOr<Priority> p = std::move(future).Await();
        if (p.ok()) {
          priorities[idx] = *p;
        } else if (first_error.ok()) {
          first_error = p.status();
        }
      }
      ABSL_RETURN_IF_ERROR(first_error);
      return absl::OkStatus();
    }

    // Dynamic work-stealing across `num_threads` workers with medium chunks so
    // heavy instructions (e.g. uncached Triton tiling searches) do not create
    // tail-latency stragglers while avoiding excessive dispatch overhead.
    // Each worker keeps its own stack-private `WorkerL1Cache` so repeated
    // layers/steps hit lock-free without contending on `structural_cache_`
    // mutexes. When `tiling_search_executor_ == nullptr` (no `MlirContextPool`),
    // workers only run `TryCalculateProducerPriorityFast` (which never touches
    // `mlir_context_`) and defer fallback items to run serially on the calling
    // thread after `counter.Wait()` so single-threaded `mlir_context_` is never
    // accessed concurrently.
    constexpr size_t kWorkStealChunkSize = 32;
    const size_t num_workers = std::min(
        num_threads, CeilOfRatio(instructions.size(), kWorkStealChunkSize));
    const bool allow_parallel_async = tiling_search_executor_ != nullptr;

    std::atomic<size_t> next_index{0};
    absl::BlockingCounter counter(instructions.size() + num_workers);
    std::vector<absl::StatusOr<Priority>> priorities_or_status(
        instructions.size());
    std::vector<WorkerL1Cache> worker_l1s(num_workers);
    std::vector<std::vector<size_t>> worker_deferred(
        allow_parallel_async ? 0 : num_workers);

    for (size_t worker = 0; worker < num_workers; ++worker) {
      thread_pool_->Schedule([this, instructions, &priorities_or_status,
                              &counter, &next_index, &worker_l1s,
                              &worker_deferred, allow_parallel_async, worker] {
        WorkerL1Cache& worker_l1 = worker_l1s[worker];
        while (true) {
          const size_t start = next_index.fetch_add(kWorkStealChunkSize,
                                                    std::memory_order_relaxed);
          if (start >= instructions.size()) {
            break;
          }
          const size_t end =
              std::min(instructions.size(), start + kWorkStealChunkSize);
          for (size_t i = start; i < end; ++i) {
            absl::StatusOr<std::optional<Priority>> fast_priority =
                TryCalculateProducerPriorityFast(instructions[i], worker_l1,
                                                 /*is_parallel_worker=*/true);
            if (!fast_priority.ok()) {
              priorities_or_status[i] = fast_priority.status();
              counter.DecrementCount();
              continue;
            }
            if (fast_priority->has_value()) {
              priorities_or_status[i] = **fast_priority;
              counter.DecrementCount();
              continue;
            }
            if (!allow_parallel_async) {
              worker_deferred[worker].push_back(i);
              counter.DecrementCount();
              continue;
            }
            CalculateProducerPriorityAsync(instructions[i],
                                           tiling_search_executor_)
                .OnReady([&priorities_or_status, &counter,
                          i](const absl::StatusOr<Priority>& priority) {
                  priorities_or_status[i] = priority;
                  counter.DecrementCount();
                });
          }
        }
        counter.DecrementCount();
      });
    }
    counter.Wait();

    if (!allow_parallel_async) {
      for (const std::vector<size_t>& deferred_indices : worker_deferred) {
        for (size_t idx : deferred_indices) {
          priorities_or_status[idx] =
              CalculateProducerPriorityAsync(instructions[idx],
                                             /*tiling_executor=*/nullptr)
                  .Await();
        }
      }
    }

    // Merge worker L1 caches into the queue's lock-free L1 cache so subsequent
    // incremental updates start warm.
    for (WorkerL1Cache& w : worker_l1s) {
      for (const auto& [k, v] : w.native_pair) {
        auto [it, inserted] = l1_cache_.native_pair.try_emplace(k, v);
        if (!inserted) {
          if (!it->second.has_can_fuse && v.has_can_fuse) {
            it->second.has_can_fuse = true;
            it->second.can_fuse_structural = v.can_fuse_structural;
            it->second.consumer_has_in_place = v.consumer_has_in_place;
          }
          if (!it->second.has_fused_time && v.has_fused_time) {
            it->second.has_fused_time = true;
            it->second.fused_time = v.fused_time;
          }
          if (!it->second.has_fused_emitter_kind && v.has_fused_emitter_kind) {
            it->second.has_fused_emitter_kind = true;
            it->second.fused_emitter_kind = v.fused_emitter_kind;
          }
        }
      }
      for (auto& [k, v] : w.triton_pair) {
        l1_cache_.triton_pair.try_emplace(k, std::move(v));
      }
      for (const auto& [k, v] : w.triton_supported) {
        l1_cache_.triton_supported.try_emplace(k, v);
      }
      for (const auto& [k, v] : w.has_in_place) {
        l1_cache_.has_in_place.try_emplace(k, v);
      }
    }

    priorities.resize(instructions.size());
    for (size_t i = 0; i < instructions.size(); ++i) {
      ABSL_ASSIGN_OR_RETURN(priorities[i], priorities_or_status[i]);
    }
    return absl::OkStatus();
  }

  // Gets the next pair of (producer, consumers) from the queue for fusion.
  // Returns true if there is the next producer to fuse, otherwise false. Stores
  // the producer and consumers in `current_producer_` and `current_consumers_`.
  bool DequeueNextProducer() {
    current_producer_ = nullptr;
    current_consumers_.clear();

    while (!producer_priority_queue_.empty() && current_consumers_.empty()) {
      current_producer_ = producer_priority_queue_.PopMax();

      const auto& users = current_producer_->users();
      current_consumers_.assign(users.begin(), users.end());
      auto preferred_consumer = GetPreferredConsumer(current_producer_);
      if (preferred_consumer) {
        current_consumers_.assign(1, *preferred_consumer);
      }

      if (IsFusibleBitcast(*current_producer_)) {
        // We don't check if bitcasts can be fused with all consumers, so we
        // have to do it here.
        llvm::erase_if(current_consumers_, [&](HloInstruction* consumer) {
          return !AwaitFusionDecision(CanFuseCachedAsync(
              current_producer_, consumer, tiling_search_executor_));
        });
      }
    }

    return !current_consumers_.empty();
  }

  std::optional<HloInstruction*> GetPreferredConsumer(
      HloInstruction* producer) {
    if (!triton_multi_output_fusion_enabled_) {
      return std::nullopt;
    }
    absl::MutexLock lock(preferred_consumer_mutex_);
    auto it = preferred_consumer_.find(producer);
    if (it == preferred_consumer_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  void RegisterLocalStructInfo(const HloInstruction* instr,
                               std::optional<bool> known_generic_triton =
                                   std::nullopt,
                               bool* out_used_fallback = nullptr) {
    const int32_t lid = instr->local_id();
    if (lid < 0) {
      if (out_used_fallback != nullptr) {
        *out_used_fallback = true;
      }
      return;
    }
    const bool is_generic_triton =
        known_generic_triton.has_value()
            ? *known_generic_triton
            : (instr->opcode() == HloOpcode::kFusion &&
               instr->fusion_kind() == HloInstruction::FusionKind::kCustom &&
               IsGenericTritonFusion(*instr));
    absl::InlinedVector<int32_t, 8> canon_order;
    EncodeInstructionLocalStructure(instr, local_struct_scratch_, canon_order,
                                    out_used_fallback);
    int64_t interned_id = -1;
    if (auto l1_it = l1_cache_.interned_local_ids.find(
            local_struct_scratch_.key);
        l1_it != l1_cache_.interned_local_ids.end()) {
      interned_id = l1_it->second;
    } else {
      {
        absl::ReaderMutexLock lock(structural_cache_.interned_local_ids_mutex);
        const auto& cache = structural_cache_.interned_local_ids;
        auto it = cache.find(local_struct_scratch_.key);
        if (it != cache.end()) {
          interned_id = it->second;
        }
      }
      if (interned_id < 0) {
        absl::WriterMutexLock lock(structural_cache_.interned_local_ids_mutex);
        auto [it, inserted] = structural_cache_.interned_local_ids.try_emplace(
            local_struct_scratch_.key, structural_cache_.next_local_id);
        if (inserted) {
          ++structural_cache_.next_local_id;
        }
        interned_id = it->second;
      }
      l1_cache_.interned_local_ids.emplace(local_struct_scratch_.key,
                                           interned_id);
    }
    const size_t idx = static_cast<size_t>(lid);
    if (idx >= local_struct_info_vec_.size()) {
      local_struct_info_vec_.resize(idx + 1);
    }
    cache_dirty_.EnsureSize(idx + 1);
    local_struct_info_vec_[idx] = LocalStructSlot{
        instr,
        LocalStructInfo{interned_id, is_generic_triton,
                        std::move(canon_order)}};
  }

  // O(1) merge-transition cached registration for a newly formed or merged
  // fusion instruction. On hits (repeated layers/steps), assigns
  // `local_struct_info_vec_[fusion->local_id()]` directly by mapping the cached
  // canonical parameter slots against `fusion->operands()` — zero DFS walks,
  // zero `LocalStructKey` hashing, zero Triton backend_config JSON serialization.
  void RegisterFusedLocalStructInfo(const HloInstruction* fusion,
                                    bool is_triton_fusion,
                                    bool creates_multi_output_fusion) {
    const bool eligible =
        merge_ctx_.valid && !creates_multi_output_fusion &&
        fusion->local_id() >= 0 && fusion->control_predecessors().empty() &&
        fusion->control_successors().empty() && !fusion->has_result_accuracy();
    if (ABSL_PREDICT_FALSE(!eligible)) {
      merge_ctx_.valid = false;
      RegisterLocalStructInfo(fusion, /*known_generic_triton=*/is_triton_fusion);
      return;
    }

    const MergeTransitionValue* hit = nullptr;
    auto l1_it = l1_cache_.merge_transitions.find(merge_ctx_.key);
    if (l1_it != l1_cache_.merge_transitions.end()) {
      hit = &l1_it->second;
    } else {
      std::optional<MergeTransitionValue> l2_val;
      {
        absl::ReaderMutexLock lock(structural_cache_.merge_transitions_mutex);
        const auto& cache = structural_cache_.merge_transitions;
        auto l2_it = cache.find(merge_ctx_.key);
        if (l2_it != cache.end()) {
          l2_val = l2_it->second;
        }
      }
      if (l2_val.has_value()) {
        hit = &l1_cache_.merge_transitions
                   .emplace(merge_ctx_.key, std::move(*l2_val))
                   .first->second;
      }
    }

    const auto fusion_ops = fusion->operands();
    const size_t k = fusion_ops.size();

    if (hit != nullptr &&
        hit->canonical_to_pre_op.size() == k &&
        k <= AliasingSignature::kMaxFastOperands &&
        (!is_triton_fusion ||
         (hit->triton_blp.has_value() && merge_ctx_.triton_blp != nullptr &&
          BlockLevelParametersEqual(*hit->triton_blp,
                                    *merge_ctx_.triton_blp)))) {
      absl::InlinedVector<int32_t, 8> new_canon_order;
      new_canon_order.reserve(k);
      uint32_t used_mask = 0;
      bool mapping_ok = true;
      for (size_t c = 0; c < k; ++c) {
        const uint8_t pre_idx = hit->canonical_to_pre_op[c];
        if (ABSL_PREDICT_FALSE(pre_idx >= merge_ctx_.pre_ops_count)) {
          mapping_ok = false;
          break;
        }
        const HloInstruction* expected = merge_ctx_.pre_ops[pre_idx];
        int32_t found_j = -1;
        for (size_t j = 0; j < k; ++j) {
          if (fusion_ops[j] == expected) {
            found_j = static_cast<int32_t>(j);
            break;
          }
        }
        if (ABSL_PREDICT_FALSE(found_j < 0 ||
                               (used_mask & (uint32_t{1} << found_j)) != 0)) {
          mapping_ok = false;
          break;
        }
        used_mask |= (uint32_t{1} << found_j);
        new_canon_order.push_back(found_j);
      }
      if (ABSL_PREDICT_TRUE(mapping_ok)) {
        const size_t idx = static_cast<size_t>(fusion->local_id());
        if (idx >= local_struct_info_vec_.size()) {
          local_struct_info_vec_.resize(idx + 1);
        }
        cache_dirty_.EnsureSize(idx + 1);
        local_struct_info_vec_[idx] = LocalStructSlot{
            fusion, LocalStructInfo{hit->result_local_id,
                                    hit->is_generic_triton,
                                    std::move(new_canon_order)}};
        merge_ctx_.valid = false;
        return;
      }
    }

    // Cache miss (or edge-case mismatch): run full registration and record the
    // transition for subsequent layers/steps.
    bool used_fallback = false;
    RegisterLocalStructInfo(fusion, /*known_generic_triton=*/is_triton_fusion,
                            &used_fallback);
    if (!used_fallback && hit == nullptr &&
        k <= AliasingSignature::kMaxFastOperands) {
      const LocalStructInfo* res = FindLocalStructInfo(fusion);
      if (res != nullptr && res->canonical_operand_order.size() == k) {
        // Verify all `fusion_ops` are pairwise distinct pointers so the
        // canonical-slot -> pre-op-slot mapping is a unique bijection on hits.
        bool all_distinct = true;
        for (size_t i = 1; i < k && all_distinct; ++i) {
          for (size_t j = 0; j < i; ++j) {
            if (fusion_ops[i] == fusion_ops[j]) {
              all_distinct = false;
              break;
            }
          }
        }
        if (all_distinct) {
          absl::InlinedVector<uint8_t, 8> canon_to_pre;
          canon_to_pre.reserve(k);
          bool all_mapped = true;
          for (size_t c = 0; c < k; ++c) {
            const HloInstruction* op =
                fusion_ops[res->canonical_operand_order[c]];
            int found_pre = -1;
            for (size_t r = 0; r < merge_ctx_.pre_ops_count; ++r) {
              if (merge_ctx_.pre_ops[r] == op) {
                found_pre = static_cast<int>(r);
                break;
              }
            }
            if (found_pre < 0) {
              all_mapped = false;
              break;
            }
            canon_to_pre.push_back(static_cast<uint8_t>(found_pre));
          }
          if (all_mapped) {
            MergeTransitionValue val;
            val.result_local_id = res->local_id;
            val.is_generic_triton = res->is_generic_triton;
            val.canonical_to_pre_op = std::move(canon_to_pre);
            if (is_triton_fusion && merge_ctx_.triton_blp != nullptr) {
              val.triton_blp = *merge_ctx_.triton_blp;
            }
            auto [it, inserted] = l1_cache_.merge_transitions.try_emplace(
                merge_ctx_.key, std::move(val));
            if (inserted) {
              absl::WriterMutexLock lock(
                  structural_cache_.merge_transitions_mutex);
              structural_cache_.merge_transitions.try_emplace(merge_ctx_.key,
                                                              it->second);
            }
          }
        }
      }
    }
    merge_ctx_.valid = false;
  }

  void InitializeLocalStructInfos(
      absl::Span<HloInstruction* const> instructions) {
    int32_t max_lid = 0;
    for (const HloInstruction* instr : instructions) {
      max_lid = std::max(max_lid, instr->local_id());
    }
    const size_t vec_size = static_cast<size_t>(max_lid) + 1;
    local_struct_info_vec_.assign(vec_size, LocalStructSlot{});
    instr_runtime_vec_.assign(vec_size, InstrRuntimeSlot{});
    to_update_stamp_.assign(vec_size, 0);
    cache_dirty_.EnsureSize(vec_size);
    producer_priority_queue_.Reserve(vec_size);
    for (const HloInstruction* instr : instructions) {
      if (instr->opcode() == HloOpcode::kConstant) {
        continue;
      }
      if (instr->opcode() == HloOpcode::kFusion &&
          instr->fusion_kind() == HloInstruction::FusionKind::kCustom) {
        const bool is_generic = IsGenericTritonFusion(*instr);
        if (!is_generic) {
          // Cache `is_generic_triton = false` so `IsFusibleCached` /
          // `IsGenericTritonCached` never re-parse backend_config for GEMM /
          // cuDNN / ragged-dot custom fusions.
          const int32_t lid = instr->local_id();
          if (lid >= 0) {
            local_struct_info_vec_[static_cast<size_t>(lid)] = LocalStructSlot{
                instr, LocalStructInfo{/*local_id=*/-1,
                                       /*is_generic_triton=*/false, {}}};
          }
          continue;
        }
        if (instr->IsFusible()) {
          RegisterLocalStructInfo(instr, /*known_generic_triton=*/true);
        }
        continue;
      }
      if (!IsFusible(*instr)) {
        continue;
      }
      RegisterLocalStructInfo(instr, /*known_generic_triton=*/false);
    }
  }

  void SeedTritonRuntimeData(const HloInstruction* fusion,
                             const EstimateRunTimeData& runtime_data) {
    SetInstrRuntime(fusion, runtime_data);
    if (auto exact_key = MakeExactInstructionKey(fusion);
        exact_key.has_value()) {
      auto [l1_it, l1_inserted] =
          l1_cache_.instruction_runtime.try_emplace(*exact_key, runtime_data);
      if (!l1_inserted) {
        return;
      }
      {
        absl::ReaderMutexLock lock(
            structural_cache_.exact_instruction_runtime_cache_mutex);
        if (structural_cache_.exact_instruction_runtime_cache.contains(
                *exact_key)) {
          return;
        }
      }
      absl::WriterMutexLock lock(
          structural_cache_.exact_instruction_runtime_cache_mutex);
      structural_cache_.exact_instruction_runtime_cache.try_emplace(
          *exact_key, runtime_data);
    }
  }

  HloInstruction::FusionKind GetFusedFusionKind(
      const HloInstruction* producer, const HloInstruction* consumer) {
    const bool is_triton =
        IsGenericTritonCached(producer) || IsGenericTritonCached(consumer);
    auto exact_key =
        MakeExactFusionKey(producer, consumer, /*allow_mof=*/false, is_triton);
    if (!is_triton && exact_key.has_value()) {
      auto l1_it = l1_cache_.native_pair.find(*exact_key);
      if (l1_it != l1_cache_.native_pair.end() &&
          l1_it->second.has_fused_emitter_kind) {
        return EmitterKindToFusionKind(l1_it->second.fused_emitter_kind);
      }
      HloFusionAnalysis::EmitterFusionKind kind =
          GetFusedEmitterFusionKind(*producer, *consumer, &*exact_key);
      L1NativePairEntry& entry = l1_cache_.native_pair[*exact_key];
      entry.has_fused_emitter_kind = true;
      entry.fused_emitter_kind = kind;
      return EmitterKindToFusionKind(kind);
    }
    return EmitterKindToFusionKind(GetFusedEmitterFusionKind(
        *producer, *consumer, exact_key ? &*exact_key : nullptr));
  }

  HloInstruction::FusionKind GetConstantFusedFusionKind(
      const HloInstruction* user) {
    if (user->opcode() == HloOpcode::kFusion &&
        user->fusion_kind() != HloInstruction::FusionKind::kCustom) {
      return user->fusion_kind();
    }
    auto exact_key = MakeExactInstructionKey(user);
    if (exact_key.has_value()) {
      auto l1_it = l1_cache_.emitter_kind.find(*exact_key);
      if (l1_it != l1_cache_.emitter_kind.end()) {
        return EmitterKindToFusionKind(l1_it->second);
      }
      HloFusionAnalysis::EmitterFusionKind kind = GetEmitterFusionKind(*user);
      l1_cache_.emitter_kind.emplace(*exact_key, kind);
      return EmitterKindToFusionKind(kind);
    }
    return EmitterKindToFusionKind(GetEmitterFusionKind(*user));
  }

  bool IsGenericTritonCached(const HloInstruction* instr) const {
    if (instr->opcode() != HloOpcode::kFusion ||
        instr->fusion_kind() != HloInstruction::FusionKind::kCustom) {
      return false;
    }
    const int32_t lid = instr->local_id();
    if (lid >= 0 &&
        static_cast<size_t>(lid) < local_struct_info_vec_.size()) {
      const LocalStructSlot& slot =
          local_struct_info_vec_[static_cast<size_t>(lid)];
      if (slot.instr == instr) {
        return slot.info.is_generic_triton;
      }
    }
    return IsGenericTritonFusion(*instr);
  }

  bool IsFusibleCached(const HloInstruction& instr) const {
    if (instr.opcode() == HloOpcode::kFusion) {
      return instr.IsFusible() &&
             (instr.fusion_kind() != HloInstruction::FusionKind::kCustom ||
              IsGenericTritonCached(&instr));
    }
    return IsFusible(instr);
  }

  absl::Status UpdatePerformanceModelCache(HloInstruction* producer) {
    if (!IsFusibleCached(*producer)) {
      return absl::OkStatus();
    }

    if (FindInstrRuntime(producer) != nullptr) {
      return absl::OkStatus();
    }

    // Deduplicate standalone cost model evaluations (both Triton and native
    // emitters) across structurally identical instructions with identical
    // operand-aliasing patterns (and `IsUnfusedBadTranspose` bit for unfused
    // `kTranspose`, so unfused transposes also hit the cache).
    std::optional<ExactInstructionKey> exact_key =
        MakeExactInstructionKey(producer);
    if (exact_key.has_value()) {
      if (auto l1_it = l1_cache_.instruction_runtime.find(*exact_key);
          l1_it != l1_cache_.instruction_runtime.end()) {
        SetInstrRuntime(producer, l1_it->second);
        return absl::OkStatus();
      }
      std::optional<EstimateRunTimeData> cached;
      {
        absl::ReaderMutexLock lock(
            structural_cache_.exact_instruction_runtime_cache_mutex);
        const auto& cache = structural_cache_.exact_instruction_runtime_cache;
        auto it = cache.find(*exact_key);
        if (it != cache.end()) {
          cached = it->second;
        }
      }
      if (cached.has_value()) {
        l1_cache_.instruction_runtime.emplace(*exact_key, *cached);
        SetInstrRuntime(producer, *cached);
        return absl::OkStatus();
      }
    }

    const bool is_triton = IsGenericTritonCached(producer);
    if (!is_triton) {
      ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(producer));
    }
    cache_dirty_.MarkRelaxed(producer, kDirtyPerfModel | kDirtyFusionAnalysis);
    EstimateRunTimeData result = EstimateRunTimeData::Zero();
    {
      absl::ReaderMutexLock lock(cost_analysis_mutex_);
      ABSL_ASSIGN_OR_RETURN(
          result, combined_gpu_performance_model_.EstimateRunTimeForInstruction(
                      producer, cost_analysis_.get()));
    }
    SetInstrRuntime(producer, result);
    if (exact_key.has_value()) {
      l1_cache_.instruction_runtime.emplace(*exact_key, result);
      absl::WriterMutexLock lock(
          structural_cache_.exact_instruction_runtime_cache_mutex);
      structural_cache_.exact_instruction_runtime_cache.try_emplace(*exact_key,
                                                                    result);
    }
    return absl::OkStatus();
  }

  // Update priorities of all affected ops.
  absl::Status UpdatePriorities() {
    // Lazily update standalone runtime estimates for newly created/modified
    // fusions. HLO cost analysis (`cost_analysis_`) is populated on-demand via
    // `EnsureCostAnalyzed` only on structural cache misses, avoiding redundant
    // post-order and utilization traversals across identical unrolled layers.
    if (updated_fusions_list_.size() == 1) {
      ABSL_RETURN_IF_ERROR(
          UpdatePerformanceModelCache(updated_fusions_list_[0]));
    } else if (updated_fusions_list_.size() > 1) {
      absl::c_sort(updated_fusions_list_, HloPtrComparator{});
      for (HloInstruction* instruction : updated_fusions_list_) {
        ABSL_RETURN_IF_ERROR(UpdatePerformanceModelCache(instruction));
      }
    }

    if (!to_update_list_.empty()) {
      ABSL_RETURN_IF_ERROR(ComputeAndSetPriorities(to_update_list_));
    }

    to_update_list_.clear();
    if (++cur_update_stamp_ == 0) {
      to_update_stamp_.assign(to_update_stamp_.size(), 0);
      cur_update_stamp_ = 1;
    }
    updated_fusions_list_.clear();
    operands_to_new_consumers_.clear();
    operands_to_removed_consumers_runtimes_.clear();
    return absl::OkStatus();
  }

  // Prepares `producer` and `consumer` to be fused, captures the pre-fusion
  // merge-transition context (reusing `pair_aliasing` for native `fusion_kind`
  // lookup in a single pass), removes non-fusion `consumer` from the priority
  // queue while its `local_id()` is still valid, and returns the fusion kind.
  HloInstruction::FusionKind PreFusionAndGetKind(
      HloInstruction* producer, HloInstruction* consumer,
      bool use_multi_output_fusion, bool is_triton_fusion,
      const BlockLevelParameters* triton_blp) {
    // Clear per-instruction runtime and cost-analysis slots while `consumer`'s
    // `local_id()` is still valid (before `FuseWithKind` / `ReplaceInstruction`
    // can reset it to -1).
    ClearInstrRuntime(consumer);
    InvalidateCostAnalysis(consumer);
    if (consumer->opcode() != HloOpcode::kFusion) {
      // `FuseWithKind` will replace and remove `consumer` (setting its
      // `local_id()` to -1), so unlink it from the `local_id`-indexed priority
      // queue and update list now.
      producer_priority_queue_.Remove(consumer);
      RemoveFromUpdatePriority(consumer, consumer->local_id());
    }
    if (dump_fusion_visualization_) {
      RegisterFusionState(
          *computation_,
          absl::StrCat("About to fuse |", producer->name(), "| into |",
                       consumer->name(), "| inside PriorityFusion"),
          *consumer, producer);
    }

    merge_ctx_.valid = false;
    const LocalStructInfo* prod_info = FindLocalStructInfo(producer);
    const LocalStructInfo* cons_info = FindLocalStructInfo(consumer);
    const size_t total_ops =
        producer->operand_count() + consumer->operand_count();
    const bool can_record_merge =
        !use_multi_output_fusion && prod_info != nullptr &&
        cons_info != nullptr &&
        producer->control_predecessors().empty() &&
        producer->control_successors().empty() &&
        consumer->control_predecessors().empty() &&
        consumer->control_successors().empty() &&
        !producer->shape().IsTuple() &&
        total_ops <= AliasingSignature::kMaxFastOperands &&
        (!is_triton_fusion || triton_blp != nullptr);

    HloInstruction::FusionKind fusion_kind = HloInstruction::FusionKind::kCustom;
    if (can_record_merge) {
      AliasingSignature pair_aliasing = ComputePairOperandAliasingSignature(
          producer, prod_info->canonical_operand_order, consumer,
          cons_info->canonical_operand_order, merge_ctx_.pre_ops);
      if (!is_triton_fusion) {
        const bool key_is_triton =
            prod_info->is_generic_triton || cons_info->is_generic_triton;
        const uint8_t flags = static_cast<uint8_t>(
            (key_is_triton ? 2 : 0) |
            (IsUnfusedBadTranspose(producer) ? 4 : 0) |
            (IsUnfusedBadTranspose(consumer) ? 8 : 0));
        ExactFusionKey exact_key{prod_info->local_id, cons_info->local_id,
                                 pair_aliasing, flags};
        if (!key_is_triton) {
          auto l1_it = l1_cache_.native_pair.find(exact_key);
          if (l1_it != l1_cache_.native_pair.end() &&
              l1_it->second.has_fused_emitter_kind) {
            fusion_kind =
                EmitterKindToFusionKind(l1_it->second.fused_emitter_kind);
          } else {
            HloFusionAnalysis::EmitterFusionKind kind =
                GetFusedEmitterFusionKind(*producer, *consumer, &exact_key);
            L1NativePairEntry& entry = l1_cache_.native_pair[exact_key];
            entry.has_fused_emitter_kind = true;
            entry.fused_emitter_kind = kind;
            fusion_kind = EmitterKindToFusionKind(kind);
          }
        } else {
          fusion_kind = EmitterKindToFusionKind(
              GetFusedEmitterFusionKind(*producer, *consumer, &exact_key));
        }
      }
      merge_ctx_.key = MergeTransitionKey{
          prod_info->local_id, cons_info->local_id, std::move(pair_aliasing),
          static_cast<uint8_t>(fusion_kind), is_triton_fusion};
      merge_ctx_.pre_ops_count = total_ops;
      merge_ctx_.triton_blp = triton_blp;
      merge_ctx_.valid = true;
      return fusion_kind;
    }

    if (!is_triton_fusion) {
      fusion_kind = GetFusedFusionKind(producer, consumer);
    }
    return fusion_kind;
  }

  // Invalidates all cached values related to `instruction`. `pre_fusion_lid`
  // and `pre_fusion_uid` are captured before `FuseWithKind` / removal so
  // `local_id`-indexed tables and dirty flags remain accurate even after
  // `ReplaceInstruction` resets `instruction->local_id()` to -1.
  void InvalidateCaches(HloInstruction* instruction, int32_t pre_fusion_lid,
                        int64_t pre_fusion_uid) {
    ClearInstrRuntime(instruction, pre_fusion_lid);
    InvalidateCostAnalysis(instruction, pre_fusion_lid);
    if (!can_fuse_cache_.empty()) {
      can_fuse_cache_.erase(instruction);
      for (const HloInstruction* operand : instruction->operands()) {
        auto it = can_fuse_cache_.find(operand);
        if (it != can_fuse_cache_.end()) {
          it->second.erase(instruction);
        }
      }
    }
    if (!local_consumer_fused_times_.empty()) {
      local_consumer_fused_times_.erase(instruction);
      for (const HloInstruction* operand : instruction->operands()) {
        if (operand->opcode() == HloOpcode::kGetTupleElement) {
          operand = operand->operand(0);
        }
        auto it = local_consumer_fused_times_.find(operand);
        if (it != local_consumer_fused_times_.end()) {
          it->second.erase(instruction);
        }
      }
    }

    const uint8_t dirty = cache_dirty_.TakeFlags(pre_fusion_lid);
    if (ABSL_PREDICT_FALSE((dirty & kDirtyPerfModel) != 0)) {
      combined_gpu_performance_model_.Invalidate(*instruction);
    }
    if (ABSL_PREDICT_FALSE((dirty & kDirtyFusionInfo) != 0)) {
      fusion_info_cache_.Invalidate(instruction);
    }
    if (ABSL_PREDICT_FALSE(pre_fusion_uid >= 0 &&
                           (dirty & kDirtyFusionAnalysis) != 0)) {
      fusion_analysis_cache_.Invalidate(pre_fusion_uid);
    }
  }

  struct CachedConsumerRuntime {
    absl::Duration fused_time = absl::ZeroDuration();
    absl::Duration consumer_exec_time = absl::ZeroDuration();
  };

  void UpdateRuntimes(
      GpuPerformanceModel::RunTimes& runtimes, const HloInstruction* consumer,
      const absl::flat_hash_map<const HloInstruction*, CachedConsumerRuntime>&
          original_consumers) {
    auto it = original_consumers.find(consumer);
    if (it != original_consumers.end()) {
      runtimes.time_fused += it->second.fused_time;
      runtimes.time_unfused += it->second.consumer_exec_time;
    }
  }

  // Prepare for incremental updates
  void ComputeRuntimesOfRemovedConsumers() {
    if (operands_to_new_consumers_.empty()) {
      return;
    }
    for (const auto& pair : operands_to_new_consumers_) {
      auto operand = pair.first;
      // Checks if this producer's priority was calculated before. If so, we can
      // do incremental update here.
      if (!producer_priority_queue_.Contains(operand)) {
        continue;
      }
      // Get all of this producer's original consumers from our lock-free
      // high-fan-out consumer table. Bitcast/constant and low-fan-out ops do
      // not use incremental updates.
      auto orig_it = local_consumer_fused_times_.find(operand);
      if (orig_it == local_consumer_fused_times_.end() ||
          orig_it->second.empty()) {
        continue;
      }
      auto& original_consumers = orig_it->second;
      GpuPerformanceModel::RunTimes runtimes;
      for (auto consumer : current_consumers()) {
        UpdateRuntimes(runtimes, consumer, original_consumers);
        original_consumers.erase(consumer);
      }
      UpdateRuntimes(runtimes, current_producer(), original_consumers);
      const EstimateRunTimeData* operand_rt = FindInstrRuntime(operand);
      if (operand_rt != nullptr) {
        runtimes.time_unfused +=
            operand_rt->exec_time + GpuPerformanceModel::kKernelLaunchOverhead;
      } else {
        auto operand_cache_result =
            combined_gpu_performance_model_.GetCache().Get(*operand);
        if (!operand_cache_result.has_value()) {
          local_consumer_fused_times_.erase(orig_it);
          continue;
        }
        runtimes.time_unfused += operand_cache_result->exec_time +
                                 GpuPerformanceModel::kKernelLaunchOverhead;
      }
      operands_to_removed_consumers_runtimes_.emplace(operand, runtimes);
    }
  }

  // Updates data for the new fusion instruction and its users and operands.
  // Both `original_producer` and `original_consumer` could have been removed
  // already from the computation, waiting for deletion. We can still
  // dereference them though.
  void OnFusingInstruction(HloInstruction* fusion,
                           HloInstruction* original_producer,
                           HloInstruction* original_consumer,
                           int32_t original_consumer_pre_fusion_lid,
                           bool is_triton_fusion) {
    bool creates_multi_output_fusion = false;
    if (triton_multi_output_fusion_enabled_) {
      absl::MutexLock lock(preferred_consumer_mutex_);
      creates_multi_output_fusion =
          preferred_consumer_.contains(original_producer);
    }
    RegisterFusedLocalStructInfo(fusion, is_triton_fusion,
                                 creates_multi_output_fusion);
    ClearInstrRuntime(fusion);
    InvalidateCostAnalysis(fusion);

    if (fusion_process_dump_) {
      auto* fusion_step =
          fusion_process_dump_->add_fusion_steps()->mutable_fusion();

      // Explicit std::string is needed for OSS proto implementation.
      fusion_step->set_fusion_name(fusion->name());
      fusion_step->set_producer_name(original_producer->name());
      fusion_step->set_consumer_name(original_consumer->name());
    }

    if (dump_fusion_visualization_) {
      RegisterFusionState(
          *computation_,
          absl::StrCat("Fused |", original_producer->name(), "| into |",
                       fusion->name(), "| inside PriorityFusion"),
          *fusion);
    }

    if (fusion == original_consumer) {
      if (triton_multi_output_fusion_enabled_) {
        // We need to check again whether we can use `original_consumer` as a
        // producer for a ProducerConsumer multi-output fusion.
        absl::MutexLock lock(preferred_consumer_mutex_);
        preferred_consumer_.erase(original_consumer);
      }
    } else {
      // The original consumer was replaced with the fusion, but its pointer
      // can still be referenced somewhere, for example, in `to_update_list_`.
      // Priority recomputation is called before DCE. Remove all references to
      // the original consumer here.
      if (reachability_ != nullptr) {
        reachability_->OnInstructionReplaced(/*previous=*/original_consumer,
                                             /*now=*/fusion);
      }
      RemoveInstruction(original_consumer, original_consumer_pre_fusion_lid);
    }
    if (creates_multi_output_fusion) {
      // After a multi-output fusion was created, we need to rebuild the
      // HloDfsReachability data structure.
      reachability_ = HloDfsReachability::Build(computation_);
    }

    // Collect the instructions whose priorities need to be updated.
    const bool skip_unfusible_operands =
        !dump_fusion_visualization_ && fusion_process_dump_ == nullptr;
    const bool track_incremental = !local_consumer_fused_times_.empty();
    for (HloInstruction* operand : fusion->operands()) {
      if (operand == original_producer ||
          HloPredicateIsOp<HloOpcode::kConstant, HloOpcode::kGetTupleElement>(
              operand)) {
        continue;
      }
      // Need to consider only instructions that are fusible, e.g., rng with
      // greater than one user is not fusible. When dumping is disabled, also
      // skip parameters / custom calls / non-generic custom fusions that
      // `IsFusibleCached` rejects immediately.
      if (skip_unfusible_operands ? !IsFusibleCached(*operand)
                                  : !operand->IsFusible()) {
        continue;
      }

      AddToUpdatePriority(operand);
      // Only track `operands_to_new_consumers_` for operands eligible for
      // incremental priority updates (already in `producer_priority_queue_`
      // with cached consumer runtimes).
      if (ABSL_PREDICT_FALSE(track_incremental) &&
          producer_priority_queue_.Contains(operand) &&
          local_consumer_fused_times_.contains(operand)) {
        auto& new_consumers = operands_to_new_consumers_[operand];
        if (!absl::c_linear_search(new_consumers, fusion)) {
          new_consumers.push_back(fusion);
        }
      }

      if (triton_multi_output_fusion_enabled_) {
        // We may need to reset `preferred_consumer_`, as we don't know yet
        // whether that fusion would still be valid.
        absl::MutexLock lock(preferred_consumer_mutex_);
        auto it = preferred_consumer_.find(operand);
        if (it != preferred_consumer_.end() &&
            it->second == original_consumer) {
          preferred_consumer_.erase(it);
        }
      }
    }
    // TODO(b/390559452): For multi-output fusion, we would also need to update
    // the priorities of the other consumers of `producer` with which we did not
    // fuse. For now, as we only allow multi-output fusion if there is just a
    // single fusible consumer, this is not needed.
    AddToUpdatePriority(fusion);
    AddUpdatedFusion(fusion);
  }

  // Removes data for the instruction.
  void RemoveInstruction(HloInstruction* instruction, int32_t known_lid = -1) {
    RemoveFromUpdatePriority(instruction, known_lid);
    if (!updated_fusions_list_.empty()) {
      if (auto it = absl::c_find(updated_fusions_list_, instruction);
          it != updated_fusions_list_.end()) {
        updated_fusions_list_.erase(it);
      }
    }
    ClearInstrRuntime(instruction, known_lid);
    InvalidateCostAnalysis(instruction, known_lid);
    const int32_t lid = known_lid >= 0 ? known_lid : instruction->local_id();
    if (lid >= 0 &&
        static_cast<size_t>(lid) < local_struct_info_vec_.size() &&
        local_struct_info_vec_[static_cast<size_t>(lid)].instr == instruction) {
      local_struct_info_vec_[static_cast<size_t>(lid)] = LocalStructSlot{};
    }

    producer_priority_queue_.Remove(instruction, known_lid);
    if (triton_multi_output_fusion_enabled_) {
      absl::MutexLock lock(preferred_consumer_mutex_);
      preferred_consumer_.erase(instruction);
    }
  }

  // Returns a list of `(consumer, TiledRunTimeData)` pairs for the current
  // producer. This is used to determine if a producer-consumer fusion is a
  // Triton fusion and to seed the newly formed fusion's standalone runtime
  // estimate without re-tiling it.
  absl::InlinedVector<std::pair<const HloInstruction*, TiledRunTimeData>, 2>
  GetCurrentTiledRunTimeDataMap(bool use_multi_output_fusion) {
    absl::InlinedVector<std::pair<const HloInstruction*, TiledRunTimeData>, 2>
        result;
    const HloInstruction* producer = current_producer();
    const bool producer_is_triton = IsGenericTritonCached(producer);
    const LocalStructInfo* prod_info = nullptr;
    bool prod_info_fetched = false;

    for (const HloInstruction* consumer : current_consumers()) {
      if (!triton_heroless_fusion_enabled_ && !producer_is_triton &&
          !IsGenericTritonCached(consumer)) {
        continue;
      }
      if (!prod_info_fetched) {
        prod_info = FindLocalStructInfo(producer);
        prod_info_fetched = true;
      }
      std::optional<ExactFusionKey> exact_key =
          MakeExactFusionKeyWithProdInfo(producer, prod_info, consumer,
                                         use_multi_output_fusion,
                                         /*is_triton=*/true);
      if (!use_multi_output_fusion && exact_key.has_value()) {
        auto l1_it = l1_cache_.triton_pair.find(*exact_key);
        if (l1_it != l1_cache_.triton_pair.end()) {
          if (l1_it->second.can_fuse && l1_it->second.tiled_data.has_value()) {
            result.emplace_back(consumer, *l1_it->second.tiled_data);
          }
          continue;
        }
      }
      TiledCacheKey key =
          exact_key.has_value()
              ? TiledCacheKey{/*is_exact=*/true, *exact_key, {}}
              : TiledCacheKey{
                    /*is_exact=*/false,
                    {},
                    FallbackTiledId{producer->unique_id(),
                                    consumer->unique_id(),
                                    use_multi_output_fusion}};

      std::optional<tsl::Future<TiledRunTimeDataOrError>> future;
      {
        absl::ReaderMutexLock lock(
            structural_cache_.tiled_run_time_data_cache_mutex);
        const auto& cache = structural_cache_.tiled_run_time_data_cache;
        auto tiled_rt_data_it = cache.find(key);
        if (tiled_rt_data_it != cache.end()) {
          future = tiled_rt_data_it->second;
        }
      }
      if (future.has_value()) {
        const absl::StatusOr<TiledRunTimeDataOrError>& status_or_data =
            future->Await();
        CHECK_OK(status_or_data);
        if (const auto* tiled_rt_data =
                std::get_if<TiledRunTimeData>(&*status_or_data)) {
          if (!use_multi_output_fusion && exact_key.has_value()) {
            l1_cache_.triton_pair.try_emplace(
                *exact_key,
                L1TritonPairEntry{/*can_fuse=*/true,
                                  tiled_rt_data->runtime_data.exec_time,
                                  *tiled_rt_data});
          }
          result.emplace_back(consumer, *tiled_rt_data);
        }
      }
    }

    return result;
  }

  HloInstruction* current_producer() { return current_producer_; }

  const std::vector<HloInstruction*>& current_consumers() {
    return current_consumers_;
  }

 private:
  // Threshold above which we maintain `local_consumer_fused_times_` for
  // incremental priority updates. Low-fan-out producers (<= 4 users, ~99% of
  // ops) are faster to re-sum directly from L1 cache with zero hash-map
  // allocations or invalidations.
  static constexpr int64_t kMinUsersForIncrementalUpdate = 5;

  void AddToUpdatePriority(HloInstruction* instr) {
    const int32_t lid = instr->local_id();
    if (ABSL_PREDICT_TRUE(lid >= 0)) {
      const size_t idx = static_cast<size_t>(lid);
      if (ABSL_PREDICT_FALSE(idx >= to_update_stamp_.size())) {
        to_update_stamp_.resize(idx + 1, 0);
      }
      if (to_update_stamp_[idx] == cur_update_stamp_) {
        return;
      }
      to_update_stamp_[idx] = cur_update_stamp_;
      to_update_list_.push_back(instr);
    } else if (!absl::c_linear_search(to_update_list_, instr)) {
      to_update_list_.push_back(instr);
    }
  }

  void RemoveFromUpdatePriority(HloInstruction* instr, int32_t known_lid = -1) {
    if (to_update_list_.empty()) {
      return;
    }
    const int32_t lid = known_lid >= 0 ? known_lid : instr->local_id();
    if (ABSL_PREDICT_TRUE(lid >= 0)) {
      const size_t idx = static_cast<size_t>(lid);
      if (idx < to_update_stamp_.size() &&
          to_update_stamp_[idx] == cur_update_stamp_) {
        to_update_stamp_[idx] = 0;
        if (auto it = absl::c_find(to_update_list_, instr);
            it != to_update_list_.end()) {
          to_update_list_.erase(it);
        }
      }
      return;
    }
    if (auto it = absl::c_find(to_update_list_, instr);
        it != to_update_list_.end()) {
      to_update_list_.erase(it);
    }
  }

  void AddUpdatedFusion(HloInstruction* fusion) {
    if (!absl::c_linear_search(updated_fusions_list_, fusion)) {
      updated_fusions_list_.push_back(fusion);
    }
  }

  const EstimateRunTimeData* FindInstrRuntime(
      const HloInstruction* instr) const {
    const int32_t lid = instr->local_id();
    if (lid >= 0 && static_cast<size_t>(lid) < instr_runtime_vec_.size()) {
      const InstrRuntimeSlot& slot =
          instr_runtime_vec_[static_cast<size_t>(lid)];
      if (slot.instr == instr) {
        return &slot.data;
      }
    }
    return nullptr;
  }

  void SetInstrRuntime(const HloInstruction* instr,
                       const EstimateRunTimeData& data) {
    const int32_t lid = instr->local_id();
    if (lid >= 0) {
      const size_t idx = static_cast<size_t>(lid);
      if (idx >= instr_runtime_vec_.size()) {
        instr_runtime_vec_.resize(idx + 1);
      }
      instr_runtime_vec_[idx] = InstrRuntimeSlot{instr, data};
    } else {
      cache_dirty_.MarkRelaxed(instr, kDirtyPerfModel);
      combined_gpu_performance_model_.GetCache().Set(*instr, data);
    }
  }

  void ClearInstrRuntime(const HloInstruction* instr, int32_t known_lid = -1) {
    const int32_t lid = known_lid >= 0 ? known_lid : instr->local_id();
    if (lid >= 0 && static_cast<size_t>(lid) < instr_runtime_vec_.size() &&
        instr_runtime_vec_[static_cast<size_t>(lid)].instr == instr) {
      instr_runtime_vec_[static_cast<size_t>(lid)] = InstrRuntimeSlot{};
    }
  }

  // Main-thread only (never called concurrently with `ComputePrioritiesInto`),
  // so no mutex acquisition is required on the common miss/clear path.
  void InvalidateCostAnalysis(const HloInstruction* instr,
                              int32_t known_lid = -1)
      ABSL_NO_THREAD_SAFETY_ANALYSIS {
    const int32_t lid = known_lid >= 0 ? known_lid : instr->local_id();
    if (lid >= 0 && static_cast<size_t>(lid) < cost_analyzed_vec_.size() &&
        cost_analyzed_vec_[static_cast<size_t>(lid)] == instr) {
      cost_analyzed_vec_[static_cast<size_t>(lid)] = nullptr;
    }
  }

  template <typename L1Cache>
  bool IsTritonSupportedWithL1(const HloInstruction& instr, L1Cache& l1) {
    if (IsGenericTritonCached(&instr)) {
      return true;
    }
    if (const LocalStructInfo* info = FindLocalStructInfo(&instr)) {
      auto it = l1.triton_supported.find(info->local_id);
      if (it != l1.triton_supported.end()) {
        return it->second;
      }
      const bool supported = static_cast<bool>(IsTritonSupported(instr));
      l1.triton_supported.emplace(info->local_id, supported);
      return supported;
    }
    return static_cast<bool>(IsTritonSupported(instr));
  }

  template <typename L1Cache>
  bool ConsumerHasInPlaceWithL1(const HloInstruction* consumer, L1Cache& l1) {
    if (const LocalStructInfo* info = FindLocalStructInfo(consumer)) {
      auto it = l1.has_in_place.find(info->local_id);
      if (it != l1.has_in_place.end()) {
        return it->second;
      }
      const bool has_in_place = ConsumerHasInPlaceInputOutputPairs(consumer);
      l1.has_in_place.emplace(info->local_id, has_in_place);
      return has_in_place;
    }
    return ConsumerHasInPlaceInputOutputPairs(consumer);
  }

  // Computes the native fused runtime for `(producer, consumer)` on a cache
  // miss, lazily running `EnsureCostAnalyzed` for both instructions and
  // seeding `exact_fusion_runtime_cache` (and `fused_emitter_kind` if
  // computed).
  absl::StatusOr<absl::Duration> ComputeNativeFusedTime(
      const HloInstruction* producer, const HloInstruction* consumer,
      const ExactFusionKey& exact_key, L1NativePairEntry& l1_entry) {
    ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(producer));
    ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(consumer));
    cache_dirty_.MarkRelaxed(producer, kDirtyPerfModel | kDirtyFusionAnalysis);
    cache_dirty_.MarkRelaxed(consumer, kDirtyPerfModel | kDirtyFusionAnalysis);
    if (const EstimateRunTimeData* prod_rt = FindInstrRuntime(producer)) {
      combined_gpu_performance_model_.GetCache().Set(*producer, *prod_rt);
    }
    if (const EstimateRunTimeData* cons_rt = FindInstrRuntime(consumer)) {
      combined_gpu_performance_model_.GetCache().Set(*consumer, *cons_rt);
    }
    std::optional<absl::Duration> fused_time;
    {
      absl::ReaderMutexLock lock(cost_analysis_mutex_);
      const HloInstruction* consumer_arr[1] = {consumer};
      ABSL_ASSIGN_OR_RETURN(
          CombinedGpuPerformanceModel::RunTimes rt,
          combined_gpu_performance_model_.EstimateRunTimes(
              producer, cost_analysis_.get(),
              absl::MakeConstSpan(consumer_arr, 1)));
      (void)rt;
      fused_time =
          combined_gpu_performance_model_.GetCache().Get(*producer, *consumer);
    }
    CHECK(fused_time.has_value());
    {
      absl::WriterMutexLock lock(
          structural_cache_.exact_fusion_runtime_cache_mutex);
      structural_cache_.exact_fusion_runtime_cache.try_emplace(exact_key,
                                                               *fused_time);
    }
    l1_entry.has_fused_time = true;
    l1_entry.fused_time = *fused_time;
    if (!l1_entry.has_fused_emitter_kind &&
        *fused_time != absl::InfiniteDuration()) {
      // `EstimateRunTimeForFusionUncached` just populated
      // `fusion_analysis_cache_` for `(producer, consumer)`, so grabbing its
      // emitter kind here is a free hit and warms `GetFusedFusionKind`.
      HloFusionAnalysis::EmitterFusionKind kind =
          fusion_analysis_cache_.Get(*producer, *consumer)
              .emitter_fusion_kind();
      l1_entry.has_fused_emitter_kind = true;
      l1_entry.fused_emitter_kind = kind;
      absl::WriterMutexLock lock(
          structural_cache_.exact_emitter_kind_cache_mutex);
      structural_cache_.exact_fused_emitter_kind_cache.try_emplace(exact_key,
                                                                   kind);
    }
    return *fused_time;
  }

  // Synchronous L1-cached fast path for `CalculateProducerPriorityAsync`.
  // Resolves native and cached-Triton producers (including unfused transposes)
  // in O(users) with zero mutex locks on L1 hits, zero `tsl::Future`
  // allocations, zero `IsGenericTritonFusion` proto parses, and zero
  // `GpuPerformanceModelCache` locks. Returns `std::nullopt` to fall back to
  // the full async path for uncached Triton tiling searches, bitcast users,
  // MOF, or dump modes.
  template <typename L1Cache>
  absl::StatusOr<std::optional<Priority>> TryCalculateProducerPriorityFast(
      HloInstruction* producer, L1Cache& l1, bool is_parallel_worker) {
    if (triton_multi_output_fusion_enabled_ || dump_fusion_visualization_ ||
        fusion_process_dump_ != nullptr) {
      return std::optional<Priority>(std::nullopt);
    }
    if (IsFusibleBitcast(*producer)) {
      return std::optional<Priority>(absl::InfiniteDuration());
    }
    if (HloPredicateIsOp<HloOpcode::kConstant>(producer)) {
      return std::optional<Priority>(-absl::InfiniteDuration());
    }

    absl::Span<HloInstruction* const> users =
        absl::MakeConstSpan(producer->users());
    if (users.empty() || producer == computation_->root_instruction() ||
        !IsFusibleCached(*producer)) {
      return std::optional<Priority>(-absl::InfiniteDuration());
    }

    bool has_non_bitcast = false;
    for (const HloInstruction* user : users) {
      if (IsFusibleBitcast(*user)) {
        // Bitcast users are skipped by `CanFuse` but still included in
        // `EstimateRunTimes`; delegate to the standard path (rare since
        // bitcasts have +Inf priority and fuse first).
        return std::optional<Priority>(std::nullopt);
      }
      has_non_bitcast = true;
      if (!IsFusibleCached(*user)) {
        return std::optional<Priority>(-absl::InfiniteDuration());
      }
    }
    if (!has_non_bitcast) {
      return std::optional<Priority>(-absl::InfiniteDuration());
    }

    const EstimateRunTimeData* prod_rt = FindInstrRuntime(producer);
    if (prod_rt == nullptr || prod_rt->IsInfinite()) {
      return std::optional<Priority>(std::nullopt);
    }
    const LocalStructInfo* prod_info = FindLocalStructInfo(producer);
    if (prod_info == nullptr) {
      return std::optional<Priority>(std::nullopt);
    }
    const bool producer_is_triton = prod_info->is_generic_triton;
    const bool producer_bad_transpose = IsUnfusedBadTranspose(producer);

    auto removed_it = operands_to_removed_consumers_runtimes_.find(producer);
    const bool is_incremental_update =
        removed_it != operands_to_removed_consumers_runtimes_.end();
    absl::Span<HloInstruction* const> new_consumers;
    if (is_incremental_update) {
      auto new_it = operands_to_new_consumers_.find(producer);
      if (new_it == operands_to_new_consumers_.end()) {
        return std::optional<Priority>(std::nullopt);
      }
      new_consumers = absl::MakeConstSpan(new_it->second);
    }

    // Check `CanFuse` for every user and simultaneously collect fused runtimes
    // for the consumers we need to sum.
    absl::InlinedVector<
        std::pair<const HloInstruction*, CachedConsumerRuntime>, 4>
        summed_consumers;
    summed_consumers.reserve(is_incremental_update ? new_consumers.size()
                                                   : users.size());
    absl::Duration sum_consumer_exec = absl::ZeroDuration();
    absl::Duration sum_fused_exec = absl::ZeroDuration();

    auto need_sum_for = [&](const HloInstruction* user) -> bool {
      if (!is_incremental_update) {
        return true;
      }
      return absl::c_linear_search(new_consumers, user);
    };

    for (HloInstruction* user : users) {
      const LocalStructInfo* cons_info = FindLocalStructInfo(user);
      if (cons_info == nullptr) {
        return std::optional<Priority>(std::nullopt);
      }
      const bool consumer_is_triton = cons_info->is_generic_triton;
      const bool is_triton_pair = producer_is_triton || consumer_is_triton;
      if (!is_triton_pair && triton_heroless_fusion_enabled_) {
        return std::optional<Priority>(std::nullopt);
      }
      const bool need_sum = need_sum_for(user);
      const uint8_t key_flags = static_cast<uint8_t>(
          (is_triton_pair ? 2 : 0) | (producer_bad_transpose ? 4 : 0) |
          (IsUnfusedBadTranspose(user) ? 8 : 0));
      ExactFusionKey exact_key{
          prod_info->local_id, cons_info->local_id,
          ComputePairOperandAliasingSignature(
              producer, prod_info->canonical_operand_order, user,
              cons_info->canonical_operand_order),
          key_flags};

      if (!is_triton_pair) {
        L1NativePairEntry& entry = l1.native_pair[exact_key];
        if (!entry.has_can_fuse) {
          std::optional<bool> structural_ok;
          {
            absl::ReaderMutexLock lock(
                structural_cache_.exact_native_can_fuse_cache_mutex);
            const auto& cache = structural_cache_.exact_native_can_fuse_cache;
            auto it = cache.find(exact_key);
            if (it != cache.end()) {
              structural_ok = static_cast<bool>(it->second);
            }
          }
          if (!structural_ok.has_value()) {
            FusionDecision decision = CanFuseWithNativeEmitterStructural(
                producer, user, &exact_key);
            structural_ok = static_cast<bool>(decision);
            absl::WriterMutexLock lock(
                structural_cache_.exact_native_can_fuse_cache_mutex);
            structural_cache_.exact_native_can_fuse_cache.try_emplace(
                exact_key, std::move(decision));
          }
          entry.can_fuse_structural = *structural_ok;
          entry.consumer_has_in_place =
              entry.can_fuse_structural
                  ? ConsumerHasInPlaceWithL1(user, l1)
                  : false;
          entry.has_can_fuse = true;
        }
        if (!entry.can_fuse_structural) {
          return std::optional<Priority>(-absl::InfiniteDuration());
        }
        if (entry.consumer_has_in_place &&
            !InstructionFusion::ShouldFuseInPlaceOp(producer, user, alias_info_,
                                                    std::nullopt)) {
          return std::optional<Priority>(-absl::InfiniteDuration());
        }

        if (need_sum) {
          const EstimateRunTimeData* cons_rt = FindInstrRuntime(user);
          if (cons_rt == nullptr || cons_rt->IsInfinite()) {
            return std::optional<Priority>(std::nullopt);
          }
          if (!entry.has_fused_time) {
            std::optional<absl::Duration> cached_time;
            {
              absl::ReaderMutexLock lock(
                  structural_cache_.exact_fusion_runtime_cache_mutex);
              const auto& cache = structural_cache_.exact_fusion_runtime_cache;
              auto it = cache.find(exact_key);
              if (it != cache.end()) {
                cached_time = it->second;
              }
            }
            if (cached_time.has_value()) {
              entry.has_fused_time = true;
              entry.fused_time = *cached_time;
            } else {
              ABSL_ASSIGN_OR_RETURN(
                  absl::Duration computed_time,
                  ComputeNativeFusedTime(producer, user, exact_key, entry));
              (void)computed_time;
            }
          }
          if (entry.fused_time == absl::InfiniteDuration()) {
            return std::optional<Priority>(std::nullopt);
          }
          sum_consumer_exec += cons_rt->exec_time;
          sum_fused_exec += entry.fused_time;
          summed_consumers.emplace_back(
              user, CachedConsumerRuntime{entry.fused_time, cons_rt->exec_time});
        }
      } else {
        // Triton pair: either producer or consumer is already a generic Triton
        // fusion, so fusion is only allowed if Triton supports and tiles it.
        auto l1_it = l1.triton_pair.find(exact_key);
        if (l1_it == l1.triton_pair.end()) {
          // Check whether `structural_cache_.tiled_run_time_data_cache`
          // already has a ready result for this exact Triton pair first (an
          // existing entry implies all structural prechecks already passed, so
          // we skip locking `fusion_info_cache_` on cross-layer L2 hits).
          TiledCacheKey tiled_key{/*is_exact=*/true, exact_key, {}};
          std::optional<tsl::Future<TiledRunTimeDataOrError>> future;
          {
            absl::ReaderMutexLock lock(
                structural_cache_.tiled_run_time_data_cache_mutex);
            const auto& cache = structural_cache_.tiled_run_time_data_cache;
            auto it = cache.find(tiled_key);
            if (it != cache.end()) {
              future = it->second;
            }
          }
          if (future.has_value()) {
            if (!future->IsKnownReady()) {
              return std::optional<Priority>(std::nullopt);
            }
            const absl::StatusOr<TiledRunTimeDataOrError>& status_or_data =
                future->Await();
            CHECK_OK(status_or_data);
            if (const auto* tiled_rt_data =
                    std::get_if<TiledRunTimeData>(&*status_or_data)) {
              l1_it = l1.triton_pair
                          .emplace(exact_key,
                                   L1TritonPairEntry{
                                       /*can_fuse=*/true,
                                       tiled_rt_data->runtime_data.exec_time,
                                       *tiled_rt_data})
                          .first;
            } else {
              l1.triton_pair.emplace(
                  exact_key, L1TritonPairEntry{/*can_fuse=*/false,
                                               absl::ZeroDuration(),
                                               std::nullopt});
              return std::optional<Priority>(-absl::InfiniteDuration());
            }
          } else {
            // Run cheap structural Triton pre-checks to reject unsupported
            // pairs synchronously before deferring to async tiling search.
            bool precheck_ok = true;
            if (producer->opcode() == HloOpcode::kFusion) {
              cache_dirty_.MarkRelaxed(producer, kDirtyFusionInfo);
            }
            if (ContainsScan(*producer, &fusion_info_cache_) &&
                !producer_is_triton) {
              precheck_ok = false;
            } else {
              if (user->opcode() == HloOpcode::kFusion) {
                cache_dirty_.MarkRelaxed(user, kDirtyFusionInfo);
              }
              if (ContainsScan(*user, &fusion_info_cache_)) {
                if (!consumer_is_triton ||
                    (!AllScansHaveDimSizeAtMost(*user,
                                                kMaxRowLocalScanDimSize) &&
                     !IsCheapNoMemoryProducer(*producer))) {
                  precheck_ok = false;
                }
              }
            }
            if (precheck_ok && (!IsTritonSupportedWithL1(*producer, l1) ||
                                !IsTritonSupportedWithL1(*user, l1) ||
                                !FusionFitsInParameterLimit(
                                    *user, *producer,
                                    /*is_consumer_producer_fusion=*/true))) {
              precheck_ok = false;
            }
            if (!precheck_ok) {
              l1.triton_pair.emplace(
                  exact_key, L1TritonPairEntry{/*can_fuse=*/false,
                                               absl::ZeroDuration(),
                                               std::nullopt});
              return std::optional<Priority>(-absl::InfiniteDuration());
            }
            // Uncached Triton tiling search: defer to async path.
            return std::optional<Priority>(std::nullopt);
          }
        }
        if (!l1_it->second.can_fuse) {
          return std::optional<Priority>(-absl::InfiniteDuration());
        }
        if (need_sum) {
          const EstimateRunTimeData* cons_rt = FindInstrRuntime(user);
          if (cons_rt == nullptr || cons_rt->IsInfinite() ||
              l1_it->second.fused_exec_time == absl::InfiniteDuration()) {
            return std::optional<Priority>(std::nullopt);
          }
          sum_consumer_exec += cons_rt->exec_time;
          sum_fused_exec += l1_it->second.fused_exec_time;
          summed_consumers.emplace_back(
              user, CachedConsumerRuntime{l1_it->second.fused_exec_time,
                                          cons_rt->exec_time});
        }
      }
    }

    const size_t num_summed = summed_consumers.size();
    absl::Duration time_unfused =
        GpuPerformanceModel::kKernelLaunchOverhead * (num_summed + 1) +
        prod_rt->exec_time + sum_consumer_exec;
    absl::Duration time_fused =
        GpuPerformanceModel::kKernelLaunchOverhead * num_summed +
        sum_fused_exec;

    Priority current_priority = absl::ZeroDuration();
    if (is_incremental_update) {
      const GpuPerformanceModel::RunTimes& removed_rt = removed_it->second;
      time_unfused -= removed_rt.time_unfused;
      time_fused -= removed_rt.time_fused;
      current_priority = producer_priority_queue_.GetPriorityOrDie(producer);
    }

    if (is_incremental_update ||
        users.size() >= static_cast<size_t>(kMinUsersForIncrementalUpdate)) {
      auto record = [&]() {
        auto& consumer_map = local_consumer_fused_times_[producer];
        if (!is_incremental_update) {
          consumer_map.clear();
          consumer_map.reserve(summed_consumers.size());
        }
        for (const auto& [cons, cached_rt] : summed_consumers) {
          consumer_map[cons] = cached_rt;
        }
      };
      if (is_parallel_worker) {
        absl::MutexLock lock(local_consumer_fused_times_mutex_);
        record();
      } else {
        record();
      }
    }

    return std::optional<Priority>(current_priority + time_unfused -
                                   time_fused);
  }

  // Returns the priority of the producer based on its current operands and
  // users.
  [[nodiscard]] tsl::Future<Priority> CalculateProducerPriorityAsync(
      HloInstruction* producer, tsl::Executor* absl_nullable tiling_executor) {
    // First cleanup any potentially remaining preferred consumer. We will
    // recompute it here.
    if (triton_multi_output_fusion_enabled_) {
      absl::MutexLock lock(preferred_consumer_mutex_);
      preferred_consumer_.erase(producer);
    }
    // Bitcasts should always be fused first, since they are no-ops.
    if (IsFusibleBitcast(*producer)) {
      return absl::InfiniteDuration();
    }
    // We always fuse constants, but the cost model doesn't handle them very
    // well: fusing constants changes costs significantly. Also, there's no
    // point recomputing priorities. Therefore, we fuse all of them at the end.
    if (HloPredicateIsOp<HloOpcode::kConstant>(producer)) {
      return -absl::InfiniteDuration();
    }

    return CanFuseWithAllNonBitcastUsersAsync(producer, tiling_executor)
        .Map([this, producer, tiling_executor](
                 const FusionDecision& fusion_decision)
                 -> tsl::Future<Priority> {
          if (!fusion_decision) {
            return CalculatePriorityForIneligibleProducerAsync(
                producer, fusion_decision, tiling_executor);
          }
          return CalculatePriorityForFusibleProducer(producer);
        });
  }

  void RecordIneligibleProducer(HloInstruction* producer,
                                const FusionDecision& fusion_decision) {
    if (fusion_process_dump_) {
      absl::MutexLock lock(fusion_process_dump_mutex_);
      auto* step = fusion_process_dump_->add_fusion_steps()
                       ->mutable_producer_ineligible();
      step->set_producer_name(producer->name());
      step->set_reason(fusion_decision.Explain());
    }
    if (dump_fusion_visualization_) {
      RegisterFusionState(*computation_,
                          absl::StrCat("Ineligible |", producer->name(),
                                       "|: ", fusion_decision.Explain()),
                          *producer);
    }
  }

  // Computes the priority of a producer that cannot be fused into all of its
  // non-bitcast users. Falls back to Triton multi-output fusion, and gives up
  // if that is not possible either.
  [[nodiscard]] tsl::Future<Priority>
  CalculatePriorityForIneligibleProducerAsync(
      HloInstruction* producer, const FusionDecision& fusion_decision,
      tsl::Executor* absl_nullable tiling_executor) {
    if (!triton_multi_output_fusion_enabled_) {
      RecordIneligibleProducer(producer, fusion_decision);
      return -absl::InfiniteDuration();
    }
    // If we cannot fuse `producer` into all non-bitcast consumers, try
    // Triton multi-output fusion next.
    return FindPossibleConsumersForTritonMultiOutputFusionAsync(producer,
                                                                tiling_executor)
        .Map([this, producer, fusion_decision](
                 const std::vector<HloInstruction*>& possible_consumers)
                 -> absl::StatusOr<Priority> {
          if (CanFuseTritonMultiOutputWithSingleUser(producer,
                                                     possible_consumers)) {
            cache_dirty_.MarkRelaxed(producer,
                                     kDirtyPerfModel | kDirtyFusionAnalysis);
            if (const EstimateRunTimeData* prod_rt =
                    FindInstrRuntime(producer)) {
              combined_gpu_performance_model_.GetCache().Set(*producer,
                                                             *prod_rt);
            } else {
              ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(producer));
            }
            for (const HloInstruction* cons : possible_consumers) {
              cache_dirty_.MarkRelaxed(cons,
                                       kDirtyPerfModel | kDirtyFusionAnalysis);
              if (const EstimateRunTimeData* cons_rt = FindInstrRuntime(cons)) {
                combined_gpu_performance_model_.GetCache().Set(*cons, *cons_rt);
              } else {
                ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(cons));
              }
              if (!combined_gpu_performance_model_.GetCache().Get(*producer,
                                                                  *cons)) {
                ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(producer));
                ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(cons));
              }
            }
            CombinedGpuPerformanceModel::RunTimes run_times;
            {
              absl::ReaderMutexLock lock(cost_analysis_mutex_);
              ABSL_ASSIGN_OR_RETURN(
                  run_times,
                  combined_gpu_performance_model_.EstimateRunTimes(
                      producer, cost_analysis_.get(),
                      /*fused_consumers=*/possible_consumers));
            }
            absl::MutexLock lock(preferred_consumer_mutex_);
            preferred_consumer_[producer] = possible_consumers[0];
            return run_times.time_unfused - run_times.time_fused;
          }
          // Don't fuse if we can't fuse in all users.
          RecordIneligibleProducer(producer, fusion_decision);
          return -absl::InfiniteDuration();
        });
  }

  // Computes the priority of a producer that can be fused into all of its
  // non-bitcast users.
  absl::StatusOr<Priority> CalculatePriorityForFusibleProducer(
      HloInstruction* producer) {
    auto removed_consumers_runtime_it =
        operands_to_removed_consumers_runtimes_.find(producer);
    bool is_incremental_update = removed_consumers_runtime_it !=
                                 operands_to_removed_consumers_runtimes_.end();
    absl::Span<HloInstruction* const> fused_consumers =
        is_incremental_update
            ? absl::MakeConstSpan(operands_to_new_consumers_.find(producer)->second)
            : absl::MakeConstSpan(producer->users());

    // Ensure standalone runtimes for `producer` and `fused_consumers` are
    // seeded in `combined_gpu_performance_model_.GetCache()` (and lazily run
    // `EnsureCostAnalyzed` only for pairs that will actually run
    // `EstimateRunTimeForFusionUncached`).
    cache_dirty_.MarkRelaxed(producer, kDirtyPerfModel | kDirtyFusionAnalysis);
    if (const EstimateRunTimeData* prod_rt = FindInstrRuntime(producer)) {
      combined_gpu_performance_model_.GetCache().Set(*producer, *prod_rt);
    } else if (!IsGenericTritonCached(producer)) {
      ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(producer));
    }

    // Deduplicate native producer-consumer fusion runtime estimates across
    // structurally identical pairs (e.g. repeated transformer layers) by
    // seeding `combined_gpu_performance_model_` cache on hits and storing
    // newly computed durations on misses.
    absl::InlinedVector<std::pair<const HloInstruction*, ExactFusionKey>, 4>
        missed_exact_keys;
    bool producer_cost_ensured = false;
    const LocalStructInfo* prod_info = FindLocalStructInfo(producer);
    const bool producer_is_triton = IsGenericTritonCached(producer);
    for (const HloInstruction* consumer : fused_consumers) {
      cache_dirty_.MarkRelaxed(consumer,
                               kDirtyPerfModel | kDirtyFusionAnalysis);
      if (const EstimateRunTimeData* cons_rt = FindInstrRuntime(consumer)) {
        combined_gpu_performance_model_.GetCache().Set(*consumer, *cons_rt);
      } else if (!IsGenericTritonCached(consumer)) {
        ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(consumer));
      }
      if (combined_gpu_performance_model_.GetCache().Get(*producer,
                                                         *consumer)) {
        continue;
      }
      auto exact_key = MakeExactFusionKeyWithProdInfo(
          producer, prod_info, consumer, /*allow_mof=*/false,
          /*is_triton=*/producer_is_triton || IsGenericTritonCached(consumer));
      if (!exact_key.has_value()) {
        if (!producer_cost_ensured) {
          ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(producer));
          producer_cost_ensured = true;
        }
        ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(consumer));
        continue;
      }
      std::optional<absl::Duration> cached_time;
      {
        absl::ReaderMutexLock lock(
            structural_cache_.exact_fusion_runtime_cache_mutex);
        const auto& cache = structural_cache_.exact_fusion_runtime_cache;
        auto it = cache.find(*exact_key);
        if (it != cache.end()) {
          cached_time = it->second;
        }
      }
      if (cached_time.has_value()) {
        combined_gpu_performance_model_.GetCache().Set(*producer, *consumer,
                                                       *cached_time);
      } else {
        if (!producer_cost_ensured) {
          ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(producer));
          producer_cost_ensured = true;
        }
        ABSL_RETURN_IF_ERROR(EnsureCostAnalyzed(consumer));
        missed_exact_keys.emplace_back(consumer, *exact_key);
      }
    }

    // Note that `gpu_performance_model_cache_` may contain a runtime estimate
    // from the Triton cost model.
    CombinedGpuPerformanceModel::RunTimes run_times;
    {
      absl::ReaderMutexLock lock(cost_analysis_mutex_);
      ABSL_ASSIGN_OR_RETURN(
          run_times, combined_gpu_performance_model_.EstimateRunTimes(
                         producer, cost_analysis_.get(), fused_consumers));
    }

    if (!missed_exact_keys.empty()) {
      absl::WriterMutexLock lock(
          structural_cache_.exact_fusion_runtime_cache_mutex);
      for (const auto& [consumer, exact_key] : missed_exact_keys) {
        if (auto computed = combined_gpu_performance_model_.GetCache().Get(
                *producer, *consumer)) {
          structural_cache_.exact_fusion_runtime_cache.emplace(exact_key,
                                                               *computed);
        }
      }
    }
    if (is_incremental_update ||
        producer->user_count() >= kMinUsersForIncrementalUpdate) {
      absl::MutexLock lock(local_consumer_fused_times_mutex_);
      auto& consumer_map = local_consumer_fused_times_[producer];
      if (!is_incremental_update) {
        consumer_map.clear();
      }
      for (const HloInstruction* consumer : fused_consumers) {
        if (auto computed = combined_gpu_performance_model_.GetCache().Get(
                *producer, *consumer)) {
          absl::Duration cons_exec = absl::ZeroDuration();
          if (const EstimateRunTimeData* cons_rt = FindInstrRuntime(consumer)) {
            cons_exec = cons_rt->exec_time;
          } else if (auto cons_cached =
                         combined_gpu_performance_model_.GetCache().Get(
                             *consumer)) {
            cons_exec = cons_cached->exec_time;
          }
          consumer_map[consumer] =
              CachedConsumerRuntime{*computed, cons_exec};
        }
      }
    }
    Priority current_priority;
    if (is_incremental_update) {
      // subtract the runtimes of removed consumers
      const GpuPerformanceModel::RunTimes& removed_consumers_runtime =
          removed_consumers_runtime_it->second;
      run_times.time_unfused -= removed_consumers_runtime.time_unfused;
      run_times.time_fused -= removed_consumers_runtime.time_fused;
      // get the original priority
      current_priority = producer_priority_queue_.GetPriorityOrDie(producer);
    }

    if (fusion_process_dump_) {
      absl::MutexLock lock(fusion_process_dump_mutex_);
      auto* step =
          fusion_process_dump_->add_fusion_steps()->mutable_update_priority();
      step->set_producer_name(producer->name());
      for (auto* consumer : producer->users()) {
        step->add_consumer_names(std::string(consumer->name()));
      }
      step->set_us_fused(absl::ToDoubleMicroseconds(run_times.time_fused));
      step->set_us_unfused(absl::ToDoubleMicroseconds(run_times.time_unfused));
    }
    return current_priority + run_times.time_unfused - run_times.time_fused;
  }

  FusionDecision IsTritonSupported(const HloInstruction& instruction) {
    if (IsGenericTritonCached(&instruction)) {
      return FusionDecision::Allow();
    }

    std::optional<int64_t> exact_id;
    if (const LocalStructInfo* info = FindLocalStructInfo(&instruction)) {
      exact_id = info->local_id;
      absl::ReaderMutexLock lock(
          structural_cache_.exact_triton_supported_cache_mutex);
      const auto& cache = structural_cache_.exact_triton_supported_cache;
      auto cache_it = cache.find(*exact_id);
      if (cache_it != cache.end()) {
        return cache_it->second;
      }
    }

    auto is_supported = [&](const HloInstruction& instr) -> CodegenDecision {
      // In PriorityFusion, concatenate operands must be aligned to a minimum
      // tile size (64) to avoid an expensive tiling search that cannot tile
      // across unaligned boundaries.
      if (const auto* concat = DynCast<HloConcatenateInstruction>(&instr);
          concat != nullptr &&
          !IsConcatenateAligned(*concat, /*min_fragment_size=*/64)) {
        return CodegenDecision::Forbid(
            "Concatenate operand is not aligned for tiling in PriorityFusion.");
      }
      return IsTritonSupportedInstructionForFusion(
          instr, device_info_->gpu_compute_capability());
    };

    FusionDecision result = FusionDecision::Allow();
    if (instruction.opcode() != HloOpcode::kFusion) {
      result = is_supported(instruction);
    } else {
      for (const HloInstruction* instr :
           instruction.fused_instructions_computation()->instructions()) {
        if (CodegenDecision decision = is_supported(*instr); !decision) {
          result = decision;
          break;
        }
      }
    }

    if (exact_id.has_value()) {
      absl::WriterMutexLock lock(
          structural_cache_.exact_triton_supported_cache_mutex);
      structural_cache_.exact_triton_supported_cache.emplace(*exact_id, result);
    }
    return result;
  }

  [[nodiscard]] tsl::Future<TiledRunTimeDataOrError>
  GetTiledRunTimeDataCachedAsync(const HloInstruction* producer,
                                 const HloInstruction* consumer,
                                 bool use_multi_output_fusion,
                                 tsl::Executor* absl_nullable tiling_executor) {
    TiledCacheKey cache_key =
        MakeTiledCacheKey(producer, consumer, use_multi_output_fusion);

    // Fast path: reader-lock lookup avoids writer lock contention on cache hits
    // across parallel worker threads.
    {
      absl::ReaderMutexLock lock(
          structural_cache_.tiled_run_time_data_cache_mutex);
      const auto& cache = structural_cache_.tiled_run_time_data_cache;
      auto it = cache.find(cache_key);
      if (it != cache.end()) {
        return it->second;
      }
    }

    // Insert the in-flight future into the cache under writer lock BEFORE
    // launching the search so concurrent threads evaluating identical fusions
    // (e.g. repeated transformer layers or unrolled steps) share a single
    // tiling search.
    auto [promise, future] = [&]() {
      absl::WriterMutexLock lock(
          structural_cache_.tiled_run_time_data_cache_mutex);
      auto it = structural_cache_.tiled_run_time_data_cache.find(cache_key);
      if (it != structural_cache_.tiled_run_time_data_cache.end()) {
        return std::pair<std::optional<tsl::Promise<TiledRunTimeDataOrError>>,
                         tsl::Future<TiledRunTimeDataOrError>>(std::nullopt,
                                                               it->second);
      }
      auto [p, f] = tsl::MakePromise<TiledRunTimeDataOrError>();
      structural_cache_.tiled_run_time_data_cache.emplace(std::move(cache_key),
                                                          f);
      return std::pair<std::optional<tsl::Promise<TiledRunTimeDataOrError>>,
                       tsl::Future<TiledRunTimeDataOrError>>(std::move(p),
                                                             std::move(f));
    }();

    if (!promise.has_value()) {
      return std::move(future);
    }

    std::unique_ptr<HloFusionAdaptor> fusion =
        HloFusionAdaptor::ForProducerConsumer(producer, consumer,
                                              use_multi_output_fusion);
    const HloFusionAdaptor& fusion_ref = *fusion;

    // `OnReady` rather than `Map`, because the continuation has to observe the
    // error status in order to fold it into a `FusionDecision` and fulfill the
    // shared promise stored in the cache.
    //
    // `fusion` is moved into the continuation because the cost model captures
    // the adaptor by reference; it has to outlive the future it returns.
    combined_gpu_performance_model_
        .TryFindBestTilingForFusionAsync(fusion_ref, tiling_executor)
        .OnReady([fusion = std::move(fusion), promise = std::move(*promise)](
                     const absl::StatusOr<TiledRunTimeDataOrError>&
                         result_or_status) mutable {
          // Convert absl::Status into FusionDecision. We don't distinguish
          // between status and FusionDecision here, because both indicate that
          // tile analysis failed and we shouldn't fuse.
          TiledRunTimeDataOrError tiled_run_time_data_or_error =
              [&]() -> TiledRunTimeDataOrError {
            if (result_or_status.ok()) {
              return *result_or_status;
            }
            return FusionDecision::Forbid(
                absl::StrCat("TiledRunTimeDataOrError return status: ",
                             result_or_status.status().message()));
          }();

          if (const auto* fusion_decision =
                  std::get_if<FusionDecision>(&tiled_run_time_data_or_error)) {
            tiled_run_time_data_or_error = FusionDecision::Forbid(absl::StrCat(
                "Failed to tile the fusion: ", fusion_decision->Explain()));
          }

          promise.Set(std::move(tiled_run_time_data_or_error));
        });

    return std::move(future);
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseTritonAsync(
      HloInstruction* producer, HloInstruction* consumer,
      bool use_multi_output_fusion,
      tsl::Executor* absl_nullable tiling_executor) {
    if (!IsFusibleCached(*producer)) {
      return FusionDecision::Forbid("the producer is not fusible");
    }

    if (!IsFusibleCached(*consumer)) {
      return FusionDecision::Forbid("the consumer is not fusible");
    }

    const bool producer_is_triton = IsGenericTritonCached(producer);
    const bool consumer_is_triton = IsGenericTritonCached(consumer);

    // Check O(1) Triton eligibility flags before querying `ContainsScan` (which
    // may lock and lookup in `fusion_info_cache_`).
    if (!(producer_is_triton || consumer_is_triton ||
          triton_heroless_fusion_enabled_)) {
      return FusionDecision::Forbid("triton heroless fusion is not enabled");
    }

    if (producer->opcode() == HloOpcode::kFusion) {
      cache_dirty_.MarkRelaxed(producer, kDirtyFusionInfo);
    }
    if (ContainsScan(*producer, &fusion_info_cache_) && !producer_is_triton) {
      return FusionDecision::Forbid(
          "epilogue fusion for a non-Triton scan is not supported");
    }

    if (consumer->opcode() == HloOpcode::kFusion) {
      cache_dirty_.MarkRelaxed(consumer, kDirtyFusionInfo);
    }
    if (ContainsScan(*consumer, &fusion_info_cache_)) {
      if (!consumer_is_triton) {
        return FusionDecision::Forbid(
            "producer fusion into a non-Triton scan fusion is not supported");
      }
      if (!AllScansHaveDimSizeAtMost(*consumer, kMaxRowLocalScanDimSize) &&
          !IsCheapNoMemoryProducer(*producer)) {
        return FusionDecision::Forbid(
            absl::StrCat("producer fusion into scan fusions with a scan "
                         "dimension > ",
                         kMaxRowLocalScanDimSize, " is not supported"));
      }
    }

    if (auto fusion_decision = IsTritonSupported(*producer); !fusion_decision) {
      return fusion_decision;
    }

    if (auto fusion_decision = IsTritonSupported(*consumer); !fusion_decision) {
      return fusion_decision;
    }

    // Avoid cases where we'd create a fusion that hit limitations in ptxas
    // regarding the maximum number of parameters that can be passed to a
    // kernel.
    if (auto fits_budget = FusionFitsInParameterLimit(
            *consumer, *producer, /*is_consumer_producer_fusion=*/true);
        !fits_budget) {
      return fits_budget;
    }

    return GetTiledRunTimeDataCachedAsync(producer, consumer,
                                          use_multi_output_fusion,
                                          tiling_executor)
        .Map([this, producer, consumer](
                 const TiledRunTimeDataOrError& tiled_run_time_data_or_error)
                 -> FusionDecision {
          if (const auto* fusion_decision =
                  std::get_if<FusionDecision>(&tiled_run_time_data_or_error)) {
            return *fusion_decision;
          }

          const TiledRunTimeData& tiled_run_time_data =
              std::get<TiledRunTimeData>(tiled_run_time_data_or_error);

          // This is our way to pass the runtime estimate to the
          // CalculatePriorities() function.
          // This is somewhat brittle as we currently don't distinguish between
          // ProducerConsumer fusion where we allow multi-output fusions to be
          // formed, and ProducerConsumer fusion where we don't allow it. Same
          // for the `block_level_parameters_cache_` down below. Currently we
          // only try out multi-output fusion if we cannot fuse into all
          // consumers, and it is tried last, so the final cached value should
          // be what we want.
          cache_dirty_.MarkRelaxed(producer, kDirtyPerfModel);
          cache_dirty_.MarkRelaxed(consumer, kDirtyPerfModel);
          combined_gpu_performance_model_.GetCache().Set(
              *producer, *consumer, tiled_run_time_data.runtime_data.exec_time);

          return FusionDecision::Allow();
        });
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseAsync(
      HloInstruction* producer, HloInstruction* consumer,
      tsl::Executor* absl_nullable tiling_executor) {
    // Don't fuse across a root instruction. There are situations when a root
    // instruction is not the last in the computation. Instructions after the
    // root are not necessary dead. They can be inputs to instructions with side
    // effects, like outfeed.
    if (producer == producer->parent()->root_instruction()) {
      return FusionDecision::Forbid(
          "not fusing into the output of the root instruction");
    }

    if (!IsFusibleCached(*producer)) {
      return FusionDecision::Forbid("the producer is not fusible");
    }

    if (!IsFusibleCached(*consumer)) {
      return FusionDecision::Forbid("the consumer is not fusible");
    }

    // Fusing with Triton is our preferred choice. If the producer-consumer
    // fusion is supported by Triton and all necessary flags are enabled, the
    // result will be a Triton fusion. If either `producer` or `consumer` is
    // already a Triton fusion, we can fuse only if the result will also be a
    // Triton fusion.
    //
    // Otherwise, we'll check if the fusion is supported by the emitter.
    return CanFuseTritonAsync(producer, consumer,
                              /*use_multi_output_fusion=*/false,
                              tiling_executor)
        .Map([this, producer, consumer](
                 const FusionDecision& can_fuse_triton) -> FusionDecision {
          if (IsGenericTritonCached(producer) ||
              IsGenericTritonCached(consumer) || can_fuse_triton) {
            return can_fuse_triton;
          }

          if (dump_fusion_visualization_) {
            RegisterFusionState(
                *computation_,
                absl::StrCat("Cannot fuse producer |", producer->name(),
                             "| with consumer |", consumer->name(),
                             "| using Triton (will try fallback): ",
                             can_fuse_triton.Explain()),
                *consumer, producer);
          }

          return CanFuseWithNativeEmitter(producer, consumer);
        });
  }

  bool ConsumerHasInPlaceInputOutputPairs(const HloInstruction* consumer) {
    std::optional<int64_t> exact_id;
    if (const LocalStructInfo* info = FindLocalStructInfo(consumer)) {
      exact_id = info->local_id;
      absl::ReaderMutexLock lock(
          structural_cache_.exact_has_in_place_cache_mutex);
      const auto& cache = structural_cache_.exact_has_in_place_cache;
      auto cache_it = cache.find(*exact_id);
      if (cache_it != cache.end()) {
        return cache_it->second;
      }
    }
    const bool has_in_place =
        !alias_info_->GetInPlaceInputOutputPairs(consumer).empty();
    if (exact_id.has_value()) {
      absl::WriterMutexLock lock(
          structural_cache_.exact_has_in_place_cache_mutex);
      structural_cache_.exact_has_in_place_cache.emplace(*exact_id,
                                                         has_in_place);
    }
    return has_in_place;
  }

  // Checks the structural (context-independent) native emitter fusibility
  // conditions for `(producer, consumer)`.
  FusionDecision CanFuseWithNativeEmitterStructural(
      HloInstruction* producer, HloInstruction* consumer,
      const ExactFusionKey* precomputed_key) {
    if (IsFusibleBitcast(*consumer)) {
      return FusionDecision::Forbid(
          "not fusing into a single bitcast as consumer");
    }

    // Scatter is special as it has no elemental version but is still input
    // fusible. Block attempts to create scatter fusions we can't codegen.
    if (auto can_fuse = CanEmitInputFusedScatter(*producer, *consumer);
        !can_fuse) {
      return can_fuse;
    }

    // Avoid fusing reduce into reduce. Our cost model doesn't currently
    // understand this case due to a lack of tiling analysis. Query
    // `fusion_info_cache_` to avoid repeatedly traversing the producer and
    // consumer fusion computations on every candidate pair.
    // TODO(b/312200883): Remove this.
    if (producer->opcode() == HloOpcode::kFusion) {
      cache_dirty_.MarkRelaxed(producer, kDirtyFusionInfo);
    }
    if (consumer->opcode() == HloOpcode::kFusion) {
      cache_dirty_.MarkRelaxed(consumer, kDirtyFusionInfo);
    }
    if (ContainsSignificantReduce(*producer, &fusion_info_cache_) &&
        ContainsSignificantReduce(*consumer, &fusion_info_cache_)) {
      return FusionDecision::Forbid(
          "both the producer and the consumer contain a reduce");
    }

    // Avoid doing fusions into the output of a reduction fusion when it would
    // switch away from the reduction emitter (e.g. to the loop or concatenate
    // emitter, which would emit the reduction as a sequential elemental loop).
    // TODO(b/312686229): Cost model should handle this.
    if (GetEmitterFusionKind(*producer) ==
        HloFusionAnalysis::EmitterFusionKind::kReduction) {
      if (GetFusedEmitterFusionKind(*producer, *consumer, precomputed_key) !=
          HloFusionAnalysis::EmitterFusionKind::kReduction) {
        return FusionDecision::Forbid(
            "fusion into output of a reduce fusion would drop the reduction "
            "emitter");
      }
    }

    // Avoid cases where we'd create a fusion that hit limitations in ptxas.
    // Would be nice to model this with cost instead.
    if (auto fits_budget = FusionFitsInBudget(
            *consumer, *producer, *device_info_,
            /*is_consumer_producer_fusion=*/true, &fusion_info_cache_);
        !fits_budget) {
      return fits_budget;
    }

    // Also check that our emitter can handle the fusion node. We currently can
    // have exponential time/memory requirements for emitting certain fusion
    // kernels, in which case we don't want to fuse.
    // TODO(b/119692968): Remove this once we have fixed our fusion emitter.
    CHECK_OK(EnsureCostAnalyzed(producer));
    CHECK_OK(EnsureCostAnalyzed(consumer));
    {
      absl::ReaderMutexLock lock(cost_analysis_mutex_);
      if (cost_analysis_->ProducerConsumerMergedTooLarge(*producer,
                                                         *consumer)) {
        return FusionDecision::Forbid(
            "the fusion would result in an overly large code duplication");
      }

      if (WouldOverBroadcastReductionInLoopFusion(producer, consumer)) {
        return FusionDecision::Forbid(
            "not fusing a reduction into a loop fusion that replicates or "
            "broadcasts it across a much larger output domain");
      }
    }

    return FusionDecision::Allow();
  }

  // Checks whether `producer` can be fused into `consumer` using native
  // emitters.
  FusionDecision CanFuseWithNativeEmitter(HloInstruction* producer,
                                          HloInstruction* consumer) {
    auto exact_key = MakeExactFusionKey(producer, consumer, /*allow_mof=*/false,
                                        /*is_triton=*/false);
    std::optional<FusionDecision> structural_decision;
    if (exact_key.has_value()) {
      absl::ReaderMutexLock lock(
          structural_cache_.exact_native_can_fuse_cache_mutex);
      const auto& cache = structural_cache_.exact_native_can_fuse_cache;
      auto it = cache.find(*exact_key);
      if (it != cache.end()) {
        structural_decision = it->second;
      }
    }
    if (!structural_decision.has_value()) {
      structural_decision = CanFuseWithNativeEmitterStructural(
          producer, consumer, exact_key ? &*exact_key : nullptr);
      if (exact_key.has_value()) {
        absl::WriterMutexLock lock(
            structural_cache_.exact_native_can_fuse_cache_mutex);
        structural_cache_.exact_native_can_fuse_cache.emplace(
            *exact_key, *structural_decision);
      }
    }
    if (!*structural_decision) {
      return *structural_decision;
    }

    if (!ConsumerHasInPlaceInputOutputPairs(consumer)) {
      return FusionDecision::Allow();
    }
    return InstructionFusion::ShouldFuseInPlaceOp(producer, consumer,
                                                  alias_info_, std::nullopt);
  }

  // Returns whether fusing `producer` into `consumer` would create a `kLoop`
  // fusion that re-evaluates a reduction across a much larger iteration domain
  // (at least 16x the reduction's input elements in total evaluations and at
  // least 256K excess output threads). Below this threshold (e.g. same-shape
  // softmax stages or small-batch consumers), keeping the computation fused
  // avoids extra kernel launch and memory traffic overhead.
  bool WouldOverBroadcastReductionInLoopFusion(const HloInstruction* producer,
                                               const HloInstruction* consumer) {
    constexpr int64_t kMinOverBroadcastRatio = 16;
    constexpr int64_t kMinOverBroadcastExcessElements = 256 * 1024;

    if (producer->opcode() == HloOpcode::kFusion) {
      cache_dirty_.MarkRelaxed(producer, kDirtyFusionInfo);
    }
    std::optional<int64_t> min_reduce_input_elements =
        GetMinReduceInputElements(*producer, &fusion_info_cache_);
    if (!min_reduce_input_elements.has_value()) {
      return false;
    }

    const Shape& consumer_root_shape =
        consumer->shape().IsTuple() && !consumer->shape().tuple_shapes().empty()
            ? consumer->shape().tuple_shapes(0)
            : consumer->shape();
    if (!consumer_root_shape.IsArray() ||
        consumer_root_shape.is_unbounded_dynamic()) {
      return false;
    }
    int64_t consumer_elements = ShapeUtil::ElementsIn(consumer_root_shape);
    if (consumer_elements - *min_reduce_input_elements <
        kMinOverBroadcastExcessElements) {
      return false;
    }

    float utilization_by_this_consumer = 0;
    int64_t producer_replication = 0;
    bool feeds_per_thread_scalar_operand = false;
    for (int64_t i = 0; i < consumer->operand_count(); ++i) {
      if (consumer->operand(i) == producer ||
          (consumer->operand(i)->opcode() == HloOpcode::kGetTupleElement &&
           consumer->operand(i)->operand(0) == producer)) {
        utilization_by_this_consumer +=
            cost_analysis_->operand_utilization(*consumer, i);
        if (consumer->opcode() == HloOpcode::kFusion) {
          const HloInstruction* fused_param = consumer->fused_parameter(i);
          producer_replication +=
              static_cast<int64_t>(cost_analysis_->IrSize(*fused_param));
          if (!feeds_per_thread_scalar_operand) {
            feeds_per_thread_scalar_operand =
                ParameterFeedsPerThreadScalarOperand(*fused_param);
          }
        } else if (!feeds_per_thread_scalar_operand) {
          feeds_per_thread_scalar_operand =
              IsScalarOperandEvaluatedPerThread(*consumer, i);
        }
      }
    }

    if (producer_replication <= 1 && utilization_by_this_consumer <= 1.0f &&
        !feeds_per_thread_scalar_operand) {
      return false;
    }

    cache_dirty_.MarkRelaxed(producer, kDirtyFusionAnalysis);
    cache_dirty_.MarkRelaxed(consumer, kDirtyFusionAnalysis);
    const HloFusionAnalysis& analysis_fused =
        fusion_analysis_cache_.Get(*producer, *consumer);
    if (analysis_fused.emitter_fusion_kind() !=
        HloFusionAnalysis::EmitterFusionKind::kLoop) {
      return false;
    }

    // `InPlaceDynamicUpdateSliceFusion` launches threads over `update`'s shape
    // (`operand(1)`) rather than `dest`'s shape (`consumer->shape()`).
    if (IsDynamicUpdateSliceFusion(analysis_fused.fusion_spec()) &&
        CanEmitFusedDynamicUpdateSlice(analysis_fused.fusion())
            .value_or(false)) {
      std::vector<HloInstructionAdaptor> dus_ops =
          GetOutputDefiningDynamicUpdateSlices(analysis_fused.fusion_roots());
      if (!dus_ops.empty()) {
        HloInstructionAdaptor update_op = dus_ops.front().GetOperand(1);
        const Shape& update_shape = update_op.shape();
        if (!update_shape.IsArray() || update_shape.is_unbounded_dynamic()) {
          return false;
        }
        consumer_elements = ShapeUtil::ElementsIn(update_shape);
        if (consumer_elements - *min_reduce_input_elements <
            kMinOverBroadcastExcessElements) {
          return false;
        }
      }
    }

    int64_t replication_factor = std::max<int64_t>(1, producer_replication);
    return absl::int128(consumer_elements) * replication_factor >=
           absl::int128(*min_reduce_input_elements) * kMinOverBroadcastRatio;
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseCachedAsync(
      HloInstruction* producer, HloInstruction* consumer,
      tsl::Executor* absl_nullable tiling_executor) {
    {
      absl::ReaderMutexLock lock(can_fuse_cache_mutex_);
      // Use `find(producer)` rather than `operator[]` on cache lookup so a
      // cache miss does not default-construct an empty inner `flat_hash_map`.
      auto producer_it = can_fuse_cache_.find(producer);
      if (producer_it != can_fuse_cache_.end()) {
        auto it = producer_it->second.find(consumer);
        if (it != producer_it->second.end()) {
          return it->second;
        }
      }
    }
    return CanFuseAsync(producer, consumer, tiling_executor)
        .Map([this, producer, consumer](
                 const FusionDecision& fusion_decision) -> FusionDecision {
          // The lock is required, because writing to a flat_hash_map is not
          // thread-safe even for different keys. We never call this computation
          // concurrently for the same producer, so it's guaranteed that we
          // don't override any value.
          {
            absl::WriterMutexLock lock(can_fuse_cache_mutex_);
            can_fuse_cache_[producer].insert_or_assign(consumer,
                                                       fusion_decision);
          }

          return fusion_decision;
        });
  }

  // Checks whether any operand of `consumer` is reachable from `producer`
  // following user edges in the HLO graph. If that is the case, we would
  // introduce a cycle by fusing `producer` into `consumer`.
  bool OperandReachableFromProducer(const HloInstruction* producer,
                                    const HloInstruction* consumer) {
    for (const auto* consumer_operand : consumer->operands()) {
      CHECK(reachability_->IsPresent(consumer_operand) &&
            reachability_->IsPresent(producer))
          << "Reachability map is incomplete. This should never "
             "happen.";
      if (producer != consumer_operand &&
          reachability_->IsReachable(producer, consumer_operand)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] tsl::Future<std::vector<HloInstruction*>>
  FindPossibleConsumersForTritonMultiOutputFusionAsync(
      HloInstruction* producer, tsl::Executor* absl_nullable tiling_executor) {
    // The empty results below are spelled out because `return {}` would
    // default-construct an invalid future rather than a ready empty vector.
    if (!triton_multi_output_fusion_enabled_) {
      return std::vector<HloInstruction*>{};
    }
    // Don't fuse across a root instruction. There are situations when a root
    // instruction is not the last in the computation. Instructions after the
    // root are not necessary dead. They can be inputs to instructions with side
    // effects, like outfeed.
    if (producer == producer->parent()->root_instruction()) {
      return std::vector<HloInstruction*>{};
    }
    std::vector<tsl::Future<HloInstruction*>> candidates;
    for (HloInstruction* user : producer->users()) {
      if (IsFusibleBitcast(*user)) {
        continue;
      }
      candidates.push_back(
          CanFuseTritonAsync(producer, user, /*use_multi_output_fusion=*/true,
                             tiling_executor)
              .Map([user](const FusionDecision& decision) -> HloInstruction* {
                return decision ? user : nullptr;
              }));
    }

    // `tsl::JoinFutures` returns an invalid future for an empty span.
    if (candidates.empty()) {
      return std::vector<HloInstruction*>{};
    }
    return tsl::JoinFutures(absl::MakeSpan(candidates))
        .Map([this, producer](const std::vector<HloInstruction*>& results) {
          std::vector<HloInstruction*> possible_consumers;
          for (HloInstruction* user : results) {
            if (user != nullptr &&
                !OperandReachableFromProducer(producer, user)) {
              possible_consumers.push_back(user);
            }
          }
          return possible_consumers;
        });
  }

  FusionDecision CanFuseTritonMultiOutputWithSingleUser(
      HloInstruction* producer,
      const std::vector<HloInstruction*>& possible_consumers) {
    if (possible_consumers.empty()) {
      return FusionDecision::Forbid("No users to fuse");
    }

    if (possible_consumers.size() != 1) {
      // TODO(b/390559452): If there are several possible consumers to fuse
      // with, decide which one is best. Also depends on what further fusions
      // might be possible, needs checking the reachability graph.
      return FusionDecision::Forbid("more than one consumer to fuse with");
    }
    return FusionDecision::Allow();
  }

  // Records that `producer` cannot be fused into `user`.
  void RecordUnfusableUser(HloInstruction* producer, HloInstruction* user,
                           const FusionDecision& fusion_decision) {
    VLOG(10) << "Cannot fuse " << producer->name() << " with " << user->name()
             << ", because: " << fusion_decision.Explain();
    if (dump_fusion_visualization_) {
      RegisterFusionState(
          *computation_,
          absl::StrCat("Cannot fuse producer |", producer->name(),
                       "| with consumer |", user->name(),
                       "|: ", fusion_decision.Explain()),
          *user, producer);
    }
  }

  [[nodiscard]] tsl::Future<FusionDecision> CanFuseWithAllNonBitcastUsersAsync(
      HloInstruction* producer, tsl::Executor* absl_nullable tiling_executor) {
    absl::Span<HloInstruction* const> users =
        absl::MakeConstSpan(producer->users());
    if (users.empty()) {
      return FusionDecision::Forbid("No users to fuse");
    }
    if (!dump_fusion_visualization_) {
      if (producer == producer->parent()->root_instruction()) {
        return FusionDecision::Forbid(
            "not fusing into the output of the root instruction");
      }
      if (!IsFusibleCached(*producer)) {
        return FusionDecision::Forbid("the producer is not fusible");
      }
      // Fast-reject in O(users) before launching any expensive Triton tiling
      // searches or native cost checks on earlier sibling users when ANY
      // non-bitcast user is unfusible (e.g. a cuBLAS kCustomCall, kTuple root,
      // or kOptimizationBarrier).
      bool has_non_bitcast = false;
      for (const HloInstruction* user : users) {
        if (IsFusibleBitcast(*user)) {
          continue;
        }
        has_non_bitcast = true;
        if (!IsFusibleCached(*user)) {
          return FusionDecision::Forbid("the consumer is not fusible");
        }
      }
      if (!has_non_bitcast) {
        return FusionDecision::Forbid(
            "not fusing because there are only bitcast users");
      }
      // Fast-reject if ANY non-bitcast user already has a cached `Forbid`
      // (skip for single-user producers since `CheckUsersFrom` immediately
      // checks `can_fuse_cache_` for that user).
      if (users.size() > 1) {
        absl::ReaderMutexLock lock(can_fuse_cache_mutex_);
        auto producer_it = can_fuse_cache_.find(producer);
        if (producer_it != can_fuse_cache_.end()) {
          for (const HloInstruction* user : users) {
            if (IsFusibleBitcast(*user)) {
              continue;
            }
            auto it = producer_it->second.find(user);
            if (it != producer_it->second.end() && !it->second) {
              return it->second;
            }
          }
        }
      }
      // If `producer` has multiple users and is not a Triton fusion itself,
      // check cheap synchronous native consumers before triggering expensive
      // Triton tiling searches on sibling Triton consumers.
      if (users.size() > 1 && !IsGenericTritonCached(producer) &&
          !triton_heroless_fusion_enabled_) {
        bool has_triton_user = false;
        for (const HloInstruction* user : users) {
          if (!IsFusibleBitcast(*user) && IsGenericTritonCached(user)) {
            has_triton_user = true;
            break;
          }
        }
        if (has_triton_user) {
          for (HloInstruction* user : users) {
            if (IsFusibleBitcast(*user) || IsGenericTritonCached(user)) {
              continue;
            }
            tsl::Future<FusionDecision> decision_future =
                CanFuseCachedAsync(producer, user, tiling_executor);
            if (decision_future.IsKnownReady()) {
              FusionDecision decision =
                  AwaitFusionDecision(std::move(decision_future));
              if (!decision) {
                RecordUnfusableUser(producer, user, decision);
                return decision;
              }
            }
          }
        }
      }
    } else if (absl::c_all_of(users, [&](const HloInstruction* user) {
                 return IsFusibleBitcast(*user);
               })) {
      return FusionDecision::Forbid(
          "not fusing because there are only bitcast users");
    }
    return CheckUsersFrom(producer, /*index=*/0, tiling_executor);
  }

  // Walks the users of `producer` in order starting at `index`, stopping at the
  // first one that `producer` cannot be fused into.
  [[nodiscard]] tsl::Future<FusionDecision> CheckUsersFrom(
      HloInstruction* producer, size_t index,
      tsl::Executor* absl_nullable tiling_executor) {
    absl::Span<HloInstruction* const> users =
        absl::MakeConstSpan(producer->users());
    for (size_t i = index; i < users.size(); ++i) {
      HloInstruction* user = users[i];
      if (IsFusibleBitcast(*user)) {
        continue;
      }

      tsl::Future<FusionDecision> decision_future =
          CanFuseCachedAsync(producer, user, tiling_executor);
      if (!decision_future.IsKnownReady()) {
        // Suspend, and resume the walk once the decision arrives.
        return decision_future.Map(
            [this, producer, user, i, tiling_executor](
                const FusionDecision& fusion_decision)
                -> tsl::Future<FusionDecision> {
              if (!fusion_decision) {
                RecordUnfusableUser(producer, user, fusion_decision);
                return fusion_decision;
              }
              return CheckUsersFrom(producer, i + 1, tiling_executor);
            });
      }

      // Does not block: the future is already resolved.
      FusionDecision fusion_decision =
          AwaitFusionDecision(std::move(decision_future));
      if (!fusion_decision) {
        RecordUnfusableUser(producer, user, fusion_decision);
        return fusion_decision;
      }
    }
    return FusionDecision::Allow();
  }

  // Store computation for cost analysis.
  HloComputation* computation_;

  const se::DeviceDescription* device_info_;

  // Cost Analysis that is used to estimate the cost of a fusion. Populated
  // lazily on structural cache misses under `cost_analysis_mutex_`.
  std::unique_ptr<GpuHloCostAnalysis> cost_analysis_;
  absl::Mutex cost_analysis_mutex_;
  std::vector<const HloInstruction*> cost_analyzed_vec_
      ABSL_GUARDED_BY(cost_analysis_mutex_);

  // Combined performance model.
  CombinedGpuPerformanceModel combined_gpu_performance_model_;

  // The priority queue of producers, implemented as a zero-allocation indexed
  // binary max-heap ordered by `(priority, unique_id)`.
  IndexedPriorityQueue producer_priority_queue_;

  // Stores a mapping from the producer to the preferred consumer to fuse into.
  // This is only used in case that we want to use ProducerConsumer multi-output
  // fusion.
  absl::flat_hash_map<HloInstruction*, HloInstruction*> preferred_consumer_
      ABSL_GUARDED_BY(preferred_consumer_mutex_);
  absl::Mutex preferred_consumer_mutex_;

  // The current producer being visited.
  HloInstruction* current_producer_;

  // The current consumers being visited.
  std::vector<HloInstruction*> current_consumers_;

  // Stamped O(1)-deduped list of producers whose priorities need to be updated.
  // Their priorities changed because neighbors got fused; updates are batched
  // until `current_consumers_` finishes to avoid redundant priority updates.
  std::vector<HloInstruction*> to_update_list_;
  std::vector<uint32_t> to_update_stamp_;
  uint32_t cur_update_stamp_ = 1;
  // Newly created or modified fusion instructions whose standalone performance
  // model cache entries need to be updated before recomputing priorities.
  absl::InlinedVector<HloInstruction*, 4> updated_fusions_list_;
  absl::flat_hash_map<HloInstruction*, absl::InlinedVector<HloInstruction*, 2>>
      operands_to_new_consumers_;
  absl::flat_hash_map<HloInstruction*, GpuPerformanceModel::RunTimes>
      operands_to_removed_consumers_runtimes_;
  // Reusable scratch buffer to avoid per-merge vector allocations in
  // `ComputeAndSetPriorities()`.
  std::vector<Priority> priorities_buf_;
  // Lock-free per-computation consumer fused runtime table maintained only for
  // high-fan-out producers (`user_count() >= kMinUsersForIncrementalUpdate`)
  // so `ComputeRuntimesOfRemovedConsumers` avoids locking and copying from
  // `GpuPerformanceModelCache`.
  absl::flat_hash_map<
      const HloInstruction*,
      absl::flat_hash_map<const HloInstruction*, CachedConsumerRuntime>>
      local_consumer_fused_times_;
  absl::Mutex local_consumer_fused_times_mutex_;
  // Proto with structured logs of fusion decisions. Used only for debugging. If
  // null, logging is disabled.
  FusionProcessDumpProto* fusion_process_dump_;
  absl::Mutex fusion_process_dump_mutex_;

  tsl::thread::ThreadPool* thread_pool_;

  // Executor that the per-tiling-candidate cost model evaluations are fanned
  // out onto, or null to evaluate them inline. See `TilingSearchExecutor` for
  // why fanning out requires both a thread pool and an MLIRContext pool.
  tsl::Executor* absl_nullable tiling_search_executor_;

  HloFusionAnalysisCache& fusion_analysis_cache_;

  // Module-wide canonical local structural caches shared across computations.
  PriorityFusionStructuralCache& structural_cache_;

  // Caches result of can_fuse for a (producer, consumer) pair. A cache entry is
  // invalidated if producer or consumer is modified.
  absl::flat_hash_map<
      const HloInstruction*,
      absl::flat_hash_map<const HloInstruction*, FusionDecision>>
      can_fuse_cache_;
  absl::Mutex can_fuse_cache_mutex_;

  struct LocalStructSlot {
    const HloInstruction* instr = nullptr;
    LocalStructInfo info;
  };

  const LocalStructInfo* FindLocalStructInfo(
      const HloInstruction* instr) const {
    const int32_t lid = instr->local_id();
    if (lid >= 0 &&
        static_cast<size_t>(lid) < local_struct_info_vec_.size()) {
      const LocalStructSlot& slot =
          local_struct_info_vec_[static_cast<size_t>(lid)];
      if (slot.instr == instr && slot.info.local_id >= 0 &&
          (slot.info.canonical_operand_order.empty() ||
           slot.info.canonical_operand_order.size() ==
               static_cast<size_t>(instr->operand_count()))) {
        return &slot.info;
      }
    }
    return nullptr;
  }

  std::optional<ExactInstructionKey> MakeExactInstructionKey(
      const HloInstruction* instr) const {
    const LocalStructInfo* info = FindLocalStructInfo(instr);
    if (info == nullptr) {
      return std::nullopt;
    }
    return ExactInstructionKey{
        info->local_id,
        ComputeOperandAliasingSignature(instr, info->canonical_operand_order),
        static_cast<uint8_t>(IsUnfusedBadTranspose(instr) ? 1 : 0)};
  }

  std::optional<ExactFusionKey> MakeExactFusionKeyWithProdInfo(
      const HloInstruction* producer, const LocalStructInfo* prod_info,
      const HloInstruction* consumer, bool allow_mof, bool is_triton) const {
    if (prod_info == nullptr) {
      return std::nullopt;
    }
    const LocalStructInfo* cons_info = FindLocalStructInfo(consumer);
    if (cons_info == nullptr) {
      return std::nullopt;
    }
    const uint8_t flags = static_cast<uint8_t>(
        (allow_mof ? 1 : 0) | (is_triton ? 2 : 0) |
        (IsUnfusedBadTranspose(producer) ? 4 : 0) |
        (IsUnfusedBadTranspose(consumer) ? 8 : 0));
    return ExactFusionKey{
        prod_info->local_id, cons_info->local_id,
        ComputePairOperandAliasingSignature(
            producer, prod_info->canonical_operand_order, consumer,
            cons_info->canonical_operand_order),
        flags};
  }

  std::optional<ExactFusionKey> MakeExactFusionKey(
      const HloInstruction* producer, const HloInstruction* consumer,
      bool allow_mof, bool is_triton) const {
    return MakeExactFusionKeyWithProdInfo(
        producer, FindLocalStructInfo(producer), consumer, allow_mof,
        is_triton);
  }

  TiledCacheKey MakeTiledCacheKey(const HloInstruction* producer,
                                  const HloInstruction* consumer,
                                  bool use_multi_output_fusion) const {
    if (auto exact_key = MakeExactFusionKey(
            producer, consumer, use_multi_output_fusion, /*is_triton=*/true);
        exact_key.has_value()) {
      return TiledCacheKey{/*is_exact=*/true, std::move(*exact_key), {}};
    }
    return TiledCacheKey{
        /*is_exact=*/false,
        {},
        FallbackTiledId{producer->unique_id(), consumer->unique_id(),
                        use_multi_output_fusion}};
  }

  HloFusionAnalysis::EmitterFusionKind GetEmitterFusionKind(
      const HloInstruction& instr) {
    auto exact_key = MakeExactInstructionKey(&instr);
    if (exact_key.has_value()) {
      absl::ReaderMutexLock lock(
          structural_cache_.exact_emitter_kind_cache_mutex);
      const auto& cache = structural_cache_.exact_emitter_kind_cache;
      auto it = cache.find(*exact_key);
      if (it != cache.end()) {
        return it->second;
      }
    }
    cache_dirty_.MarkRelaxed(&instr, kDirtyFusionAnalysis);
    HloFusionAnalysis::EmitterFusionKind kind =
        fusion_analysis_cache_.Get(instr).emitter_fusion_kind();
    if (exact_key.has_value()) {
      absl::WriterMutexLock lock(
          structural_cache_.exact_emitter_kind_cache_mutex);
      structural_cache_.exact_emitter_kind_cache.emplace(*exact_key, kind);
    }
    return kind;
  }

  HloFusionAnalysis::EmitterFusionKind GetFusedEmitterFusionKind(
      const HloInstruction& producer, const HloInstruction& consumer,
      const ExactFusionKey* precomputed_key = nullptr) {
    const std::optional<ExactFusionKey> local_key =
        precomputed_key != nullptr
            ? std::nullopt
            : MakeExactFusionKey(&producer, &consumer, /*allow_mof=*/false,
                                 /*is_triton=*/IsGenericTritonCached(&producer) ||
                                     IsGenericTritonCached(&consumer));
    const ExactFusionKey* exact_key =
        precomputed_key != nullptr
            ? precomputed_key
            : (local_key.has_value() ? &*local_key : nullptr);
    if (exact_key != nullptr) {
      absl::ReaderMutexLock lock(
          structural_cache_.exact_emitter_kind_cache_mutex);
      const auto& cache = structural_cache_.exact_fused_emitter_kind_cache;
      auto it = cache.find(*exact_key);
      if (it != cache.end()) {
        return it->second;
      }
    }
    cache_dirty_.MarkRelaxed(&producer, kDirtyFusionAnalysis);
    cache_dirty_.MarkRelaxed(&consumer, kDirtyFusionAnalysis);
    HloFusionAnalysis::EmitterFusionKind kind =
        fusion_analysis_cache_.Get(producer, consumer).emitter_fusion_kind();
    if (exact_key != nullptr) {
      absl::WriterMutexLock lock(
          structural_cache_.exact_emitter_kind_cache_mutex);
      structural_cache_.exact_fused_emitter_kind_cache.emplace(*exact_key,
                                                               kind);
    }
    return kind;
  }

  // Main-thread-only per-computation local_id-indexed tables (read-only during
  // parallel `ComputePrioritiesInto`, updated only on the main thread).
  std::vector<LocalStructSlot> local_struct_info_vec_;
  std::vector<InstrRuntimeSlot> instr_runtime_vec_;
  AtomicByteArray cache_dirty_;
  PendingMergeContext merge_ctx_;
  LocalStructScratch local_struct_scratch_;
  QueueL1Cache l1_cache_;

  // Cache for `FusionFitsInBudget` to avoid recomputing expensive properties
  // like shared memory usage or number of unnested reductions of fusion nodes.
  FusionInfoCache fusion_info_cache_;

  // Cached flag for `xla_gpu_unsupported_enable_triton_multi_output_fusion`.
  // When false, skips building `reachability_` and locking
  // `preferred_consumer_mutex_`.
  bool triton_multi_output_fusion_enabled_;

  // Allows evaluation of whether an HloInstruction is an ancestor of another
  // HloInstruction. Lazily initialized only when
  // `triton_multi_output_fusion_enabled_` is true.
  std::unique_ptr<HloDfsReachability> reachability_;

  // If true, redirect all fusion decisions to Triton fusion.
  bool triton_heroless_fusion_enabled_;

  const AliasInfo* alias_info_;

  bool dump_fusion_visualization_;
};

}  // namespace

// Return true, if instr is a small constant.
//
// There is not single definition for what is a small constant in XLA.
// ThunkEmitter::EmitConstant treats as small only constants of 1 element.
// HloPrintOptions::print_large_constants is effective for constants larger
// than 10 elements.
//
// This function matches the emitter logic.
bool IsSmallConstant(const HloInstruction* instr) {
  return HloPredicateIsOp<HloOpcode::kConstant>(instr) &&
         instr->shape().IsArray() && ShapeUtil::ElementsIn(instr->shape()) <= 1;
}

bool PriorityFusion::ConsumeFuel(HloInstruction* producer,
                                 HloInstruction* consumer) {
  return xla::ConsumeFuel(name(), /*ran_out_of_fuel_msg=*/[&] {
    return absl::StrFormat("Not fusing producer %s with consumer %s",
                           producer->name(), consumer->name());
  });
}

FusionDecision PriorityFusion::CanFuseConstant(const HloInstruction* constant,
                                               const HloInstruction* user) {
  // If user is a scatter, verify that we can fuse the constant correctly.
  if (auto fusion_decision = CanEmitInputFusedScatter(*constant, *user);
      !fusion_decision) {
    return fusion_decision;
  }

  // If user is a Triton fusion, verify that the constant is supported
  // by Triton.
  //
  // Note: `IsFusible` should not be used for Triton fusions. Generally,
  // `IsFusible` returns `false` for Triton fusions, because Triton fusions have
  // kCustom fusion kind, but sometimes `IsFusible` will return `true` if the
  // fusion contains only elementwise instructions.
  // We can always fuse a producer into Triton fusions if the producer is
  // supported by Triton, so it's enough to check if the constant is supported.
  if (IsGenericTritonFusion(*user)) {
    return IsTritonSupportedInstruction(*constant,
                                        device_info_.gpu_compute_capability());
  }

  // Verify that the user is fusible.
  if (!IsFusible(*user)) {
    return FusionDecision::Forbid("User is not fusible");
  }

  return FusionDecision::Allow();
}

absl::StatusOr<bool> PriorityFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("PriorityFusion::RunImpl");
  bool dump_enabled =
      DumpingEnabledForHloPass(name(), module->config().debug_options());
  if (dump_enabled) {
    fusion_process_dump_ = std::make_unique<FusionProcessDumpProto>();
    *fusion_process_dump_->mutable_gpu_device_info() = device_info_.ToProto();
  }

  // Compute the computations within which more fusion is possible.
  auto fusible_computations =
      GetFusibleComputations(*module, execution_threads);

  if (dump_enabled) {
    fusion_process_dump_->set_hlo_module_before_fusion(
        module->ToString(HloPrintOptions::ShortParsable()));
  }

  bool triton_heroless_fusion_enabled =
      module->config()
          .debug_options()
          .xla_gpu_experimental_enable_triton_heroless_priority_fusion();

  PriorityFusionStructuralCache structural_cache;

  auto run_computation =
      [&](HloComputation* computation,
          tsl::thread::ThreadPool* worker_thread_pool,
          mlir::MLIRContext* worker_mlir_context,
          MlirContextPool* worker_mlir_context_pool,
          HloFusionAnalysisCache& local_fusion_analysis_cache,
          absl::Mutex* module_mutation_mu) -> absl::StatusOr<bool> {
    CHECK(!computation->IsFusionComputation());
    bool comp_changed = false;

    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<PriorityFusionQueue> fusion_queue,
        PriorityFusionQueue::Create(
            computation, cost_analysis_options_, &device_info_,
            fusion_process_dump_.get(), worker_thread_pool,
            worker_mlir_context, local_fusion_analysis_cache, structural_cache,
            triton_heroless_fusion_enabled, alias_info_,
            worker_mlir_context_pool));

    struct PreFusionConsumerInfo {
      HloInstruction* consumer;
      int64_t unique_id;
      int32_t local_id;
    };

    while (fusion_queue->DequeueNextProducer()) {
      auto producer = fusion_queue->current_producer();

      auto preferred_consumer = fusion_queue->GetPreferredConsumer(producer);
      absl::Span<HloInstruction* const> consumers =
          fusion_queue->current_consumers();
      bool use_multi_output_fusion = preferred_consumer.has_value();
      const int64_t pre_fusion_producer_id = producer->unique_id();
      const int32_t pre_fusion_producer_lid = producer->local_id();
      absl::InlinedVector<PreFusionConsumerInfo, 4> pre_fusion_consumers;
      auto tiled_runtime_data_list =
          fusion_queue->GetCurrentTiledRunTimeDataMap(use_multi_output_fusion);
      absl::InlinedVector<std::pair<HloInstruction*, EstimateRunTimeData>, 4>
          seeded_triton_runtimes;

      for (auto* consumer : consumers) {
        // Don't fuse into single bitcasts. We ignore them in the check
        // CanFuseWithAllNonBitcastUsers(), so we need to check it here.
        if (IsFusibleBitcast(*consumer)) {
          continue;
        }
        {
          absl::MutexLockMaybe lock(module_mutation_mu);
          if (!ConsumeFuel(producer, consumer)) {
            continue;
          }
        }

        VLOG(5) << "next: " << consumer->name() << "(" << consumer << ") + "
                << producer->name() << "(" << producer << ")";

        const int64_t consumer_pre_fusion_id = consumer->unique_id();
        const int32_t consumer_pre_fusion_lid = consumer->local_id();
        pre_fusion_consumers.push_back(
            {consumer, consumer_pre_fusion_id, consumer_pre_fusion_lid});
        const TiledRunTimeData* tiled_data = nullptr;
        for (const auto& [tiled_cons, data] : tiled_runtime_data_list) {
          if (tiled_cons == consumer) {
            tiled_data = &data;
            break;
          }
        }
        const bool is_triton_fusion = tiled_data != nullptr;
        const HloInstruction::FusionKind fusion_kind =
            fusion_queue->PreFusionAndGetKind(
                producer, consumer, use_multi_output_fusion, is_triton_fusion,
                is_triton_fusion ? &tiled_data->block_level_parameters
                                 : nullptr);
        HloInstruction* fusion_instruction = nullptr;
        {
          // Serialize HLO module/computation mutations (AddEmbeddedComputation,
          // RemoveEmbeddedComputation, NameUniquer, caller/callee maps) while
          // keeping all analysis, cost-model, and tiling work lock-free.
          absl::MutexLockMaybe lock(module_mutation_mu);
          fusion_instruction = FuseWithKind(producer, consumer, fusion_kind,
                                            use_multi_output_fusion);
          if (is_triton_fusion) {
            ABSL_RETURN_IF_ERROR(fusion_instruction->set_backend_config(
                GetTritonGpuBackendConfig(
                    tiled_data->block_level_parameters)));
            if (fusion_instruction->fusion_kind() !=
                HloInstruction::FusionKind::kCustom) {
              fusion_instruction->set_fusion_kind(
                  HloInstruction::FusionKind::kCustom);
            }
          }
        }
        if (is_triton_fusion) {
          seeded_triton_runtimes.emplace_back(fusion_instruction,
                                              tiled_data->runtime_data);
        }
        fusion_queue->OnFusingInstruction(fusion_instruction, producer,
                                          consumer, consumer_pre_fusion_lid,
                                          is_triton_fusion);

        comp_changed = true;
      }

      fusion_queue->ComputeRuntimesOfRemovedConsumers();
      if (use_multi_output_fusion || producer->user_count() == 0) {
        fusion_queue->InvalidateCaches(producer, pre_fusion_producer_lid,
                                       pre_fusion_producer_id);
        fusion_queue->RemoveInstruction(producer, pre_fusion_producer_lid);
        // When we use ProducerConsumer multi-output fusion, `producer` will
        // have been removed already.
        if (!use_multi_output_fusion) {
          absl::MutexLockMaybe lock(module_mutation_mu);
          producer->DetachFromOperandsAndUsers();
          ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(producer));
        }
      }

      for (const PreFusionConsumerInfo& info : pre_fusion_consumers) {
        fusion_queue->InvalidateCaches(info.consumer, info.local_id,
                                       info.unique_id);
      }
      for (const auto& [fusion_instr, runtime_data] : seeded_triton_runtimes) {
        fusion_queue->SeedTritonRuntimeData(fusion_instr, runtime_data);
      }
      ABSL_RETURN_IF_ERROR(fusion_queue->UpdatePriorities());
    }

    // Fuse all constants.
    std::vector<HloInstruction*> constants;
    for (auto* instruction : computation->instructions()) {
      // Small constants should be fused, because they can be folded and
      // codegened efficiently.
      // Fusing large constants doesn't give much benefits, because they're
      // treated like parameters and read from global memory anyway. Fusion
      // and duplication of large constants can, however, cause problems if we
      // want to dump hlo and parse back, because in that case duplicated
      // constants will be filled with different data.
      if (IsSmallConstant(instruction)) {
        constants.push_back(instruction);
      }
    }

    for (auto* constant : constants) {
      auto users = constant->users();
      std::optional<bool> triton_supported_const;
      for (auto* user : users) {
        const bool is_triton_user = fusion_queue->IsGenericTritonCached(user);
        if (is_triton_user) {
          if (CanEmitInputFusedScatter(*constant, *user)) {
            if (!triton_supported_const.has_value()) {
              triton_supported_const = static_cast<bool>(
                  IsTritonSupportedInstruction(
                      *constant, device_info_.gpu_compute_capability()));
            }
            if (*triton_supported_const) {
              absl::MutexLockMaybe lock(module_mutation_mu);
              FuseWithKind(constant, user, HloInstruction::FusionKind::kCustom,
                           /*use_multi_output_fusion=*/false);
              comp_changed = true;
            }
          }
        } else if (CanEmitInputFusedScatter(*constant, *user) &&
                   fusion_queue->IsFusibleCached(*user)) {
          // Fusing a 1-element scalar constant into `user` never changes the
          // consumer's emitter/fusion kind (a scalar constant is never a hero
          // or non-elementwise user of a hero), so query the cached emitter
          // kind of `user` instead of constructing a fresh HloFusionAnalysis.
          const HloInstruction::FusionKind kind =
              fusion_queue->GetConstantFusedFusionKind(user);
          absl::MutexLockMaybe lock(module_mutation_mu);
          FuseWithKind(constant, user, kind, /*use_multi_output_fusion=*/false);
          comp_changed = true;
        }
      }
    }
    return comp_changed;
  };

  const int num_pool_threads =
      thread_pool_ != nullptr ? thread_pool_->NumThreads() : 0;
  const size_t num_large_computations = absl::c_count_if(
      fusible_computations, [](const HloComputation* comp) {
        return comp->instruction_count() >= 128;
      });
  const bool parallelize_computations =
      thread_pool_ != nullptr && num_pool_threads >= 2 &&
      mlir_context_pool_ != nullptr && !dump_enabled &&
      !module->config().debug_options().xla_dump_fusion_visualization() &&
      thread_pool_->CurrentThreadId() == -1 &&
      fusible_computations.size() >= 2 && num_large_computations >= 2;

  bool changed = false;
  if (parallelize_computations) {
    // Sort descending by instruction count so the largest computation starts
    // immediately on the calling thread (which retains `thread_pool_` for bulk
    // `ComputePriorities` batches) while the remaining computations run
    // concurrently on background workers, sharing `structural_cache`.
    absl::c_stable_sort(fusible_computations, [](const HloComputation* a,
                                                 const HloComputation* b) {
      return a->instruction_count() > b->instruction_count();
    });

    const size_t num_comps = fusible_computations.size();
    // Reserve at least half the pool (and at least 1 thread) so the calling
    // thread's bulk `ComputePriorities` and any shared in-flight tiling
    // futures never starve on pool threads.
    const size_t max_bg_workers =
        std::max<size_t>(1, static_cast<size_t>(num_pool_threads) / 2);
    const size_t num_bg_workers = std::min(num_comps - 1, max_bg_workers);

    absl::Mutex module_mutation_mu;
    std::vector<absl::StatusOr<bool>> comp_results(num_comps, false);
    std::atomic<size_t> next_comp_index{1};
    absl::BlockingCounter bg_done(num_bg_workers);

    for (size_t w = 0; w < num_bg_workers; ++w) {
      thread_pool_->Schedule([&]() {
        // Destroy `borrowed_ctx` and `local_fusion_analysis_cache` BEFORE
        // signaling `bg_done` so neither can reference `mlir_context_pool_` or
        // `device_info_` after `PriorityFusion::RunImpl` returns.
        {
          absl::StatusOr<PooledOrFallbackMlirContext> borrowed_ctx =
              BorrowMlirContextOr(mlir_context_pool_, nullptr);
          HloFusionAnalysisCache local_fusion_analysis_cache(device_info_);
          while (true) {
            const size_t idx =
                next_comp_index.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_comps) {
              break;
            }
            if (!borrowed_ctx.ok()) {
              comp_results[idx] = borrowed_ctx.status();
              continue;
            }
            comp_results[idx] = run_computation(
                fusible_computations[idx],
                /*worker_thread_pool=*/nullptr, borrowed_ctx->get(),
                /*worker_mlir_context_pool=*/nullptr,
                local_fusion_analysis_cache, &module_mutation_mu);
            local_fusion_analysis_cache.Clear();
          }
        }
        bg_done.DecrementCount();
      });
    }

    // Run the largest computation on the calling thread, then help drain any
    // remaining computations before joining background workers.
    {
      HloFusionAnalysisCache main_fusion_analysis_cache(device_info_);
      comp_results[0] = run_computation(
          fusible_computations[0], thread_pool_, mlir_context_,
          mlir_context_pool_, main_fusion_analysis_cache, &module_mutation_mu);
      main_fusion_analysis_cache.Clear();
      while (true) {
        const size_t idx =
            next_comp_index.fetch_add(1, std::memory_order_relaxed);
        if (idx >= num_comps) {
          break;
        }
        comp_results[idx] = run_computation(
            fusible_computations[idx], thread_pool_, mlir_context_,
            mlir_context_pool_, main_fusion_analysis_cache,
            &module_mutation_mu);
        main_fusion_analysis_cache.Clear();
      }
    }

    bg_done.Wait();

    for (size_t i = 0; i < num_comps; ++i) {
      ABSL_ASSIGN_OR_RETURN(bool comp_changed, comp_results[i]);
      changed |= comp_changed;
    }
  } else {
    for (auto* computation : fusible_computations) {
      ABSL_ASSIGN_OR_RETURN(
          bool comp_changed,
          run_computation(computation, thread_pool_, mlir_context_,
                          mlir_context_pool_, fusion_analysis_cache_,
                          /*module_mutation_mu=*/nullptr));
      changed |= comp_changed;
    }
  }

  // FusionAnalysis cache uses unique_id as key. IDs are only unique inside one
  // module. It's important to fully clear the cache if the same instance of the
  // pass will be called on a different module.
  fusion_analysis_cache_.Clear();

  if (dump_enabled) {
    DumpPerModuleProtobufToFile(*module, *fusion_process_dump_,
                                module->config().debug_options(),
                                "priority_fusion_dump");
  }

  return changed;
}

HloInstruction::FusionKind PriorityFusion::ChooseKind(
    const HloInstruction* producer, const HloInstruction* consumer) {
  // Derive kInput/kLoop fusion kinds from fusion analysis. This shouldn't
  // matter but some passes downstream still query these instead of fusion
  // analysis.
  const auto& analysis = fusion_analysis_cache_.Get(*producer, *consumer);
  switch (analysis.emitter_fusion_kind()) {
    case HloFusionAnalysis::EmitterFusionKind::kLoop:
      return HloInstruction::FusionKind::kLoop;
    case HloFusionAnalysis::EmitterFusionKind::kTriton:
    case HloFusionAnalysis::EmitterFusionKind::kCustomFusion:
    case HloFusionAnalysis::EmitterFusionKind::kCuDnn:
    case HloFusionAnalysis::EmitterFusionKind::kSort:
    case HloFusionAnalysis::EmitterFusionKind::kTensorIr:
    case HloFusionAnalysis::EmitterFusionKind::kThreadBlockSpecialized:
      return HloInstruction::FusionKind::kCustom;
    case HloFusionAnalysis::EmitterFusionKind::kConcatenate:
    case HloFusionAnalysis::EmitterFusionKind::kReduction:
    case HloFusionAnalysis::EmitterFusionKind::kTranspose:
    case HloFusionAnalysis::EmitterFusionKind::kScatter:
      return HloInstruction::FusionKind::kInput;
  }
}

HloInstruction* PriorityFusion::Fuse(HloInstruction* producer,
                                     HloInstruction* consumer,
                                     bool use_multi_output_fusion) {
  VLOG(2) << "Fusing " << producer->ToString() << " into "
          << consumer->ToString();

  HloComputation* computation = consumer->parent();
  auto kind = ChooseKind(producer, consumer);
  HloInstruction* fusion_instruction = consumer;

  if (HloPredicateIsNotOp<HloOpcode::kFusion>(fusion_instruction)) {
    fusion_instruction = computation->AddInstruction(
        HloInstruction::CreateFusion(consumer->shape(), kind, consumer));
    CHECK_OK(computation->ReplaceInstruction(consumer, fusion_instruction));
  } else if (kind != fusion_instruction->fusion_kind()) {
    fusion_instruction->set_fusion_kind(kind);
  }

  if (fusion_instruction->fused_instructions_computation()->execution_thread() !=
      computation->execution_thread()) {
    fusion_instruction->set_called_computations_execution_thread(
        computation->execution_thread());
  }

  if (HloPredicateIsOp<HloOpcode::kFusion>(producer)) {
    if (use_multi_output_fusion) {
      fusion_instruction->MergeFusionInstructionIntoMultiOutput(producer);
    } else {
      fusion_instruction->MergeFusionInstruction(producer);
    }
  } else {
    if (use_multi_output_fusion) {
      fusion_instruction->FuseInstructionIntoMultiOutput(producer);
      // MergeFusionInstructionIntoMultiOutput already removes `producer` from
      // the computation. Do the same here, so that we have the invariant that
      // the producer has been cleaned up when multi-output fusion is used.
      CHECK_EQ(0, producer->user_count());
      CHECK_OK(producer->parent()->RemoveInstruction(producer));
    } else {
      fusion_instruction->FuseInstruction(producer);
    }
  }

  if (fusion_instruction != consumer) {
    VLOG(2) << "       created new fusion: " << fusion_instruction->ToString();
  }

  return fusion_instruction;
}

}  // namespace gpu
}  // namespace xla

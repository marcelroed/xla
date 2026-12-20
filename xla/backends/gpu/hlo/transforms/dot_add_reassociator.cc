/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/dot_add_reassociator.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

bool IsSupportedFloatType(PrimitiveType type) {
  switch (type) {
    case F16:
    case BF16:
    case F32:
    case F64:
      return true;
    default:
      return false;
  }
}

bool SameSharding(const HloInstruction* a, const HloInstruction* b) {
  if (a->has_sharding() != b->has_sharding()) {
    return false;
  }
  return !a->has_sharding() || a->sharding() == b->sharding();
}

bool IsEligibleInternalAdd(const HloInstruction* instr,
                           const HloInstruction* root) {
  if (instr->opcode() != HloOpcode::kAdd) {
    return false;
  }
  if (instr != root) {
    if (instr->user_count() != 1) {
      return false;
    }
    if (!instr->control_predecessors().empty() ||
        !instr->control_successors().empty()) {
      return false;
    }
  }
  if (!ShapeUtil::Equal(instr->shape(), root->shape())) {
    return false;
  }
  if (!SameSharding(instr, root)) {
    return false;
  }
  return true;
}

bool IsSliceSupportedByGemmRewriter(const HloInstruction* slice) {
  for (int64_t start : slice->slice_starts()) {
    if (start != 0) {
      return false;
    }
  }
  for (int64_t stride : slice->slice_strides()) {
    if (stride != 1) {
      return false;
    }
  }
  return true;
}

// Returns true if `instr` is a single-use kDot (or beta==0 cuBLASLt matmul),
// optionally wrapped by single-use bitcast and/or zero-start unit-stride slice,
// matching GemmRewriter::HandleAdd / FuseMatrixBiasAdd.
bool IsSingleUseDotCore(const HloInstruction* instr,
                        PrimitiveType root_element_type) {
  const HloInstruction* cur = instr;
  if (cur->opcode() == HloOpcode::kBitcast) {
    if (cur->user_count() != 1) {
      return false;
    }
    cur = cur->operand(0);
  }
  if (cur->opcode() == HloOpcode::kSlice) {
    if (cur->user_count() != 1 || !IsSliceSupportedByGemmRewriter(cur)) {
      return false;
    }
    cur = cur->operand(0);
  }
  if (cur->user_count() != 1) {
    return false;
  }
  if (cur->shape().element_type() != root_element_type) {
    return false;
  }
  if (ShapeUtil::IsZeroElementArray(cur->shape())) {
    return false;
  }
  if (cur->opcode() == HloOpcode::kDot) {
    return cur->dot_dimension_numbers().lhs_contracting_dimensions_size() > 0;
  }
  if (cur->opcode() == HloOpcode::kCustomCall &&
      (IsCublasLtMatmul(*cur) || IsCublasLtMatmulF8(*cur) ||
       IsCublasLtGroupedMatmul(*cur))) {
    absl::StatusOr<GpuBackendConfig> gpu_cfg =
        cur->backend_config<GpuBackendConfig>();
    if (!gpu_cfg.ok() || !gpu_cfg->has_gemm_backend_config()) {
      return false;
    }
    const GemmBackendConfig& gemm_cfg = gpu_cfg->gemm_backend_config();
    return gemm_cfg.beta() == 0.0 &&
           (gemm_cfg.epilogue() == GemmBackendConfig::DEFAULT ||
            gemm_cfg.epilogue() == GemmBackendConfig::BIAS);
  }
  return false;
}

bool IsVectorBiasBroadcast(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kBroadcast &&
         instr->dimensions().size() == 1;
}

// Returns true if `instr` is an already-paired `add(dot, broadcast_1d)` that
// GemmRewriter::FuseVectorBiasAdd can fold into a `beta == 0, epilogue = BIAS`
// GEMM, which itself remains eligible to absorb a `beta = 1` matrix bias.
bool IsVectorBiasDotAdd(const HloInstruction* instr,
                        PrimitiveType root_element_type) {
  if (instr->opcode() != HloOpcode::kAdd || instr->user_count() != 1) {
    return false;
  }
  const HloInstruction* op0 = instr->operand(0);
  const HloInstruction* op1 = instr->operand(1);
  return (IsSingleUseDotCore(op0, root_element_type) &&
          IsVectorBiasBroadcast(op1)) ||
         (IsSingleUseDotCore(op1, root_element_type) &&
          IsVectorBiasBroadcast(op0));
}

struct AddTreeInfo {
  std::vector<HloInstruction*> leaves;
  absl::flat_hash_map<const HloInstruction*, int> leaf_counts;
  absl::flat_hash_set<const HloInstruction*> internal_add_set;
};

void CollectAddTree(HloInstruction* node, const HloInstruction* root,
                    PrimitiveType elem_type, AddTreeInfo& info) {
  // Treat a non-root `add(dot, vector_bias_broadcast)` as an atomic fusible
  // dot leaf so we never split a vector bias away from its GEMM.
  if (node != root && IsVectorBiasDotAdd(node, elem_type)) {
    info.leaves.push_back(node);
    ++info.leaf_counts[node];
    return;
  }
  if (IsEligibleInternalAdd(node, root)) {
    info.internal_add_set.insert(node);
    CollectAddTree(node->mutable_operand(0), root, elem_type, info);
    CollectAddTree(node->mutable_operand(1), root, elem_type, info);
    return;
  }
  info.leaves.push_back(node);
  ++info.leaf_counts[node];
}

// Simulates bottom-up GemmRewriter matrix-bias matching on the existing tree.
// Returns {fused_add_count, produces_unused_beta0_dot}.
std::pair<int, bool> SimulateGemmRewriterMatches(
    const HloInstruction* node, const AddTreeInfo& info,
    const absl::flat_hash_set<const HloInstruction*>& fusible_dots) {
  if (!info.internal_add_set.contains(node)) {
    return {0, fusible_dots.contains(node)};
  }
  const HloInstruction* lhs = node->operand(0);
  const HloInstruction* rhs = node->operand(1);
  auto [f_lhs, dot_lhs] = SimulateGemmRewriterMatches(lhs, info, fusible_dots);
  auto [f_rhs, dot_rhs] = SimulateGemmRewriterMatches(rhs, info, fusible_dots);
  // GemmRewriter::HandleAdd does not fuse a bare kBroadcast as a matrix bias.
  bool lhs_is_bcast =
      !info.internal_add_set.contains(lhs) &&
      lhs->opcode() == HloOpcode::kBroadcast;
  bool rhs_is_bcast =
      !info.internal_add_set.contains(rhs) &&
      rhs->opcode() == HloOpcode::kBroadcast;
  if ((dot_lhs && !rhs_is_bcast) || (dot_rhs && !lhs_is_bcast)) {
    return {f_lhs + f_rhs + 1, false};
  }
  return {f_lhs + f_rhs, false};
}

HloInstruction* CreateTreeAdd(HloComputation* computation,
                              const HloInstruction* root, HloInstruction* lhs,
                              HloInstruction* rhs) {
  HloInstruction* add = computation->AddInstruction(
      HloInstruction::CreateBinary(root->shape(), HloOpcode::kAdd, lhs, rhs));
  add->set_metadata(root->metadata());
  if (root->has_sharding()) {
    add->set_sharding(root->sharding());
  }
  if (!root->frontend_attributes().map().empty()) {
    add->set_frontend_attributes(root->frontend_attributes());
  }
  return add;
}

absl::StatusOr<bool> RunOnComputation(HloComputation* computation,
                                      int64_t& reassociated_trees,
                                      int64_t& extra_fusable_adds) {
  std::vector<HloInstruction*> post_order =
      computation->MakeInstructionPostOrder();
  absl::flat_hash_map<const HloInstruction*, int64_t> post_order_index;
  post_order_index.reserve(post_order.size());
  for (int64_t i = 0; i < static_cast<int64_t>(post_order.size()); ++i) {
    post_order_index[post_order[i]] = i;
  }

  // Find maximal roots of floating-point `kAdd` trees.
  std::vector<HloInstruction*> add_roots;
  for (HloInstruction* instr : post_order) {
    if (instr->opcode() != HloOpcode::kAdd || !instr->shape().IsArray()) {
      continue;
    }
    const PrimitiveType elem_type = instr->shape().element_type();
    if (!IsSupportedFloatType(elem_type)) {
      continue;
    }
    // Skip if `instr` will be absorbed into a parent `kAdd` tree.
    if (instr->user_count() == 1 &&
        instr->control_predecessors().empty() &&
        instr->control_successors().empty()) {
      const HloInstruction* parent = instr->users()[0];
      if (parent->opcode() == HloOpcode::kAdd &&
          ShapeUtil::Equal(instr->shape(), parent->shape()) &&
          SameSharding(instr, parent) &&
          !IsVectorBiasDotAdd(instr, elem_type)) {
        continue;
      }
    }
    add_roots.push_back(instr);
  }

  bool changed = false;
  for (HloInstruction* root : add_roots) {
    const PrimitiveType elem_type = root->shape().element_type();
    AddTreeInfo info;
    CollectAddTree(root, root, elem_type, info);
    if (info.leaves.size() < 3) {
      continue;
    }

    std::vector<HloInstruction*> dots;
    std::vector<HloInstruction*> others;
    absl::flat_hash_set<const HloInstruction*> fusible_dot_set;
    for (HloInstruction* leaf : info.leaves) {
      bool is_unique_in_tree = info.leaf_counts[leaf] == 1;
      bool is_dot = is_unique_in_tree &&
                    (IsSingleUseDotCore(leaf, elem_type) ||
                     IsVectorBiasDotAdd(leaf, elem_type));
      if (is_dot) {
        dots.push_back(leaf);
        fusible_dot_set.insert(leaf);
      } else {
        others.push_back(leaf);
      }
    }
    if (dots.empty()) {
      continue;
    }

    auto [current_fused, unused_beta0] =
        SimulateGemmRewriterMatches(root, info, fusible_dot_set);

    // Determine whether `others` yields a non-broadcast seed that GemmRewriter
    // can pass as the `beta = 1` C matrix of the first dot.
    bool has_matrix_seed =
        !others.empty() &&
        !(others.size() == 1 && others[0]->opcode() == HloOpcode::kBroadcast);
    int optimal_fused = has_matrix_seed
                            ? static_cast<int>(dots.size())
                            : static_cast<int>(dots.size()) - 1;
    if (optimal_fused <= current_fused) {
      continue;
    }

    // Order leaves by ascending post-order position to minimize peak live
    // memory and keep execution deterministic.
    auto cmp_post_order = [&](const HloInstruction* a,
                              const HloInstruction* b) {
      return post_order_index[a] < post_order_index[b];
    };
    std::stable_sort(dots.begin(), dots.end(), cmp_post_order);
    std::stable_sort(others.begin(), others.end(), cmp_post_order);

    // Build innermost seed from non-dot leaves (or earliest dot if none).
    HloInstruction* acc = nullptr;
    size_t dot_start_idx = 0;
    if (!others.empty()) {
      acc = others[0];
      for (size_t i = 1; i < others.size(); ++i) {
        acc = CreateTreeAdd(computation, root, acc, others[i]);
      }
      // If `others` was a single bare broadcast, pairing it with a dot cannot
      // fuse as matrix bias, so seed with the earliest dot first and add the
      // broadcast at the top only if needed. (Note: `optimal_fused` already
      // accounted for `!has_matrix_seed`, so this branch only runs when
      // `dots.size() - 1 > current_fused`.)
      if (!has_matrix_seed) {
        HloInstruction* bcast = acc;
        acc = dots[0];
        dot_start_idx = 1;
        for (size_t i = dot_start_idx; i < dots.size(); ++i) {
          acc = CreateTreeAdd(computation, root, dots[i], acc);
        }
        acc = CreateTreeAdd(computation, root, acc, bcast);
        dot_start_idx = dots.size();
      }
    } else {
      acc = dots[0];
      dot_start_idx = 1;
    }

    // Chain every remaining fusible dot right-deep onto `acc`:
    //   add(dot_k, add(dot_{k-1}, ... add(dot_1, acc)))
    for (size_t i = dot_start_idx; i < dots.size(); ++i) {
      acc = CreateTreeAdd(computation, root, dots[i], acc);
    }

    if (root->original_value() != nullptr) {
      acc->set_original_value(root->original_value());
    }
    // ReplaceInstruction replaces `root` and recursively removes unused
    // internal `kAdd` operands (leaves remain referenced by the new chain).
    ABSL_RETURN_IF_ERROR(computation->ReplaceInstruction(root, acc));

    ++reassociated_trees;
    extra_fusable_adds += (optimal_fused - current_fused);
    changed = true;
  }

  return changed;
}

}  // namespace

absl::StatusOr<bool> DotAddReassociator::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  int64_t reassociated_trees = 0;
  int64_t extra_fusable_adds = 0;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(
        bool comp_changed,
        RunOnComputation(computation, reassociated_trees, extra_fusable_adds));
    changed |= comp_changed;
  }
  if (changed) {
    VLOG(1) << "DotAddReassociator reassociated " << reassociated_trees
            << " add trees, unlocking " << extra_fusable_adds
            << " additional beta=1 GEMM add fusions.";
  }
  return changed;
}

}  // namespace xla::gpu

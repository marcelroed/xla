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

#include "xla/hlo/transforms/preopt_hlo_cleanup.h"

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/hash/hash.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"

namespace xla {
namespace {

bool HasControlDeps(const HloInstruction* inst) {
  return !inst->control_predecessors().empty() ||
         !inst->control_successors().empty();
}

bool HasCompatibleSharding(const HloInstruction* a, const HloInstruction* b) {
  if (a->has_sharding() != b->has_sharding()) {
    return false;
  }
  if (!a->has_sharding()) {
    return true;
  }
  return a->sharding() == b->sharding();
}

bool IsStaticArrayShape(const Shape& shape) {
  return shape.IsArray() && !shape.is_dynamic();
}

bool IsIdentityPermutation(absl::Span<const int64_t> dims) {
  for (int64_t i = 0; i < static_cast<int64_t>(dims.size()); ++i) {
    if (dims[i] != i) {
      return false;
    }
  }
  return true;
}

int64_t SafeShapeBytes(const Shape& shape) {
  if (!shape.IsArray() || shape.is_dynamic()) {
    return 0;
  }
  return ShapeUtil::ByteSizeOf(shape);
}

// Memoized purity check: returns true if `comp` and all computations it calls
// contain no side-effecting instructions or control dependencies.
bool IsPureComputation(
    const HloComputation* comp,
    absl::flat_hash_map<const HloComputation*, bool>& cache) {
  if (auto it = cache.find(comp); it != cache.end()) {
    return it->second;
  }
  // Insert false transiently to guard against any unexpected recursion.
  cache[comp] = false;
  for (const HloInstruction* inst : comp->instructions()) {
    if (inst->HasSideEffect() || HasControlDeps(inst)) {
      return false;
    }
    for (const HloComputation* called : inst->called_computations()) {
      if (!IsPureComputation(called, cache)) {
        return false;
      }
    }
  }
  cache[comp] = true;
  return true;
}

bool IsNonTrivialComputeOpcode(HloOpcode op) {
  switch (op) {
    case HloOpcode::kIota:
    case HloOpcode::kCompare:
    case HloOpcode::kConvert:
    case HloOpcode::kSin:
    case HloOpcode::kCos:
    case HloOpcode::kExp:
    case HloOpcode::kExpm1:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLogistic:
    case HloOpcode::kTanh:
    case HloOpcode::kSqrt:
    case HloOpcode::kRsqrt:
    case HloOpcode::kCbrt:
    case HloOpcode::kPower:
    case HloOpcode::kDivide:
    case HloOpcode::kSelect:
    case HloOpcode::kDot:
    case HloOpcode::kReduce:
    case HloOpcode::kGather:
      return true;
    default:
      return false;
  }
}

bool ComputationHasNonTrivialCompute(
    const HloComputation* comp,
    absl::flat_hash_map<const HloComputation*, bool>& cache) {
  if (auto it = cache.find(comp); it != cache.end()) {
    return it->second;
  }
  cache[comp] = false;
  for (const HloInstruction* inst : comp->instructions()) {
    if (IsNonTrivialComputeOpcode(inst->opcode())) {
      cache[comp] = true;
      return true;
    }
    for (const HloComputation* called : inst->called_computations()) {
      if (ComputationHasNonTrivialCompute(called, cache)) {
        cache[comp] = true;
        return true;
      }
    }
  }
  return false;
}

bool IsSafeToHoistFromZeroTripWhile(const HloInstruction* inst) {
  // Integer divide/remainder can trap on division by zero if a while loop runs
  // zero times; skip them.
  if ((inst->opcode() == HloOpcode::kDivide ||
       inst->opcode() == HloOpcode::kRemainder) &&
      primitive_util::IsIntegralType(inst->shape().element_type())) {
    return false;
  }
  return true;
}

bool IsWhilePassthroughSlot(const HloInstruction* while_op, int64_t slot) {
  const HloComputation* body = while_op->while_body();
  const HloInstruction* root = body->root_instruction();
  if (root->opcode() != HloOpcode::kTuple || slot >= root->operand_count()) {
    return false;
  }
  const HloInstruction* elem = root->operand(slot);
  return elem->opcode() == HloOpcode::kGetTupleElement &&
         elem->operand(0) == body->parameter_instruction(0) &&
         elem->tuple_index() == slot;
}

bool IsInPlaceMutatingUse(const HloInstruction* user, int64_t op_idx) {
  switch (user->opcode()) {
    case HloOpcode::kScatter:
      return op_idx <
             Cast<HloScatterInstruction>(user)->scatter_operand_count();
    case HloOpcode::kDynamicUpdateSlice:
      return op_idx == 0;
    case HloOpcode::kCustomCall: {
      const auto* cc = Cast<HloCustomCallInstruction>(user);
      for (const auto& pair : cc->output_to_operand_aliasing()) {
        if (pair.second.first == op_idx) {
          return true;
        }
      }
      return false;
    }
    case HloOpcode::kTuple: {
      for (const HloInstruction* tu : user->users()) {
        if (tu->opcode() == HloOpcode::kWhile &&
            !IsWhilePassthroughSlot(tu, op_idx)) {
          return true;
        }
      }
      return false;
    }
    default:
      return false;
  }
}

absl::flat_hash_map<const HloComputation*, int> ComputeComputationUseCounts(
    const HloModule& module) {
  absl::flat_hash_map<const HloComputation*, int> counts;
  for (const HloComputation* comp : module.computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      for (const HloComputation* called : inst->called_computations()) {
        counts[called]++;
      }
    }
  }
  return counts;
}

bool CanSafelyHoistFromWhile(
    const HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts) {
  if (while_op->opcode() != HloOpcode::kWhile) {
    return false;
  }
  if (while_op == while_op->parent()->root_instruction()) {
    return false;
  }
  if (HasControlDeps(while_op) ||
      while_op->operand(0)->opcode() != HloOpcode::kTuple) {
    return false;
  }
  const HloComputation* body = while_op->while_body();
  const HloComputation* cond = while_op->while_condition();
  if (body == nullptr || cond == nullptr || body == cond) {
    return false;
  }
  auto bit = comp_use_counts.find(body);
  auto cit = comp_use_counts.find(cond);
  if (bit == comp_use_counts.end() || bit->second != 1 ||
      cit == comp_use_counts.end() || cit->second != 1) {
    return false;
  }
  if (body->root_instruction()->opcode() != HloOpcode::kTuple) {
    return false;
  }
  for (const HloInstruction* u : while_op->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return false;
    }
  }
  return true;
}

// ============================================================================
// Sub-pass 1: Identity / Composed View & Lossless Convert Simplification
// ============================================================================

enum class ViewConvertMatchKind {
  kNone,
  kIdentityOrComposedView,
  kLosslessChainedConvert,
};

ViewConvertMatchKind ClassifyViewOrConvert(const HloInstruction* inst) {
  if (HasControlDeps(inst) || inst->HasSideEffect() ||
      !IsStaticArrayShape(inst->shape())) {
    return ViewConvertMatchKind::kNone;
  }
  switch (inst->opcode()) {
    case HloOpcode::kBroadcast: {
      const HloInstruction* op = inst->operand(0);
      if (!IsStaticArrayShape(op->shape())) {
        return ViewConvertMatchKind::kNone;
      }
      if (ShapeUtil::Equal(inst->shape(), op->shape()) &&
          IsIdentityPermutation(inst->dimensions()) &&
          HasCompatibleSharding(inst, op)) {
        return ViewConvertMatchKind::kIdentityOrComposedView;
      }
      if (op->opcode() == HloOpcode::kBroadcast && !HasControlDeps(op) &&
          IsStaticArrayShape(op->operand(0)->shape()) &&
          HasCompatibleSharding(inst, op)) {
        return ViewConvertMatchKind::kIdentityOrComposedView;
      }
      return ViewConvertMatchKind::kNone;
    }
    case HloOpcode::kReshape: {
      const HloInstruction* op = inst->operand(0);
      if (!IsStaticArrayShape(op->shape())) {
        return ViewConvertMatchKind::kNone;
      }
      if (ShapeUtil::Equal(inst->shape(), op->shape()) &&
          HasCompatibleSharding(inst, op)) {
        return ViewConvertMatchKind::kIdentityOrComposedView;
      }
      if (op->opcode() == HloOpcode::kReshape && !HasControlDeps(op) &&
          IsStaticArrayShape(op->operand(0)->shape()) &&
          HasCompatibleSharding(inst, op)) {
        return ViewConvertMatchKind::kIdentityOrComposedView;
      }
      return ViewConvertMatchKind::kNone;
    }
    case HloOpcode::kTranspose: {
      const HloInstruction* op = inst->operand(0);
      if (!IsStaticArrayShape(op->shape())) {
        return ViewConvertMatchKind::kNone;
      }
      if (IsIdentityPermutation(inst->dimensions()) &&
          ShapeUtil::Equal(inst->shape(), op->shape()) &&
          HasCompatibleSharding(inst, op)) {
        return ViewConvertMatchKind::kIdentityOrComposedView;
      }
      if (op->opcode() == HloOpcode::kTranspose && !HasControlDeps(op) &&
          IsStaticArrayShape(op->operand(0)->shape()) &&
          HasCompatibleSharding(inst, op)) {
        return ViewConvertMatchKind::kIdentityOrComposedView;
      }
      return ViewConvertMatchKind::kNone;
    }
    case HloOpcode::kConvert: {
      const HloInstruction* op = inst->operand(0);
      if (!IsStaticArrayShape(op->shape())) {
        return ViewConvertMatchKind::kNone;
      }
      if (inst->shape().element_type() == op->shape().element_type() &&
          ShapeUtil::Equal(inst->shape(), op->shape()) &&
          HasCompatibleSharding(inst, op)) {
        return ViewConvertMatchKind::kLosslessChainedConvert;
      }
      if (op->opcode() == HloOpcode::kConvert && !HasControlDeps(op) &&
          IsStaticArrayShape(op->operand(0)->shape())) {
        const HloInstruction* src = op->operand(0);
        PrimitiveType src_ty = src->shape().element_type();
        PrimitiveType mid_ty = op->shape().element_type();
        PrimitiveType dst_ty = inst->shape().element_type();
        if (src_ty == dst_ty &&
            primitive_util::CastPreservesValues(src_ty, mid_ty) &&
            ShapeUtil::Equal(inst->shape(), src->shape()) &&
            HasCompatibleSharding(inst, src)) {
          return ViewConvertMatchKind::kLosslessChainedConvert;
        }
      }
      return ViewConvertMatchKind::kNone;
    }
    default:
      return ViewConvertMatchKind::kNone;
  }
}

absl::StatusOr<bool> SimplifyViewsAndConvertsInComp(HloComputation* comp) {
  bool any_changed = false;
  for (int round = 0; round < 4; ++round) {
    bool round_changed = false;
    std::vector<HloInstruction*> po = comp->MakeInstructionPostOrder();
    for (HloInstruction* inst : po) {
      if (inst == comp->root_instruction() && inst->user_count() > 0) {
        // Still safe to replace even if root, ReplaceAllUsesWith updates root.
      }
      ViewConvertMatchKind kind = ClassifyViewOrConvert(inst);
      if (kind == ViewConvertMatchKind::kNone) {
        continue;
      }

      HloInstruction* replacement = nullptr;
      switch (inst->opcode()) {
        case HloOpcode::kBroadcast: {
          HloInstruction* op = inst->mutable_operand(0);
          if (ShapeUtil::Equal(inst->shape(), op->shape()) &&
              IsIdentityPermutation(inst->dimensions())) {
            replacement = op;
          } else if (op->opcode() == HloOpcode::kBroadcast) {
            std::vector<int64_t> composed_dims;
            composed_dims.reserve(op->dimensions().size());
            for (int64_t d : op->dimensions()) {
              composed_dims.push_back(inst->dimensions(d));
            }
            replacement = comp->AddInstruction(HloInstruction::CreateBroadcast(
                inst->shape(), op->mutable_operand(0), composed_dims));
            replacement->set_metadata(inst->metadata());
            if (inst->has_sharding()) {
              replacement->set_sharding(inst->sharding());
            }
          }
          break;
        }
        case HloOpcode::kReshape: {
          HloInstruction* op = inst->mutable_operand(0);
          if (ShapeUtil::Equal(inst->shape(), op->shape())) {
            replacement = op;
          } else if (op->opcode() == HloOpcode::kReshape) {
            HloInstruction* src = op->mutable_operand(0);
            if (ShapeUtil::Equal(inst->shape(), src->shape()) &&
                HasCompatibleSharding(inst, src)) {
              replacement = src;
            } else {
              replacement = comp->AddInstruction(
                  HloInstruction::CreateReshape(inst->shape(), src));
              replacement->set_metadata(inst->metadata());
              if (inst->has_sharding()) {
                replacement->set_sharding(inst->sharding());
              }
            }
          }
          break;
        }
        case HloOpcode::kTranspose: {
          HloInstruction* op = inst->mutable_operand(0);
          if (IsIdentityPermutation(inst->dimensions())) {
            replacement = op;
          } else if (op->opcode() == HloOpcode::kTranspose) {
            std::vector<int64_t> composed(inst->dimensions().size());
            for (size_t d = 0; d < inst->dimensions().size(); ++d) {
              composed[d] = op->dimensions(inst->dimensions(d));
            }
            HloInstruction* src = op->mutable_operand(0);
            if (IsIdentityPermutation(composed) &&
                ShapeUtil::Equal(inst->shape(), src->shape()) &&
                HasCompatibleSharding(inst, src)) {
              replacement = src;
            } else {
              replacement = comp->AddInstruction(
                  HloInstruction::CreateTranspose(inst->shape(), src,
                                                  composed));
              replacement->set_metadata(inst->metadata());
              if (inst->has_sharding()) {
                replacement->set_sharding(inst->sharding());
              }
            }
          }
          break;
        }
        case HloOpcode::kConvert: {
          HloInstruction* op = inst->mutable_operand(0);
          if (inst->shape().element_type() == op->shape().element_type()) {
            replacement = op;
          } else if (op->opcode() == HloOpcode::kConvert) {
            replacement = op->mutable_operand(0);
          }
          break;
        }
        default:
          break;
      }

      if (replacement != nullptr && replacement != inst) {
        if (inst->original_value() != nullptr &&
            replacement->original_value() == nullptr &&
            ShapeUtil::Compatible(inst->shape(), replacement->shape())) {
          replacement->set_original_value(inst->original_value());
        }
        ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(replacement));
        if (inst->user_count() == 0 && inst != comp->root_instruction()) {
          std::vector<HloInstruction*> ops;
          ops.reserve(inst->operand_count());
          for (int64_t oi = 0; oi < inst->operand_count(); ++oi) {
            ops.push_back(inst->mutable_operand(oi));
          }
          ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(inst));
          for (HloInstruction* op : ops) {
            if (op->user_count() == 0 && op != comp->root_instruction() &&
                op->opcode() != HloOpcode::kParameter && !op->HasSideEffect() &&
                !HasControlDeps(op)) {
              ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(op));
            }
          }
        }
        round_changed = true;
        any_changed = true;
      }
    }
    if (!round_changed) {
      break;
    }
  }
  return any_changed;
}

// ============================================================================
// Sub-pass 2: Pure Same-Callee kCall CSE
// ============================================================================

struct CallCseKey {
  const HloComputation* callee;
  std::vector<const HloInstruction*> operands;
  bool has_sharding;
  std::string sharding_str;

  bool operator==(const CallCseKey& other) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const CallCseKey& k) {
    return H::combine(std::move(h), k.callee, k.operands, k.has_sharding,
                      k.sharding_str);
  }
};

CallCseKey MakeCallCseKey(const HloInstruction* call) {
  return CallCseKey{
      call->to_apply(),
      std::vector<const HloInstruction*>(call->operands().begin(),
                                         call->operands().end()),
      call->has_sharding(),
      call->has_sharding() ? call->sharding().ToString() : "",
  };
}

absl::StatusOr<bool> CsePureCallsInComp(
    HloComputation* comp,
    absl::flat_hash_map<const HloComputation*, bool>& pure_cache) {
  bool changed = false;
  absl::flat_hash_map<CallCseKey, HloInstruction*> seen;
  std::vector<HloInstruction*> po = comp->MakeInstructionPostOrder();
  for (HloInstruction* inst : po) {
    if (inst->opcode() != HloOpcode::kCall || HasControlDeps(inst) ||
        inst->HasSideEffect()) {
      continue;
    }
    if (!IsPureComputation(inst->to_apply(), pure_cache)) {
      continue;
    }
    CallCseKey key = MakeCallCseKey(inst);
    auto [it, inserted] = seen.try_emplace(std::move(key), inst);
    if (!inserted && ShapeUtil::Equal(inst->shape(), it->second->shape())) {
      ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(it->second));
      if (inst->user_count() == 0 && inst != comp->root_instruction()) {
        ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(inst));
      }
      changed = true;
    }
  }
  return changed;
}

// ============================================================================
// Sub-pass 3: Bounded Non-Trivial While Loop-Invariant Hoisting
// ============================================================================

struct WhileHoistPlan {
  std::vector<const HloInstruction*> frontier_insts;
  absl::flat_hash_map<const HloInstruction*, int64_t> passthrough_gte_to_slot;
};

WhileHoistPlan FindHoistableInvariants(
    const HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts,
    absl::flat_hash_map<const HloComputation*, bool>& pure_cache,
    absl::flat_hash_map<const HloComputation*, bool>& compute_cache,
    int64_t max_hoist_bytes) {
  WhileHoistPlan plan;
  if (!CanSafelyHoistFromWhile(while_op, comp_use_counts)) {
    return plan;
  }

  const HloComputation* body = while_op->while_body();
  const HloInstruction* body_param = body->parameter_instruction(0);
  const HloInstruction* body_root = body->root_instruction();

  absl::flat_hash_set<const HloInstruction*> is_invariant;
  absl::flat_hash_set<const HloInstruction*> has_compute;

  std::vector<HloInstruction*> po = body->MakeInstructionPostOrder();
  for (const HloInstruction* inst : po) {
    if (inst == body_param || inst == body_root) {
      continue;
    }
    if (HasControlDeps(inst) || inst->HasSideEffect() ||
        !IsSafeToHoistFromZeroTripWhile(inst)) {
      continue;
    }

    // Passthrough GTE of body_param is loop-invariant (already outside).
    if (inst->opcode() == HloOpcode::kGetTupleElement &&
        inst->operand(0) == body_param) {
      if (IsWhilePassthroughSlot(while_op, inst->tuple_index())) {
        is_invariant.insert(inst);
        plan.passthrough_gte_to_slot[inst] = inst->tuple_index();
      }
      continue;
    }

    // Reject control-flow, mutating, and layout-sensitive or non-pure ops.
    switch (inst->opcode()) {
      case HloOpcode::kWhile:
      case HloOpcode::kConditional:
      case HloOpcode::kDynamicUpdateSlice:
      case HloOpcode::kScatter:
      case HloOpcode::kCustomCall:
      case HloOpcode::kFusion:
      case HloOpcode::kParameter:
      case HloOpcode::kTuple:
      case HloOpcode::kGetTupleElement:
        continue;
      case HloOpcode::kCall:
        if (!IsPureComputation(inst->to_apply(), pure_cache)) {
          continue;
        }
        break;
      default:
        break;
    }

    // Never hoist an expanding broadcast of a non-scalar tensor (e.g.
    // broadcasting a [512,512] tril mask to [1,8,512,512]). Stop the invariant
    // frontier BEFORE the expanding broadcast so only the compact tensor is
    // hoisted and GPU fusion broadcasts it for free.
    if (inst->opcode() == HloOpcode::kBroadcast &&
        IsStaticArrayShape(inst->shape()) &&
        IsStaticArrayShape(inst->operand(0)->shape()) &&
        !ShapeUtil::IsScalar(inst->operand(0)->shape()) &&
        ShapeUtil::ElementsIn(inst->shape()) >
            ShapeUtil::ElementsIn(inst->operand(0)->shape())) {
      continue;
    }

    bool all_ops_inv = true;
    bool any_op_compute = false;
    for (const HloInstruction* op : inst->operands()) {
      if (!is_invariant.contains(op)) {
        all_ops_inv = false;
        break;
      }
      if (has_compute.contains(op)) {
        any_op_compute = true;
      }
    }
    if (!all_ops_inv) {
      continue;
    }

    bool self_compute = IsNonTrivialComputeOpcode(inst->opcode());
    if (!self_compute && inst->opcode() == HloOpcode::kCall) {
      self_compute =
          ComputationHasNonTrivialCompute(inst->to_apply(), compute_cache);
    }
    is_invariant.insert(inst);
    if (self_compute || any_op_compute) {
      has_compute.insert(inst);
    }
  }

  // Select maximal frontier instructions: invariant instructions with
  // non-trivial compute that feed at least one non-invariant user, have a
  // bounded static array shape, and have no in-place mutating user.
  absl::flat_hash_set<const HloInstruction*> selected_frontier;
  for (const HloInstruction* inst : po) {
    if (!is_invariant.contains(inst) || !has_compute.contains(inst)) {
      continue;
    }
    if (plan.passthrough_gte_to_slot.contains(inst)) {
      continue;
    }
    // Avoid adding a redundant passthrough slot solely for a zero-cost
    // reshape/bitcast of an invariant tensor that is already being hoisted.
    if ((inst->opcode() == HloOpcode::kReshape ||
         inst->opcode() == HloOpcode::kBitcast) &&
        selected_frontier.contains(inst->operand(0))) {
      continue;
    }
    if (!IsStaticArrayShape(inst->shape()) ||
        ShapeUtil::IsZeroElementArray(inst->shape())) {
      continue;
    }
    int64_t bytes = SafeShapeBytes(inst->shape());
    if (bytes <= 0 || bytes > max_hoist_bytes) {
      continue;
    }
    bool feeds_variant = false;
    bool has_mutating_user = false;
    for (const HloInstruction* u : inst->users()) {
      if (!is_invariant.contains(u)) {
        feeds_variant = true;
      }
      for (int64_t oi = 0; oi < u->operand_count(); ++oi) {
        if (u->operand(oi) == inst && IsInPlaceMutatingUse(u, oi)) {
          has_mutating_user = true;
          break;
        }
      }
    }
    if (!feeds_variant || has_mutating_user) {
      continue;
    }
    selected_frontier.insert(inst);
    plan.frontier_insts.push_back(inst);
  }
  return plan;
}

absl::StatusOr<HloInstruction*> AppendWhilePassthroughs(
    HloInstruction* while_op,
    absl::Span<HloInstruction* const> append_passthroughs,
    std::vector<HloInstruction*>* new_body_gtes_out) {
  HloComputation* parent = while_op->parent();
  HloInstruction* old_init = while_op->mutable_operand(0);
  HloComputation* body = while_op->while_body();
  HloComputation* cond = while_op->while_condition();
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* cond_param = cond->parameter_instruction(0);
  HloInstruction* old_body_root = body->root_instruction();

  const int64_t old_n = while_op->shape().tuple_shapes().size();
  std::vector<Shape> new_shapes(while_op->shape().tuple_shapes().begin(),
                                while_op->shape().tuple_shapes().end());
  std::vector<HloInstruction*> new_init_ops;
  new_init_ops.reserve(old_init->operand_count() + append_passthroughs.size());
  for (int64_t i = 0; i < old_init->operand_count(); ++i) {
    new_init_ops.push_back(old_init->mutable_operand(i));
  }
  std::vector<HloInstruction*> new_body_root_ops;
  new_body_root_ops.reserve(old_body_root->operand_count() +
                            append_passthroughs.size());
  for (int64_t i = 0; i < old_body_root->operand_count(); ++i) {
    new_body_root_ops.push_back(old_body_root->mutable_operand(i));
  }

  for (HloInstruction* extra : append_passthroughs) {
    new_shapes.push_back(extra->shape());
    new_init_ops.push_back(extra);
  }
  Shape new_tuple_shape = ShapeUtil::MakeTupleShape(new_shapes);

  *body_param->mutable_shape() = new_tuple_shape;
  *cond_param->mutable_shape() = new_tuple_shape;

  new_body_gtes_out->clear();
  new_body_gtes_out->reserve(append_passthroughs.size());
  for (size_t k = 0; k < append_passthroughs.size(); ++k) {
    int64_t slot = old_n + static_cast<int64_t>(k);
    HloInstruction* gte =
        body->AddInstruction(HloInstruction::CreateGetTupleElement(
            append_passthroughs[k]->shape(), body_param, slot));
    new_body_root_ops.push_back(gte);
    new_body_gtes_out->push_back(gte);
  }

  HloInstruction* new_body_root =
      body->AddInstruction(HloInstruction::CreateTuple(new_body_root_ops));
  body->set_root_instruction(new_body_root, /*accept_different_shape=*/true);
  if (old_body_root->user_count() == 0) {
    ABSL_RETURN_IF_ERROR(body->RemoveInstruction(old_body_root));
  }

  HloInstruction* new_init =
      parent->AddInstruction(HloInstruction::CreateTuple(new_init_ops));
  HloInstruction* new_while = parent->AddInstruction(
      HloInstruction::CreateWhile(new_tuple_shape, cond, body, new_init));
  new_while->set_metadata(while_op->metadata());
  if (while_op->has_frontend_attributes()) {
    new_while->set_frontend_attributes(while_op->frontend_attributes());
  }
  if (while_op->has_sharding()) {
    new_while->set_sharding(while_op->sharding());
  }
  if (while_op->has_backend_config()) {
    new_while->set_raw_backend_config_string(
        while_op->raw_backend_config_string());
  }

  std::vector<HloInstruction*> while_users(while_op->users().begin(),
                                           while_op->users().end());
  for (HloInstruction* u : while_users) {
    ABSL_RETURN_IF_ERROR(u->ReplaceOperandWithDifferentShape(0, new_while));
  }
  if (while_op->user_count() == 0) {
    ABSL_RETURN_IF_ERROR(parent->RemoveInstructionAndUnusedOperands(while_op));
  }
  return new_while;
}

absl::StatusOr<bool> HoistInvariantsForWhile(
    HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts,
    absl::flat_hash_map<const HloComputation*, bool>& pure_cache,
    absl::flat_hash_map<const HloComputation*, bool>& compute_cache,
    int64_t max_hoist_bytes) {
  WhileHoistPlan plan = FindHoistableInvariants(
      while_op, comp_use_counts, pure_cache, compute_cache, max_hoist_bytes);
  if (plan.frontier_insts.empty()) {
    return false;
  }

  HloComputation* parent = while_op->parent();
  HloInstruction* old_init = while_op->mutable_operand(0);
  HloComputation* body = while_op->while_body();

  // Clone the invariant DAG for each frontier instruction into `parent`.
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> body_to_parent;
  std::function<HloInstruction*(const HloInstruction*)> clone_to_parent =
      [&](const HloInstruction* u) -> HloInstruction* {
    if (auto it = body_to_parent.find(u); it != body_to_parent.end()) {
      return it->second;
    }
    if (auto it = plan.passthrough_gte_to_slot.find(u);
        it != plan.passthrough_gte_to_slot.end()) {
      HloInstruction* parent_val = old_init->mutable_operand(it->second);
      body_to_parent[u] = parent_val;
      return parent_val;
    }
    std::vector<HloInstruction*> new_ops;
    new_ops.reserve(u->operand_count());
    for (const HloInstruction* op : u->operands()) {
      new_ops.push_back(clone_to_parent(op));
    }
    HloInstruction* cloned = parent->AddInstruction(
        u->CloneWithNewOperands(u->shape(), new_ops));
    body_to_parent[u] = cloned;
    return cloned;
  };

  std::vector<HloInstruction*> hoisted_in_parent;
  hoisted_in_parent.reserve(plan.frontier_insts.size());
  int64_t hoisted_bytes = 0;
  for (const HloInstruction* f : plan.frontier_insts) {
    hoisted_in_parent.push_back(clone_to_parent(f));
    hoisted_bytes += SafeShapeBytes(f->shape());
  }

  VLOG(1) << "PreoptHloCleanupPass: hoisting " << hoisted_in_parent.size()
          << " loop-invariant value(s) (" << (hoisted_bytes / 1e3)
          << " KB) out of " << while_op->name() << " in " << parent->name();

  std::vector<HloInstruction*> new_body_gtes;
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * new_while,
      AppendWhilePassthroughs(while_op, hoisted_in_parent, &new_body_gtes));
  (void)new_while;

  // Replace every frontier instruction in `body` with its new passthrough GTE.
  std::vector<HloInstruction*> dead_worklist;
  for (size_t k = 0; k < plan.frontier_insts.size(); ++k) {
    HloInstruction* orig = const_cast<HloInstruction*>(plan.frontier_insts[k]);
    ABSL_RETURN_IF_ERROR(orig->ReplaceAllUsesWith(new_body_gtes[k]));
    dead_worklist.push_back(orig);
  }

  // Clean up dead instructions inside `body`.
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* body_root = body->root_instruction();
  absl::flat_hash_set<const HloInstruction*> enqueued;
  std::vector<HloInstruction*> worklist;
  auto maybe_enqueue = [&](HloInstruction* inst) {
    if (inst == body_param || inst == body_root || inst->user_count() != 0 ||
        inst->HasSideEffect() || HasControlDeps(inst)) {
      return;
    }
    if (enqueued.insert(inst).second) {
      worklist.push_back(inst);
    }
  };
  for (HloInstruction* d : dead_worklist) {
    maybe_enqueue(d);
  }
  while (!worklist.empty()) {
    HloInstruction* cur = worklist.back();
    worklist.pop_back();
    std::vector<HloInstruction*> ops;
    ops.reserve(cur->operand_count());
    for (int64_t oi = 0; oi < cur->operand_count(); ++oi) {
      ops.push_back(cur->mutable_operand(oi));
    }
    ABSL_RETURN_IF_ERROR(body->RemoveInstruction(cur));
    for (HloInstruction* op : ops) {
      maybe_enqueue(op);
    }
  }
  return true;
}

}  // namespace

PreoptCleanupReport AnalyzePreoptCleanup(const HloModule& module,
                                         const PreoptCleanupOptions& options) {
  PreoptCleanupReport report;
  absl::flat_hash_map<const HloComputation*, bool> pure_cache;
  absl::flat_hash_map<const HloComputation*, bool> compute_cache;
  absl::flat_hash_map<const HloComputation*, int> comp_use_counts =
      ComputeComputationUseCounts(module);

  for (const HloComputation* comp : module.MakeNonfusionComputations()) {
    absl::flat_hash_set<CallCseKey> seen_calls;
    for (const HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (options.simplify_views_and_converts) {
        ViewConvertMatchKind kind = ClassifyViewOrConvert(inst);
        if (kind == ViewConvertMatchKind::kIdentityOrComposedView) {
          report.identity_or_composed_views++;
        } else if (kind == ViewConvertMatchKind::kLosslessChainedConvert) {
          report.lossless_chained_converts++;
        }
      }
      if (options.cse_pure_calls && inst->opcode() == HloOpcode::kCall &&
          !HasControlDeps(inst) && !inst->HasSideEffect() &&
          IsPureComputation(inst->to_apply(), pure_cache)) {
        if (!seen_calls.insert(MakeCallCseKey(inst)).second) {
          report.duplicate_pure_calls++;
        }
      }
      if (options.hoist_while_invariants &&
          inst->opcode() == HloOpcode::kWhile) {
        WhileHoistPlan plan = FindHoistableInvariants(
            inst, comp_use_counts, pure_cache, compute_cache,
            options.max_hoist_bytes);
        for (const HloInstruction* f : plan.frontier_insts) {
          report.hoistable_while_invariants++;
          report.hoistable_while_invariant_bytes += SafeShapeBytes(f->shape());
        }
      }
    }
  }
  return report;
}

absl::StatusOr<bool> PreoptHloCleanupPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  absl::flat_hash_map<const HloComputation*, bool> pure_cache;
  absl::flat_hash_map<const HloComputation*, bool> compute_cache;

  std::vector<HloComputation*> comps =
      module->MakeNonfusionComputations(execution_threads);

  if (options_.simplify_views_and_converts) {
    for (HloComputation* comp : comps) {
      ABSL_ASSIGN_OR_RETURN(bool c, SimplifyViewsAndConvertsInComp(comp));
      changed |= c;
    }
  }

  if (options_.cse_pure_calls) {
    for (HloComputation* comp : comps) {
      ABSL_ASSIGN_OR_RETURN(bool c, CsePureCallsInComp(comp, pure_cache));
      changed |= c;
    }
  }

  if (options_.hoist_while_invariants) {
    absl::flat_hash_map<const HloComputation*, int> comp_use_counts =
        ComputeComputationUseCounts(*module);
    for (HloComputation* comp : comps) {
      std::vector<HloInstruction*> whiles;
      for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
        if (inst->opcode() == HloOpcode::kWhile) {
          whiles.push_back(inst);
        }
      }
      for (HloInstruction* w : whiles) {
        ABSL_ASSIGN_OR_RETURN(
            bool c,
            HoistInvariantsForWhile(w, comp_use_counts, pure_cache,
                                    compute_cache, options_.max_hoist_bytes));
        changed |= c;
      }
    }
  }

  return changed;
}

}  // namespace xla

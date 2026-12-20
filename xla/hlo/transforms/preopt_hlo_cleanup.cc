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
#include "xla/hlo/transforms/preprocess_utils.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"

namespace xla {
namespace {

using preprocess::CanSafelyRebuildWhile;
using preprocess::ComputeComputationUseCounts;
using preprocess::IsInPlaceMutatingUse;
using preprocess::IsWhilePassthroughSlot;
using preprocess::RebuildWhileTuple;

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
    if (inst->HasSideEffect() || inst->IsAsynchronous() ||
        DynCast<HloChannelInstruction>(inst) != nullptr ||
        HasControlDeps(inst)) {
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

// ============================================================================
// Sub-pass 1: Identity / Composed View & Lossless Convert Simplification
// ============================================================================

enum class ViewConvertMatchKind {
  kNone,
  kIdentityOrComposedView,
  kLosslessChainedConvert,
};

bool IsTransparentViewForConvert(const HloInstruction* inst) {
  switch (inst->opcode()) {
    case HloOpcode::kReshape:
    case HloOpcode::kTranspose:
    case HloOpcode::kSlice:
    case HloOpcode::kBitcast:
      return true;
    default:
      return false;
  }
}

bool MatchesLosslessConvertAcrossView(const HloInstruction* inst) {
  const HloInstruction* view = inst->operand(0);
  if (!IsTransparentViewForConvert(view) || view->user_count() != 1 ||
      HasControlDeps(view) || view->HasSideEffect() ||
      !IsStaticArrayShape(view->shape())) {
    return false;
  }
  if (view->opcode() == HloOpcode::kBitcast &&
      !LayoutUtil::LayoutsInShapesEqual(view->shape(), inst->shape())) {
    return false;
  }
  const HloInstruction* inner = view->operand(0);
  if (inner->opcode() != HloOpcode::kConvert || HasControlDeps(inner) ||
      !IsStaticArrayShape(inner->operand(0)->shape())) {
    return false;
  }
  const HloInstruction* src = inner->operand(0);
  PrimitiveType src_ty = src->shape().element_type();
  PrimitiveType mid_ty = inner->shape().element_type();
  PrimitiveType dst_ty = inst->shape().element_type();
  return src_ty == dst_ty && view->shape().element_type() == mid_ty &&
         primitive_util::CastPreservesValues(src_ty, mid_ty) &&
         HasCompatibleSharding(inst, view) && HasCompatibleSharding(view, src);
}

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
      if (MatchesLosslessConvertAcrossView(inst)) {
        return ViewConvertMatchKind::kLosslessChainedConvert;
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
          } else if (MatchesLosslessConvertAcrossView(inst)) {
            HloInstruction* src = op->mutable_operand(0)->mutable_operand(0);
            replacement = comp->AddInstruction(
                op->CloneWithNewOperands(inst->shape(), {src}));
            replacement->set_metadata(op->metadata());
            if (inst->has_sharding()) {
              replacement->set_sharding(inst->sharding());
            }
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
          std::vector<HloInstruction*> worklist = {inst};
          while (!worklist.empty()) {
            HloInstruction* dead = worklist.back();
            worklist.pop_back();
            if (dead->user_count() != 0 || dead == comp->root_instruction() ||
                dead->opcode() == HloOpcode::kParameter ||
                dead->HasSideEffect() || HasControlDeps(dead)) {
              continue;
            }
            for (int64_t oi = 0; oi < dead->operand_count(); ++oi) {
              worklist.push_back(dead->mutable_operand(oi));
            }
            ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(dead));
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
  std::string backend_config_str;
  std::vector<std::pair<std::string, std::string>> frontend_attrs;

  bool operator==(const CallCseKey& other) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const CallCseKey& k) {
    return H::combine(std::move(h), k.callee, k.operands, k.has_sharding,
                      k.sharding_str, k.backend_config_str, k.frontend_attrs);
  }
};

CallCseKey MakeCallCseKey(const HloInstruction* call) {
  std::vector<std::pair<std::string, std::string>> attrs;
  if (call->has_frontend_attributes()) {
    const auto& m = call->frontend_attributes().map();
    attrs.reserve(m.size());
    for (const auto& [k, v] : m) {
      attrs.emplace_back(k, v);
    }
    std::sort(attrs.begin(), attrs.end());
  }
  return CallCseKey{
      call->to_apply(),
      std::vector<const HloInstruction*>(call->operands().begin(),
                                         call->operands().end()),
      call->has_sharding(),
      call->has_sharding() ? call->sharding().ToString() : "",
      call->has_backend_config() ? std::string(call->raw_backend_config_string())
                                 : "",
      std::move(attrs),
  };
}

absl::StatusOr<bool> CsePureCallsInComp(
    HloComputation* comp,
    absl::flat_hash_map<const HloComputation*, bool>& pure_cache) {
  bool changed = false;
  absl::flat_hash_map<CallCseKey, HloInstruction*> seen;
  std::vector<HloInstruction*> po = comp->MakeInstructionPostOrder();
  for (HloInstruction* inst : po) {
    if (inst->opcode() != HloOpcode::kCall || inst->is_composite() ||
        HasControlDeps(inst) || inst->HasSideEffect()) {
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
    int64_t max_hoist_bytes, int64_t max_narrowing_cast_hoist_bytes) {
  WhileHoistPlan plan;
  if (!CanSafelyRebuildWhile(while_op, comp_use_counts)) {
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
        inst->IsAsynchronous() ||
        DynCast<HloChannelInstruction>(inst) != nullptr ||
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
    int64_t byte_limit = max_hoist_bytes;
    if (inst->opcode() == HloOpcode::kConvert &&
        plan.passthrough_gte_to_slot.contains(inst->operand(0)) &&
        primitive_util::BitWidth(inst->shape().element_type()) <
            primitive_util::BitWidth(
                inst->operand(0)->shape().element_type())) {
      byte_limit = std::max(byte_limit, max_narrowing_cast_hoist_bytes);
    }
    if (bytes <= 0 || bytes > byte_limit) {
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

absl::StatusOr<bool> HoistInvariantsForWhile(
    HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts,
    absl::flat_hash_map<const HloComputation*, bool>& pure_cache,
    absl::flat_hash_map<const HloComputation*, bool>& compute_cache,
    int64_t max_hoist_bytes, int64_t max_narrowing_cast_hoist_bytes) {
  WhileHoistPlan plan = FindHoistableInvariants(
      while_op, comp_use_counts, pure_cache, compute_cache, max_hoist_bytes,
      max_narrowing_cast_hoist_bytes);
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

  const int64_t first_slot = while_op->shape().tuple_shapes().size();
  ABSL_RETURN_IF_ERROR(
      RebuildWhileTuple(while_op, /*drop_indices=*/{}, hoisted_in_parent)
          .status());

  // Replace every frontier instruction in `body` with its new passthrough GTE.
  std::vector<HloInstruction*> dead_worklist;
  for (size_t k = 0; k < plan.frontier_insts.size(); ++k) {
    HloInstruction* orig = const_cast<HloInstruction*>(plan.frontier_insts[k]);
    ABSL_RETURN_IF_ERROR(orig->ReplaceAllUsesWith(
        body->root_instruction()->mutable_operand(first_slot + k)));
    dead_worklist.push_back(orig);
  }

  ABSL_RETURN_IF_ERROR(
      preprocess::RemoveDeadWhileBodyInstructions(body, dead_worklist));
  return true;
}

// ============================================================================
// Sub-pass 4: Prune Unused While-Loop Tuple Slots
// ============================================================================

struct UnusedWhileSlotsPlan {
  absl::flat_hash_set<int64_t> drop_indices;
  std::vector<std::pair<HloInstruction*, HloInstruction*>>
      passthrough_out_replacements;
  int64_t dropped_bytes = 0;
};

UnusedWhileSlotsPlan FindUnusedWhileSlots(
    const HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts) {
  UnusedWhileSlotsPlan plan;
  if (!CanSafelyRebuildWhile(while_op, comp_use_counts)) {
    return plan;
  }
  const HloInstruction* init_tuple = while_op->operand(0);
  const HloComputation* body = while_op->while_body();
  const HloComputation* cond = while_op->while_condition();
  const HloInstruction* body_param = body->parameter_instruction(0);
  const HloInstruction* cond_param = cond->parameter_instruction(0);
  const HloInstruction* body_root = body->root_instruction();
  const int64_t n = while_op->shape().tuple_shapes().size();
  if (n <= 1) {
    return plan;
  }

  std::vector<bool> used_in_cond(n, false);
  for (const HloInstruction* u : cond_param->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return plan;
    }
    if (u->user_count() > 0 || u == cond->root_instruction()) {
      used_in_cond[u->tuple_index()] = true;
    }
  }

  std::vector<bool> used_in_body(n, false);
  for (const HloInstruction* u : body_param->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return plan;
    }
    const int64_t slot = u->tuple_index();
    for (const HloInstruction* usr : u->users()) {
      if (usr != body_root) {
        used_in_body[slot] = true;
        break;
      }
      for (int64_t oi = 0; oi < usr->operand_count(); ++oi) {
        if (usr->operand(oi) == u && oi != slot) {
          used_in_body[slot] = true;
          break;
        }
      }
      if (used_in_body[slot]) {
        break;
      }
    }
  }

  std::vector<std::vector<HloInstruction*>> out_gtes(n);
  for (HloInstruction* u : while_op->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return plan;
    }
    out_gtes[u->tuple_index()].push_back(u);
  }

  for (int64_t i = 0; i < n; ++i) {
    if (used_in_cond[i] || used_in_body[i]) {
      continue;
    }
    const bool is_passthrough = IsWhilePassthroughSlot(while_op, i);
    HloInstruction* init_val =
        const_cast<HloInstruction*>(init_tuple->operand(i));
    bool has_live_out = false;
    bool can_bypass_passthrough = is_passthrough;
    for (HloInstruction* g : out_gtes[i]) {
      if (g->user_count() > 0 || g == while_op->parent()->root_instruction()) {
        has_live_out = true;
        if (!is_passthrough || !ShapeUtil::Equal(g->shape(), init_val->shape()) ||
            !HasCompatibleSharding(g, init_val) || HasControlDeps(g)) {
          can_bypass_passthrough = false;
        }
      }
    }
    if (has_live_out) {
      if (!can_bypass_passthrough) {
        continue;
      }
      for (HloInstruction* g : out_gtes[i]) {
        if (g->user_count() > 0 || g == while_op->parent()->root_instruction()) {
          plan.passthrough_out_replacements.emplace_back(g, init_val);
        }
      }
    } else if (!is_passthrough) {
      const HloInstruction* root_op = body_root->operand(i);
      if (root_op->HasSideEffect() || HasControlDeps(root_op)) {
        continue;
      }
    }
    plan.drop_indices.insert(i);
    plan.dropped_bytes += SafeShapeBytes(while_op->shape().tuple_shapes(i));
  }

  // Keep at least one tuple slot so we never construct an empty while tuple.
  if (static_cast<int64_t>(plan.drop_indices.size()) >= n) {
    plan.drop_indices.erase(0);
    plan.dropped_bytes -= SafeShapeBytes(while_op->shape().tuple_shapes(0));
    std::erase_if(plan.passthrough_out_replacements,
                   [](const std::pair<HloInstruction*, HloInstruction*>& p) {
                     return p.first->tuple_index() == 0;
                   });
  }
  return plan;
}

absl::StatusOr<bool> PruneUnusedSlotsForWhile(
    HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts) {
  UnusedWhileSlotsPlan plan = FindUnusedWhileSlots(while_op, comp_use_counts);
  if (plan.drop_indices.empty()) {
    return false;
  }
  for (auto [out_gte, init_val] : plan.passthrough_out_replacements) {
    ABSL_RETURN_IF_ERROR(out_gte->ReplaceAllUsesWith(init_val));
  }
  VLOG(1) << "PreoptHloCleanupPass: pruning " << plan.drop_indices.size()
          << " unused while tuple slot(s) (" << (plan.dropped_bytes / 1e3)
          << " KB) from " << while_op->name() << " in "
          << while_op->parent()->name();
  ABSL_RETURN_IF_ERROR(
      RebuildWhileTuple(while_op, plan.drop_indices, /*append_passthroughs=*/{})
          .status());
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
            options.max_hoist_bytes, options.max_narrowing_cast_hoist_bytes);
        for (const HloInstruction* f : plan.frontier_insts) {
          report.hoistable_while_invariants++;
          report.hoistable_while_invariant_bytes += SafeShapeBytes(f->shape());
        }
      }
      if (options.prune_unused_while_slots &&
          inst->opcode() == HloOpcode::kWhile) {
        UnusedWhileSlotsPlan uplan =
            FindUnusedWhileSlots(inst, comp_use_counts);
        report.unused_while_slots +=
            static_cast<int64_t>(uplan.drop_indices.size());
        report.unused_while_slot_bytes += uplan.dropped_bytes;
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
            bool c, HoistInvariantsForWhile(
                        w, comp_use_counts, pure_cache, compute_cache,
                        options_.max_hoist_bytes,
                        options_.max_narrowing_cast_hoist_bytes));
        changed |= c;
      }
    }
  }

  if (options_.prune_unused_while_slots) {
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
        ABSL_ASSIGN_OR_RETURN(bool c,
                              PruneUnusedSlotsForWhile(w, comp_use_counts));
        changed |= c;
      }
    }
  }

  return changed;
}

}  // namespace xla

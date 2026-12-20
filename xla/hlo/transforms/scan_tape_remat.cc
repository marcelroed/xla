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

#include "xla/hlo/transforms/scan_tape_remat.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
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
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

constexpr int kMaxTrivialHelperOps = 36;
constexpr int kMaxHelperTraceDepth = 3;
constexpr int kSmallTapeTrivialOpLimit = 4;

bool IsSupportedTapeArrayShape(const Shape& shape) {
  if (!shape.IsArray() || shape.is_dynamic()) {
    return false;
  }
  if (ShapeUtil::IsZeroElementArray(shape) || shape.dimensions().empty()) {
    return false;
  }
  if (primitive_util::IsSubByteNonPredType(shape.element_type())) {
    return false;
  }
  return true;
}

int64_t SafeShapeBytes(const Shape& shape) {
  if (!shape.IsArray() || shape.is_dynamic()) {
    return 0;
  }
  return ShapeUtil::ByteSizeOf(shape);
}

bool IsZeroConstant(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kConstant) {
    return false;
  }
  if (!ShapeUtil::IsScalar(instr->shape())) {
    return false;
  }
  return instr->literal().IsAll(0);
}

bool IsScalarInteger(const HloInstruction* instr) {
  return ShapeUtil::IsScalar(instr->shape()) &&
         primitive_util::IsIntegralType(instr->shape().element_type());
}

// Extracts the underlying scalar constant from `broadcast(constant)` (with
// optional bitcast/reshape wrappers of the scalar constant) or returns
// std::nullopt if `instr` is not a pure constant broadcast / constant.
const HloInstruction* ExtractPureConstantBroadcastLeaf(
    const HloInstruction* instr) {
  if (instr->opcode() == HloOpcode::kConstant) {
    return instr;
  }
  if (instr->opcode() == HloOpcode::kBroadcast) {
    const HloInstruction* op = instr->operand(0);
    while (op->opcode() == HloOpcode::kBitcast ||
           op->opcode() == HloOpcode::kReshape ||
           op->opcode() == HloOpcode::kConvert) {
      op = op->operand(0);
    }
    if (op->opcode() == HloOpcode::kConstant) {
      return op;
    }
  }
  return nullptr;
}

bool IsPureConstantOrBroadcast(const HloInstruction* instr) {
  if (ExtractPureConstantBroadcastLeaf(instr) != nullptr) {
    return true;
  }
  if (instr->opcode() == HloOpcode::kFusion && instr->operand_count() == 0 &&
      instr->fusion_kind() == HloInstruction::FusionKind::kLoop) {
    const HloComputation* body = instr->fused_instructions_computation();
    if (body->root_instruction()->shape().IsTuple()) {
      return false;
    }
    for (const HloInstruction* sub : body->instructions()) {
      switch (sub->opcode()) {
        case HloOpcode::kConstant:
        case HloOpcode::kBroadcast:
        case HloOpcode::kBitcast:
        case HloOpcode::kReshape:
        case HloOpcode::kConvert:
        case HloOpcode::kCopy:
          break;
        default:
          return false;
      }
    }
    return true;
  }
  return false;
}

// Returns true if `a` and `b` are provably identical initial values for a tape
// slot (same instruction pointer, or same shape and identical scalar constant
// broadcast).
bool AreEquivalentInitValues(const HloInstruction* a, const HloInstruction* b) {
  if (a == b) {
    return true;
  }
  if (!ShapeUtil::Equal(a->shape(), b->shape())) {
    return false;
  }
  // Both direct constants.
  if (a->opcode() == HloOpcode::kConstant &&
      b->opcode() == HloOpcode::kConstant) {
    return a->literal() == b->literal();
  }
  // Both direct broadcasts of scalar constants of the same element type.
  if (a->opcode() == HloOpcode::kBroadcast &&
      b->opcode() == HloOpcode::kBroadcast &&
      a->dimensions().empty() && b->dimensions().empty() &&
      a->operand(0)->opcode() == HloOpcode::kConstant &&
      b->operand(0)->opcode() == HloOpcode::kConstant &&
      ShapeUtil::Equal(a->operand(0)->shape(), b->operand(0)->shape())) {
    return a->operand(0)->literal() == b->operand(0)->literal();
  }
  return false;
}

bool IsCheapRematOpcode(HloOpcode op) {
  switch (op) {
    case HloOpcode::kAbs:
    case HloOpcode::kAdd:
    case HloOpcode::kAnd:
    case HloOpcode::kBitcast:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCbrt:
    case HloOpcode::kCeil:
    case HloOpcode::kClamp:
    case HloOpcode::kCompare:
    case HloOpcode::kConstant:
    case HloOpcode::kConvert:
    case HloOpcode::kCos:
    case HloOpcode::kDivide:
    case HloOpcode::kExp:
    case HloOpcode::kExpm1:
    case HloOpcode::kFloor:
    case HloOpcode::kIota:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLogistic:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kNegate:
    case HloOpcode::kNot:
    case HloOpcode::kOr:
    case HloOpcode::kPad:
    case HloOpcode::kPower:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kRsqrt:
    case HloOpcode::kSelect:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSlice:
    case HloOpcode::kSqrt:
    case HloOpcode::kSubtract:
    case HloOpcode::kTanh:
    case HloOpcode::kTranspose:
    case HloOpcode::kXor:
      return true;
    default:
      return false;
  }
}

bool IsTrivialInlineableHelperCall(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kCall) {
    return false;
  }
  if (instr->HasSideEffect() || !instr->control_predecessors().empty() ||
      !instr->control_successors().empty()) {
    return false;
  }
  if (instr->has_frontend_attributes()) {
    const auto& attrs = instr->frontend_attributes().map();
    auto it = attrs.find("inlineable");
    if (it != attrs.end() && it->second == "false") {
      return false;
    }
  }
  const HloComputation* callee = instr->to_apply();
  if (callee == nullptr || callee->instruction_count() > kMaxTrivialHelperOps) {
    return false;
  }
  for (const HloInstruction* sub : callee->instructions()) {
    if (sub->HasSideEffect()) {
      return false;
    }
    switch (sub->opcode()) {
      case HloOpcode::kWhile:
      case HloOpcode::kConditional:
      case HloOpcode::kCall:
      case HloOpcode::kDot:
      case HloOpcode::kConvolution:
      case HloOpcode::kCustomCall:
      case HloOpcode::kFusion:
      case HloOpcode::kScatter:
      case HloOpcode::kGather:
        return false;
      default:
        break;
    }
  }
  return true;
}

// Checks whether `squeezed_shape` equals `full_shape` with dimension
// `slice_dim` (which must have size 1 in `full_shape`) deleted.
bool ShapeMatchesWithDeletedDim(const Shape& full_shape,
                                 const Shape& squeezed_shape,
                                 int64_t slice_dim) {
  if (!full_shape.IsArray() || !squeezed_shape.IsArray()) {
    return false;
  }
  if (full_shape.element_type() != squeezed_shape.element_type()) {
    return false;
  }
  const int64_t full_rank = full_shape.dimensions().size();
  if (slice_dim < 0 || slice_dim >= full_rank ||
      full_shape.dimensions(slice_dim) != 1) {
    return false;
  }
  if (squeezed_shape.dimensions().size() + 1 != full_rank) {
    return false;
  }
  int64_t sq_d = 0;
  for (int64_t d = 0; d < full_rank; ++d) {
    if (d == slice_dim) {
      continue;
    }
    if (full_shape.dimensions(d) != squeezed_shape.dimensions(sq_d++)) {
      return false;
    }
  }
  return true;
}

// Finds the unique single slice dimension `d` in `[0, rank)` where
// `slice_dims[d] == 1`, all other `k != d` satisfy
// `slice_dims[k] == base_shape.dimensions(k)`, and `start_indices[k]` is
// scalar constant 0.
std::optional<int64_t> FindSingleSliceDim(
    const Shape& base_shape, absl::Span<const int64_t> slice_dims,
    absl::Span<const HloInstruction* const> start_indices) {
  if (!IsSupportedTapeArrayShape(base_shape)) {
    return std::nullopt;
  }
  const int64_t rank = base_shape.dimensions().size();
  if (static_cast<int64_t>(slice_dims.size()) != rank ||
      static_cast<int64_t>(start_indices.size()) != rank) {
    return std::nullopt;
  }

  std::vector<int64_t> candidates;
  for (int64_t d = 0; d < rank; ++d) {
    if (slice_dims[d] != 1) {
      continue;
    }
    if (!IsScalarInteger(start_indices[d])) {
      continue;
    }
    bool others_ok = true;
    for (int64_t k = 0; k < rank; ++k) {
      if (k == d) {
        continue;
      }
      if (slice_dims[k] != base_shape.dimensions(k) ||
          !IsZeroConstant(start_indices[k])) {
        others_ok = false;
        break;
      }
    }
    if (others_ok) {
      candidates.push_back(d);
    }
  }
  if (candidates.empty()) {
    return std::nullopt;
  }
  if (candidates.size() == 1) {
    return candidates[0];
  }
  // Multiple size-1 dimensions: pick the unique one with a non-zero start
  // index, or fall back to the first candidate.
  int64_t dynamic_dim = -1;
  int dynamic_count = 0;
  for (int64_t d : candidates) {
    if (!IsZeroConstant(start_indices[d])) {
      dynamic_dim = d;
      dynamic_count++;
    }
  }
  if (dynamic_count == 1) {
    return dynamic_dim;
  }
  return candidates[0];
}

struct DusWriteInfo {
  int64_t slot = -1;
  int64_t slice_dim = 0;
  const HloInstruction* dus = nullptr;      // kDynamicUpdateSlice or helper kCall
  const HloInstruction* raw_val = nullptr;  // value written (squeezed if reshaped)
  const HloInstruction* idx = nullptr;
};

// Matches either a raw single-dim `kDynamicUpdateSlice` or a trivial helper
// `kCall` (such as JAX's `dynamic_update_index_in_dim`) writing a single slice
// along any dimension `slice_dim` into `gte(param, expected_slot)`.
std::optional<DusWriteInfo> MatchSingleDimDusWrite(
    const HloInstruction* instr, const HloInstruction* param,
    int64_t expected_slot) {
  if (instr->opcode() == HloOpcode::kDynamicUpdateSlice) {
    const HloInstruction* base = instr->operand(0);
    if (base->opcode() != HloOpcode::kGetTupleElement ||
        base->operand(0) != param || base->tuple_index() != expected_slot) {
      return std::nullopt;
    }
    if (base->user_count() != 1) {
      return std::nullopt;
    }
    const HloInstruction* update = instr->operand(1);
    if (!IsSupportedTapeArrayShape(update->shape())) {
      return std::nullopt;
    }
    std::vector<const HloInstruction*> starts;
    starts.reserve(instr->operand_count() - 2);
    for (int64_t i = 2; i < instr->operand_count(); ++i) {
      starts.push_back(instr->operand(i));
    }
    std::optional<int64_t> slice_dim =
        FindSingleSliceDim(base->shape(), update->shape().dimensions(), starts);
    if (!slice_dim.has_value()) {
      return std::nullopt;
    }
    const HloInstruction* raw = update;
    if ((raw->opcode() == HloOpcode::kReshape ||
         raw->opcode() == HloOpcode::kBitcast) &&
        ShapeMatchesWithDeletedDim(update->shape(), raw->operand(0)->shape(),
                                   *slice_dim)) {
      raw = raw->operand(0);
    }
    return DusWriteInfo{expected_slot, *slice_dim, instr, raw,
                        starts[*slice_dim]};
  }

  if (IsTrivialInlineableHelperCall(instr)) {
    const HloComputation* callee = instr->to_apply();
    const HloInstruction* root = callee->root_instruction();
    if (root->opcode() != HloOpcode::kDynamicUpdateSlice) {
      return std::nullopt;
    }
    const HloInstruction* c_base = root->operand(0);
    if (c_base->opcode() != HloOpcode::kParameter) {
      return std::nullopt;
    }
    const HloInstruction* base = instr->operand(c_base->parameter_number());
    if (base->opcode() != HloOpcode::kGetTupleElement ||
        base->operand(0) != param || base->tuple_index() != expected_slot) {
      return std::nullopt;
    }
    if (base->user_count() != 1) {
      return std::nullopt;
    }
    const HloInstruction* c_update = root->operand(1);
    if (!IsSupportedTapeArrayShape(c_update->shape())) {
      return std::nullopt;
    }
    std::vector<const HloInstruction*> c_starts;
    c_starts.reserve(root->operand_count() - 2);
    for (int64_t i = 2; i < root->operand_count(); ++i) {
      c_starts.push_back(root->operand(i));
    }
    std::optional<int64_t> slice_dim = FindSingleSliceDim(
        base->shape(), c_update->shape().dimensions(), c_starts);
    if (!slice_dim.has_value()) {
      return std::nullopt;
    }
    const HloInstruction* c_idx = c_starts[*slice_dim];
    if (c_idx->opcode() != HloOpcode::kParameter) {
      return std::nullopt;
    }
    const HloInstruction* caller_idx =
        instr->operand(c_idx->parameter_number());

    const HloInstruction* c_raw = c_update;
    if ((c_raw->opcode() == HloOpcode::kReshape ||
         c_raw->opcode() == HloOpcode::kBitcast) &&
        ShapeMatchesWithDeletedDim(c_update->shape(),
                                   c_raw->operand(0)->shape(), *slice_dim)) {
      c_raw = c_raw->operand(0);
    }
    if (c_raw->opcode() != HloOpcode::kParameter) {
      return std::nullopt;
    }
    const HloInstruction* caller_raw =
        instr->operand(c_raw->parameter_number());
    // Also unwrap an outer caller-side reshape inserting size-1 slice_dim if
    // the callee took the unsqueezed tensor directly.
    if (c_raw == c_update &&
        (caller_raw->opcode() == HloOpcode::kReshape ||
         caller_raw->opcode() == HloOpcode::kBitcast) &&
        ShapeMatchesWithDeletedDim(c_update->shape(),
                                   caller_raw->operand(0)->shape(),
                                   *slice_dim)) {
      caller_raw = caller_raw->operand(0);
    }
    return DusWriteInfo{expected_slot, *slice_dim, instr, caller_raw,
                        caller_idx};
  }

  return std::nullopt;
}

struct DsReadInfo {
  int64_t slot = -1;
  int64_t slice_dim = 0;
  const HloInstruction* ds = nullptr;  // kDynamicSlice or helper kCall
  const HloInstruction* idx = nullptr;
};

// Matches either a raw single-dim `kDynamicSlice` or a trivial helper `kCall`
// (such as JAX's `dynamic_index_in_dim`) slicing a single element along any
// dimension `slice_dim` from `gte(param, slot)`.
std::optional<DsReadInfo> MatchSingleDimDsRead(const HloInstruction* instr,
                                               const HloInstruction* param) {
  if (instr->opcode() == HloOpcode::kDynamicSlice) {
    const HloInstruction* base = instr->operand(0);
    if (base->opcode() != HloOpcode::kGetTupleElement ||
        base->operand(0) != param) {
      return std::nullopt;
    }
    std::vector<const HloInstruction*> starts;
    starts.reserve(instr->operand_count() - 1);
    for (int64_t i = 1; i < instr->operand_count(); ++i) {
      starts.push_back(instr->operand(i));
    }
    std::optional<int64_t> slice_dim =
        FindSingleSliceDim(base->shape(), instr->dynamic_slice_sizes(), starts);
    if (!slice_dim.has_value()) {
      return std::nullopt;
    }
    return DsReadInfo{base->tuple_index(), *slice_dim, instr,
                      starts[*slice_dim]};
  }

  if (IsTrivialInlineableHelperCall(instr)) {
    const HloComputation* callee = instr->to_apply();
    const HloInstruction* root = callee->root_instruction();
    const HloInstruction* c_ds = root;
    bool squeezed = false;
    if ((root->opcode() == HloOpcode::kReshape ||
         root->opcode() == HloOpcode::kBitcast) &&
        root->operand(0)->opcode() == HloOpcode::kDynamicSlice) {
      c_ds = root->operand(0);
      squeezed = true;
    }
    if (c_ds->opcode() != HloOpcode::kDynamicSlice) {
      return std::nullopt;
    }
    const HloInstruction* c_base = c_ds->operand(0);
    if (c_base->opcode() != HloOpcode::kParameter) {
      return std::nullopt;
    }
    const HloInstruction* base = instr->operand(c_base->parameter_number());
    if (base->opcode() != HloOpcode::kGetTupleElement ||
        base->operand(0) != param) {
      return std::nullopt;
    }
    std::vector<const HloInstruction*> c_starts;
    c_starts.reserve(c_ds->operand_count() - 1);
    for (int64_t i = 1; i < c_ds->operand_count(); ++i) {
      c_starts.push_back(c_ds->operand(i));
    }
    std::optional<int64_t> slice_dim = FindSingleSliceDim(
        base->shape(), c_ds->dynamic_slice_sizes(), c_starts);
    if (!slice_dim.has_value()) {
      return std::nullopt;
    }
    if (squeezed && !ShapeMatchesWithDeletedDim(c_ds->shape(), root->shape(),
                                                *slice_dim)) {
      return std::nullopt;
    }
    const HloInstruction* c_idx = c_starts[*slice_dim];
    if (c_idx->opcode() != HloOpcode::kParameter) {
      return std::nullopt;
    }
    return DsReadInfo{base->tuple_index(), *slice_dim, instr,
                      instr->operand(c_idx->parameter_number())};
  }

  return std::nullopt;
}

bool IsTupleSlotUnusedInComp(const HloComputation* comp, int64_t slot) {
  const HloInstruction* p = comp->parameter_instruction(0);
  for (const HloInstruction* u : p->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return false;
    }
    if (u->tuple_index() == slot && u->user_count() > 0) {
      return false;
    }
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

// Returns true if operand `op_idx` of `user` mutates that buffer in-place (or
// feeds a non-passthrough slot of a downstream while loop).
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
        if (tu->opcode() == HloOpcode::kWhile) {
          if (!IsWhilePassthroughSlot(tu, op_idx)) {
            return true;
          }
        }
      }
      return false;
    }
    case HloOpcode::kCall: {
      // Be conservative if a call's body mutates the parameter via DUS/scatter.
      if (IsTrivialInlineableHelperCall(user)) {
        const HloComputation* callee = user->to_apply();
        if (op_idx < callee->num_parameters()) {
          const HloInstruction* p = callee->parameter_instruction(op_idx);
          for (const HloInstruction* pu : p->users()) {
            if (pu->opcode() == HloOpcode::kDynamicUpdateSlice &&
                pu->operand(0) == p) {
              return true;
            }
          }
        }
      }
      return false;
    }
    default:
      return false;
  }
}

bool HasAnyMutatingUse(const HloInstruction* instr) {
  for (const HloInstruction* u : instr->users()) {
    for (int64_t i = 0; i < u->operand_count(); ++i) {
      if (u->operand(i) == instr && IsInPlaceMutatingUse(u, i)) {
        return true;
      }
    }
  }
  return false;
}

// Counts how many instructions reference each computation across `module`, so
// we only mutate `while_body` / `while_condition` computations that are
// uniquely owned by a single `kWhile`.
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

bool CanSafelyRebuildWhile(
    const HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts) {
  if (while_op->opcode() != HloOpcode::kWhile) {
    return false;
  }
  if (while_op == while_op->parent()->root_instruction()) {
    return false;
  }
  if (!while_op->control_predecessors().empty() ||
      !while_op->control_successors().empty()) {
    return false;
  }
  if (while_op->operand(0)->opcode() != HloOpcode::kTuple) {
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

// Rebuilds a while instruction with `drop_indices` removed from its tuple and
// `append_passthroughs` appended as loop-invariant passthroughs. Returns the
// new `kWhile` instruction.
absl::StatusOr<HloInstruction*> RebuildWhileTuple(
    HloInstruction* while_op,
    const absl::flat_hash_set<int64_t>& drop_indices,
    absl::Span<HloInstruction* const> append_passthroughs) {
  if (drop_indices.empty() && append_passthroughs.empty()) {
    return while_op;
  }
  HloComputation* parent = while_op->parent();
  HloInstruction* old_init = while_op->mutable_operand(0);
  HloComputation* body = while_op->while_body();
  HloComputation* cond = while_op->while_condition();
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* cond_param = cond->parameter_instruction(0);
  HloInstruction* old_body_root = body->root_instruction();

  const int64_t old_n = while_op->shape().tuple_shapes().size();
  std::vector<int64_t> old_to_new(old_n, -1);
  std::vector<Shape> new_shapes;
  std::vector<HloInstruction*> new_init_ops;
  std::vector<HloInstruction*> new_body_root_ops;
  std::vector<HloInstruction*> dropped_body_root_ops;

  for (int64_t i = 0; i < old_n; ++i) {
    if (drop_indices.contains(i)) {
      dropped_body_root_ops.push_back(old_body_root->mutable_operand(i));
      continue;
    }
    old_to_new[i] = static_cast<int64_t>(new_shapes.size());
    new_shapes.push_back(while_op->shape().tuple_shapes(i));
    new_init_ops.push_back(old_init->mutable_operand(i));
    new_body_root_ops.push_back(old_body_root->mutable_operand(i));
  }

  for (HloInstruction* extra : append_passthroughs) {
    new_shapes.push_back(extra->shape());
    new_init_ops.push_back(extra);
  }
  Shape new_tuple_shape = ShapeUtil::MakeTupleShape(new_shapes);

  // Update body_param and cond_param shapes and remap surviving GTE indices.
  auto remap_param_gtes = [&](HloInstruction* p) {
    *p->mutable_shape() = new_tuple_shape;
    std::vector<HloInstruction*> dead_gtes;
    for (HloInstruction* u : p->users()) {
      if (u->opcode() == HloOpcode::kGetTupleElement) {
        int64_t idx = u->tuple_index();
        if (drop_indices.contains(idx)) {
          dead_gtes.push_back(u);
        } else {
          u->set_tuple_index(old_to_new[idx]);
        }
      }
    }
    return dead_gtes;
  };

  std::vector<HloInstruction*> dead_body_gtes = remap_param_gtes(body_param);
  std::vector<HloInstruction*> dead_cond_gtes = remap_param_gtes(cond_param);

  // Append passthrough GTEs in body and feed them into the new body root.
  const int64_t base_append_idx =
      static_cast<int64_t>(new_shapes.size() - append_passthroughs.size());
  for (size_t k = 0; k < append_passthroughs.size(); ++k) {
    const int64_t slot = base_append_idx + static_cast<int64_t>(k);
    HloInstruction* gte =
        body->AddInstruction(HloInstruction::CreateGetTupleElement(
            append_passthroughs[k]->shape(), body_param, slot));
    new_body_root_ops.push_back(gte);
  }

  HloInstruction* new_body_root =
      body->AddInstruction(HloInstruction::CreateTuple(new_body_root_ops));
  body->set_root_instruction(new_body_root, /*accept_different_shape=*/true);
  if (old_body_root->user_count() == 0) {
    ABSL_RETURN_IF_ERROR(body->RemoveInstruction(old_body_root));
  }

  // Clean up dead instructions left behind by dropped body root slots (e.g.,
  // the dead DUS / wrapper call, its reshape, and the dropped param GTE) so
  // no stale out-of-range GTE remains for HloVerifier.
  absl::flat_hash_set<const HloInstruction*> dead_body_gte_set(
      dead_body_gtes.begin(), dead_body_gtes.end());
  absl::flat_hash_set<const HloInstruction*> enqueued;
  std::vector<HloInstruction*> worklist;
  auto maybe_enqueue = [&](HloInstruction* inst) {
    if (inst == body_param || inst == new_body_root || inst->user_count() != 0 ||
        inst->HasSideEffect() || !inst->control_predecessors().empty() ||
        !inst->control_successors().empty()) {
      return;
    }
    if (enqueued.insert(inst).second) {
      worklist.push_back(inst);
    }
  };
  for (HloInstruction* dropped_op : dropped_body_root_ops) {
    maybe_enqueue(dropped_op);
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

  // Remove any remaining dropped param GTEs that already had 0 users before
  // rebuilding. Iterate live `body_param->users()` to avoid dereferencing
  // instructions freed by the worklist loop above.
  std::vector<HloInstruction*> remaining_body_param_users(
      body_param->users().begin(), body_param->users().end());
  for (HloInstruction* g : remaining_body_param_users) {
    if (dead_body_gte_set.contains(g)) {
      TF_RET_CHECK(g->user_count() == 0)
          << "Dropped while body GTE still has users: " << g->ToString();
      ABSL_RETURN_IF_ERROR(body->RemoveInstruction(g));
    }
  }
  for (HloInstruction* g : dead_cond_gtes) {
    TF_RET_CHECK(g->user_count() == 0)
        << "Dropped while condition GTE still has users: " << g->ToString();
    ABSL_RETURN_IF_ERROR(cond->RemoveInstruction(g));
  }

  // Build new init tuple and replace while instruction in parent.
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

  // Remap all GTEs on while_op in parent.
  std::vector<HloInstruction*> while_users(while_op->users().begin(),
                                           while_op->users().end());
  for (HloInstruction* u : while_users) {
    if (u->opcode() == HloOpcode::kGetTupleElement) {
      int64_t idx = u->tuple_index();
      if (drop_indices.contains(idx)) {
        TF_RET_CHECK(u->user_count() == 0)
            << "Dropped while output GTE still has users: " << u->ToString();
        ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(u));
      } else {
        u->set_tuple_index(old_to_new[idx]);
        ABSL_RETURN_IF_ERROR(u->ReplaceOperandWithDifferentShape(0, new_while));
      }
    }
  }
  if (while_op->user_count() == 0) {
    ABSL_RETURN_IF_ERROR(parent->RemoveInstructionAndUnusedOperands(while_op));
  }
  return new_while;
}

// Inline tiny non-remat helper kCalls in a computation and fold trivial
// GTE(Tuple(...)) left behind by multi-output helpers.
absl::Status InlineTrivialHelperCallsInComp(HloComputation* comp) {
  bool iter_changed = true;
  while (iter_changed) {
    iter_changed = false;
    std::vector<HloInstruction*> to_inline;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (IsTrivialInlineableHelperCall(inst)) {
        to_inline.push_back(inst);
      }
    }
    for (HloInstruction* call : to_inline) {
      ABSL_RETURN_IF_ERROR(CallInliner::Inline(call).status());
      iter_changed = true;
    }
    std::vector<HloInstruction*> gtes;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kGetTupleElement &&
          inst->operand(0)->opcode() == HloOpcode::kTuple) {
        gtes.push_back(inst);
      }
    }
    for (HloInstruction* gte : gtes) {
      HloInstruction* elem =
          gte->mutable_operand(0)->mutable_operand(gte->tuple_index());
      ABSL_RETURN_IF_ERROR(gte->ReplaceAllUsesWith(elem));
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(gte));
      iter_changed = true;
    }
  }
  return absl::OkStatus();
}

// ============================================================================
// Phase 1: Intra-while duplicate tape discovery
// ============================================================================

struct IntraWhileDuplicate {
  int64_t canonical_slot = -1;
  int64_t duplicate_slot = -1;
  int64_t slice_dim = 0;
  int64_t tape_bytes = 0;
  DusWriteInfo dus;
};

std::vector<IntraWhileDuplicate> FindIntraWhileDuplicateTapes(
    const HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts) {
  std::vector<IntraWhileDuplicate> duplicates;
  if (!CanSafelyRebuildWhile(while_op, comp_use_counts)) {
    return duplicates;
  }
  const HloInstruction* init = while_op->operand(0);
  const HloComputation* body = while_op->while_body();
  const HloComputation* cond = while_op->while_condition();
  const HloInstruction* body_param = body->parameter_instruction(0);
  const HloInstruction* body_root = body->root_instruction();

  // Map output slot -> all output GTEs of while_op in parent.
  absl::flat_hash_map<int64_t, std::vector<const HloInstruction*>> out_gtes;
  for (const HloInstruction* u : while_op->users()) {
    if (u->opcode() == HloOpcode::kGetTupleElement) {
      out_gtes[u->tuple_index()].push_back(u);
    }
  }

  // Collect all valid single-dim DUS tape slots in deterministic slot order.
  std::vector<DusWriteInfo> writes;
  const int64_t num_slots = body_root->operand_count();
  for (int64_t slot = 0; slot < num_slots; ++slot) {
    if (!IsTupleSlotUnusedInComp(cond, slot)) {
      continue;
    }
    std::optional<DusWriteInfo> dus =
        MatchSingleDimDusWrite(body_root->operand(slot), body_param, slot);
    if (!dus.has_value()) {
      continue;
    }
    // Never merge a slot that has an in-place mutating downstream consumer,
    // which could force CopyInsertion to materialize a copy anyway.
    bool mutating_out = false;
    if (auto it = out_gtes.find(slot); it != out_gtes.end()) {
      for (const HloInstruction* gte : it->second) {
        if (HasAnyMutatingUse(gte)) {
          mutating_out = true;
          break;
        }
      }
    }
    if (mutating_out) {
      continue;
    }
    writes.push_back(*dus);
  }

  // Pairwise match duplicate writes (identical raw_val, idx, slice_dim, and
  // equivalent initial values). Keep the smallest slot as canonical.
  std::vector<bool> is_dup(writes.size(), false);
  for (size_t i = 0; i < writes.size(); ++i) {
    if (is_dup[i]) {
      continue;
    }
    const DusWriteInfo& canon = writes[i];
    const HloInstruction* canon_init = init->operand(canon.slot);
    for (size_t j = i + 1; j < writes.size(); ++j) {
      if (is_dup[j]) {
        continue;
      }
      const DusWriteInfo& cand = writes[j];
      if (canon.raw_val != cand.raw_val || canon.idx != cand.idx ||
          canon.slice_dim != cand.slice_dim) {
        continue;
      }
      const HloInstruction* cand_init = init->operand(cand.slot);
      if (!AreEquivalentInitValues(canon_init, cand_init)) {
        continue;
      }
      is_dup[j] = true;
      duplicates.push_back(IntraWhileDuplicate{
          canon.slot, cand.slot, cand.slice_dim,
          SafeShapeBytes(cand_init->shape()), cand});
    }
  }
  return duplicates;
}

// ============================================================================
// Phase 2: Cross-while redundant tape discovery
// ============================================================================

struct StackedInputSource {
  const HloInstruction* parent_tensor = nullptr;
  int64_t slice_dim = 0;
};

struct TapeChannel {
  int64_t fwd_slot = -1;
  int64_t bwd_slot = -1;
  int64_t slice_dim = 0;
  int64_t tape_bytes = 0;
  DusWriteInfo dus;
  std::vector<DsReadInfo> bwd_ds_reads;
};

struct RematCheckResult {
  bool ok = false;
  int op_count = 0;
  bool is_loop_invariant = false;
};

struct ScanPairAnalysis {
  const HloInstruction* w_fwd = nullptr;
  const HloInstruction* w_bwd = nullptr;
  const HloInstruction* fwd_idx = nullptr;
  const HloInstruction* bwd_idx = nullptr;
  std::vector<TapeChannel> channels;
  // Loop-invariant stacked inputs sliced by fwd_idx in fwd_body.
  absl::flat_hash_map<const HloInstruction*, StackedInputSource>
      fwd_ds_to_parent;
  // Loop-invariant passthrough GTEs in fwd_body -> parent tensor.
  absl::flat_hash_map<const HloInstruction*, const HloInstruction*>
      fwd_inv_gte_to_parent;
  // Indices into `channels` selected for elimination (deterministic order).
  std::vector<int> redundant_channel_indices;
  std::vector<RematCheckResult> redundant_channel_info;
  // Map from raw_val (in w_fwd body) -> kept channel index in `channels`.
  absl::flat_hash_map<const HloInstruction*, int> kept_raw_val_to_channel;
};

// Checks whether `root_val` (in `w_fwd`'s body) can be cheaply recomputed in
// `w_bwd`'s body from `kept_raw_vals`, `fwd_ds_to_parent`,
// `fwd_inv_gte_to_parent`, and constants/iotas, tracing through trivial
// inlineable helper calls (including multi-output tuple helpers) without
// mutating the module.
RematCheckResult CanRematFromKept(
    const HloInstruction* root_val,
    const absl::flat_hash_map<const HloInstruction*, int>& kept_raw_vals,
    const absl::flat_hash_map<const HloInstruction*, StackedInputSource>&
        fwd_ds_to_parent,
    const absl::flat_hash_map<const HloInstruction*, const HloInstruction*>&
        fwd_inv_gte_to_parent,
    int max_ops) {
  // Exact duplicate of a kept tape channel: 0 remat ops.
  if (kept_raw_vals.contains(root_val)) {
    return RematCheckResult{/*ok=*/true, /*op_count=*/0,
                            /*is_loop_invariant=*/false};
  }

  using VisitKey = std::pair<const HloInstruction*, const HloInstruction*>;
  absl::flat_hash_set<VisitKey> visited;
  int op_count = 0;
  bool ok = true;
  bool uses_loop_varying_leaf = false;

  std::function<void(const HloInstruction*, const HloInstruction*, int)> dfs =
      [&](const HloInstruction* u, const HloInstruction* call_site, int depth) {
        if (!ok) {
          return;
        }
        VisitKey key{u, call_site};
        if (!visited.insert(key).second) {
          return;
        }

        // Inside a helper callee: map kParameter back to caller operand.
        if (call_site != nullptr && u->opcode() == HloOpcode::kParameter) {
          dfs(call_site->operand(u->parameter_number()), /*call_site=*/nullptr,
              depth - 1);
          return;
        }

        // Top-level leaves in fwd_body:
        if (call_site == nullptr) {
          if (u != root_val && kept_raw_vals.contains(u)) {
            uses_loop_varying_leaf = true;
            return;
          }
          if (fwd_ds_to_parent.contains(u)) {
            uses_loop_varying_leaf = true;
            return;
          }
          if (fwd_inv_gte_to_parent.contains(u)) {
            return;
          }
          if ((u->opcode() == HloOpcode::kReshape ||
               u->opcode() == HloOpcode::kBitcast) &&
              fwd_ds_to_parent.contains(u->operand(0))) {
            uses_loop_varying_leaf = true;
            op_count++;
            if (op_count > max_ops) {
              ok = false;
            }
            return;
          }
        }

        // Trace through multi-output trivial helper call: GTE(kCall, idx).
        if (call_site == nullptr && depth < kMaxHelperTraceDepth &&
            u->opcode() == HloOpcode::kGetTupleElement &&
            IsTrivialInlineableHelperCall(u->operand(0))) {
          const HloInstruction* callee_root =
              u->operand(0)->to_apply()->root_instruction();
          if (callee_root->opcode() == HloOpcode::kTuple &&
              u->tuple_index() < callee_root->operand_count()) {
            dfs(callee_root->operand(u->tuple_index()), u->operand(0),
                depth + 1);
            return;
          }
        }

        // Trace through single-output trivial helper call.
        if (call_site == nullptr && depth < kMaxHelperTraceDepth &&
            IsTrivialInlineableHelperCall(u)) {
          const HloInstruction* callee_root = u->to_apply()->root_instruction();
          if (!callee_root->shape().IsTuple()) {
            dfs(callee_root, u, depth + 1);
            return;
          }
        }

        if (u->HasSideEffect() || !IsCheapRematOpcode(u->opcode())) {
          ok = false;
          return;
        }

        for (const HloInstruction* op : u->operands()) {
          dfs(op, call_site, depth);
          if (!ok) {
            return;
          }
        }

        op_count++;
        if (op_count > max_ops) {
          ok = false;
          return;
        }
      };

  dfs(root_val, /*call_site=*/nullptr, /*depth=*/0);
  return RematCheckResult{ok, op_count, ok && !uses_loop_varying_leaf};
}

std::optional<ScanPairAnalysis> AnalyzeScanPair(
    const HloInstruction* w_fwd, const HloInstruction* w_bwd,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts,
    int64_t min_tape_bytes, int max_remat_ops) {
  if (!CanSafelyRebuildWhile(w_fwd, comp_use_counts) ||
      !CanSafelyRebuildWhile(w_bwd, comp_use_counts)) {
    return std::nullopt;
  }

  const HloComputation* fwd_body = w_fwd->while_body();
  const HloComputation* bwd_body = w_bwd->while_body();
  const HloComputation* fwd_cond = w_fwd->while_condition();
  const HloComputation* bwd_cond = w_bwd->while_condition();
  const HloInstruction* fwd_init = w_fwd->operand(0);
  const HloInstruction* bwd_init = w_bwd->operand(0);

  // Map fwd_slot -> bwd_slot for slots whose sole output use is bwd_init.
  absl::flat_hash_map<int64_t, int> fwd_slot_gte_count;
  for (const HloInstruction* u : w_fwd->users()) {
    fwd_slot_gte_count[u->tuple_index()]++;
  }
  std::vector<std::pair<int64_t, int64_t>> fwd_to_bwd_slots;
  for (const HloInstruction* u : w_fwd->users()) {
    int64_t fslot = u->tuple_index();
    if (fwd_slot_gte_count[fslot] != 1) {
      continue;
    }
    if (u->user_count() != 1 || u->users()[0] != bwd_init) {
      continue;
    }
    int64_t bslot = -1;
    int count_in_init = 0;
    for (int64_t j = 0; j < bwd_init->operand_count(); ++j) {
      if (bwd_init->operand(j) == u) {
        bslot = j;
        count_in_init++;
      }
    }
    if (count_in_init != 1 || bslot < 0) {
      continue;
    }
    if (!IsWhilePassthroughSlot(w_bwd, bslot)) {
      continue;
    }
    if (!IsTupleSlotUnusedInComp(fwd_cond, fslot) ||
        !IsTupleSlotUnusedInComp(bwd_cond, bslot)) {
      continue;
    }
    fwd_to_bwd_slots.emplace_back(fslot, bslot);
  }
  if (fwd_to_bwd_slots.empty()) {
    return std::nullopt;
  }
  absl::c_sort(fwd_to_bwd_slots);

  const HloInstruction* fwd_param = fwd_body->parameter_instruction(0);
  const HloInstruction* bwd_param = bwd_body->parameter_instruction(0);
  const HloInstruction* fwd_root = fwd_body->root_instruction();

  // Collect all single-dim DS reads in bwd_body grouped by bwd_slot.
  absl::flat_hash_map<int64_t, std::vector<DsReadInfo>> bwd_reads_by_slot;
  absl::flat_hash_set<int64_t> bwd_slot_has_non_ds_use;
  for (const HloInstruction* u : bwd_param->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return std::nullopt;
    }
    int64_t bslot = u->tuple_index();
    for (const HloInstruction* gte_use : u->users()) {
      if (gte_use == bwd_body->root_instruction()) {
        continue;
      }
      std::optional<DsReadInfo> ds = MatchSingleDimDsRead(gte_use, bwd_param);
      if (ds.has_value()) {
        bwd_reads_by_slot[bslot].push_back(*ds);
      } else {
        bwd_slot_has_non_ds_use.insert(bslot);
      }
    }
  }

  // Ensure bwd_slot is not live-out of w_bwd.
  absl::flat_hash_set<int64_t> bwd_live_out_slots;
  for (const HloInstruction* u : w_bwd->users()) {
    if (u->user_count() > 0) {
      bwd_live_out_slots.insert(u->tuple_index());
    }
  }

  ScanPairAnalysis res;
  res.w_fwd = w_fwd;
  res.w_bwd = w_bwd;

  const HloInstruction* common_fwd_idx = nullptr;
  const HloInstruction* common_bwd_idx = nullptr;

  for (const auto& [fslot, bslot] : fwd_to_bwd_slots) {
    if (bwd_live_out_slots.contains(bslot) ||
        bwd_slot_has_non_ds_use.contains(bslot)) {
      continue;
    }
    auto it_reads = bwd_reads_by_slot.find(bslot);
    if (it_reads == bwd_reads_by_slot.end() || it_reads->second.empty()) {
      continue;
    }
    if (!IsPureConstantOrBroadcast(fwd_init->operand(fslot))) {
      continue;
    }
    std::optional<DusWriteInfo> dus =
        MatchSingleDimDusWrite(fwd_root->operand(fslot), fwd_param, fslot);
    if (!dus.has_value()) {
      continue;
    }

    // All correlated tape channels must use the same fwd_idx and bwd_idx, and
    // each channel's bwd reads must slice the exact same slice_dim as its DUS.
    if (common_fwd_idx == nullptr) {
      common_fwd_idx = dus->idx;
    } else if (common_fwd_idx != dus->idx) {
      continue;
    }
    bool reads_ok = true;
    for (const DsReadInfo& r : it_reads->second) {
      if (r.slice_dim != dus->slice_dim) {
        reads_ok = false;
        break;
      }
      if (common_bwd_idx == nullptr) {
        common_bwd_idx = r.idx;
      } else if (common_bwd_idx != r.idx) {
        reads_ok = false;
        break;
      }
    }
    if (!reads_ok) {
      continue;
    }

    TapeChannel ch;
    ch.fwd_slot = fslot;
    ch.bwd_slot = bslot;
    ch.slice_dim = dus->slice_dim;
    ch.tape_bytes = SafeShapeBytes(fwd_init->operand(fslot)->shape());
    ch.dus = *dus;
    ch.bwd_ds_reads = it_reads->second;
    res.channels.push_back(std::move(ch));
  }

  if (res.channels.empty() || common_fwd_idx == nullptr ||
      common_bwd_idx == nullptr) {
    return std::nullopt;
  }
  res.fwd_idx = common_fwd_idx;
  res.bwd_idx = common_bwd_idx;

  // Discover loop-invariant passthrough GTEs and stacked inputs sliced by
  // common_fwd_idx in fwd_body.
  for (const HloInstruction* inst : fwd_body->MakeInstructionPostOrder()) {
    if (inst->opcode() == HloOpcode::kGetTupleElement &&
        inst->operand(0) == fwd_param) {
      int64_t slot = inst->tuple_index();
      if (IsWhilePassthroughSlot(w_fwd, slot) &&
          IsSupportedTapeArrayShape(inst->shape())) {
        res.fwd_inv_gte_to_parent[inst] = fwd_init->operand(slot);
      }
      continue;
    }
    std::optional<DsReadInfo> ds = MatchSingleDimDsRead(inst, fwd_param);
    if (!ds.has_value() || ds->idx != common_fwd_idx) {
      continue;
    }
    if (!IsWhilePassthroughSlot(w_fwd, ds->slot)) {
      continue;
    }
    const HloInstruction* parent_tensor = fwd_init->operand(ds->slot);
    res.fwd_ds_to_parent[inst] =
        StackedInputSource{parent_tensor, ds->slice_dim};
  }

  // Greedy two-phase selection: start with all channels kept, then try
  // dropping downstream/derived channels first while preserving
  // rematerializability of every previously dropped channel.
  std::vector<bool> is_kept(res.channels.size(), true);
  auto rebuild_kept_map = [&]() {
    absl::flat_hash_map<const HloInstruction*, int> m;
    for (int i = 0; i < static_cast<int>(res.channels.size()); ++i) {
      if (is_kept[i]) {
        m.try_emplace(res.channels[i].dus.raw_val, i);
      }
    }
    return m;
  };

  absl::flat_hash_map<const HloInstruction*, int> po_idx;
  int idx_counter = 0;
  for (const HloInstruction* inst : fwd_body->MakeInstructionPostOrder()) {
    po_idx[inst] = idx_counter++;
  }
  std::vector<int> cand_order(res.channels.size());
  for (int i = 0; i < static_cast<int>(res.channels.size()); ++i) {
    cand_order[i] = i;
  }
  absl::c_sort(cand_order, [&](int a, int b) {
    int pa = po_idx[res.channels[a].dus.raw_val];
    int pb = po_idx[res.channels[b].dus.raw_val];
    if (pa != pb) {
      return pa > pb;  // Downstream / derived channels first.
    }
    if (res.channels[a].tape_bytes != res.channels[b].tape_bytes) {
      return res.channels[a].tape_bytes > res.channels[b].tape_bytes;
    }
    return res.channels[a].fwd_slot < res.channels[b].fwd_slot;
  });

  std::vector<int> dropped;
  std::vector<RematCheckResult> dropped_info;
  for (int c : cand_order) {
    const TapeChannel& ch = res.channels[c];
    is_kept[c] = false;
    auto kept_map = rebuild_kept_map();

    RematCheckResult check = CanRematFromKept(
        ch.dus.raw_val, kept_map, res.fwd_ds_to_parent,
        res.fwd_inv_gte_to_parent, max_remat_ops);
    if (check.ok && ch.tape_bytes < min_tape_bytes &&
        check.op_count > kSmallTapeTrivialOpLimit && !check.is_loop_invariant) {
      check.ok = false;
    }
    if (check.ok) {
      for (int prev_d : dropped) {
        if (!CanRematFromKept(res.channels[prev_d].dus.raw_val, kept_map,
                              res.fwd_ds_to_parent, res.fwd_inv_gte_to_parent,
                              max_remat_ops)
                 .ok) {
          check.ok = false;
          break;
        }
      }
    }
    if (check.ok) {
      dropped.push_back(c);
      dropped_info.push_back(check);
    } else {
      is_kept[c] = true;
    }
  }

  if (dropped.empty()) {
    return std::nullopt;
  }

  // Re-evaluate final remat stats against the final kept_map for accurate
  // reporting.
  res.kept_raw_val_to_channel = rebuild_kept_map();
  res.redundant_channel_indices = std::move(dropped);
  res.redundant_channel_info.resize(res.redundant_channel_indices.size());
  for (size_t k = 0; k < res.redundant_channel_indices.size(); ++k) {
    const TapeChannel& ch = res.channels[res.redundant_channel_indices[k]];
    res.redundant_channel_info[k] = CanRematFromKept(
        ch.dus.raw_val, res.kept_raw_val_to_channel, res.fwd_ds_to_parent,
        res.fwd_inv_gte_to_parent, max_remat_ops);
  }
  return res;
}

}  // namespace

ScanTapeAnalysisReport AnalyzeScanTapes(const HloModule& module,
                                        int64_t min_tape_bytes,
                                        int max_remat_ops) {
  ScanTapeAnalysisReport report;
  absl::flat_hash_map<const HloComputation*, int> comp_use_counts =
      ComputeComputationUseCounts(module);

  for (const HloComputation* comp : module.MakeNonfusionComputations()) {
    std::vector<const HloInstruction*> whiles;
    for (const HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kWhile) {
        whiles.push_back(inst);
      }
    }
    if (whiles.empty()) {
      continue;
    }

    // 1. Intra-while duplicate tapes.
    absl::flat_hash_map<const HloInstruction*, absl::flat_hash_set<int64_t>>
        deduped_slots;
    for (const HloInstruction* w : whiles) {
      std::vector<IntraWhileDuplicate> dups =
          FindIntraWhileDuplicateTapes(w, comp_use_counts);
      for (const IntraWhileDuplicate& dup : dups) {
        deduped_slots[w].insert(dup.duplicate_slot);
        report.intra_while_duplicate_tapes++;
        report.intra_while_duplicate_bytes += dup.tape_bytes;
        report.channels.push_back(RedundantTapeChannelSummary{
            std::string(comp->name()),
            std::string(w->name()),
            /*consumer_while_name=*/"",
            dup.duplicate_slot,
            dup.canonical_slot,
            dup.slice_dim,
            dup.tape_bytes,
            dup.dus.dus->shape().ToString(/*print_layout=*/false),
            std::string(dup.dus.raw_val->name()),
            /*is_intra_while_duplicate=*/true,
            /*is_loop_invariant=*/false,
            /*remat_op_count=*/0,
        });
      }
    }

    // 2. Cross-while redundant tapes.
    if (whiles.size() < 2) {
      continue;
    }
    for (size_t i = 0; i < whiles.size(); ++i) {
      const HloInstruction* w_fwd = whiles[i];
      for (size_t j = i + 1; j < whiles.size(); ++j) {
        const HloInstruction* w_bwd = whiles[j];
        std::optional<ScanPairAnalysis> analysis = AnalyzeScanPair(
            w_fwd, w_bwd, comp_use_counts, min_tape_bytes, max_remat_ops);
        if (!analysis.has_value()) {
          continue;
        }
        const auto& already_deduped = deduped_slots[w_fwd];
        for (size_t k = 0; k < analysis->redundant_channel_indices.size();
             ++k) {
          const TapeChannel& ch =
              analysis->channels[analysis->redundant_channel_indices[k]];
          if (already_deduped.contains(ch.fwd_slot)) {
            continue;
          }
          const RematCheckResult& info = analysis->redundant_channel_info[k];
          report.cross_while_redundant_tapes++;
          report.cross_while_redundant_bytes += ch.tape_bytes;
          report.channels.push_back(RedundantTapeChannelSummary{
              std::string(comp->name()),
              std::string(w_fwd->name()),
              std::string(w_bwd->name()),
              ch.fwd_slot,
              ch.bwd_slot,
              ch.slice_dim,
              ch.tape_bytes,
              ch.dus.dus->shape().ToString(/*print_layout=*/false),
              std::string(ch.dus.raw_val->name()),
              /*is_intra_while_duplicate=*/false,
              info.is_loop_invariant,
              info.op_count,
          });
        }
      }
    }
  }
  return report;
}

absl::StatusOr<bool> ScanTapeRematPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  absl::flat_hash_map<const HloComputation*, int> comp_use_counts =
      ComputeComputationUseCounts(*module);

  std::vector<HloComputation*> comps =
      module->MakeNonfusionComputations(execution_threads);

  for (HloComputation* comp : comps) {
    std::vector<HloInstruction*> whiles;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kWhile) {
        whiles.push_back(inst);
      }
    }
    if (whiles.empty()) {
      continue;
    }

    // ------------------------------------------------------------------------
    // Phase 1: Intra-while duplicate tape deduplication.
    // ------------------------------------------------------------------------
    for (size_t i = 0; i < whiles.size(); ++i) {
      HloInstruction* w = whiles[i];
      if (w == nullptr) {
        continue;
      }
      std::vector<IntraWhileDuplicate> dups =
          FindIntraWhileDuplicateTapes(w, comp_use_counts);
      if (dups.empty()) {
        continue;
      }

      // Find or create canonical output GTEs in `comp`, then redirect all
      // duplicate output GTEs to their canonical GTE.
      absl::flat_hash_map<int64_t, HloInstruction*> canon_gte_by_slot;
      std::vector<HloInstruction*> w_users(w->users().begin(),
                                           w->users().end());
      for (HloInstruction* u : w_users) {
        if (u->opcode() == HloOpcode::kGetTupleElement) {
          canon_gte_by_slot.try_emplace(u->tuple_index(), u);
        }
      }

      absl::flat_hash_set<int64_t> drop_slots;
      int64_t saved_bytes = 0;
      for (const IntraWhileDuplicate& dup : dups) {
        drop_slots.insert(dup.duplicate_slot);
        saved_bytes += dup.tape_bytes;
        HloInstruction* canon_gte = nullptr;
        if (auto it = canon_gte_by_slot.find(dup.canonical_slot);
            it != canon_gte_by_slot.end()) {
          canon_gte = it->second;
        } else {
          canon_gte = comp->AddInstruction(
              HloInstruction::CreateGetTupleElement(
                  w->shape().tuple_shapes(dup.canonical_slot), w,
                  dup.canonical_slot));
          canon_gte_by_slot[dup.canonical_slot] = canon_gte;
        }
        for (HloInstruction* u : w_users) {
          if (u->opcode() == HloOpcode::kGetTupleElement &&
              u->tuple_index() == dup.duplicate_slot) {
            ABSL_RETURN_IF_ERROR(u->ReplaceAllUsesWith(canon_gte));
          }
        }
      }

      VLOG(1) << "ScanTapeRematPass: deduplicating " << drop_slots.size()
              << " intra-while duplicate tape(s) (" << (saved_bytes / 1e6)
              << " MB) in " << w->name() << " of " << comp->name();

      ABSL_ASSIGN_OR_RETURN(
          HloInstruction * new_w,
          RebuildWhileTuple(w, drop_slots, /*append_passthroughs=*/{}));
      whiles[i] = new_w;
      changed = true;
    }

    // ------------------------------------------------------------------------
    // Phase 2: Cross-while redundant tape elimination.
    // ------------------------------------------------------------------------
    if (whiles.size() < 2) {
      continue;
    }
    for (size_t i = 0; i < whiles.size(); ++i) {
      HloInstruction* w_fwd = whiles[i];
      if (w_fwd == nullptr) {
        continue;
      }
      for (size_t j = i + 1; j < whiles.size(); ++j) {
        HloInstruction* w_bwd = whiles[j];
        if (w_bwd == nullptr) {
          continue;
        }
        if (w_bwd->operand(0)->opcode() != HloOpcode::kTuple) {
          continue;
        }

        // Quick connectivity check before running analysis.
        bool connected = false;
        for (const HloInstruction* u : w_fwd->users()) {
          if (u->opcode() == HloOpcode::kGetTupleElement &&
              u->user_count() == 1 && u->users()[0] == w_bwd->operand(0)) {
            connected = true;
            break;
          }
        }
        if (!connected) {
          continue;
        }

        // Read-only analysis BEFORE any inlining/mutation so untouched pairs
        // incur zero IR changes.
        std::optional<ScanPairAnalysis> pre_analysis = AnalyzeScanPair(
            w_fwd, w_bwd, comp_use_counts, min_tape_bytes_, max_remat_ops_);
        if (!pre_analysis.has_value()) {
          continue;
        }

        // Inline trivial helper calls ONLY for this confirmed redundant pair
        // so DUS/DS/silu/_where/tril are raw instructions during cloning.
        ABSL_RETURN_IF_ERROR(
            InlineTrivialHelperCallsInComp(w_fwd->while_body()));
        ABSL_RETURN_IF_ERROR(
            InlineTrivialHelperCallsInComp(w_bwd->while_body()));

        std::optional<ScanPairAnalysis> analysis = AnalyzeScanPair(
            w_fwd, w_bwd, comp_use_counts, min_tape_bytes_, max_remat_ops_);
        if (!analysis.has_value()) {
          continue;
        }

        int64_t saved_bytes = 0;
        for (int idx : analysis->redundant_channel_indices) {
          saved_bytes += analysis->channels[idx].tape_bytes;
        }
        VLOG(1) << "ScanTapeRematPass: eliminating "
                << analysis->redundant_channel_indices.size()
                << " redundant scan tape(s) (" << (saved_bytes / 1e6)
                << " MB) between " << w_fwd->name() << " and " << w_bwd->name()
                << " in " << comp->name();

        HloComputation* bwd_body = w_bwd->while_body();
        HloInstruction* bwd_param = bwd_body->parameter_instruction(0);
        HloInstruction* bwd_init = w_bwd->mutable_operand(0);

        // Map parent_tensor -> existing passthrough slot in w_bwd.
        absl::flat_hash_map<const HloInstruction*, int64_t> parent_to_bwd_slot;
        for (int64_t s = 0; s < bwd_init->operand_count(); ++s) {
          if (IsWhilePassthroughSlot(w_bwd, s)) {
            parent_to_bwd_slot.try_emplace(bwd_init->operand(s), s);
          }
        }

        std::vector<HloInstruction*> to_append_bwd;
        absl::flat_hash_map<const HloInstruction*, int64_t>
            missing_parent_to_future_slot;
        int64_t next_bwd_slot = bwd_init->operand_count();

        auto ensure_parent_in_bwd =
            [&](const HloInstruction* parent_tensor) -> int64_t {
          if (auto it = parent_to_bwd_slot.find(parent_tensor);
              it != parent_to_bwd_slot.end()) {
            return it->second;
          }
          if (auto it = missing_parent_to_future_slot.find(parent_tensor);
              it != missing_parent_to_future_slot.end()) {
            return it->second;
          }
          int64_t slot = next_bwd_slot++;
          missing_parent_to_future_slot[parent_tensor] = slot;
          to_append_bwd.push_back(const_cast<HloInstruction*>(parent_tensor));
          return slot;
        };

        // Collect every parent tensor needed (either stacked DS inputs or
        // direct loop-invariant passthroughs) across all eliminated channels.
        absl::flat_hash_set<const HloInstruction*> scan_visited;
        std::function<void(const HloInstruction*, const HloInstruction*)>
            collect_needed_parents = [&](const HloInstruction* u,
                                         const HloInstruction* root_val) {
              if (!scan_visited.insert(u).second) {
                return;
              }
              if (u != root_val &&
                  analysis->kept_raw_val_to_channel.contains(u)) {
                return;
              }
              if (auto it = analysis->fwd_ds_to_parent.find(u);
                  it != analysis->fwd_ds_to_parent.end()) {
                ensure_parent_in_bwd(it->second.parent_tensor);
                return;
              }
              if (auto it = analysis->fwd_inv_gte_to_parent.find(u);
                  it != analysis->fwd_inv_gte_to_parent.end()) {
                ensure_parent_in_bwd(it->second);
                return;
              }
              for (const HloInstruction* op : u->operands()) {
                collect_needed_parents(op, root_val);
              }
            };

        for (int ch_idx : analysis->redundant_channel_indices) {
          const TapeChannel& ch = analysis->channels[ch_idx];
          if (analysis->kept_raw_val_to_channel.contains(ch.dus.raw_val)) {
            continue;
          }
          collect_needed_parents(ch.dus.raw_val, ch.dus.raw_val);
        }

        // Append any missing passthrough parent tensors to w_bwd before
        // cloning into bwd_body.
        if (!to_append_bwd.empty()) {
          ABSL_ASSIGN_OR_RETURN(
              w_bwd, RebuildWhileTuple(w_bwd, /*drop_indices=*/{},
                                       to_append_bwd));
          whiles[j] = w_bwd;
          for (const auto& [pt, slot] : missing_parent_to_future_slot) {
            parent_to_bwd_slot[pt] = slot;
          }
        }

        // Map w_fwd body instruction -> equivalent instruction in bwd_body
        // (sharing CSE across all eliminated channels).
        absl::flat_hash_map<const HloInstruction*, HloInstruction*> fwd_to_bwd;

        // Pre-populate kept tape channels' raw_val -> sliced value in bwd_body
        // in deterministic channel order.
        for (int ch_idx = 0; ch_idx < static_cast<int>(analysis->channels.size());
             ++ch_idx) {
          const TapeChannel& kept_ch = analysis->channels[ch_idx];
          auto it = analysis->kept_raw_val_to_channel.find(kept_ch.dus.raw_val);
          if (it == analysis->kept_raw_val_to_channel.end() ||
              it->second != ch_idx) {
            continue;
          }
          HloInstruction* ds =
              const_cast<HloInstruction*>(kept_ch.bwd_ds_reads[0].ds);
          HloInstruction* mapped = ds;
          if (!ShapeUtil::Equal(ds->shape(), kept_ch.dus.raw_val->shape())) {
            HloInstruction* existing_r = nullptr;
            for (HloInstruction* u : ds->users()) {
              if ((u->opcode() == HloOpcode::kReshape ||
                   u->opcode() == HloOpcode::kBitcast) &&
                  ShapeUtil::Equal(u->shape(), kept_ch.dus.raw_val->shape())) {
                existing_r = u;
                break;
              }
            }
            if (existing_r != nullptr) {
              mapped = existing_r;
            } else {
              mapped = bwd_body->AddInstruction(HloInstruction::CreateReshape(
                  kept_ch.dus.raw_val->shape(), ds));
            }
          }
          fwd_to_bwd[kept_ch.dus.raw_val] = mapped;
        }

        // Index existing DS reads in bwd_body by (bwd_slot, slice_dim) so we
        // reuse existing slices of stacked weights instead of duplicating them.
        absl::flat_hash_map<std::pair<int64_t, int64_t>, HloInstruction*>
            bwd_slot_dim_to_ds;
        for (HloInstruction* inst : bwd_body->MakeInstructionPostOrder()) {
          std::optional<DsReadInfo> ds = MatchSingleDimDsRead(inst, bwd_param);
          if (ds.has_value() && ds->idx == analysis->bwd_idx) {
            bwd_slot_dim_to_ds.try_emplace({ds->slot, ds->slice_dim}, inst);
          }
        }

        // Index existing GTEs of bwd_param by slot.
        absl::flat_hash_map<int64_t, HloInstruction*> bwd_slot_to_gte;
        for (HloInstruction* u : bwd_param->users()) {
          if (u->opcode() == HloOpcode::kGetTupleElement) {
            bwd_slot_to_gte.try_emplace(u->tuple_index(), u);
          }
        }

        auto get_or_create_bwd_gte = [&](int64_t bslot,
                                         const Shape& shape) -> HloInstruction* {
          if (auto it = bwd_slot_to_gte.find(bslot);
              it != bwd_slot_to_gte.end()) {
            return it->second;
          }
          HloInstruction* gte = bwd_body->AddInstruction(
              HloInstruction::CreateGetTupleElement(shape, bwd_param, bslot));
          bwd_slot_to_gte[bslot] = gte;
          return gte;
        };

        auto get_or_create_bwd_ds =
            [&](const HloInstruction* fwd_ds_inst) -> HloInstruction* {
          if (auto it = fwd_to_bwd.find(fwd_ds_inst); it != fwd_to_bwd.end()) {
            return it->second;
          }
          const StackedInputSource& src =
              analysis->fwd_ds_to_parent.at(fwd_ds_inst);
          int64_t bslot = parent_to_bwd_slot.at(src.parent_tensor);
          if (auto it = bwd_slot_dim_to_ds.find({bslot, src.slice_dim});
              it != bwd_slot_dim_to_ds.end() &&
              ShapeUtil::Equal(it->second->shape(), fwd_ds_inst->shape())) {
            fwd_to_bwd[fwd_ds_inst] = it->second;
            return it->second;
          }
          HloInstruction* gte =
              get_or_create_bwd_gte(bslot, src.parent_tensor->shape());
          const int64_t rank = src.parent_tensor->shape().dimensions().size();
          HloInstruction* bwd_idx_inst =
              const_cast<HloInstruction*>(analysis->bwd_idx);
          const PrimitiveType idx_type = bwd_idx_inst->shape().element_type();
          HloInstruction* zero = bwd_body->AddInstruction(
              HloInstruction::CreateConstant(LiteralUtil::Zero(idx_type)));
          std::vector<HloInstruction*> starts(rank, zero);
          starts[src.slice_dim] = bwd_idx_inst;
          std::vector<int64_t> slice_sizes(
              src.parent_tensor->shape().dimensions().begin(),
              src.parent_tensor->shape().dimensions().end());
          slice_sizes[src.slice_dim] = 1;
          HloInstruction* ds =
              bwd_body->AddInstruction(HloInstruction::CreateDynamicSlice(
                  fwd_ds_inst->shape(), gte, starts, slice_sizes));
          bwd_slot_dim_to_ds[{bslot, src.slice_dim}] = ds;
          fwd_to_bwd[fwd_ds_inst] = ds;
          return ds;
        };

        std::function<HloInstruction*(const HloInstruction*)> clone_into_bwd =
            [&](const HloInstruction* u) -> HloInstruction* {
          if (auto it = fwd_to_bwd.find(u); it != fwd_to_bwd.end()) {
            return it->second;
          }
          if (analysis->fwd_ds_to_parent.contains(u)) {
            return get_or_create_bwd_ds(u);
          }
          if (auto it = analysis->fwd_inv_gte_to_parent.find(u);
              it != analysis->fwd_inv_gte_to_parent.end()) {
            int64_t bslot = parent_to_bwd_slot.at(it->second);
            HloInstruction* gte =
                get_or_create_bwd_gte(bslot, it->second->shape());
            fwd_to_bwd[u] = gte;
            return gte;
          }
          std::vector<HloInstruction*> new_ops;
          new_ops.reserve(u->operand_count());
          for (const HloInstruction* op : u->operands()) {
            new_ops.push_back(clone_into_bwd(op));
          }
          HloInstruction* cloned = bwd_body->AddInstruction(
              u->CloneWithNewOperands(u->shape(), new_ops));
          fwd_to_bwd[u] = cloned;
          return cloned;
        };

        // Replace every eliminated channel's DS reads in bwd_body.
        absl::flat_hash_set<int64_t> drop_fwd_slots;
        absl::flat_hash_set<int64_t> drop_bwd_slots;
        for (int ch_idx : analysis->redundant_channel_indices) {
          const TapeChannel& ch = analysis->channels[ch_idx];
          HloInstruction* remat_raw = clone_into_bwd(ch.dus.raw_val);
          for (const DsReadInfo& r : ch.bwd_ds_reads) {
            HloInstruction* ds_inst = const_cast<HloInstruction*>(r.ds);
            HloInstruction* replacement = remat_raw;
            if (!ShapeUtil::Equal(remat_raw->shape(), ds_inst->shape())) {
              replacement = bwd_body->AddInstruction(
                  HloInstruction::CreateReshape(ds_inst->shape(), remat_raw));
            }
            ABSL_RETURN_IF_ERROR(ds_inst->ReplaceAllUsesWith(replacement));
            ABSL_RETURN_IF_ERROR(bwd_body->RemoveInstruction(ds_inst));
          }
          drop_fwd_slots.insert(ch.fwd_slot);
          drop_bwd_slots.insert(ch.bwd_slot);
        }

        // Rebuild w_bwd first so it stops referencing w_fwd's dropped output
        // GTEs, then rebuild w_fwd.
        ABSL_ASSIGN_OR_RETURN(
            w_bwd, RebuildWhileTuple(w_bwd, drop_bwd_slots,
                                     /*append_passthroughs=*/{}));
        whiles[j] = w_bwd;
        ABSL_ASSIGN_OR_RETURN(
            w_fwd, RebuildWhileTuple(w_fwd, drop_fwd_slots,
                                     /*append_passthroughs=*/{}));
        whiles[i] = w_fwd;
        changed = true;
      }
    }
  }

  return changed;
}

}  // namespace xla

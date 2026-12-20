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

#include "xla/backends/gpu/hlo/transforms/dot_bf16_demotion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/linked_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/tensor_float_32_utils.h"
#include "xla/backends/gpu/hlo/transforms/dot_operand_converter.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

bool IsBf16ExactScalarConstant(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kConstant ||
      !ShapeUtil::IsScalar(instr->shape()) ||
      instr->shape().element_type() != F32) {
    return false;
  }
  const float val = instr->literal().GetFirstElement<float>();
  if (std::isnan(val)) {
    return false;
  }
  return static_cast<float>(static_cast<bfloat16>(val)) == val;
}

// Returns true if `instr` only moves or combines values without changing their
// numerical representation (so BF16-exact inputs produce BF16-exact outputs).
bool IsValuePreservingDataMovement(const HloInstruction* instr) {
  if (!instr->shape().IsArray() || instr->shape().element_type() != F32) {
    return false;
  }
  switch (instr->opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCopy:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return instr->operand(0)->shape().element_type() ==
             instr->shape().element_type();
    case HloOpcode::kPad:
      return instr->operand(0)->shape().element_type() ==
                 instr->shape().element_type() &&
             IsBf16ExactScalarConstant(instr->operand(1));
    case HloOpcode::kConcatenate:
      return instr->operand_count() > 0 &&
             absl::c_all_of(instr->operands(), [&](const HloInstruction* op) {
               return op->shape().IsArray() &&
                      op->shape().element_type() ==
                          instr->shape().element_type();
             });
    default:
      return false;
  }
}

// Returns true if `instr` is a direct `convert<f32>(bf16)` with matching
// non-type shape (and no control dependencies), so its BF16 source can be
// reused directly without allocating any new buffer.
bool IsFreeBf16Bypass(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kConvert &&
         !instr->HasControlDependencies() && instr->shape().IsArray() &&
         instr->shape().element_type() == F32 &&
         instr->operand(0)->shape().element_type() == BF16 &&
         ShapeUtil::Equal(instr->operand(0)->shape(),
                          ShapeUtil::ChangeElementType(instr->shape(), BF16));
}

bool IsBf16ExactLeaf(const HloInstruction* instr) {
  if (!instr->shape().IsArray() || instr->shape().element_type() != F32) {
    return false;
  }
  switch (instr->opcode()) {
    case HloOpcode::kConvert:
      return primitive_util::CastPreservesValues(
          instr->operand(0)->shape().element_type(), BF16);
    case HloOpcode::kReducePrecision: {
      const auto* rp = Cast<HloReducePrecisionInstruction>(instr);
      return rp->exponent_bits() <= primitive_util::ExponentWidth(BF16) &&
             rp->mantissa_bits() <= primitive_util::SignificandWidth(BF16) - 1;
    }
    default:
      return false;
  }
}

bool IsEligibleF32Dot(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kDot || instr->operand_count() != 2) {
    return false;
  }
  const PrimitiveType out = instr->shape().element_type();
  const PrecisionConfig& pc = instr->precision_config();
  return (out == F32 || out == BF16) &&
         instr->operand(0)->shape().element_type() == F32 &&
         instr->operand(1)->shape().element_type() == F32 &&
         pc.algorithm() == PrecisionConfig::ALG_UNSET &&
         absl::c_all_of(pc.operand_precision(),
                        [](int p) { return p <= PrecisionConfig::HIGH; });
}

// Describes a closed group of `kWhile` instructions sharing `body` and their
// condition computations, along with loop-invariant F32 tuple slots whose init
// operand in every caller has an already-live BF16 source.
struct WhileGroupInfo {
  HloComputation* body = nullptr;
  std::vector<HloInstruction*> callers;
  std::vector<HloComputation*> conds;
  // Maps loop-invariant F32 slot index -> BF16 source instruction per caller
  // (in the same order as `callers`).
  absl::flat_hash_map<int64_t, std::vector<HloInstruction*>>
      passthrough_bf16_slots;
};

bool AllUsersAreGtes(const HloInstruction* instr) {
  return absl::c_all_of(instr->users(), [](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kGetTupleElement;
  });
}

// Analyzes whether `body` is a closed while-body group eligible for
// loop-invariant BF16 tuple forwarding.
WhileGroupInfo AnalyzeWhileGroup(
    HloComputation* body,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    const absl::flat_hash_map<const HloInstruction*, HloInstruction*>&
        forwarded_bf16_map) {
  WhileGroupInfo info;
  auto thread_allowed = [&](const HloComputation* comp) {
    return execution_threads.empty() ||
           execution_threads.contains(comp->execution_thread());
  };
  if (body->num_parameters() != 1 || !thread_allowed(body)) {
    return info;
  }
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* body_root = body->root_instruction();
  if (!body_param->shape().IsTuple() ||
      body_root->opcode() != HloOpcode::kTuple ||
      body_param->has_sharding() || body_root->has_sharding() ||
      !AllUsersAreGtes(body_param)) {
    return info;
  }

  const auto& raw_callers = body->caller_instructions();
  if (raw_callers.empty()) {
    return info;
  }
  std::vector<HloInstruction*> callers(raw_callers.begin(), raw_callers.end());
  absl::c_sort(callers, [](const HloInstruction* a, const HloInstruction* b) {
    return a->unique_id() < b->unique_id();
  });

  absl::flat_hash_set<const HloInstruction*> caller_set;
  absl::flat_hash_set<HloComputation*> cond_set;
  for (HloInstruction* caller : callers) {
    if (caller->opcode() != HloOpcode::kWhile ||
        !thread_allowed(caller->parent()) ||
        caller->while_body() != body || caller->while_condition() == body ||
        caller->while_condition() == nullptr ||
        caller == caller->parent()->root_instruction() ||
        caller->HasControlDependencies() || caller->has_sharding() ||
        caller->operand(0)->opcode() != HloOpcode::kTuple ||
        !AllUsersAreGtes(caller)) {
      return info;
    }
    caller_set.insert(caller);
    cond_set.insert(caller->while_condition());
  }

  std::vector<HloComputation*> conds(cond_set.begin(), cond_set.end());
  absl::c_sort(conds, [](const HloComputation* a, const HloComputation* b) {
    return a->unique_id() < b->unique_id();
  });
  for (HloComputation* cond : conds) {
    if (cond->num_parameters() != 1 || !thread_allowed(cond) ||
        cond->parameter_instruction(0)->has_sharding() ||
        !AllUsersAreGtes(cond->parameter_instruction(0))) {
      return info;
    }
    for (const HloInstruction* cond_caller : cond->caller_instructions()) {
      if (!caller_set.contains(cond_caller)) {
        return info;
      }
    }
  }

  const int64_t num_slots = body_param->shape().tuple_shapes().size();
  for (int64_t slot = 0; slot < num_slots; ++slot) {
    const Shape& slot_shape = body_param->shape().tuple_shapes(slot);
    if (!slot_shape.IsArray() || slot_shape.element_type() != F32) {
      continue;
    }
    // Check loop-invariance inside `body`.
    const HloInstruction* root_op = body_root->operand(slot);
    if (root_op->opcode() != HloOpcode::kGetTupleElement ||
        root_op->operand(0) != body_param || root_op->tuple_index() != slot) {
      continue;
    }

    const Shape expected_bf16_shape =
        ShapeUtil::ChangeElementType(slot_shape, BF16);
    std::vector<HloInstruction*> bf16_srcs;
    bf16_srcs.reserve(callers.size());
    bool all_callers_ok = true;
    for (HloInstruction* caller : callers) {
      HloInstruction* init_op = caller->mutable_operand(0)->mutable_operand(slot);
      HloInstruction* bf16_src = nullptr;
      if (IsFreeBf16Bypass(init_op)) {
        bf16_src = init_op->mutable_operand(0);
      } else if (auto it = forwarded_bf16_map.find(init_op);
                 it != forwarded_bf16_map.end()) {
        bf16_src = it->second;
      }
      if (bf16_src == nullptr ||
          !ShapeUtil::Equal(bf16_src->shape(), expected_bf16_shape)) {
        all_callers_ok = false;
        break;
      }
      bf16_srcs.push_back(bf16_src);
    }
    if (all_callers_ok) {
      info.passthrough_bf16_slots.emplace(slot, std::move(bf16_srcs));
    }
  }

  if (!info.passthrough_bf16_slots.empty()) {
    info.body = body;
    info.callers = std::move(callers);
    info.conds = std::move(conds);
  }
  return info;
}

bool IsFreeWhilePassthroughBypass(const HloInstruction* instr,
                                  const WhileGroupInfo& while_group) {
  return while_group.body != nullptr &&
         instr->opcode() == HloOpcode::kGetTupleElement &&
         !instr->HasControlDependencies() &&
         instr->operand(0) == while_group.body->parameter_instruction(0) &&
         while_group.passthrough_bf16_slots.contains(instr->tuple_index());
}

// Rebuilds every `kWhile` in `while_group` along with `body` and `conds`,
// dropping `drop_indices` and appending loop-invariant `append_per_caller`
// slots. Updates `while_group.callers` in place and returns the newly created
// passthrough GTEs inside `body` (in the same order as `append_slots`).
absl::StatusOr<std::vector<HloInstruction*>> RebuildWhileGroupTuple(
    WhileGroupInfo& while_group,
    const absl::flat_hash_set<int64_t>& drop_indices,
    absl::Span<const int64_t> append_slots) {
  if (drop_indices.empty() && append_slots.empty()) {
    return std::vector<HloInstruction*>{};
  }
  HloComputation* body = while_group.body;
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* old_body_root = body->root_instruction();
  const int64_t old_n = body_param->shape().tuple_shapes().size();

  std::vector<int64_t> old_to_new(old_n, -1);
  std::vector<Shape> new_shapes;
  std::vector<HloInstruction*> new_body_root_ops;
  new_shapes.reserve(old_n - drop_indices.size() + append_slots.size());
  new_body_root_ops.reserve(old_n - drop_indices.size() + append_slots.size());

  for (int64_t i = 0; i < old_n; ++i) {
    if (drop_indices.contains(i)) {
      continue;
    }
    old_to_new[i] = static_cast<int64_t>(new_shapes.size());
    new_shapes.push_back(body_param->shape().tuple_shapes(i));
    new_body_root_ops.push_back(old_body_root->mutable_operand(i));
  }

  for (int64_t slot : append_slots) {
    new_shapes.push_back(
        while_group.passthrough_bf16_slots.at(slot)[0]->shape());
  }
  const Shape new_tuple_shape = ShapeUtil::MakeTupleShape(new_shapes);

  auto remap_param_gtes = [&](HloInstruction* param) {
    *param->mutable_shape() = new_tuple_shape;
    std::vector<HloInstruction*> dead_gtes;
    if (drop_indices.empty()) {
      return dead_gtes;
    }
    for (HloInstruction* user : param->users()) {
      if (user->opcode() == HloOpcode::kGetTupleElement) {
        const int64_t idx = user->tuple_index();
        if (drop_indices.contains(idx)) {
          dead_gtes.push_back(user);
        } else {
          user->set_tuple_index(old_to_new[idx]);
        }
      }
    }
    return dead_gtes;
  };

  std::vector<HloInstruction*> dead_body_gtes = remap_param_gtes(body_param);
  std::vector<std::pair<HloComputation*, std::vector<HloInstruction*>>>
      dead_cond_gtes;
  dead_cond_gtes.reserve(while_group.conds.size());
  for (HloComputation* cond : while_group.conds) {
    dead_cond_gtes.emplace_back(
        cond, remap_param_gtes(cond->parameter_instruction(0)));
  }

  std::vector<HloInstruction*> appended_body_gtes;
  appended_body_gtes.reserve(append_slots.size());
  const int64_t base_append_idx =
      static_cast<int64_t>(new_shapes.size() - append_slots.size());
  for (size_t k = 0; k < append_slots.size(); ++k) {
    const int64_t new_slot = base_append_idx + static_cast<int64_t>(k);
    HloInstruction* gte = body->AddInstruction(
        HloInstruction::CreateGetTupleElement(new_shapes[new_slot], body_param,
                                              new_slot));
    new_body_root_ops.push_back(gte);
    appended_body_gtes.push_back(gte);
  }

  HloInstruction* new_body_root =
      body->AddInstruction(HloInstruction::CreateTuple(new_body_root_ops));
  new_body_root->set_metadata(old_body_root->metadata());
  body->set_root_instruction(new_body_root, /*accept_different_shape=*/true);
  if (old_body_root->user_count() == 0) {
    ABSL_RETURN_IF_ERROR(body->RemoveInstruction(old_body_root));
  }

  for (HloInstruction* dead_gte : dead_body_gtes) {
    TF_RET_CHECK(dead_gte->user_count() == 0)
        << "Dropped while body GTE still has users: " << dead_gte->ToString();
    ABSL_RETURN_IF_ERROR(body->RemoveInstruction(dead_gte));
  }
  for (auto& [cond, dead_gtes] : dead_cond_gtes) {
    for (HloInstruction* dead_gte : dead_gtes) {
      TF_RET_CHECK(dead_gte->user_count() == 0)
          << "Dropped while condition GTE still has users: "
          << dead_gte->ToString();
      ABSL_RETURN_IF_ERROR(cond->RemoveInstruction(dead_gte));
    }
  }

  // Rebuild every caller `kWhile` in `while_group`.
  for (size_t c = 0; c < while_group.callers.size(); ++c) {
    HloInstruction* old_while = while_group.callers[c];
    HloComputation* parent = old_while->parent();
    HloInstruction* old_init = old_while->mutable_operand(0);
    std::vector<HloInstruction*> new_init_ops;
    new_init_ops.reserve(new_shapes.size());
    for (int64_t i = 0; i < old_n; ++i) {
      if (!drop_indices.contains(i)) {
        new_init_ops.push_back(old_init->mutable_operand(i));
      }
    }
    for (int64_t slot : append_slots) {
      new_init_ops.push_back(while_group.passthrough_bf16_slots.at(slot)[c]);
    }
    HloInstruction* new_init =
        parent->AddInstruction(HloInstruction::CreateTuple(new_init_ops));
    HloInstruction* new_while = parent->AddInstruction(
        HloInstruction::CreateWhile(new_tuple_shape,
                                    old_while->while_condition(), body,
                                    new_init));
    new_while->set_metadata(old_while->metadata());
    if (old_while->has_frontend_attributes()) {
      new_while->set_frontend_attributes(old_while->frontend_attributes());
    }
    if (old_while->has_backend_config()) {
      new_while->set_raw_backend_config_string(
          old_while->raw_backend_config_string());
    }

    std::vector<HloInstruction*> while_users(old_while->users().begin(),
                                             old_while->users().end());
    for (HloInstruction* user : while_users) {
      if (user->opcode() == HloOpcode::kGetTupleElement) {
        const int64_t idx = user->tuple_index();
        if (drop_indices.contains(idx)) {
          TF_RET_CHECK(user->user_count() == 0)
              << "Dropped while output GTE still has users: "
              << user->ToString();
          ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(user));
        } else {
          user->set_tuple_index(old_to_new[idx]);
          ABSL_RETURN_IF_ERROR(
              user->ReplaceOperandWithDifferentShape(0, new_while));
        }
      }
    }
    if (old_while->user_count() == 0) {
      ABSL_RETURN_IF_ERROR(
          parent->RemoveInstructionAndUnusedOperands(old_while));
    }
    while_group.callers[c] = new_while;
  }

  return appended_body_gtes;
}

// Returns true iff `slot` in `while_group` has no remaining uses in any
// condition, any caller's `while` output GTEs, or inside `body` other than the
// passthrough edge into `body_root->operand(slot)`.
bool IsWhilePassthroughSlotDead(const WhileGroupInfo& while_group,
                                int64_t slot) {
  HloComputation* body = while_group.body;
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* body_root = body->root_instruction();
  if (body_root->user_count() != 0) {
    return false;
  }

  for (const HloComputation* cond : while_group.conds) {
    for (const HloInstruction* user : cond->parameter_instruction(0)->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement) {
        return false;
      }
      if (user->tuple_index() == slot &&
          (user->user_count() > 0 || user->IsRoot() ||
           user->HasControlDependencies())) {
        return false;
      }
    }
  }
  for (const HloInstruction* caller : while_group.callers) {
    for (const HloInstruction* user : caller->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement) {
        return false;
      }
      if (user->tuple_index() == slot &&
          (user->user_count() > 0 || user->IsRoot() ||
           user->HasControlDependencies())) {
        return false;
      }
    }
  }
  for (const HloInstruction* user : body_param->users()) {
    if (user->opcode() != HloOpcode::kGetTupleElement) {
      return false;
    }
    if (user->tuple_index() != slot) {
      continue;
    }
    if (user->HasControlDependencies()) {
      return false;
    }
    for (const HloInstruction* gte_user : user->users()) {
      if (gte_user != body_root) {
        return false;
      }
      auto indices = body_root->OperandIndices(user);
      if (indices.size() != 1 || indices[0] != slot) {
        return false;
      }
    }
  }
  return true;
}

// Walks the value-preserving data-movement DAG from `operand` to its producing
// leaves. Returns true iff every leaf is BF16-exact (including free while
// passthrough slots), appending all non-free nodes on the DAG to
// `non_free_nodes` and any needed while passthrough slots to `while_slots`.
bool CollectNonFreeChain(HloInstruction* operand,
                         const WhileGroupInfo& while_group,
                         absl::flat_hash_set<const HloInstruction*>& visited,
                         std::vector<HloInstruction*>& non_free_nodes,
                         absl::flat_hash_set<int64_t>& while_slots) {
  if (!visited.insert(operand).second) {
    return true;
  }
  if (IsFreeWhilePassthroughBypass(operand, while_group)) {
    while_slots.insert(operand->tuple_index());
    return true;
  }
  if (IsValuePreservingDataMovement(operand)) {
    if (operand->opcode() == HloOpcode::kConcatenate) {
      for (HloInstruction* sub : operand->mutable_operands()) {
        if (!CollectNonFreeChain(sub, while_group, visited, non_free_nodes,
                                 while_slots)) {
          return false;
        }
      }
    } else {
      if (!CollectNonFreeChain(operand->mutable_operand(0), while_group,
                               visited, non_free_nodes, while_slots)) {
        return false;
      }
    }
    non_free_nodes.push_back(operand);
    return true;
  }
  if (!IsBf16ExactLeaf(operand)) {
    return false;
  }
  if (!IsFreeBf16Bypass(operand)) {
    non_free_nodes.push_back(operand);
  }
  return true;
}

HloInstruction* DemoteOperandToBf16(
    HloInstruction* operand, const WhileGroupInfo& while_group,
    const absl::flat_hash_map<int64_t, HloInstruction*>&
        while_slot_to_bf16_gte,
    absl::flat_hash_map<HloInstruction*, HloInstruction*>& cache) {
  if (auto it = cache.find(operand); it != cache.end()) {
    return it->second;
  }
  HloInstruction* demoted = nullptr;
  if (IsFreeWhilePassthroughBypass(operand, while_group)) {
    demoted = while_slot_to_bf16_gte.at(operand->tuple_index());
  } else if (IsFreeBf16Bypass(operand)) {
    demoted = operand->mutable_operand(0);
  } else if (IsValuePreservingDataMovement(operand)) {
    const Shape bf16_shape =
        ShapeUtil::ChangeElementType(operand->shape(), BF16);
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(operand->operand_count());
    if (operand->opcode() == HloOpcode::kConcatenate) {
      for (HloInstruction* sub : operand->mutable_operands()) {
        new_operands.push_back(DemoteOperandToBf16(
            sub, while_group, while_slot_to_bf16_gte, cache));
      }
    } else if (operand->opcode() == HloOpcode::kPad) {
      new_operands.push_back(DemoteOperandToBf16(
          operand->mutable_operand(0), while_group, while_slot_to_bf16_gte,
          cache));
      const float pad_val =
          operand->operand(1)->literal().GetFirstElement<float>();
      HloInstruction* bf16_pad = operand->AddInstruction(
          HloInstruction::CreateConstant(
              LiteralUtil::CreateR0<bfloat16>(static_cast<bfloat16>(pad_val))));
      new_operands.push_back(bf16_pad);
    } else {
      new_operands.push_back(DemoteOperandToBf16(
          operand->mutable_operand(0), while_group, while_slot_to_bf16_gte,
          cache));
      for (int64_t i = 1; i < operand->operand_count(); ++i) {
        new_operands.push_back(operand->mutable_operand(i));
      }
    }
    demoted = operand->AddInstruction(
        operand->CloneWithNewOperands(bf16_shape, new_operands));
  } else {
    const Shape bf16_shape =
        ShapeUtil::ChangeElementType(operand->shape(), BF16);
    HloInstruction* source = operand->opcode() == HloOpcode::kConvert
                                 ? operand->mutable_operand(0)
                                 : operand;
    demoted = operand->AddInstruction(
        HloInstruction::CreateConvert(bf16_shape, source));
  }
  cache[operand] = demoted;
  return demoted;
}

absl::StatusOr<bool> RunOnComputation(
    HloComputation* comp,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    absl::flat_hash_map<const HloInstruction*, HloInstruction*>&
        forwarded_bf16_map) {
  WhileGroupInfo while_group =
      AnalyzeWhileGroup(comp, execution_threads, forwarded_bf16_map);

  absl::linked_hash_set<HloInstruction*> candidate_dots;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>> dot_nodes;
  absl::flat_hash_map<HloInstruction*, absl::flat_hash_set<int64_t>>
      dot_while_slots;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>>
      node_to_dots;
  absl::linked_hash_set<HloInstruction*> active_nodes;

  for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
    if (!IsEligibleF32Dot(instr)) {
      continue;
    }
    std::vector<HloInstruction*> nodes;
    absl::flat_hash_set<const HloInstruction*> visited;
    absl::flat_hash_set<int64_t> while_slots;
    if (!CollectNonFreeChain(instr->mutable_operand(0), while_group, visited,
                             nodes, while_slots) ||
        !CollectNonFreeChain(instr->mutable_operand(1), while_group, visited,
                             nodes, while_slots)) {
      continue;
    }
    candidate_dots.insert(instr);
    for (HloInstruction* node : nodes) {
      active_nodes.insert(node);
      node_to_dots[node].push_back(instr);
    }
    dot_nodes.emplace(instr, std::move(nodes));
    if (!while_slots.empty()) {
      dot_while_slots.emplace(instr, std::move(while_slots));
    }
  }
  if (candidate_dots.empty()) {
    return false;
  }

  // Prune any dot whose non-free chain is also kept alive in F32 (by root,
  // control dependencies, a non-candidate consumer, or a pruned candidate dot).
  absl::flat_hash_set<HloInstruction*> blocked;
  std::deque<HloInstruction*> queue;
  auto mark_blocked = [&](HloInstruction* node) {
    if (blocked.insert(node).second) {
      queue.push_back(node);
    }
  };
  for (HloInstruction* node : active_nodes) {
    if (node->IsRoot() || node->HasControlDependencies() ||
        absl::c_any_of(node->users(), [&](HloInstruction* user) {
          return !candidate_dots.contains(user) && !active_nodes.contains(user);
        })) {
      mark_blocked(node);
    }
  }
  while (!queue.empty()) {
    HloInstruction* node = queue.front();
    queue.pop_front();
    for (HloInstruction* dot : node_to_dots[node]) {
      if (candidate_dots.erase(dot) != 0) {
        for (HloInstruction* dep : dot_nodes[dot]) {
          mark_blocked(dep);
        }
      }
    }
  }
  if (candidate_dots.empty()) {
    return false;
  }

  // Collect all loop-invariant while slots actually needed by surviving dots
  // (sorted deterministically) and forward their BF16 sources into the loop.
  std::vector<int64_t> used_while_slots;
  {
    absl::flat_hash_set<int64_t> used_set;
    for (HloInstruction* dot : candidate_dots) {
      if (auto it = dot_while_slots.find(dot); it != dot_while_slots.end()) {
        for (int64_t slot : it->second) {
          if (used_set.insert(slot).second) {
            used_while_slots.push_back(slot);
          }
        }
      }
    }
    absl::c_sort(used_while_slots);
  }

  absl::flat_hash_map<int64_t, HloInstruction*> while_slot_to_bf16_gte;
  if (!used_while_slots.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        std::vector<HloInstruction*> appended_gtes,
        RebuildWhileGroupTuple(while_group, /*drop_indices=*/{},
                               used_while_slots));
    for (size_t k = 0; k < used_while_slots.size(); ++k) {
      const int64_t slot = used_while_slots[k];
      while_slot_to_bf16_gte.emplace(slot, appended_gtes[k]);
      // Record transitive mapping for any nested inner `while` loops inside
      // `comp` that forward this same loop-invariant F32 slot.
      for (HloInstruction* param_user :
           comp->parameter_instruction(0)->users()) {
        if (param_user->opcode() == HloOpcode::kGetTupleElement &&
            param_user->tuple_index() == slot) {
          forwarded_bf16_map[param_user] = appended_gtes[k];
        }
      }
    }
  }

  absl::flat_hash_map<HloInstruction*, HloInstruction*> demoted_cache;
  for (HloInstruction* dot : candidate_dots) {
    for (int i : {0, 1}) {
      HloInstruction* demoted = DemoteOperandToBf16(
          dot->mutable_operand(i), while_group, while_slot_to_bf16_gte,
          demoted_cache);
      ABSL_RETURN_IF_ERROR(dot->ReplaceOperandWithDifferentShape(i, demoted));
    }
  }

  // Clean up newly-dead F32 chain instructions in reverse post-order so
  // consumers are removed before producers.
  std::vector<HloInstruction*> post_order = comp->MakeInstructionPostOrder();
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    HloInstruction* instr = *it;
    if (demoted_cache.contains(instr) && instr->IsDead() &&
        comp->IsSafelyRemovable(instr)) {
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(instr));
    }
  }

  // Drop any original loop-invariant F32 slots whose last uses were demoted,
  // allowing the outer `convert<f32>(bf16)` to become dead as well.
  if (!used_while_slots.empty()) {
    absl::flat_hash_set<int64_t> drop_slots;
    for (int64_t slot : used_while_slots) {
      if (IsWhilePassthroughSlotDead(while_group, slot)) {
        drop_slots.insert(slot);
      }
    }
    if (!drop_slots.empty()) {
      for (HloInstruction* param_user :
           comp->parameter_instruction(0)->users()) {
        if (param_user->opcode() == HloOpcode::kGetTupleElement &&
            drop_slots.contains(param_user->tuple_index())) {
          forwarded_bf16_map.erase(param_user);
        }
      }
      ABSL_RETURN_IF_ERROR(
          RebuildWhileGroupTuple(while_group, drop_slots, /*append_slots=*/{})
              .status());
    }
  }
  return true;
}

}  // namespace

absl::StatusOr<bool> DotBf16Demotion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (!DotOperandConverter::SupportsBf16Dot(gpu_version_) ||
      !tsl::tensor_float_32_execution_enabled()) {
    return false;
  }
  bool changed = false;
  absl::flat_hash_map<const HloInstruction*, HloInstruction*>
      forwarded_bf16_map;
  // Visit computations top-down (callers before callees) so loop-invariant
  // BF16 slots forwarded into an outer `while` can propagate transitively into
  // nested inner `while` loops.
  std::vector<HloComputation*> post_order =
      module->MakeNonfusionComputations(execution_threads);
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    ABSL_ASSIGN_OR_RETURN(
        bool comp_changed,
        RunOnComputation(*it, execution_threads, forwarded_bf16_map));
    changed |= comp_changed;
  }
  return changed;
}

}  // namespace xla::gpu

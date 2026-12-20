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

#include "xla/hlo/transforms/preprocess_utils.h"

#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"

namespace xla::preprocess {

bool IsConstantFillFusion(const HloInstruction* instr, bool allow_iota) {
  if (instr->opcode() != HloOpcode::kFusion || instr->operand_count() != 0 ||
      instr->fusion_kind() != HloInstruction::FusionKind::kLoop) {
    return false;
  }
  const HloComputation* body = instr->fused_instructions_computation();
  const Shape& shape = body->root_instruction()->shape();
  if (shape.IsTuple() || (allow_iota && !shape.IsArray())) {
    return false;
  }
  for (const HloInstruction* sub : body->instructions()) {
    switch (sub->opcode()) {
      case HloOpcode::kIota:
        if (!allow_iota) return false;
        break;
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

bool IsConstantOrBroadcast(const HloInstruction* instr) {
  if (instr->opcode() == HloOpcode::kBroadcast) {
    instr = instr->operand(0);
    while (instr->opcode() == HloOpcode::kBitcast ||
           instr->opcode() == HloOpcode::kReshape ||
           instr->opcode() == HloOpcode::kConvert) {
      instr = instr->operand(0);
    }
    return instr->opcode() == HloOpcode::kConstant;
  }
  return instr->opcode() == HloOpcode::kConstant ||
         IsConstantFillFusion(instr, /*allow_iota=*/false);
}

bool FeedsWhileLoop(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kTuple) {
    return false;
  }
  return absl::c_any_of(instr->users(), [](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kWhile;
  });
}

namespace {

bool IsAnchorableProducer(const HloInstruction* producer) {
  switch (producer->opcode()) {
    case HloOpcode::kParameter:
    case HloOpcode::kConstant:
    case HloOpcode::kIota:
    case HloOpcode::kAfterAll:
    case HloOpcode::kInfeed:
    case HloOpcode::kOutfeed:
    case HloOpcode::kAsyncStart:
    case HloOpcode::kAsyncUpdate:
    case HloOpcode::kAsyncDone:
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kGetDimensionSize:
    case HloOpcode::kSetDimensionSize:
      return false;
    default:
      return true;
  }
}

}  // namespace

// Anchors `fill` to run after non-trivial producer(s) that already feed
// `consumer`. Because `fill` only flows to `consumer` (either directly or
// through a single-user bitcast) and has no control successors, adding
// `anchor -> fill` is guaranteed acyclic and prevents ListMemoryScheduler and
// bottom-up LatencyHidingScheduler from hoisting zero-operand fills before
// earlier while loops or compute chains.
absl::Status AnchorFillToConsumer(
    HloInstruction* fill, const HloInstruction* consumer,
    const TopoIndex& topo_index,
    absl::FunctionRef<bool(const HloInstruction*)> is_fill) {
  if (!fill->control_successors().empty() || fill->user_count() != 1) {
    return absl::OkStatus();
  }
  const HloInstruction* direct_user = fill->users()[0];
  if (direct_user != consumer) {
    if (direct_user->opcode() != HloOpcode::kBitcast ||
        direct_user->user_count() != 1 || direct_user->users()[0] != consumer ||
        !direct_user->control_successors().empty()) {
      return absl::OkStatus();
    }
  }

  std::vector<HloInstruction*> while_anchors;
  absl::flat_hash_set<const HloInstruction*> seen_whiles;
  HloInstruction* latest_anchor = nullptr;
  int64_t latest_topo = -1;

  for (HloInstruction* op : consumer->operands()) {
    if (op == fill || op == direct_user) {
      continue;
    }
    HloInstruction* producer = op;
    while (producer->opcode() == HloOpcode::kGetTupleElement ||
           producer->opcode() == HloOpcode::kBitcast ||
           producer->opcode() == HloOpcode::kReshape) {
      producer = producer->mutable_operand(0);
    }
    if (producer == fill || producer == consumer ||
        !IsAnchorableProducer(producer) || is_fill(producer)) {
      continue;
    }
    auto it = topo_index.find(producer);
    if (it == topo_index.end()) {
      continue;
    }
    if (producer->opcode() == HloOpcode::kWhile &&
        seen_whiles.insert(producer).second) {
      while_anchors.push_back(producer);
    }
    if (it->second > latest_topo) {
      latest_topo = it->second;
      latest_anchor = producer;
    }
  }

  if (FeedsWhileLoop(consumer) && !while_anchors.empty()) {
    absl::c_sort(while_anchors,
                 [&](const HloInstruction* a, const HloInstruction* b) {
                   return topo_index.at(a) < topo_index.at(b);
                 });
    for (HloInstruction* w : while_anchors) {
      ABSL_RETURN_IF_ERROR(w->AddControlDependencyTo(fill));
    }
    return absl::OkStatus();
  }

  if (latest_anchor != nullptr) {
    ABSL_RETURN_IF_ERROR(latest_anchor->AddControlDependencyTo(fill));
  }
  return absl::OkStatus();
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

bool IsWhilePassthroughSlot(const HloInstruction* while_op, int64_t slot) {
  const HloComputation* body = while_op->while_body();
  const HloInstruction* root = body->root_instruction();
  if (root->opcode() != HloOpcode::kTuple || slot < 0 ||
      slot >= root->operand_count()) {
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
  if (while_op->has_sharding() || while_op->operand(0)->has_sharding() ||
      body->parameter_instruction(0)->has_sharding() ||
      cond->parameter_instruction(0)->has_sharding() ||
      body->root_instruction()->has_sharding()) {
    return false;
  }
  for (const HloInstruction* u : while_op->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return false;
    }
  }
  return true;
}

absl::Status RemoveDeadWhileBodyInstructions(
    HloComputation* body, absl::Span<HloInstruction* const> candidates) {
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* body_root = body->root_instruction();
  absl::flat_hash_set<const HloInstruction*> enqueued;
  std::vector<HloInstruction*> worklist;
  auto maybe_enqueue = [&](HloInstruction* inst) {
    if (inst == body_param || inst == body_root || inst->user_count() != 0 ||
        inst->HasSideEffect() || !inst->control_predecessors().empty() ||
        !inst->control_successors().empty()) {
      return;
    }
    if (enqueued.insert(inst).second) {
      worklist.push_back(inst);
    }
  };
  for (HloInstruction* dropped_op : candidates) {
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
  return absl::OkStatus();
}

absl::StatusOr<HloInstruction*> RebuildWhileTuple(
    HloInstruction* while_op, const absl::flat_hash_set<int64_t>& drop_indices,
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
    if (drop_indices.empty()) {
      return dead_gtes;
    }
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
  ABSL_RETURN_IF_ERROR(
      RemoveDeadWhileBodyInstructions(body, dropped_body_root_ops));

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
  if (while_op->has_backend_config() && drop_indices.empty()) {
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

}  // namespace xla::preprocess

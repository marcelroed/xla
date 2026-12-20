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

#include "xla/hlo/transforms/clone_broadcast_for_mutators.h"

#include <cstddef>
#include <cstdint>
#include <queue>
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
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

int64_t SafeStaticArrayBytes(const Shape& shape) {
  if (!shape.IsArray() || shape.is_dynamic() ||
      ShapeUtil::IsZeroElementArray(shape)) {
    return 0;
  }
  return ShapeUtil::ByteSizeOf(shape);
}

// Returns true if `instr` is a pure constant fill:
//   1. `broadcast(constant)` (optionally wrapped by bitcast/reshape/convert),
//   2. `iota()`, or
//   3. a zero-operand kLoop fusion whose body only contains constants, iotas,
//      broadcasts, bitcasts, reshapes, converts, and copies.
bool IsPureConstantFill(const HloInstruction* instr) {
  if (!instr->shape().IsArray() || instr->shape().is_dynamic() ||
      ShapeUtil::IsZeroElementArray(instr->shape()) ||
      instr->HasControlDependencies()) {
    return false;
  }
  if (instr->opcode() == HloOpcode::kIota) {
    return true;
  }
  if (instr->opcode() == HloOpcode::kBroadcast) {
    const HloInstruction* op = instr->operand(0);
    while (op->opcode() == HloOpcode::kBitcast ||
           op->opcode() == HloOpcode::kReshape ||
           op->opcode() == HloOpcode::kConvert) {
      if (op->HasControlDependencies()) {
        return false;
      }
      op = op->operand(0);
    }
    return op->opcode() == HloOpcode::kConstant &&
           !op->HasControlDependencies();
  }
  if (instr->opcode() == HloOpcode::kFusion && instr->operand_count() == 0 &&
      instr->fusion_kind() == HloInstruction::FusionKind::kLoop) {
    const HloComputation* body = instr->fused_instructions_computation();
    if (!body->root_instruction()->shape().IsArray()) {
      return false;
    }
    for (const HloInstruction* sub : body->instructions()) {
      switch (sub->opcode()) {
        case HloOpcode::kConstant:
        case HloOpcode::kBroadcast:
        case HloOpcode::kIota:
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

bool FusionParameterIsMutatedInPlace(const HloComputation* body,
                                     int64_t param_idx) {
  if (param_idx < 0 || param_idx >= body->num_parameters()) {
    return false;
  }
  const HloInstruction* param = body->parameter_instruction(param_idx);
  std::queue<const HloInstruction*> worklist;
  absl::flat_hash_set<const HloInstruction*> visited;
  worklist.push(param);
  visited.insert(param);
  while (!worklist.empty()) {
    const HloInstruction* cur = worklist.front();
    worklist.pop();
    for (const HloInstruction* user : cur->users()) {
      if (user->opcode() == HloOpcode::kScatter) {
        const auto* scatter = Cast<HloScatterInstruction>(user);
        for (int64_t idx : user->OperandIndices(cur)) {
          if (idx < scatter->scatter_operand_count()) {
            return true;
          }
        }
      } else if (user->opcode() == HloOpcode::kDynamicUpdateSlice) {
        if (user->operand(0) == cur) {
          return true;
        }
      } else if (user->opcode() == HloOpcode::kBitcast ||
                 user->opcode() == HloOpcode::kReshape) {
        if (visited.insert(user).second) {
          worklist.push(user);
        }
      }
    }
  }
  return false;
}

// Returns true if operand `op_idx` of `user` is mutated in-place (or enters a
// while-loop tuple whose body mutates that slot, or is an aliased custom-call
// input).
bool IsInPlaceMutatingUse(const HloInstruction* user, int64_t op_idx) {
  switch (user->opcode()) {
    case HloOpcode::kScatter:
      return op_idx <
             Cast<HloScatterInstruction>(user)->scatter_operand_count();
    case HloOpcode::kDynamicUpdateSlice:
      return op_idx == 0;
    case HloOpcode::kFusion:
      return FusionParameterIsMutatedInPlace(
          user->fused_instructions_computation(), op_idx);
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
          const HloComputation* body = tu->while_body();
          const HloInstruction* root = body->root_instruction();
          if (root->opcode() == HloOpcode::kTuple &&
              op_idx < root->operand_count()) {
            const HloInstruction* out_elem = root->operand(op_idx);
            const HloInstruction* param = body->parameter_instruction(0);
            if (!(out_elem->opcode() == HloOpcode::kGetTupleElement &&
                  out_elem->operand(0) == param &&
                  out_elem->tuple_index() == op_idx)) {
              return true;
            }
          } else {
            return true;
          }
        }
      }
      return false;
    }
    default:
      return false;
  }
}

bool FeedsWhileLoop(const HloInstruction* tuple_inst) {
  if (tuple_inst->opcode() != HloOpcode::kTuple) {
    return false;
  }
  return absl::c_any_of(tuple_inst->users(), [](const HloInstruction* u) {
    return u->opcode() == HloOpcode::kWhile;
  });
}

// Clones a pure constant fill (and any scalar constant / view chain for a
// non-fused broadcast) into `comp`, preserving layout, metadata, sharding,
// frontend attributes, backend config, and original value.
HloInstruction* ClonePureConstantFill(HloInstruction* orig,
                                      HloComputation* comp) {
  if (orig->opcode() == HloOpcode::kBroadcast) {
    std::vector<HloInstruction*> chain;
    HloInstruction* cur = orig->mutable_operand(0);
    while (cur->opcode() == HloOpcode::kBitcast ||
           cur->opcode() == HloOpcode::kReshape ||
           cur->opcode() == HloOpcode::kConvert) {
      chain.push_back(cur);
      cur = cur->mutable_operand(0);
    }
    HloInstruction* leaf = comp->AddInstruction(cur->Clone("cloned"));
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
      leaf = comp->AddInstruction(
          (*it)->CloneWithNewOperands((*it)->shape(), {leaf}));
    }
    return comp->AddInstruction(
        orig->CloneWithNewOperands(orig->shape(), {leaf}));
  }
  // Zero-operand kLoop fusion or kIota: HloInstruction::Clone handles cloning
  // the embedded fused computation and all instruction attributes.
  return comp->AddInstruction(orig->Clone("cloned"));
}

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
      return !IsPureConstantFill(producer);
  }
}

// Anchors `fill` to run after non-trivial producer(s) that already feed
// `consumer`. Because `fill` only flows to `consumer` (either directly or
// through a single-user bitcast) and has no control successors, adding
// `anchor -> fill` is guaranteed acyclic and prevents ListMemoryScheduler and
// bottom-up LatencyHidingScheduler from hoisting zero-operand fills before
// earlier while loops or compute chains.
absl::Status AnchorFillToConsumer(
    HloInstruction* fill, const HloInstruction* consumer,
    const absl::flat_hash_map<const HloInstruction*, int64_t>& topo_index) {
  if (!fill->control_successors().empty()) {
    return absl::OkStatus();
  }
  // Verify every outgoing data path from `fill` terminates immediately at
  // `consumer` (directly or via a single-user bitcast), guaranteeing cycle-
  // freedom.
  if (fill->user_count() != 1) {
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
        !IsAnchorableProducer(producer)) {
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

struct MutatingUseSite {
  HloInstruction* consumer = nullptr;
  int64_t operand_idx = -1;
  // Optional single-user bitcast between the fill and `consumer`.
  HloInstruction* bitcast = nullptr;
};

}  // namespace

absl::StatusOr<bool> CloneBroadcastForMutatorsPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  int64_t total_cloned = 0;
  int64_t total_bytes = 0;

  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    if (comp->IsAsyncComputation()) {
      continue;
    }
    std::vector<HloInstruction*> post_order = comp->MakeInstructionPostOrder();
    absl::flat_hash_map<const HloInstruction*, int64_t> topo_index;
    topo_index.reserve(post_order.size());
    std::vector<HloInstruction*> candidates;
    for (int64_t i = 0; i < static_cast<int64_t>(post_order.size()); ++i) {
      HloInstruction* inst = post_order[i];
      topo_index[inst] = i;
      if (IsPureConstantFill(inst) &&
          SafeStaticArrayBytes(inst->shape()) >= min_bytes_) {
        candidates.push_back(inst);
      }
    }

    for (HloInstruction* fill : candidates) {
      std::vector<MutatingUseSite> mut_uses;
      int64_t total_use_slots = 0;
      std::vector<HloInstruction*> fill_users(fill->users().begin(),
                                              fill->users().end());
      for (HloInstruction* u : fill_users) {
        if (u->opcode() == HloOpcode::kBitcast && u->user_count() == 1 &&
            !u->HasControlDependencies() &&
            u->OperandIndices(fill).size() == 1) {
          HloInstruction* bc_user = u->users()[0];
          for (int64_t idx : bc_user->OperandIndices(u)) {
            total_use_slots++;
            if (IsInPlaceMutatingUse(bc_user, idx)) {
              mut_uses.push_back({bc_user, idx, u});
            }
          }
          continue;
        }
        for (int64_t idx : u->OperandIndices(fill)) {
          total_use_slots++;
          if (IsInPlaceMutatingUse(u, idx)) {
            mut_uses.push_back({u, idx, nullptr});
          }
        }
      }
      if (total_use_slots < 2 || mut_uses.empty()) {
        continue;
      }

      // Keep the original fill for one use (either a non-mutating reader if
      // any exists, or the first mutating use), and clone a fresh fill for
      // every remaining mutating use.
      const bool has_non_mut_use =
          total_use_slots > static_cast<int64_t>(mut_uses.size());
      const size_t start_k = has_non_mut_use ? 0 : 1;
      for (size_t k = start_k; k < mut_uses.size(); ++k) {
        const MutatingUseSite& site = mut_uses[k];
        HloInstruction* clone = ClonePureConstantFill(fill, comp);
        HloInstruction* replacement = clone;
        if (site.bitcast != nullptr) {
          replacement = comp->AddInstruction(
              site.bitcast->CloneWithNewOperands(site.bitcast->shape(),
                                                 {clone}));
        }
        ABSL_RETURN_IF_ERROR(
            site.consumer->ReplaceOperandWith(site.operand_idx, replacement));
        ABSL_RETURN_IF_ERROR(
            AnchorFillToConsumer(clone, site.consumer, topo_index));
        if (site.bitcast != nullptr && site.bitcast->user_count() == 0) {
          ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(site.bitcast));
        }
        total_cloned++;
        total_bytes += SafeStaticArrayBytes(fill->shape());
        changed = true;
      }

      // If the original fill now feeds a single mutating consumer, anchor it
      // as well so the scheduler cannot hoist the original fill early either.
      if (!has_non_mut_use && !mut_uses.empty() && fill->user_count() == 1) {
        ABSL_RETURN_IF_ERROR(
            AnchorFillToConsumer(fill, mut_uses[0].consumer, topo_index));
      }
    }
  }

  if (total_cloned > 0) {
    VLOG(1) << "CloneBroadcastForMutatorsPass: cloned " << total_cloned
            << " pure constant fills (" << (total_bytes / 1e6)
            << " MB) to eliminate CopyInsertion aliasing copies.";
  }
  return changed;
}

}  // namespace xla

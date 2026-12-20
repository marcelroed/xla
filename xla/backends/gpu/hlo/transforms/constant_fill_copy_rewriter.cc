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

#include "xla/backends/gpu/hlo/transforms/constant_fill_copy_rewriter.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/decision.h"
#include "xla/shape_util.h"

namespace xla::gpu {
namespace {

// Splitting small fills can cost more in launches than it saves in memory.
constexpr int64_t kMinFillBytes = 1024 * 1024;

using TopoIndexTable = std::vector<std::pair<const HloInstruction*, int64_t>>;

int64_t LookupTopoIndex(const TopoIndexTable& table,
                        const HloInstruction* instr) {
  auto it = std::lower_bound(
      table.begin(), table.end(), instr,
      [](const std::pair<const HloInstruction*, int64_t>& entry,
         const HloInstruction* key) { return entry.first < key; });
  if (it != table.end() && it->first == instr) {
    return it->second;
  }
  return -1;
}

// Look through the same single-user bitcast and copy as the rewrite.
bool HasNoOtherConsumer(const HloInstruction* user,
                        const HloInstruction* consumer) {
  if (user->opcode() == HloOpcode::kBitcast && user->user_count() == 1) {
    user = user->users()[0];
  }
  if (user->opcode() == HloOpcode::kCopy) {
    // Even an ordering-only copy reads the fill before its control successors.
    // Fusing a sibling copy into the fill would force its buffer live then too.
    for (const HloInstruction* successor : user->control_successors()) {
      if (successor != consumer) {
        return false;
      }
    }
    if (user->user_count() == 1) {
      user = user->users()[0];
    }
  }
  return user == consumer;
}

bool IsConstantOrIotaFillBody(const HloComputation& computation) {
  const HloInstruction* root = computation.root_instruction();
  if (computation.instruction_count() == 1 &&
      root->opcode() == HloOpcode::kIota) {
    return true;
  }
  return computation.instruction_count() == 2 &&
         hlo_query::IsBroadcastOfScalarConstant(*root);
}

bool IsIndependentConstantFill(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kFusion &&
         instr->fusion_kind() == HloInstruction::FusionKind::kLoop &&
         instr->operand_count() == 0 &&
         IsConstantOrIotaFillBody(*instr->fused_instructions_computation());
}

bool ConsumesCopyDirectlyOrViaBitcasts(const HloInstruction& succ,
                                       const HloInstruction& copy) {
  return absl::c_any_of(succ.operands(), [&](const HloInstruction* operand) {
    while (operand->opcode() == HloOpcode::kBitcast) {
      operand = operand->operand(0);
    }
    return operand == &copy;
  });
}

bool FeedsWhileLoop(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kTuple) {
    return false;
  }
  return absl::c_any_of(instr->users(), [](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kWhile;
  });
}

bool ShouldAnchorForConsumer(const HloInstruction* consumer) {
  if (FeedsWhileLoop(consumer)) {
    return true;
  }
  switch (consumer->opcode()) {
    case HloOpcode::kScatter:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kFusion:
    case HloOpcode::kCustomCall:
      return true;
    default:
      return false;
  }
}

bool IsAnchorableProducer(const HloInstruction* producer) {
  switch (producer->opcode()) {
    case HloOpcode::kParameter:
    case HloOpcode::kConstant:
    case HloOpcode::kIota:
    case HloOpcode::kBroadcast:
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
      return !IsIndependentConstantFill(producer);
  }
}

// Anchors a single-consumer zero-operand fill to run after non-trivial
// producer(s) feeding the same consumer (such as a preceding kWhile feeding
// the same init tuple, or the latest computed operand of a scatter/DUS).
// This prevents ListMemoryScheduler and bottom-up LatencyHidingScheduler from
// hoisting rematerialized fills early and inflating peak memory.
absl::Status AnchorFillToSingleConsumer(HloInstruction* fill,
                                        const TopoIndexTable& topo_table) {
  if (!fill->control_successors().empty() || fill->user_count() != 1) {
    return absl::OkStatus();
  }
  HloInstruction* direct_user = fill->users()[0];
  HloInstruction* consumer = direct_user;
  if (consumer->opcode() == HloOpcode::kBitcast) {
    if (consumer->user_count() != 1 || !consumer->control_successors().empty()) {
      return absl::OkStatus();
    }
    consumer = consumer->users()[0];
  }
  if (!ShouldAnchorForConsumer(consumer)) {
    return absl::OkStatus();
  }

  std::vector<HloInstruction*> while_anchors;
  absl::flat_hash_set<const HloInstruction*> seen_whiles;
  HloInstruction* latest_anchor = nullptr;
  int64_t latest_topo = -1;

  for (HloInstruction* operand : consumer->operands()) {
    if (operand == fill || operand == direct_user) {
      continue;
    }
    HloInstruction* producer = operand;
    while (producer->opcode() == HloOpcode::kGetTupleElement ||
           producer->opcode() == HloOpcode::kBitcast ||
           producer->opcode() == HloOpcode::kReshape) {
      producer = producer->mutable_operand(0);
    }
    if (producer == fill || producer == consumer ||
        !IsAnchorableProducer(producer)) {
      continue;
    }
    const int64_t topo = LookupTopoIndex(topo_table, producer);
    if (topo < 0) {
      continue;
    }
    if (producer->opcode() == HloOpcode::kWhile &&
        seen_whiles.insert(producer).second) {
      while_anchors.push_back(producer);
    }
    if (topo > latest_topo) {
      latest_topo = topo;
      latest_anchor = producer;
    }
  }

  if (FeedsWhileLoop(consumer) && !while_anchors.empty()) {
    absl::c_sort(while_anchors,
                 [&](const HloInstruction* a, const HloInstruction* b) {
                   return LookupTopoIndex(topo_table, a) <
                          LookupTopoIndex(topo_table, b);
                 });
    for (HloInstruction* while_anchor : while_anchors) {
      ABSL_RETURN_IF_ERROR(while_anchor->AddControlDependencyTo(fill));
    }
    return absl::OkStatus();
  }

  if (latest_anchor != nullptr) {
    ABSL_RETURN_IF_ERROR(latest_anchor->AddControlDependencyTo(fill));
  }
  return absl::OkStatus();
}

Decision CanReplaceCopyWithFill(const HloInstruction& copy,
                                bool is_entry_computation) {
  const HloInstruction* source = copy.operand(0);
  if (!copy.shape().IsArray() || copy.shape() != source->shape() ||
      copy.has_sharding() || copy.IsDead()) {
    return Decision::Forbid("Copy changes layout, has sharding, or is dead");
  }
  const HloInstruction* fill = source;
  if (source->opcode() == HloOpcode::kBitcast) {
    // CopyFusion looks through such bitcasts as well, so leaving the copy in
    // place would fuse it back into the fill.
    if (source->user_count() != 1 || source->HasControlDependencies() ||
        source->has_sharding() ||
        !hlo_instruction_utils::KeepsBitwidth(*source)) {
      return Decision::Forbid("Bitcast is shared or changes bitwidth");
    }
    fill = source->operand(0);
  }
  if (fill->opcode() != HloOpcode::kFusion ||
      fill->fusion_kind() != HloInstruction::FusionKind::kLoop ||
      fill->operand_count() != 0 || fill->HasControlDependencies() ||
      fill->has_sharding()) {
    return Decision::Forbid("Not an independent loop fill");
  }
  if (!IsConstantOrIotaFillBody(*fill->fused_instructions_computation())) {
    return Decision::Forbid(
        "Not a broadcast of a scalar literal or an iota fill");
  }
  if (ShapeUtil::ByteSizeOfElements(copy.shape()) < kMinFillBytes) {
    return Decision::Forbid("Fill is too small to split");
  }
  // A control edge to a consumer of the copy's buffer adds no ordering
  // beyond the data dependency, even if bitcasts intervene.
  if (copy.HasControlDependencies()) {
    if (copy.control_successors().empty()) {
      return Decision::Forbid(
          "Control predecessors alone cannot force the copy to run early");
    }
    if (absl::c_all_of(copy.control_successors(),
                       [&](const HloInstruction* succ) {
                         return ConsumesCopyDirectlyOrViaBitcasts(*succ, copy);
                       })) {
      return Decision::Forbid(
          "All control successors consume the copy directly or through "
          "bitcasts, so a new fill would still have to run before them");
    }
    // A separate control successor can force the copy to run early, and
    // CopyFusion cannot fold copies with control dependencies.
    return Decision::Allow();
  }
  // CopyFusion only runs on the entry computation. Leave copies there for
  // CopyFusion if no other use forces the fill early.
  if (is_entry_computation && copy.user_count() == 1 &&
      absl::c_all_of(fill->users(), [&](const HloInstruction* user) {
        return HasNoOtherConsumer(user, copy.users()[0]);
      })) {
    return Decision::Forbid(
        "Leave copies with a shared data consumer for CopyFusion");
  }
  return Decision::Allow();
}

}  // namespace

absl::StatusOr<bool> ConstantFillCopyRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (computation->IsAsyncComputation()) {
      continue;
    }
    const bool is_entry_computation =
        computation == module->entry_computation();
    std::vector<HloInstruction*> post_order =
        computation->MakeInstructionPostOrder();
    TopoIndexTable topo_table;
    topo_table.reserve(post_order.size());
    for (int64_t i = 0; i < static_cast<int64_t>(post_order.size()); ++i) {
      topo_table.emplace_back(post_order[i], i);
    }
    absl::c_sort(topo_table, [](const auto& a, const auto& b) {
      return a.first < b.first;
    });

    std::vector<HloInstruction*> fills_to_anchor;
    absl::flat_hash_set<const HloInstruction*> seen_original_fills;
    std::vector<HloInstruction*> touched_original_fills;

    // Each decision sees the replacements and ordering constraints left by
    // earlier rewrites.
    for (HloInstruction* copy : post_order) {
      if (copy->opcode() != HloOpcode::kCopy) {
        continue;
      }
      if (Decision decision =
              CanReplaceCopyWithFill(*copy, is_entry_computation);
          decision.IsForbidden()) {
        VLOG(4) << "Not rematerializing " << copy->name() << ": "
                << decision.Explain();
        continue;
      }
      HloInstruction* source = copy->mutable_operand(0);
      HloInstruction* fill = source->opcode() == HloOpcode::kBitcast
                                 ? source->mutable_operand(0)
                                 : source;
      const bool keep_copy = !copy->control_successors().empty();
      HloInstruction* replacement_fill = fill;
      HloInstruction* replacement = source;
      const bool cloned = keep_copy || fill->user_count() > 1;
      if (cloned) {
        // The retained copy or another user still needs the original fill.
        replacement_fill =
            computation->AddInstruction(fill->Clone("rematerialized"));
        replacement = replacement_fill;
        if (keep_copy) {
          // The copy may have to read the fill before an in-place update.
          // Keep that ordering and order the new fill after the copy so its
          // consumers still follow all of the copy's control predecessors.
          ABSL_RETURN_IF_ERROR(copy->AddControlDependencyTo(replacement));
        }
        if (source != fill) {
          replacement = computation->AddInstruction(
              HloInstruction::CreateBitcast(copy->shape(), replacement));
        }
      }
      if (keep_copy) {
        // Control successors do not keep the copy's destination buffer live.
        ABSL_RETURN_IF_ERROR(copy->ReplaceAllUsesWith(replacement));
      } else {
        ABSL_RETURN_IF_ERROR(computation->ReplaceInstruction(copy, replacement));
        if (cloned) {
          fills_to_anchor.push_back(replacement_fill);
        }
      }
      if (seen_original_fills.insert(fill).second) {
        touched_original_fills.push_back(fill);
      }
      changed = true;
    }

    // Anchor newly rematerialized fills and any original fill that now has a
    // single consumer, after all copy decisions in this computation finish so
    // adding control edges does not block rewriting sibling copies of the same
    // fill.
    for (HloInstruction* fill : fills_to_anchor) {
      ABSL_RETURN_IF_ERROR(AnchorFillToSingleConsumer(fill, topo_table));
    }
    for (HloInstruction* fill : touched_original_fills) {
      if (!fill->HasControlDependencies()) {
        ABSL_RETURN_IF_ERROR(AnchorFillToSingleConsumer(fill, topo_table));
      }
    }
  }
  return changed;
}

}  // namespace xla::gpu

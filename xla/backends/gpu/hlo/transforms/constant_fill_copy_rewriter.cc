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

#include <cstdint>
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
#include "xla/hlo/transforms/preprocess_utils.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/decision.h"
#include "xla/shape_util.h"

namespace xla::gpu {
namespace {

// Splitting small fills can cost more in launches than it saves in memory.
constexpr int64_t kMinFillBytes = 1024 * 1024;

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

bool ShouldAnchorForConsumer(const HloInstruction* consumer) {
  if (preprocess::FeedsWhileLoop(consumer)) {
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

absl::Status AnchorFillToSingleConsumer(
    HloInstruction* fill, const preprocess::TopoIndex& topo_table) {
  if (!fill->control_successors().empty() || fill->user_count() != 1) {
    return absl::OkStatus();
  }
  HloInstruction* consumer = fill->users()[0];
  if (consumer->opcode() == HloOpcode::kBitcast) {
    if (consumer->user_count() != 1 || !consumer->control_successors().empty()) {
      return absl::OkStatus();
    }
    consumer = consumer->users()[0];
  }
  if (!ShouldAnchorForConsumer(consumer)) {
    return absl::OkStatus();
  }

  return preprocess::AnchorFillToConsumer(
      fill, consumer, topo_table, [](const HloInstruction* producer) {
        return producer->opcode() == HloOpcode::kBroadcast ||
               IsIndependentConstantFill(producer);
      });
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
    preprocess::TopoIndex topo_table;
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
      // Preserve the original ordering before replacing any instructions.
      if (topo_table.empty()) {
        topo_table.reserve(post_order.size());
        for (int64_t i = 0; i < post_order.size(); ++i) {
          topo_table.emplace(post_order[i], i);
        }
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

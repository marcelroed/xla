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

#include "xla/hlo/transforms/hlo_module_stitcher.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_module_metadata.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla {
namespace {

// Recursively interns `src_id` (and its ancestor chain) from `src_frames` into
// `dst_frames`, returning the corresponding ID in `dst_frames`.
StackFrameId InternStackFrame(
    const StackFrames& src_frames, StackFrameId src_id, StackFrames& dst_frames,
    absl::flat_hash_map<StackFrameId, StackFrameId>& interned) {
  if (auto it = interned.find(src_id); it != interned.end()) {
    return it->second;
  }
  HloStackFrame frame = src_frames.GetStackFrame(src_id);
  if (frame.empty()) {
    return StackFrameId{};
  }
  frame.parent_frame_id =
      InternStackFrame(src_frames, frame.parent_frame_id, dst_frames, interned);
  StackFrameId dst_id = dst_frames.AddStackFrame(frame);
  interned[src_id] = dst_id;
  return dst_id;
}

void InternInstructionStackFrame(
    HloInstruction* new_inst, const StackFrames& src_frames,
    StackFrames& dst_frames,
    absl::flat_hash_map<StackFrameId, StackFrameId>& frame_id_map) {
  int src_id = new_inst->metadata().stack_frame_id();
  if (src_id != 0) {
    new_inst->mutable_metadata().set_stack_frame_id(
        InternStackFrame(src_frames, StackFrameId{src_id}, dst_frames,
                         frame_id_map)
            .value);
  }
}

void InternClonedComputationsStackFrames(
    const HloCloneContext& context, const StackFrames& src_frames,
    StackFrames& dst_frames,
    absl::flat_hash_map<StackFrameId, StackFrameId>& frame_id_map) {
  if (src_frames.empty()) {
    return;
  }
  for (const auto& [src_comp, cloned_comp] : context.cloned_computations()) {
    if (cloned_comp == nullptr) {
      continue;
    }
    for (HloInstruction* new_inst : cloned_comp->instructions()) {
      InternInstructionStackFrame(new_inst, src_frames, dst_frames,
                                  frame_id_map);
    }
  }
}

// Converts `value` to `target_shape` (which must be ShapeUtil::Compatible with
// `value->shape()`), inserting kCopy only on array leaves whose layout differs.
HloInstruction* RelayoutToShape(HloComputation* comp, HloInstruction* value,
                                const Shape& target_shape) {
  if (ShapeUtil::Equal(value->shape(), target_shape)) {
    return value;
  }
  if (!target_shape.IsTuple()) {
    return comp->AddInstruction(
        HloInstruction::CreateUnary(target_shape, HloOpcode::kCopy, value));
  }
  std::vector<HloInstruction*> elements;
  elements.reserve(target_shape.tuple_shapes().size());
  for (int64_t i = 0; i < static_cast<int64_t>(target_shape.tuple_shapes().size());
       ++i) {
    HloInstruction* gte = comp->AddInstruction(
        HloInstruction::CreateGetTupleElement(value, i));
    elements.push_back(
        RelayoutToShape(comp, gte, target_shape.tuple_shapes(i)));
  }
  return comp->AddInstruction(HloInstruction::CreateTuple(elements));
}

int64_t ComputeNextChannelId(const HloModule& module) {
  int64_t max_channel_id = 0;
  for (const HloComputation* comp : module.computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      if (const auto* ch = DynCast<HloChannelInstruction>(inst);
          ch != nullptr && ch->channel_id().has_value()) {
        max_channel_id = std::max(max_channel_id, *ch->channel_id());
      }
    }
  }
  return max_channel_id + 1;
}

bool MustPreserveDuringStitchPrune(const HloInstruction* inst) {
  return inst->HasSideEffect() || inst->IsAsynchronous() ||
         DynCast<HloChannelInstruction>(inst) != nullptr;
}

// Reassigns every channel_id present in a stitched clone (both top-level
// inlined instructions and any cloned subcomputations, including async-wrapped
// collectives and while bodies) to fresh globally unique IDs while preserving
// shared IDs within the same clone (e.g., paired start/done or send/recv).
void RemapClonedChannelIds(const std::vector<HloInstruction*>& top_level,
                           const HloCloneContext& context,
                           int64_t* next_channel_id) {
  absl::flat_hash_map<int64_t, int64_t> remap;
  auto remap_inst = [&](HloInstruction* inst) {
    if (auto* ch = DynCast<HloChannelInstruction>(inst);
        ch != nullptr && ch->channel_id().has_value()) {
      auto [it, inserted] = remap.try_emplace(*ch->channel_id(), 0);
      if (inserted) {
        it->second = (*next_channel_id)++;
      }
      ch->set_channel_id(it->second);
    }
  };
  for (HloInstruction* inst : top_level) {
    remap_inst(inst);
  }
  std::vector<HloComputation*> cloned_comps;
  cloned_comps.reserve(context.cloned_computations().size());
  for (const auto& [src_comp, cloned_comp] : context.cloned_computations()) {
    if (cloned_comp != nullptr) {
      cloned_comps.push_back(cloned_comp);
    }
  }
  std::sort(cloned_comps.begin(), cloned_comps.end(),
            [](const HloComputation* a, const HloComputation* b) {
              return a->unique_id() < b->unique_id();
            });
  for (HloComputation* comp : cloned_comps) {
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      remap_inst(inst);
    }
  }
}

// Inlines `sub_module`'s entry computation directly into `comp` at `inst`,
// pruning dead root-tuple outputs at this call site before cloning whenever all
// users of `inst` are plain `kGetTupleElement` instructions.
absl::Status InlineStitchedSubmodule(
    HloModule* module, HloComputation* comp, HloInstruction* inst,
    HloModule* sub_module,
    absl::flat_hash_map<StackFrameId, StackFrameId>& frame_id_map,
    int64_t* next_channel_id) {
  HloComputation* sub_entry = sub_module->entry_computation();
  for (int i = 0; i < inst->operand_count(); ++i) {
    const Shape& expected_shape = sub_entry->parameter_instruction(i)->shape();
    if (!ShapeUtil::Compatible(inst->operand(i)->shape(), expected_shape)) {
      return InvalidArgumentStrCat(
          "Incompatible operand shape at index ", i, ": expected ",
          ShapeUtil::HumanString(expected_shape), ", got ",
          ShapeUtil::HumanString(inst->operand(i)->shape()));
    }
  }

  HloInstruction* sub_root = sub_entry->root_instruction();
  if (!ShapeUtil::Compatible(sub_root->shape(), inst->shape())) {
    return InvalidArgumentStrCat("Incompatible result shape: expected ",
                                 ShapeUtil::HumanString(inst->shape()),
                                 ", got ",
                                 ShapeUtil::HumanString(sub_root->shape()));
  }

  bool can_prune_tuple_outputs =
      inst != comp->root_instruction() && inst->control_successors().empty() &&
      sub_root->opcode() == HloOpcode::kTuple;
  if (can_prune_tuple_outputs) {
    for (const HloInstruction* user : inst->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement ||
          user->HasControlDependencies()) {
        can_prune_tuple_outputs = false;
        break;
      }
    }
  }

  HloCloneContext context(module);
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> inst_map;
  std::vector<HloInstruction*> cloned_top_level;
  const std::vector<HloInstruction*> sub_post_order =
      sub_entry->MakeInstructionPostOrder();

  absl::flat_hash_set<const HloInstruction*> live_sub_insts;
  if (can_prune_tuple_outputs) {
    absl::flat_hash_set<int64_t> used_tuple_indices;
    for (const HloInstruction* user : inst->users()) {
      used_tuple_indices.insert(user->tuple_index());
    }

    std::vector<const HloInstruction*> worklist;
    auto mark_live = [&](const HloInstruction* hlo) {
      if (live_sub_insts.insert(hlo).second) {
        worklist.push_back(hlo);
      }
    };
    for (int64_t idx : used_tuple_indices) {
      mark_live(sub_root->operand(idx));
    }
    for (const HloInstruction* sub_inst : sub_post_order) {
      if (MustPreserveDuringStitchPrune(sub_inst)) {
        mark_live(sub_inst);
      }
    }
    while (!worklist.empty()) {
      const HloInstruction* cur = worklist.back();
      worklist.pop_back();
      for (const HloInstruction* op : cur->operands()) {
        mark_live(op);
      }
      for (const HloInstruction* cp : cur->control_predecessors()) {
        mark_live(cp);
      }
    }
  }

  const size_t count =
      can_prune_tuple_outputs ? live_sub_insts.size() : sub_post_order.size();
  inst_map.reserve(count);
  cloned_top_level.reserve(count);
  for (HloInstruction* sub_inst : sub_post_order) {
    if (can_prune_tuple_outputs && !live_sub_insts.contains(sub_inst)) {
      continue;
    }
    if (sub_inst->opcode() == HloOpcode::kParameter) {
      int64_t param_no = sub_inst->parameter_number();
      HloInstruction* operand = RelayoutToShape(
          comp, inst->mutable_operand(param_no), sub_inst->shape());
      inst_map.emplace(sub_inst, operand);
      continue;
    }
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(sub_inst->operand_count());
    for (const HloInstruction* op : sub_inst->operands()) {
      new_operands.push_back(inst_map.at(op));
    }
    HloInstruction* new_inst = comp->AddInstruction(
        sub_inst->CloneWithNewOperands(sub_inst->shape(), new_operands,
                                       &context));
    inst_map.emplace(sub_inst, new_inst);
    cloned_top_level.push_back(new_inst);
    for (const HloInstruction* cp : sub_inst->control_predecessors()) {
      ABSL_RETURN_IF_ERROR(inst_map.at(cp)->AddControlDependencyTo(new_inst));
    }
    for (HloInstruction* cp : inst->control_predecessors()) {
      ABSL_RETURN_IF_ERROR(cp->AddControlDependencyTo(new_inst));
    }
  }

  RemapClonedChannelIds(cloned_top_level, context, next_channel_id);

  const StackFrames& src_frames = sub_module->stack_frames();
  StackFrames& dst_frames = module->mutable_stack_frames();
  if (!src_frames.empty()) {
    for (HloInstruction* new_inst : cloned_top_level) {
      InternInstructionStackFrame(new_inst, src_frames, dst_frames,
                                  frame_id_map);
    }
    InternClonedComputationsStackFrames(context, src_frames, dst_frames,
                                        frame_id_map);
  }

  if (can_prune_tuple_outputs) {
    std::vector<HloInstruction*> gte_users(inst->users().begin(),
                                           inst->users().end());
    for (HloInstruction* gte : gte_users) {
      HloInstruction* new_elem =
          inst_map.at(sub_root->operand(gte->tuple_index()));
      if (!ShapeUtil::Compatible(new_elem->shape(), gte->shape())) {
        return InvalidArgumentStrCat(
            "Incompatible tuple element shape: expected ",
            ShapeUtil::HumanString(gte->shape()), ", got ",
            ShapeUtil::HumanString(new_elem->shape()));
      }
      HloInstruction* relayout = RelayoutToShape(comp, new_elem, gte->shape());
      ABSL_RETURN_IF_ERROR(
          comp->ReplaceInstruction(gte, relayout, /*preserve_sharding=*/false,
                                   /*relay_control_dependency=*/true,
                                   /*remove_unused_operands=*/false,
                                   /*preserve_frontend_attributes=*/false)
              .status());
    }

    ABSL_RETURN_IF_ERROR(inst->DropAllControlDeps());
    ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(inst));
    return absl::OkStatus();
  }

  HloInstruction* new_root = inst_map.at(sub_root);
  HloInstruction* replacement = RelayoutToShape(comp, new_root, inst->shape());

  if (!inst->control_successors().empty()) {
    if (cloned_top_level.empty()) {
      for (HloInstruction* pred : inst->control_predecessors()) {
        for (HloInstruction* succ : inst->control_successors()) {
          ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(succ));
        }
      }
    }
    for (HloInstruction* cloned_inst : cloned_top_level) {
      if (MustPreserveDuringStitchPrune(cloned_inst)) {
        for (HloInstruction* succ : inst->control_successors()) {
          ABSL_RETURN_IF_ERROR(cloned_inst->AddControlDependencyTo(succ));
        }
      }
    }
    for (HloInstruction* succ : inst->control_successors()) {
      ABSL_RETURN_IF_ERROR(replacement->AddControlDependencyTo(succ));
    }
  }

  ABSL_RETURN_IF_ERROR(inst->DropAllControlDeps());
  ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(replacement));
  ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(inst));
  return absl::OkStatus();
}

// Simplifies GTE-of-Tuple chains and identity tuples and removes dead
// side-effect-free instructions in `comp` (exposing dead branches across
// inlined stitched call boundaries).
absl::Status SimplifyTuplesAndDce(HloComputation* comp) {
  constexpr int kMaxIterations = 8;
  for (int iter = 0; iter < kMaxIterations; ++iter) {
    bool iter_changed = false;
    std::vector<HloInstruction*> post_order = comp->MakeInstructionPostOrder();
    for (HloInstruction* inst : post_order) {
      if (inst->IsDead() || !inst->control_predecessors().empty() ||
          !inst->control_successors().empty()) {
        continue;
      }
      if (inst->opcode() == HloOpcode::kGetTupleElement) {
        auto [ancestor, index] = inst->LatestNonGteAncestorAndIndex();
        HloInstruction* cur = const_cast<HloInstruction*>(ancestor);
        for (int64_t idx : index) {
          if (cur->opcode() != HloOpcode::kTuple) {
            cur = nullptr;
            break;
          }
          cur = cur->mutable_operand(idx);
        }
        if (cur != nullptr && cur != inst &&
            ShapeUtil::Equal(cur->shape(), inst->shape())) {
          ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(cur));
          iter_changed = true;
        }
      } else if (inst->opcode() == HloOpcode::kTuple &&
                 inst->operand_count() > 0) {
        HloInstruction* top_tuple = nullptr;
        bool is_identity_tuple = true;
        for (int64_t i = 0; i < inst->operand_count(); ++i) {
          HloInstruction* op = inst->mutable_operand(i);
          if (op->opcode() != HloOpcode::kGetTupleElement ||
              op->tuple_index() != i) {
            is_identity_tuple = false;
            break;
          }
          if (top_tuple == nullptr) {
            top_tuple = op->mutable_operand(0);
            if (!ShapeUtil::Equal(top_tuple->shape(), inst->shape())) {
              is_identity_tuple = false;
              break;
            }
          } else if (op->operand(0) != top_tuple) {
            is_identity_tuple = false;
            break;
          }
        }
        if (is_identity_tuple && top_tuple != nullptr && top_tuple != inst) {
          ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(top_tuple));
          iter_changed = true;
        }
      }
    }

    // Reverse post-order DCE.
    for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
      HloInstruction* inst = *it;
      if (inst == comp->root_instruction() ||
          inst->opcode() == HloOpcode::kParameter || !inst->IsDead() ||
          MustPreserveDuringStitchPrune(inst) ||
          !inst->control_successors().empty()) {
        continue;
      }
      ABSL_RETURN_IF_ERROR(inst->DropAllControlDeps());
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(inst));
      iter_changed = true;
    }

    if (!iter_changed) {
      break;
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<bool> HloModuleStitcher::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Reset visited set on top-level entry to support pass reuse.
  if (visiting_modules_.empty()) {  // Top-level call.
    visited_modules_.clear();
  }

  if (visiting_modules_.contains(module)) {
    return InternalStrCat(
        "Circular dependency detected in submodule stitching: ",
        module->name());
  }

  if (visited_modules_.contains(module)) {
    return false;
  }

  visiting_modules_.insert(module);
  auto cleanup =
      absl::MakeCleanup([this, module]() { visiting_modules_.erase(module); });

  bool changed = false;
  bool any_inlined = false;
  int64_t next_channel_id = ComputeNextChannelId(*module);
  absl::flat_hash_map<const HloModule*,
                      absl::flat_hash_map<StackFrameId, StackFrameId>>
      per_submodule_frame_maps;

  std::vector<HloComputation*> computations =
      module->MakeComputationPostOrder(execution_threads);

  for (HloComputation* comp : computations) {
    // Pre-collect target custom calls so inlining and removing GTE users does
    // not invalidate our iteration list.
    std::vector<HloInstruction*> custom_calls;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kCustomCall &&
          inst->custom_call_target() == kMultiModuleCustomCallTarget) {
        custom_calls.push_back(inst);
      }
    }
    if (custom_calls.empty()) {
      continue;
    }

    bool comp_inlined_any = false;
    for (HloInstruction* inst : custom_calls) {
      std::string sub_module_name = inst->raw_backend_config_string();
      auto it = optimized_modules_.find(sub_module_name);
      if (it == optimized_modules_.end()) {
        return NotFoundStrCat("Sub-module ", sub_module_name, " not found");
      }

      HloModule* sub_module = it->second;
      if (sub_module == nullptr) {
        return absl::InternalError("sub_module is null");
      }
      // Resolve all nested custom calls in the submodule first recursively.
      ABSL_RETURN_IF_ERROR(Run(sub_module).status());
      HloComputation* sub_entry = sub_module->entry_computation();

      if (inst->operand_count() != sub_entry->num_parameters()) {
        return InvalidArgumentStrCat(
            "Operand count mismatch: custom call has ", inst->operand_count(),
            " operands but sub-module expects ", sub_entry->num_parameters());
      }

      auto& frame_id_map = per_submodule_frame_maps[sub_module];
      const bool should_inline =
          inline_stitched_calls_ ||
          inst->get_frontend_attribute(kMultiModuleInlineAttr) == "true";

      if (should_inline) {
        ABSL_RETURN_IF_ERROR(InlineStitchedSubmodule(
            module, comp, inst, sub_module, frame_id_map, &next_channel_id));
        comp_inlined_any = true;
        any_inlined = true;
        changed = true;
        continue;
      }

      HloCloneContext context(module);
      HloComputation* cloned_sub_entry = context.FindComputation(sub_entry);
      if (cloned_sub_entry == nullptr) {
        cloned_sub_entry = module->DeepCloneComputation(sub_entry, &context);
      }
      RemapClonedChannelIds(/*top_level=*/{}, context, &next_channel_id);
      // Intern the submodule's stack frames into the parent module and remap
      // cloned instructions' stack_frame_ids.
      InternClonedComputationsStackFrames(context, sub_module->stack_frames(),
                                          module->mutable_stack_frames(),
                                          frame_id_map);

      std::vector<HloInstruction*> operands;
      operands.reserve(inst->operand_count());
      for (int i = 0; i < inst->operand_count(); ++i) {
        HloInstruction* operand = inst->mutable_operand(i);
        const Shape& expected_shape =
            cloned_sub_entry->parameter_instruction(i)->shape();
        if (!ShapeUtil::Equal(operand->shape(), expected_shape)) {
          if (!ShapeUtil::Compatible(operand->shape(), expected_shape)) {
            return InvalidArgumentStrCat(
                "Incompatible operand shape at index ", i, ": expected ",
                ShapeUtil::HumanString(expected_shape), ", got ",
                ShapeUtil::HumanString(operand->shape()));
          }
          operand = RelayoutToShape(comp, operand, expected_shape);
        }
        operands.push_back(operand);
      }

      const Shape& result_shape =
          cloned_sub_entry->root_instruction()->shape();
      HloInstruction* call = comp->AddInstruction(HloInstruction::CreateCall(
          result_shape, operands, cloned_sub_entry));
      call->set_frontend_attributes(inst->frontend_attributes());
      call->set_metadata(inst->metadata());

      HloInstruction* replacement = call;
      if (!ShapeUtil::Equal(result_shape, inst->shape())) {
        if (!ShapeUtil::Compatible(result_shape, inst->shape())) {
          return InvalidArgumentStrCat("Incompatible result shape: expected ",
                                       ShapeUtil::HumanString(inst->shape()),
                                       ", got ",
                                       ShapeUtil::HumanString(result_shape));
        }
        replacement = RelayoutToShape(comp, call, inst->shape());
      }

      for (HloInstruction* pred : inst->control_predecessors()) {
        ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(call));
      }
      for (HloInstruction* succ : inst->control_successors()) {
        ABSL_RETURN_IF_ERROR(replacement->AddControlDependencyTo(succ));
      }
      ABSL_RETURN_IF_ERROR(inst->DropAllControlDeps());
      ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(replacement));
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(inst));
      changed = true;
    }

    if (comp_inlined_any) {
      ABSL_RETURN_IF_ERROR(SimplifyTuplesAndDce(comp));
    }
  }

  if (any_inlined) {
    ABSL_RETURN_IF_ERROR(module->RemoveUnusedComputations());
  }

  visited_modules_.insert(module);
  return changed;
}

}  // namespace xla

/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/call_inliner.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_module_metadata.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/hlo/parallel/hlo_parallel_utils.h"
#include "xla/hlo/pass/hlo_pass_context.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/transforms/propagate_call_metadata.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/call_graph.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

struct CallMetadataFrame {
  absl::string_view op_name;
  StackFrameId stack_frame_id;
};

// Fast cached metadata propagator: applies a stack of enclosing call frames
// innermost-to-outermost with at most one OpMetadata copy per modified
// instruction and memoized StackFrames::IsPrefix/Concatenate lookups.
class CachedMetadataPropagator {
 public:
  explicit CachedMetadataPropagator(HloModule* module) : module_(module) {}

  void ApplyToInstruction(HloInstruction* hlo,
                          absl::Span<const CallMetadataFrame> frames) {
    if (frames.empty()) {
      return;
    }

    if (GetInstructionCallContext(hlo->opcode()) == CallContext::kControlFlow &&
        hlo->opcode() != HloOpcode::kCall) {
      for (HloComputation* computation : hlo->called_computations()) {
        for (HloInstruction* instruction : computation->instructions()) {
          ApplyToInstruction(instruction, frames);
        }
      }
    }

    const OpMetadata& orig_md = hlo->metadata();
    int frame_id = orig_md.stack_frame_id();
    for (int i = static_cast<int>(frames.size()) - 1; i >= 0; --i) {
      const StackFrameId parent_id = frames[i].stack_frame_id;
      if (!parent_id.valid()) {
        continue;
      }
      auto key = std::make_pair(parent_id.value, frame_id);
      auto [it, inserted] = stack_frame_cache_.try_emplace(key, frame_id);
      if (inserted) {
        if (!module_->stack_frames().IsPrefix(parent_id,
                                              StackFrameId{frame_id})) {
          it->second = module_->mutable_stack_frames()
                           .Concatenate(parent_id, StackFrameId{frame_id})
                           .value;
        }
      }
      frame_id = it->second;
    }

    absl::string_view orig_name = orig_md.op_name();
    std::string updated_name;
    bool name_changed = false;
    for (int i = static_cast<int>(frames.size()) - 1; i >= 0; --i) {
      absl::string_view prefix = frames[i].op_name;
      if (prefix.empty()) {
        continue;
      }
      absl::string_view clean_prefix = absl::StripSuffix(prefix, "/");
      if (clean_prefix.empty()) {
        continue;
      }
      absl::string_view active =
          name_changed ? absl::string_view(updated_name) : orig_name;
      absl::string_view clean_name =
          absl::StripSuffix(absl::StripPrefix(active, "/"), "/");
      if (absl::StartsWith(clean_name, clean_prefix)) {
        continue;
      }
      if (clean_prefix.size() + clean_name.size() >=
          PropagateCallMetadata::kMaxOpNameSize) {
        continue;
      }
      if (clean_name.empty()) {
        updated_name.assign(clean_prefix.data(), clean_prefix.size());
      } else {
        updated_name = absl::StrCat(clean_prefix, "/", clean_name);
      }
      name_changed = true;
    }

    const bool frame_changed = frame_id != orig_md.stack_frame_id();
    if (name_changed || frame_changed) {
      OpMetadata md = orig_md;
      if (name_changed) {
        md.set_op_name(std::move(updated_name));
      }
      if (frame_changed) {
        md.set_stack_frame_id(frame_id);
      }
      hlo->set_metadata(std::move(md));
    }
  }

 private:
  HloModule* module_;
  absl::flat_hash_map<std::pair<int, int>, int> stack_frame_cache_;
};

struct CachedCalleePostOrder {
  std::vector<HloInstruction*> post_order;
  int32_t max_local_id = -1;
};

struct InlineSession {
  explicit InlineSession(HloModule* module) : metadata_propagator(module) {}

  const CachedCalleePostOrder& GetCalleePostOrder(HloComputation* callee) {
    auto [it, inserted] = post_order_cache.try_emplace(callee);
    if (inserted) {
      it->second.post_order = callee->MakeInstructionPostOrder();
      int32_t max_lid = -1;
      for (const HloInstruction* instr : it->second.post_order) {
        max_lid = std::max(max_lid, instr->local_id());
      }
      it->second.max_local_id = max_lid;
    }
    return it->second;
  }

  CachedMetadataPropagator metadata_propagator;
  absl::flat_hash_map<HloComputation*, CachedCalleePostOrder> post_order_cache;
  // Computations whose every caller is a clean inlineable kCall (and whose own
  // inlineable kCalls are clean), so they are skipped during post-order visit
  // and directly inlined recursively into surviving callers.
  absl::flat_hash_set<const HloComputation*> skip_intermediate;
};

bool HasNonTrivialFrontendAttrs(const HloInstruction* call) {
  if (!call->has_frontend_attributes()) {
    return false;
  }
  for (const auto& [k, v] : call->frontend_attributes().map()) {
    if (k != parallel::kInlineableAttr && k != "composite.name" &&
        k != "composite.attributes" && k != "composite.version") {
      return true;
    }
  }
  return false;
}

bool IsCleanRecursiveCall(const CallInliner& inliner,
                          const CallGraph& call_graph, HloInstruction* call) {
  return call->opcode() == HloOpcode::kCall &&
         inliner.ShouldInline(call_graph, call) &&
         call->control_predecessors().empty() &&
         call->control_successors().empty() &&
         call->original_value() == nullptr && !HasNonTrivialFrontendAttrs(call);
}

void PropagateOriginalValueToCloned(
    HloInstruction* new_hlo_pointer, HloInstruction* hlo,
    const std::optional<std::string>& call_hierarchy) {
  if (!call_hierarchy.has_value()) {
    new_hlo_pointer->set_original_value(nullptr);
    return;
  }
  new_hlo_pointer->CopyOriginalValue(hlo, /*clone=*/true,
                                     /*issue_warning=*/true);
  if (call_hierarchy->empty()) {
    return;
  }
  std::shared_ptr<OriginalValue> original_value =
      new_hlo_pointer->original_value();
  if (!original_value) {
    return;
  }
  for (auto& pair : original_value->mutable_original_arrays()) {
    std::optional<OriginalArray>& original_array = pair.second;
    if (original_array.has_value()) {
      original_array->instruction_name =
          absl::StrCat(*call_hierarchy, "/", original_array->instruction_name);
    }
  }
}

absl::StatusOr<HloInstruction*> InlineBodyIntoOuter(
    HloComputation* outer, HloComputation* callee,
    absl::Span<HloInstruction* const> call_operands,
    absl::Span<HloInstruction* const> inherited_control_preds,
    const std::optional<std::string>& call_hierarchy,
    std::vector<CallMetadataFrame>& metadata_frames, bool propagate_metadata,
    InlineSession& session, const CallInliner* inliner,
    const CallGraph* call_graph,
    CallInliner::InlinedInstructionMap* out_inline_map) {
  const CachedCalleePostOrder& cached = session.GetCalleePostOrder(callee);
  std::vector<HloInstruction*> local_id_to_new_hlo(
      cached.max_local_id >= 0 ? static_cast<size_t>(cached.max_local_id) + 1
                               : 0,
      nullptr);
  if (out_inline_map != nullptr) {
    out_inline_map->reserve(cached.post_order.size());
  }

  auto resolve = [&](HloInstruction* sub_hlo) -> absl::StatusOr<HloInstruction*> {
    const int32_t lid = sub_hlo->local_id();
    if (lid < 0 || static_cast<size_t>(lid) >= local_id_to_new_hlo.size() ||
        local_id_to_new_hlo[lid] == nullptr) {
      return NotFound(
          "Could not find mapping from subcomputation HLO %s to a cloned HLO.",
          sub_hlo->ToString());
    }
    return local_id_to_new_hlo[lid];
  };

  auto note_mapping = [&](HloInstruction* sub_hlo,
                          HloInstruction* new_hlo) -> absl::Status {
    const int32_t lid = sub_hlo->local_id();
    TF_RET_CHECK(lid >= 0 &&
                 static_cast<size_t>(lid) < local_id_to_new_hlo.size() &&
                 local_id_to_new_hlo[lid] == nullptr)
        << "A mapping for the subcomputation HLO is already present.";
    local_id_to_new_hlo[lid] = new_hlo;
    if (out_inline_map != nullptr) {
      out_inline_map->emplace(sub_hlo, new_hlo);
    }
    return absl::OkStatus();
  };

  std::vector<HloInstruction*> new_operands;
  for (HloInstruction* hlo : cached.post_order) {
    if (hlo->opcode() == HloOpcode::kParameter) {
      ABSL_RETURN_IF_ERROR(
          note_mapping(hlo, call_operands[hlo->parameter_number()]));
      continue;
    }

    // If we are directly inlining a skipped intermediate callee and hit a clean
    // inlineable nested kCall, recursively inline its body directly into
    // `outer` so leaf instructions are cloned only once.
    if (inliner != nullptr && call_graph != nullptr &&
        out_inline_map == nullptr && hlo->opcode() == HloOpcode::kCall &&
        session.skip_intermediate.contains(callee) &&
        IsCleanRecursiveCall(*inliner, *call_graph, hlo)) {
      std::vector<HloInstruction*> inner_operands;
      inner_operands.reserve(hlo->operand_count());
      for (HloInstruction* operand : hlo->operands()) {
        ABSL_ASSIGN_OR_RETURN(HloInstruction * resolved, resolve(operand));
        inner_operands.push_back(resolved);
      }
      bool pushed_frame = false;
      if (propagate_metadata) {
        absl::string_view inner_op_name = hlo->metadata().op_name();
        StackFrameId inner_frame{hlo->metadata().stack_frame_id()};
        if (!inner_op_name.empty() || inner_frame.valid()) {
          metadata_frames.push_back({inner_op_name, inner_frame});
          pushed_frame = true;
        }
      }
      ABSL_ASSIGN_OR_RETURN(
          HloInstruction * inner_root,
          InlineBodyIntoOuter(outer, hlo->to_apply(), inner_operands,
                              inherited_control_preds, call_hierarchy,
                              metadata_frames, propagate_metadata, session,
                              inliner, call_graph, /*out_inline_map=*/nullptr));
      if (pushed_frame) {
        metadata_frames.pop_back();
      }
      ABSL_RETURN_IF_ERROR(note_mapping(hlo, inner_root));
      continue;
    }

    new_operands.clear();
    new_operands.reserve(hlo->operand_count());
    for (HloInstruction* operand : hlo->operands()) {
      ABSL_ASSIGN_OR_RETURN(HloInstruction * new_operand, resolve(operand));
      new_operands.push_back(new_operand);
    }
    VLOG(1) << "Cloning HLO and adding to caller: " << hlo->ToString();
    auto new_hlo = hlo->CloneWithNewOperands(hlo->shape(), new_operands);
    HloInstruction* new_hlo_pointer =
        outer->AddInstruction(std::move(new_hlo));
    if (propagate_metadata && !metadata_frames.empty()) {
      session.metadata_propagator.ApplyToInstruction(new_hlo_pointer,
                                                     metadata_frames);
    }
    ABSL_RETURN_IF_ERROR(note_mapping(hlo, new_hlo_pointer));

    PropagateOriginalValueToCloned(new_hlo_pointer, hlo, call_hierarchy);

    // Account for control edges.
    for (HloInstruction* control_predecessor : hlo->control_predecessors()) {
      ABSL_ASSIGN_OR_RETURN(HloInstruction * new_control_predecessor,
                            resolve(control_predecessor));
      ABSL_RETURN_IF_ERROR(
          new_control_predecessor->AddControlDependencyTo(new_hlo_pointer));
    }

    // The newly inlined instructions should honor the control predecessors of
    // the previous call instruction.
    for (HloInstruction* control_predecessor : inherited_control_preds) {
      ABSL_RETURN_IF_ERROR(control_predecessor->AddControlDependencyTo(
          /*instruction=*/new_hlo_pointer));
    }
  }

  return resolve(callee->root_instruction());
}

absl::Status InlineCallWithSession(
    HloInstruction* call, bool propagate_metadata, InlineSession& session,
    const CallInliner* inliner, const CallGraph* call_graph,
    CallInliner::InlinedInstructionMap* out_inline_map) {
  TF_RET_CHECK(call->opcode() == HloOpcode::kCall)
      << "Instruction was not a call op: " << call->opcode();
  if (call->is_composite()) {
    // Remove composite FE attrs before inlining, else they will appear on the
    // inlined instructions.
    call->erase_frontend_attribute("composite.name");
    call->erase_frontend_attribute("composite.attributes");
    call->erase_frontend_attribute("composite.version");
  }

  const auto& callees = call->called_computations();
  TF_RET_CHECK(callees.size() == 1);
  HloComputation* callee = callees[0];

  // Propagate the frontend attributes related to fusion from the call to the
  // inlined instructions.
  if (call->has_frontend_attributes()) {
    const FrontendAttributes& call_attributes = call->frontend_attributes();
    for (auto maybe_attribute :
         {call_attributes.map().contains("MUST_FUSE")
              ? std::make_optional("MUST_FUSE")
          : call_attributes.map().contains("MAXIMAL_FUSE")
              ? std::make_optional("MAXIMAL_FUSE")
              : std::nullopt,
          call_attributes.map().contains("mosaic_fusion_group")
              ? std::make_optional("mosaic_fusion_group")
              : std::nullopt}) {
      if (!maybe_attribute.has_value()) {
        continue;
      }
      const auto attribute = *maybe_attribute;
      const std::string& attr_value = call_attributes.map().at(attribute);
      for (auto instruction : callee->instructions()) {
        // Do so for only fusible instructions.
        if (instruction->IsFusible()) {
          // Use assignment to overwrite any existing inner attributes. This
          // ensures that in nested fusion scopes, the outermost scope's ID
          // overrides inner IDs, unifying the entire region under a single
          // logical ID instead of fragmenting it.
          instruction->set_frontend_attribute(attribute, attr_value);
        }
      }
    }
  }

  std::optional<std::string> call_hierarchy;
  if (std::shared_ptr<OriginalValue> call_ov = call->original_value()) {
    call_hierarchy = call_ov->call_hierarchy();
  }

  std::vector<CallMetadataFrame> metadata_frames;
  if (propagate_metadata) {
    absl::string_view op_name = call->metadata().op_name();
    StackFrameId frame_id{call->metadata().stack_frame_id()};
    if (!op_name.empty() || frame_id.valid()) {
      metadata_frames.push_back({op_name, frame_id});
    }
  }

  HloComputation* outer = call->parent();
  const auto& call_ctrl_preds = call->control_predecessors();
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * new_root,
      InlineBodyIntoOuter(
          outer, callee, call->operands(),
          absl::Span<HloInstruction* const>(call_ctrl_preds.data(),
                                            call_ctrl_preds.size()),
          call_hierarchy, metadata_frames, propagate_metadata, session, inliner,
          call_graph, out_inline_map));

  VLOG(1) << "Replacing all uses of " << call->ToString() << " with new root "
          << new_root->ToString();
  auto original_value = new_root->original_value();
  // We must relay the control dependencies from this call instruction to
  // the successors too after inlining. They will now depend on the newly
  // inlined root.
  // If new_root is an operand of call (e.g. an identity function call(x) ->
  // x), do not propagate call-level frontend attributes backward onto
  // existing caller operands. Otherwise, newly cloned instructions inherit
  // the call's frontend attributes.
  absl::Status status =
      outer
          ->ReplaceInstruction(
              /*old_instruction=*/call, /*new_instruction=*/new_root,
              /*preserve_sharding=*/false,
              /*relay_control_dependency=*/true,
              /*remove_unused_operands=*/false,
              /*preserve_frontend_attributes=*/
              !absl::c_linear_search(call->operands(), new_root))
          .status();
  // Restores the original value of the new root, which gets overwritten
  // when it's used to replace the call instruction.
  new_root->set_original_value(original_value);
  return status;
}

bool InlineComposites(
    HloInstruction* instruction,
    const absl::flat_hash_set<std::string>& composites_to_preserve) {
  return !instruction->is_composite() ||
         !composites_to_preserve.contains(
             instruction->frontend_attributes().map().at("composite.name"));
}

class CallInlinerFactory : public HloPassFactory {
 public:
  absl::string_view name() const override { return "call-inliner"; }

  absl::StatusOr<std::unique_ptr<HloPassInterface>> Create(
      const HloPassContext&, const HloPassOptions& options) const override {
    return std::make_unique<CallInliner>(
        options.Get<bool>("single_call_site").value_or(false),
        /*composites_to_preserve=*/absl::flat_hash_set<std::string>{},
        /*override_policy=*/std::nullopt,
        options.Get<bool>("propagate_metadata").value_or(true));
  }
};

const HloPassFactory* const kCallInlinerRegistration =
    RegisterHloPassFactory<CallInlinerFactory>();

}  // namespace

// Introduces a specific attribute so that the frontend has the direct
// control over inlining specific calls.
CallInliner::FrontendInlinePolicy CallInliner::GetFrontendInlinePolicy(
    const HloInstruction* instruction) {
  if (std::optional<std::string> inlineable =
          instruction->get_frontend_attribute(parallel::kInlineableAttr)) {
    if (*inlineable == "false" ||
        *inlineable == parallel::kXlaLateInlinePolicy) {
      return FrontendInlinePolicy::kXlaLate;
    }
    if (*inlineable == "true" ||
        *inlineable == parallel::kXlaEarlyInlinePolicy) {
      return FrontendInlinePolicy::kXlaEarly;
    }
  }
  return FrontendInlinePolicy::kAuto;
}

/* static */ absl::StatusOr<CallInliner::InlinedInstructionMap>
CallInliner::Inline(HloInstruction* call, bool propagate_metadata) {
  InlineSession session(call->GetModule());
  InlinedInstructionMap inline_map;
  ABSL_RETURN_IF_ERROR(InlineCallWithSession(
      call, propagate_metadata, session, /*inliner=*/nullptr,
      /*call_graph=*/nullptr, &inline_map));
  return inline_map;
}

bool CallInliner::IsInlineableCallOp(HloInstruction* instruction) const {
  bool prerequisite = instruction->opcode() == HloOpcode::kCall &&
                      !instruction->has_backend_config() &&
                      !instruction->parent()->IsAsyncComputation();
  if (!prerequisite) {
    return false;
  }
  if (instruction->GetModule()->config().use_shardy_partitioner() &&
      (absl::StrContains(instruction->to_apply()->name(), "shmap_body") ||
       absl::StrContains(instruction->to_apply()->name(),
                         sdy::kManualComputationFuncName.str()))) {
    // TODO(b/436603025). Remove this special handling by marking the
    // instruction as uninlineable with the frontend attribute.
    //
    // Specific inlining rules when needing to round-trip from MLIR->HLO->MLIR
    // when using Shardy (github.com/openxla/shardy).
    //
    // - shmap_body: We do not want to inline the bodies of JAX shard maps to
    //   import them into an `sdy.ManualComputationOp`. This is for the MHLO
    //   round-trip pipeline
    // - kManualComputationFuncName: Same as shmap_body except for the SDY
    //   round-trip pipeline.
    return false;
  }
  return InlineComposites(instruction, composites_to_preserve_);
}

/* static */ bool CallInliner::InlineInstructionAllowed(
    const HloInstruction* instruction, InlineOverridePolicy policy) {
  if (policy == InlineOverridePolicy::kProhibitInline) {
    return false;
  }

  if (policy != InlineOverridePolicy::kAllowIgnoreFrontendAttributes) {
    if (GetFrontendInlinePolicy(instruction) ==
        FrontendInlinePolicy::kXlaLate) {
      return false;
    }
  }

  return true;
}

bool CallInliner::ShouldInline(const CallGraph& call_graph,
                               HloInstruction* instruction) const {
  // Check this is an inlineable call op (but not frontend attributes)
  if (!IsInlineableCallOp(instruction)) {
    return false;
  }

  // Check the override policy, if any.
  InlineOverridePolicy policy = InlineOverridePolicy::kAllowInline;
  if (override_policy_.has_value()) {
    policy = (*override_policy_)(call_graph, instruction);
  }

  if (!InlineInstructionAllowed(instruction, policy)) {
    return false;
  }

  if (GetFrontendInlinePolicy(instruction) == FrontendInlinePolicy::kXlaEarly) {
    return true;
  }

  // If we're only inlining calls with a single call site, check that.
  if (single_call_site_) {
    return call_graph.GetNode(instruction->to_apply())
               .caller_callsites()
               .size() == 1;
  }

  return true;
}

absl::StatusOr<bool> CallInliner::InlineAndLegalize(
    const CallGraph& call_graph, HloComputation* computation,
    absl::Span<HloInstruction* const> instruction_sequence,
    std::optional<InlinedInstructionMap*> inline_map) {
  HloModule* module = computation->parent();
  bool did_node_mutate = false;
  std::vector<HloInstruction*> inlined_instructions;
  for (HloInstruction* instruction : instruction_sequence) {
    // Don't inline async called computation since currently it's only
    // used for parallel device computation.
    // TODO(b/229887502): update the inliner to ignore only parallel
    // device type async call instead of all.
    if (ShouldInline(call_graph, instruction)) {
      // The caller instruction will get removed after inlining. Record the
      // callee computation beforehand, so we can find its schedule.
      HloComputation* callee = instruction->to_apply();
      ABSL_ASSIGN_OR_RETURN(InlinedInstructionMap inline_map_cur_call,
                            Inline(instruction, propagate_metadata_));
      if (module->has_schedule()) {
        for (HloInstruction* inlined_instruction :
             module->schedule().sequence(callee).instructions()) {
          // Parameters were already added to sequence as operands to the
          // call.
          if (inlined_instruction->opcode() != HloOpcode::kParameter) {
            inlined_instructions.push_back(
                inline_map_cur_call[inlined_instruction]);
          }
        }
      }
      if (inline_map.has_value()) {
        inline_map.value()->insert(inline_map_cur_call.begin(),
                                   inline_map_cur_call.end());
      }
      did_node_mutate = true;
    } else if (module->has_schedule()) {
      inlined_instructions.push_back(instruction);
    }
  }
  if (did_node_mutate && module->has_schedule()) {
    module->schedule().GetOrCreateSequence(computation) =
        HloInstructionSequence(inlined_instructions);
  }
  return did_node_mutate;
}

absl::StatusOr<bool> CallInliner::RunWithInlineMap(
    HloModule* module, std::optional<InlinedInstructionMap*> inline_map,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module);
  InlineSession session(module);

  const bool has_schedule = module->has_schedule();
  const bool need_inline_map = has_schedule || inline_map.has_value();

  // When no schedule or inline map is requested, identify intermediate
  // computations whose every caller is a clean inlineable kCall (and whose own
  // inlineable kCalls are clean). Skipping inlining into these intermediate
  // computations and recursively inlining them directly into surviving callers
  // avoids O(call_depth * N) repeated cloning of large nested subgraphs.
  if (!need_inline_map) {
    for (const CallGraphNode& node : call_graph->nodes()) {
      HloComputation* comp = node.computation();
      if (comp->IsEntryComputation() || comp->IsAsyncComputation() ||
          !HloInstruction::IsThreadIncluded(comp->execution_thread(),
                                            execution_threads) ||
          node.caller_callsites().empty()) {
        continue;
      }
      bool all_callers_clean = true;
      for (const CallSite& cs : node.caller_callsites()) {
        HloInstruction* caller = cs.instruction();
        if (!HloInstruction::IsThreadIncluded(
                caller->parent()->execution_thread(), execution_threads) ||
            caller->parent()->IsAsyncComputation() ||
            !IsCleanRecursiveCall(*this, *call_graph, caller)) {
          all_callers_clean = false;
          break;
        }
      }
      if (!all_callers_clean) {
        continue;
      }
      bool all_internal_inlineable_calls_clean = true;
      for (const CallSite& cs : node.callsites()) {
        HloInstruction* instr = cs.instruction();
        if (instr->opcode() == HloOpcode::kCall &&
            ShouldInline(*call_graph, instr) &&
            !IsCleanRecursiveCall(*this, *call_graph, instr)) {
          all_internal_inlineable_calls_clean = false;
          break;
        }
      }
      if (all_internal_inlineable_calls_clean) {
        session.skip_intermediate.insert(comp);
      }
    }
  }

  // Because call graph nodes are visited in post-order (callees before callers)
  // we'll always inline kCalls into their callers in the appropriate order.
  ABSL_ASSIGN_OR_RETURN(
      bool did_mutate,
      call_graph->VisitNodesWithReturn(
          [&](const CallGraphNode& node) -> absl::StatusOr<bool> {
            HloComputation* comp = node.computation();
            if (!HloInstruction::IsThreadIncluded(comp->execution_thread(),
                                                  execution_threads)) {
              return false;
            }
            if (comp->IsAsyncComputation()) {
              return false;
            }
            if (session.skip_intermediate.contains(comp)) {
              return false;
            }
            // Fast exit for computations with no kCall callsites (including all
            // fusion computations), avoiding MakeInstructionPostOrder().
            if (!absl::c_any_of(node.callsites(), [](const CallSite& cs) {
                  return cs.instruction()->opcode() == HloOpcode::kCall;
                })) {
              return false;
            }
            if (has_schedule) {
              HloInstructionSequence& sequence =
                  module->schedule().GetOrCreateSequence(comp);
              return InlineAndLegalize(*call_graph, comp,
                                       sequence.instructions(), inline_map);
            }

            bool did_node_mutate = false;
            for (HloInstruction* instruction : comp->MakeInstructionPostOrder()) {
              if (!ShouldInline(*call_graph, instruction)) {
                continue;
              }
              if (inline_map.has_value()) {
                InlinedInstructionMap inline_map_cur_call;
                ABSL_RETURN_IF_ERROR(InlineCallWithSession(
                    instruction, propagate_metadata_, session, this,
                    call_graph.get(), &inline_map_cur_call));
                inline_map.value()->insert(inline_map_cur_call.begin(),
                                           inline_map_cur_call.end());
              } else {
                ABSL_RETURN_IF_ERROR(InlineCallWithSession(
                    instruction, propagate_metadata_, session, this,
                    call_graph.get(), /*out_inline_map=*/nullptr));
              }
              did_node_mutate = true;
            }
            return did_node_mutate;
          }));
  if (did_mutate) {
    // Run DCE to remove called computations which are now becoming unused.
    // This can result then in problems if within the called computation, there
    // were send/recv instructions, which the module group verifier will flag as
    // error finding the same channel ID used for multiple send/recv
    // instructions.
    ABSL_RETURN_IF_ERROR(HloDCE().Run(module, execution_threads).status());
    if (module->has_schedule()) {
      ABSL_RETURN_IF_ERROR(module->schedule().Update(execution_threads));
    }
  }
  return did_mutate;
}

absl::StatusOr<bool> CallInliner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return RunWithInlineMap(module, std::nullopt, execution_threads);
}

bool IsInlineableComputation(HloComputation* computation) {
  auto is_inlineable_call_op = [](HloInstruction* instruction) {
    bool prerequisite = instruction->opcode() == HloOpcode::kCall &&
                        !instruction->has_backend_config() &&
                        !instruction->parent()->IsAsyncComputation();
    if (!prerequisite || CallInliner::GetFrontendInlinePolicy(instruction) ==
                             CallInliner::FrontendInlinePolicy::kXlaLate) {
      return false;
    }
    return true;
  };
  return absl::c_any_of(computation->instructions(), is_inlineable_call_op);
}

const HloInstruction* InlinedModule::get_inlined_inst(
    const HloInstruction* inst) {
  auto it = clone_context->cloned_instructions().find(inst);
  if (it != clone_context->cloned_instructions().end()) {
    auto it2 = clone_inlined_map.find(it->second);
    if (it2 != clone_inlined_map.end()) {
      return it2->second;
    }
    return it->second;
  }
  return nullptr;
}

absl::StatusOr<InlinedModule> GetInlinedModule(const HloModule* module) {
  auto [cloned_module, clone_context] =
      module->CloneWithContext("inline", module->config());
  CallInliner::InlinedInstructionMap clone_inlined_map;
  CallInliner inliner;
  ABSL_RETURN_IF_ERROR(
      inliner.RunWithInlineMap(cloned_module.get(), &clone_inlined_map, {})
          .status());
  return InlinedModule{std::move(cloned_module), std::move(clone_context),
                       std::move(clone_inlined_map)};
}

}  // namespace xla

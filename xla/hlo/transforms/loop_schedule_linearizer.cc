/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/loop_schedule_linearizer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/graphcycles/graphcycles.h"
#include "xla/service/hlo_value.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {

namespace {

// Calculate ordering for HLO, for fast online checking of whether adding
// additional dependencies would create cycles.
class ComputationInstructionOrdering {
 public:
  explicit ComputationInstructionOrdering(const HloComputation& computation)
      : computation_(&computation) {
    // Allocate GraphCycles nodes in ascending topological-depth (Kahn level)
    // order so that:
    //  1. Every existing DAG edge satisfies rank(pred) < rank(instr), avoiding
    //     all dynamic Reorder() DFS traversals during initial construction.
    //  2. Early loop-parameter readers receive low ranks and late loop-output
    //     writers receive high ranks, making almost all subsequent (read,write)
    //     InsertEdge calls O(1) rank comparisons with zero Reorder().
    std::vector<HloInstruction*> post_order =
        computation.MakeInstructionPostOrder();
    int32_t max_local_id = -1;
    for (const HloInstruction* instr : post_order) {
      max_local_id = std::max(max_local_id, instr->local_id());
    }
    if (max_local_id >= 0) {
      local_id_to_graph_id_.assign(static_cast<size_t>(max_local_id) + 1, -1);
    }

    std::vector<int32_t> local_id_to_pos(local_id_to_graph_id_.size(), -1);
    for (size_t p = 0; p < post_order.size(); ++p) {
      const int32_t local_id = post_order[p]->local_id();
      if (local_id >= 0 &&
          static_cast<size_t>(local_id) < local_id_to_pos.size()) {
        local_id_to_pos[local_id] = static_cast<int32_t>(p);
      }
    }

    std::vector<int32_t> depth(post_order.size(), 0);
    int32_t max_depth = 0;
    for (size_t p = 0; p < post_order.size(); ++p) {
      const HloInstruction* instr = post_order[p];
      int32_t d = 0;
      for (const HloInstruction* op : instr->operands()) {
        const int32_t op_pos = local_id_to_pos[op->local_id()];
        if (op_pos >= 0) {
          d = std::max(d, depth[op_pos] + 1);
        }
      }
      for (const HloInstruction* control_pred : instr->control_predecessors()) {
        const int32_t cp_pos = local_id_to_pos[control_pred->local_id()];
        if (cp_pos >= 0) {
          d = std::max(d, depth[cp_pos] + 1);
        }
      }
      depth[p] = d;
      max_depth = std::max(max_depth, d);
    }

    std::vector<size_t> level_offsets(static_cast<size_t>(max_depth) + 2, 0);
    for (int32_t d : depth) {
      ++level_offsets[static_cast<size_t>(d) + 1];
    }
    for (size_t i = 1; i < level_offsets.size(); ++i) {
      level_offsets[i] += level_offsets[i - 1];
    }
    std::vector<const HloInstruction*> level_order(post_order.size());
    for (size_t p = 0; p < post_order.size(); ++p) {
      level_order[level_offsets[static_cast<size_t>(depth[p])]++] =
          post_order[p];
    }

    for (const HloInstruction* instr : level_order) {
      const int32_t local_id = instr->local_id();
      if (local_id >= 0 &&
          static_cast<size_t>(local_id) < local_id_to_graph_id_.size()) {
        local_id_to_graph_id_[local_id] = graph_cycles_.NewNode();
      }
    }
    for (const HloInstruction* instr : level_order) {
      const int32_t dest_id = NodeIdForInstruction(*instr);
      for (const HloInstruction* control_pred : instr->control_predecessors()) {
        CHECK(graph_cycles_.InsertEdge(NodeIdForInstruction(*control_pred),
                                       dest_id))
            << "Graph already contained a cycle";
      }

      for (const HloInstruction* op : instr->operands()) {
        CHECK(graph_cycles_.InsertEdge(NodeIdForInstruction(*op), dest_id))
            << "Graph already contained a cycle";
      }
    }
  }

  int32_t NodeIdForInstruction(const HloInstruction& instr) {
    const int32_t local_id = instr.local_id();
    if (instr.parent() == computation_ && local_id >= 0 &&
        static_cast<size_t>(local_id) < local_id_to_graph_id_.size()) {
      int32_t& node_id = local_id_to_graph_id_[local_id];
      if (node_id < 0) {
        node_id = graph_cycles_.NewNode();
      }
      return node_id;
    }
    int32_t instruction_id = instr.unique_id();
    auto it = external_id_to_graph_id_.find(instruction_id);
    if (it != external_id_to_graph_id_.end()) {
      return it->second;
    }
    int32_t node_id = graph_cycles_.NewNode();
    external_id_to_graph_id_[instruction_id] = node_id;
    return node_id;
  }

  // Returns `false` if adding an edge would have introduced a cycle. Does not
  // add an edge in that case. Returns `true` otherwise.
  bool InsertEdge(const HloInstruction& source, const HloInstruction& dest) {
    int32_t source_id = NodeIdForInstruction(source);
    int32_t dest_id = NodeIdForInstruction(dest);
    return graph_cycles_.InsertEdge(source_id, dest_id);
  }

 private:
  const HloComputation* computation_;
  std::vector<int32_t> local_id_to_graph_id_;
  absl::flat_hash_map<int32_t, int32_t> external_id_to_graph_id_;
  GraphCycles graph_cycles_;
};

}  // namespace

static absl::StatusOr<bool> AddControlEdgesForLoopWrites(
    HloInstruction* xla_while, HloDataflowAnalysis& dataflow) {
  HloComputation* body = xla_while->while_body();
  HloInstruction* root = body->root_instruction();
  HloInstruction* input = body->parameter_instruction(0);

  bool changed = false;

  // Lazily construct dependency ordering only when a candidate control edge is
  // actually considered.
  std::optional<ComputationInstructionOrdering> ordering;
  const InstructionValueSet& root_value_sets =
      dataflow.GetInstructionValueSet(root);
  const InstructionValueSet& input_value_sets =
      dataflow.GetInstructionValueSet(input);

  for (const auto& [index, root_value_set] : root_value_sets) {
    if (index.empty()) {
      continue;
    }

    const HloValueSet& input_value_set = input_value_sets.element(index);
    if (root_value_set.values().size() > 1 ||
        input_value_set.values().size() > 1) {
      VLOG(2) << "Index " << index.ToString() << " is associated with multiple "
              << "values, not attempting to introduce stricter dependencies";
    } else {
      const HloValue& value_at_root = root_value_set.GetUniqueValue();
      const HloValue& value_at_input = input_value_set.GetUniqueValue();

      if (value_at_root.shape().IsTuple() || value_at_root == value_at_input) {
        // TODO(cheshire): For simplicity we currently do not handle nested
        // tuples, as we haven't seen them in the examples we care about.
        continue;
      }

      // TODO(cheshire): This is too conservative and does not take aliasing
      // into account.
      HloInstruction* write = value_at_root.defining_instruction();

      for (const HloUse& use : value_at_input.GetUses()) {
        HloInstruction* read = use.instruction;

        if (read != write

            // TODO(cheshire): Parents sometimes differ in case of e.g. nested
            // loops, where the value is read/written into in the inner loop.
            // For now we skip this case for simplicity (as the inner loop
            // performance is more important in any case)
            && read->parent() == write->parent()) {
          // Skip if the control dependency already exists.
          if (absl::c_linear_search(read->control_successors(), write)) {
            continue;
          }
          if (!ordering.has_value()) {
            ordering.emplace(*body);
          }
          VLOG(2) << "Inside " << body->name() << ", index "
                  << index.ToString();
          if (!ordering->InsertEdge(*read, *write)) {
            VLOG(2) << "Not adding a control dependency from "
                    << read->ToShortString() << " to " << write->ToShortString()
                    << " as it would introduce a cycle";
            continue;
          }

          // Unless we want a copy, read should happen before write.
          ABSL_RETURN_IF_ERROR(read->AddControlDependencyTo(write));
          VLOG(2) << "Adding dependency: " << read->ToShortString()
                  << " before " << write->ToShortString();
          changed = true;
        }
      }
    }
  }
  return changed;
}

absl::StatusOr<bool> LoopScheduleLinearizer::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // AddControlEdgesForLoopWrites only consults HloDataflowAnalysis (never
  // HloBuffers), so running HloDataflowAnalysis directly with the same options
  // as HloAliasAnalysis::Run avoids expensive buffer creation across all
  // computations.
  (void)alias_info_;
  std::unique_ptr<HloDataflowAnalysis> dataflow;

  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() != HloOpcode::kWhile) {
        continue;
      }

      // Skip loops that have async collectives, as the additional control deps
      // inserted by this pass can constrain scheduling and hamper compute
      // and communication overlap.
      const HloComputation* body = instruction->while_body();
      bool has_async_collectives =
          absl::c_any_of(body->instructions(), [](const HloInstruction* instr) {
            return hlo_query::IsAsyncCollectiveStartOp(
                       instr, /*include_send_recv=*/true) ||
                   hlo_query::IsAsyncCollectiveDoneOp(
                       instr, /*include_send_recv=*/true);
          });

      if (has_async_collectives) {
        VLOG(2) << "Skipping " << instruction->name()
                << " since body has async collectives";
        continue;
      }

      if (dataflow == nullptr) {
        ABSL_ASSIGN_OR_RETURN(
            dataflow,
            HloDataflowAnalysis::Run(
                *module, /*ssa_form=*/true,
                /*bitcast_defines_value=*/false,
                /*execution_threads=*/{},
                /*propagate_through_calls=*/true,
                /*precompute_uses=*/std::nullopt,
                /*propagate_through_control_flow=*/true,
                /*is_passthrough=*/nullptr,
                /*skip_fusion_computations=*/true));
      }
      ABSL_ASSIGN_OR_RETURN(
          bool updated_loop,
          AddControlEdgesForLoopWrites(instruction, *dataflow));
      changed |= updated_loop;
    }
  }

  return changed;
}

}  // end namespace xla

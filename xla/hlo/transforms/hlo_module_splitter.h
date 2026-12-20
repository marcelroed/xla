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

#ifndef XLA_HLO_TRANSFORMS_HLO_MODULE_SPLITTER_H_
#define XLA_HLO_TRANSFORMS_HLO_MODULE_SPLITTER_H_

#include <memory>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

class HloInstruction;

// Replaces inline copies of repeated kCall bodies in parent computations with
// the existing kCall outputs (e.g., unrolled forward recomputation inside
// higher-order VJP that duplicates earlier repeated layer kCalls).
absl::StatusOr<bool> DeduplicateInlineCallBodies(HloModule* module);

// Collapses pure kCalls whose entire output is already produced and returned
// by another kCall in the same parent computation with matching operands
// (e.g., a dx-only layer backward call subsumed by a full layer backward call).
absl::StatusOr<bool> EliminateSubsumedCalls(HloModule* module);

// Identifies repeated kCall pairs (call_A, call_B) that share inputs across a
// module (e.g., forward and backward layer calls), structurally matches shared
// pure subgraphs between their callees, hoists the shared cut frontier out of
// call_B's callee as extra tuple outputs of call_A's callee, and wires
// GTE(call_A) -> call_B at each paired call site.
absl::StatusOr<bool> HoistSharedCallSubgraphs(HloModule* module);

// A pass that identifies non-inlineable computations, extracts them into
// separate modules, and replaces calls in the main module with kCustomCall
// instructions.
class HloModuleSplitter : public HloModulePass {
 public:
  explicit HloModuleSplitter(int min_call_count = 1,
                             int min_instruction_count = 0,
                             bool skip_collectives = false,
                             bool constrain_layouts = false)
      : min_call_count_(min_call_count),
        min_instruction_count_(min_instruction_count),
        skip_collectives_(skip_collectives),
        constrain_layouts_(constrain_layouts) {}
  ~HloModuleSplitter() override = default;

  absl::string_view name() const override { return "hlo-module-splitter"; }

  // Returns true if the instruction is a call that should trigger splitting.
  static bool ShouldSplitCall(const HloInstruction* instruction);

  // Returns the submodules extracted by this pass.
  std::vector<std::unique_ptr<HloModule>>& submodules() { return submodules_; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int min_call_count_ = 1;
  int min_instruction_count_ = 0;
  bool skip_collectives_ = false;
  bool constrain_layouts_ = false;
  std::vector<std::unique_ptr<HloModule>> submodules_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_HLO_MODULE_SPLITTER_H_

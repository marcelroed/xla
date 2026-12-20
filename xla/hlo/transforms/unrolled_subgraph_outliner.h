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

#ifndef XLA_HLO_TRANSFORMS_UNROLLED_SUBGRAPH_OUTLINER_H_
#define XLA_HLO_TRANSFORMS_UNROLLED_SUBGRAPH_OUTLINER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Configuration and cost-model profitability thresholds for
// UnrolledSubgraphOutliner.
struct UnrolledSubgraphOutlinerConfig {
  // Minimum instructions in an outlined block (after frontier pruning).
  int min_block_ops = 32;
  // Minimum isomorphic instances required to outline a block.
  int min_occurrences = 3;
  // Profitability gate: minimum duplicate instructions eliminated across all
  // instances: (occurrences - 1) * pruned_block_ops >= min_total_saved_ops.
  int min_total_saved_ops = 128;
  // Profitability gate: maximum exported output bytes per outlined block
  // instance. Prevents pinning excessive HBM across compilation_unit
  // boundaries. Set <= 0 to disable.
  int64_t max_output_bytes_per_block = 1024LL * 1024 * 1024;
  // Profitability gate: maximum number of exported outputs per outlined block
  // instance. Set <= 0 to disable.
  int max_outputs_per_block = 48;
  // Maximum cheap elementwise/view/cast ops cloned in the parent to avoid
  // exporting a non-materialized boundary output.
  int max_frontier_remat_ops = 24;
  // When true, evicts cheap sink outputs from the outlined block and
  // rematerializes cheap dual-use boundary outputs in the parent so only
  // materialized tensors cross the compilation_unit boundary.
  bool prune_cheap_output_frontier = true;
  // When true, inlines tiny pure-elementwise/view/iota helper calls (such as
  // silu, tril, _where) before outlining so their internals can be pruned from
  // the exported boundary. Only applied if a profitable block exists.
  bool inline_trivial_helper_calls = true;
  // Maximum outlining rounds (distinct repeated block groups) per module.
  int max_rounds = 8;
  // When true, allows synchronous post-SPMD collective ops (AllReduce,
  // AllGather, ReduceScatter, AllToAll, RaggedAllToAll, CollectiveBroadcast,
  // CollectivePermute) inside outlined blocks, matching them modulo channel_id.
  bool outline_collectives = false;
};

// Summary of a single discovered repeated isomorphic block group (both before
// and after cut-frontier pruning).
struct OutlinedBlockSummary {
  std::string computation_name;
  std::string outlined_callee_name;
  std::string seed_name;
  int instance_count = 0;
  int input_count = 0;
  int raw_block_ops = 0;
  int pruned_block_ops = 0;
  int raw_output_count = 0;
  int materialized_output_count = 0;
  int non_materialized_output_count = 0;
  int evicted_sink_ops = 0;
  int rematerialized_boundary_outputs = 0;
  int64_t raw_output_bytes = 0;
  int64_t materialized_output_bytes = 0;
  int64_t estimated_saved_ops = 0;
  bool profitable = false;
  std::string profitability_reason;
};

// Read-only discovery of repeated isomorphic unrolled blocks in `module`.
// Simulates multi-round discovery without mutating `module`, returning all
// structurally valid candidate groups (both profitable and unprofitable,
// annotated with `profitable` and `profitability_reason`).
absl::StatusOr<std::vector<OutlinedBlockSummary>>
DiscoverRepeatedUnrolledBlocks(
    const HloModule& module,
    const UnrolledSubgraphOutlinerConfig& config = {});

// Discovers repeated isomorphic multi-op layer blocks (anchored on heavy
// compute ops such as dot/convolution/reduce) in flat unrolled computations,
// prunes cheap non-materialized ops from the exported cut frontier, checks a
// cost-model profitability gate, and outlines profitable groups into shared
// `compilation_unit="true"` kCall computations.
class UnrolledSubgraphOutliner : public HloModulePass {
 public:
  explicit UnrolledSubgraphOutliner(
      UnrolledSubgraphOutlinerConfig config = {})
      : config_(config) {}

  absl::string_view name() const override {
    return "unrolled-subgraph-outliner";
  }

  // Returns summaries of all groups outlined during the most recent Run().
  const std::vector<OutlinedBlockSummary>& last_outlined_blocks() const {
    return last_outlined_blocks_;
  }

  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  UnrolledSubgraphOutlinerConfig config_;
  std::vector<OutlinedBlockSummary> last_outlined_blocks_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_UNROLLED_SUBGRAPH_OUTLINER_H_

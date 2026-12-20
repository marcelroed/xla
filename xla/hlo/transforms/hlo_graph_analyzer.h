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

#ifndef XLA_HLO_TRANSFORMS_HLO_GRAPH_ANALYZER_H_
#define XLA_HLO_TRANSFORMS_HLO_GRAPH_ANALYZER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/unrolled_subgraph_outliner.h"

namespace xla {

// Finding 1: Redundant scan tape written in producer while and read in consumer
// while whose per-iteration value can be cheaply recomputed in the consumer.
struct ScanTapeFinding {
  std::string computation_name;
  std::string fwd_while_name;
  std::string bwd_while_name;
  int64_t fwd_slot = -1;
  int64_t bwd_slot = -1;
  std::string shape_str;
  std::string source_name;
  int64_t tape_bytes = 0;
  int64_t estimated_hbm_bytes_per_step = 0;
  int remat_ops = 0;
};

// Finding 2: Pure constant/zero broadcast shared across multiple uses where at
// least one use mutates the buffer in-place, forcing CopyInsertion aliasing
// copies and long-lived pinned zero buffers.
struct BroadcastMutatorFinding {
  std::string computation_name;
  std::string instruction_name;
  std::string shape_str;
  int64_t tensor_bytes = 0;
  int total_uses = 0;
  int mutating_uses = 0;
  int extra_clones_needed = 0;
  int64_t estimated_copy_bytes = 0;
  int64_t estimated_pinned_vram_bytes = 0;
};

// Finding 3: Live-operand beta=1 cuBLASLt / cuBLAS aliasing copy in post-opt
// HLO where an aliased operand is fed by an explicit kCopy.
struct Beta1AliasCopyFinding {
  std::string computation_name;
  std::string gemm_name;
  std::string copy_name;
  std::string shape_str;
  int64_t aliased_operand_index = -1;
  int64_t copy_bytes = 0;
};

// Finding 4: Loop-invariant op inside a while loop body (constant broadcast,
// iota/tril computation, or repeated cast of a loop-invariant passthrough
// weight/input tensor).
struct LoopInvariantWhileOpFinding {
  std::string while_name;
  std::string body_name;
  std::string instruction_name;
  // One of: "constant_broadcast", "iota_or_tril", "repeated_weight_cast".
  std::string category;
  std::string shape_str;
  int64_t tensor_bytes = 0;
};

// Finding 5: Lossless chained convert (e.g., bf16->f32->bf16, f16->f32->f16).
struct LosslessChainedConvertFinding {
  std::string computation_name;
  std::string instruction_name;
  std::string shape_str;
  std::string chain_str;
  int64_t intermediate_bytes = 0;
};

// Finding 6: Unused and passthrough tuple slots in a while loop.
struct WhileTupleHygieneFinding {
  std::string computation_name;
  std::string while_name;
  int64_t tuple_size = 0;
  int64_t unused_slots = 0;
  int64_t passthrough_slots = 0;
  int64_t unused_slot_bytes = 0;
};

enum class RecommendationConfidence {
  kLow,
  kMedium,
  kHigh,
};

absl::string_view ConfidenceToString(RecommendationConfidence confidence);

// Single prioritized pass recommendation produced by HloGraphAnalyzer.
struct PassRecommendation {
  std::string pass_name;
  // Corresponding hlo-preprocess CLI flag (empty if advisory / compiler-stage).
  std::string cli_flag;
  // True if `hlo-preprocess --auto` should automatically execute this pass.
  bool auto_applicable = false;
  RecommendationConfidence confidence = RecommendationConfidence::kMedium;
  // Higher means higher priority in the ordered recommendation list.
  double impact_score = 0.0;
  std::string estimated_impact;
  std::string rationale;
};

// Configuration for HloGraphAnalyzer.
struct HloGraphAnalyzerConfig {
  int64_t min_scan_tape_bytes = 64LL * 1024;
  int max_scan_remat_ops = 24;
  int64_t min_broadcast_mutator_bytes = 64LL * 1024;
  int64_t min_loop_invariant_bytes = 4LL * 1024;
  UnrolledSubgraphOutlinerConfig outliner_config;
  int max_details_per_category = 20;
};

// Structured diagnostic and pass-recommendation report produced by
// HloGraphAnalyzer::Analyze().
struct HloGraphAnalysisReport {
  std::string module_name;
  int64_t total_computations = 0;
  int64_t total_instructions = 0;
  int64_t while_loops = 0;

  // [1] Redundant scan tapes.
  int64_t redundant_scan_tapes = 0;
  int64_t redundant_scan_tape_bytes = 0;
  int64_t redundant_scan_hbm_bytes_per_step = 0;
  std::vector<ScanTapeFinding> scan_tape_findings;

  // [2] Shared zero/constant broadcast mutators.
  int64_t shared_broadcast_mutator_sites = 0;
  int64_t shared_broadcast_copy_bytes = 0;
  int64_t shared_broadcast_pinned_vram_bytes = 0;
  std::vector<BroadcastMutatorFinding> broadcast_mutator_findings;

  // [3] Repeated isomorphic unrolled blocks.
  int64_t unrolled_block_groups = 0;
  int64_t profitable_unrolled_block_groups = 0;
  int64_t unrolled_total_instances = 0;
  int64_t unrolled_estimated_saved_ops = 0;
  int64_t unrolled_raw_frontier_outputs = 0;
  int64_t unrolled_materialized_frontier_outputs = 0;
  int64_t unrolled_non_materialized_frontier_outputs = 0;
  std::vector<OutlinedBlockSummary> unrolled_block_findings;

  // [4] Live-operand beta=1 cuBLASLt aliasing copies (post-opt HLO).
  int64_t live_beta1_gemm_copies = 0;
  int64_t live_beta1_gemm_copy_bytes = 0;
  std::vector<Beta1AliasCopyFinding> beta1_alias_copy_findings;

  // [5] Loop-invariant ops inside while bodies.
  int64_t loop_invariant_constant_broadcasts = 0;
  int64_t loop_invariant_iotas_or_trils = 0;
  int64_t loop_invariant_weight_casts = 0;
  int64_t loop_invariant_total_bytes = 0;
  std::vector<LoopInvariantWhileOpFinding> loop_invariant_while_findings;

  // [6] Hygiene: lossless chained converts & unused/passthrough while slots.
  int64_t lossless_chained_converts = 0;
  int64_t lossless_chained_convert_bytes = 0;
  std::vector<LosslessChainedConvertFinding> chained_convert_findings;
  int64_t while_unused_tuple_slots = 0;
  int64_t while_unused_tuple_bytes = 0;
  int64_t while_passthrough_tuple_slots = 0;
  std::vector<WhileTupleHygieneFinding> while_tuple_hygiene_findings;

  // Ordered list of recommended passes (highest impact first).
  std::vector<PassRecommendation> recommendations;

  const std::vector<PassRecommendation>& RecommendedPasses() const {
    return recommendations;
  }

  // Human-readable structured summary including all categories and prioritized
  // pass recommendations.
  std::string ToString() const;

  // Strictly valid JSON representation of the full analysis report and pass
  // recommendations.
  std::string ToJson() const;
};

// Automatically discovers and scores graph/aliasing/compile-time pathologies on
// any pre-opt or post-opt HloModule without mutating it.
class HloGraphAnalyzer {
 public:
  explicit HloGraphAnalyzer(HloGraphAnalyzerConfig config = {})
      : config_(std::move(config)) {}

  absl::StatusOr<HloGraphAnalysisReport> Analyze(
      const HloModule& module) const;

 private:
  HloGraphAnalyzerConfig config_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_HLO_GRAPH_ANALYZER_H_

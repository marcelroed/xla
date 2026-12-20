#ifndef XLA_HLO_TRANSFORMS_HLO_PREPROCESS_PASSES_H_
#define XLA_HLO_TRANSFORMS_HLO_PREPROCESS_PASSES_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Structured diagnostic summary produced by AnalyzeHloModule().
struct HloDiagnosticReport {
  int64_t total_computations = 0;
  int64_t total_instructions = 0;
  int64_t while_loops = 0;

  // Scan tape redundancy findings.
  int64_t redundant_scan_tapes = 0;
  int64_t redundant_scan_tape_bytes = 0;
  std::vector<std::string> scan_tape_details;

  // Shared zero/constant broadcast aliasing findings.
  int64_t shared_broadcast_mutator_sites = 0;
  int64_t shared_broadcast_copy_bytes = 0;
  std::vector<std::string> broadcast_aliasing_details;

  // Repeated isomorphic unrolled subgraph findings.
  int64_t unrolled_block_groups = 0;
  int64_t unrolled_total_instances = 0;
  int64_t unrolled_saved_instructions = 0;
  std::vector<std::string> unrolled_block_details;

  // Live-operand beta=1 cuBLASLt aliasing copy findings (for post-opt HLO).
  int64_t live_beta1_gemm_copies = 0;
  int64_t live_beta1_gemm_copy_bytes = 0;

  // Other pre-opt hygiene findings.
  int64_t lossless_chained_converts = 0;
  int64_t loop_invariant_broadcasts_or_iotas = 0;

  std::string ToString() const;
};

// Inspects an HloModule and discovers graph/aliasing/compile-time issues
// without mutating the module.
HloDiagnosticReport AnalyzeHloModule(const HloModule& module);

// Pass 1: Automatic Cross-While Redundant Scan Tape Elimination.
// Discovers producer-while (DUS tape writes) -> consumer-while (DS tape reads)
// pairs and eliminates tape channels whose per-iteration values are loop-
// invariant constants/inputs or cheap elementwise/cast/view DAGs over other
// kept tape channels and loop-invariant inputs, recomputing them inline in
// the consumer while body.
class ScanTapeRematPass : public HloModulePass {
 public:
  explicit ScanTapeRematPass(int64_t min_tape_bytes = 64 * 1024,
                             int max_remat_ops = 24)
      : min_tape_bytes_(min_tape_bytes), max_remat_ops_(max_remat_ops) {}

  absl::string_view name() const override { return "scan-tape-remat"; }

  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int64_t min_tape_bytes_;
  int max_remat_ops_;
};

// Pass 2: Zero/Constant Broadcast Un-sharing for In-Place Mutators.
// Prevents CopyInsertion from inserting giant copy(broadcast(constant)) ops
// and pinning huge zero buffers across thousands of instructions when HloCSE
// merges broadcast(constant) tensors consumed by multiple in-place mutators
// (scatter, while init tuples with DUS, or aliased custom-calls).
class CloneBroadcastForMutatorsPass : public HloModulePass {
 public:
  explicit CloneBroadcastForMutatorsPass(int64_t min_bytes = 64 * 1024)
      : min_bytes_(min_bytes) {}

  absl::string_view name() const override {
    return "clone-broadcast-for-mutators";
  }

  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int64_t min_bytes_;
};

// Pass 3: Automatic Repeated-Block Subgraph Outliner.
// Discovers repeated isomorphic multi-op layer blocks (anchored on compute ops
// such as dots/convs/reduces) in flat unrolled computations and outlines them
// into shared kCall computations so downstream deduplication / MultiModule
// compilation compiles each unique layer once instead of N times.
class UnrolledSubgraphOutlinerPass : public HloModulePass {
 public:
  explicit UnrolledSubgraphOutlinerPass(int min_block_ops = 32,
                                        int min_occurrences = 3)
      : min_block_ops_(min_block_ops), min_occurrences_(min_occurrences) {}

  absl::string_view name() const override {
    return "unrolled-subgraph-outliner";
  }

  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int min_block_ops_;
  int min_occurrences_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_HLO_PREPROCESS_PASSES_H_

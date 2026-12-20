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

#ifndef XLA_HLO_TRANSFORMS_SCAN_TAPE_REMAT_H_
#define XLA_HLO_TRANSFORMS_SCAN_TAPE_REMAT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Structured description of a single redundant scan tape channel discovered by
// AnalyzeScanTapes().
struct RedundantTapeChannelSummary {
  std::string computation_name;
  std::string producer_while_name;
  // Empty for intra-while duplicate tapes; consumer while name for cross-while
  // rematerializable tapes.
  std::string consumer_while_name;
  int64_t producer_slot = -1;
  // For intra-while duplicate tapes, the canonical producer_slot that this slot
  // duplicates. For cross-while tapes, the slot index in consumer_while.
  int64_t consumer_slot = -1;
  int64_t slice_dim = 0;
  int64_t tape_bytes = 0;
  std::string tape_shape;
  std::string source_instruction_name;
  bool is_intra_while_duplicate = false;
  bool is_loop_invariant = false;
  int remat_op_count = 0;
};

// Structured summary of all redundant scan tapes in an HloModule.
struct ScanTapeAnalysisReport {
  int64_t intra_while_duplicate_tapes = 0;
  int64_t intra_while_duplicate_bytes = 0;
  int64_t cross_while_redundant_tapes = 0;
  int64_t cross_while_redundant_bytes = 0;
  std::vector<RedundantTapeChannelSummary> channels;

  int64_t total_redundant_tapes() const {
    return intra_while_duplicate_tapes + cross_while_redundant_tapes;
  }
  int64_t total_redundant_bytes() const {
    return intra_while_duplicate_bytes + cross_while_redundant_bytes;
  }
};

// Read-only analysis helper that discovers both intra-while duplicate scan
// tapes and cross-while rematerializable scan tapes without mutating `module`.
ScanTapeAnalysisReport AnalyzeScanTapes(const HloModule& module,
                                        int64_t min_tape_bytes = 64 * 1024,
                                        int max_remat_ops = 24);

// Eliminates redundant scan tape buffers written via DynamicUpdateSlice inside
// producer `while` loops:
//   1. Intra-while duplicate tape deduplication: merges two tape slots in the
//      same `while` loop that have identical initial values and write the exact
//      same per-iteration value at the same slice dimension and index (even if
//      consumed by different downstream `while` loops).
//   2. Cross-while redundant tape rematerialization: discovers producer-while
//      (DUS tape writes along any single slice dimension) -> consumer-while
//      (DS tape reads along the matching slice dimension) pairs and eliminates
//      tape channels whose per-iteration values are loop-invariant constants or
//      passthrough inputs, or cheap elementwise/cast/view DAGs over other kept
//      tape channels and loop-invariant inputs, recomputing them inline in the
//      consumer while body.
class ScanTapeRematPass : public HloModulePass {
 public:
  explicit ScanTapeRematPass(int64_t min_tape_bytes = 64 * 1024,
                             int max_remat_ops = 24)
      : min_tape_bytes_(min_tape_bytes), max_remat_ops_(max_remat_ops) {}

  absl::string_view name() const override { return "scan-tape-remat"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int64_t min_tape_bytes_;
  int max_remat_ops_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_SCAN_TAPE_REMAT_H_

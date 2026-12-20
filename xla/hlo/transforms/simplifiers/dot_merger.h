/* Copyright 2021 The OpenXLA Authors.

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

#ifndef XLA_HLO_TRANSFORMS_SIMPLIFIERS_DOT_MERGER_H_
#define XLA_HLO_TRANSFORMS_SIMPLIFIERS_DOT_MERGER_H_

#include <cstdint>
#include <functional>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Merges dots that share an operand.  Transforms
//
//   x = dot(a, b)
//   y = dot(a, c)
//
// into
//
//   z = dot(a, concat(b, c))
//   x = slice(z)
//   y = slice(z).
//
// This requires that x and y are independent -- that is, x does not
// transitively depend on y, and y does not transitively depend on x.
//
// This is a good transformation if the merged dot runs faster than the original
// dots.  On the other hand, merging the dots results in a single result buffer
// z whose live range is the union of x and y's live ranges, so can lead to
// increased memory pressure.  You probably only want to do this optimization on
// "small" dots which cannot saturate your device when run alone.
class DotMerger : public HloModulePass {
 public:
  struct Options {
    int64_t max_size_to_merge = 0;
    // When true, explicitly accounts for the HBM read+write cost of
    // materializing the concatenated operand, requiring
    // `(k - 1) * shared_op_bytes >= min_activation_to_concat_ratio *
    // total_concat_op_bytes` unless the concat is zero-cost (contiguous slices
    // of a single base tensor) or loop-invariant and hoisted out of an
    // enclosing `while` loop.
    bool require_profitable_concat = false;
    // When true, detects when all concatenated operands of a merged dot inside
    // a uniquely-owned `while` body are loop-invariant, treats their in-loop
    // concat cost as zero, and hoists the concatenated operand (and its
    // invariant input DAG) out of the enclosing `while` loop(s).
    bool hoist_invariant_concat_from_while = false;
    // Maximum byte size of a single hoisted loop-invariant concatenated
    // operand.
    int64_t max_hoist_bytes = int64_t{64} << 20;
    // Minimum ratio `(k - 1) * shared_op_bytes / total_concat_op_bytes`
    // required when the concatenated operand must be materialized in-place.
    double min_activation_to_concat_ratio = 3.0;
  };

  explicit DotMerger(
      int64_t max_size_to_merge,
      std::function<int64_t(const HloInstruction* dot)> queue_id =
          [](const HloInstruction* dot) -> int64_t { return 0; })
      : options_(Options{max_size_to_merge}), queue_id_(std::move(queue_id)) {}

  explicit DotMerger(
      Options options,
      std::function<int64_t(const HloInstruction* dot)> queue_id =
          [](const HloInstruction* dot) -> int64_t { return 0; })
      : options_(options), queue_id_(std::move(queue_id)) {}

  absl::string_view name() const override { return "dot-merger"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  Options options_;
  // Predicate function for backend-specific operation queue mapping.
  std::function<int64_t(const HloInstruction* dot)> queue_id_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_SIMPLIFIERS_DOT_MERGER_H_

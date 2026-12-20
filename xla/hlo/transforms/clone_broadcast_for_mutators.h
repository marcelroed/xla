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

#ifndef XLA_HLO_TRANSFORMS_CLONE_BROADCAST_FOR_MUTATORS_H_
#define XLA_HLO_TRANSFORMS_CLONE_BROADCAST_FOR_MUTATORS_H_

#include <cstdint>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Clones shared pure constant broadcasts, iotas, and zero-operand kLoop fill
// fusions for in-place mutating consumers (scatter, dynamic-update-slice,
// in-place fusions, aliased custom-calls, and mutated while-loop init slots)
// before CopyInsertion.
//
// Each cloned fill (and the original fill if only one consumer remains) is
// anchored via control dependencies to a non-trivial producer feeding the same
// consumer (such as a preceding kWhile feeding the same init tuple, or the
// latest computed operand of a scatter/DUS), preventing ListMemoryScheduler and
// bottom-up LatencyHidingScheduler from hoisting zero-operand fills early and
// inflating peak memory.
class CloneBroadcastForMutatorsPass : public HloModulePass {
 public:
  explicit CloneBroadcastForMutatorsPass(int64_t min_bytes = 64 * 1024)
      : min_bytes_(min_bytes) {}

  absl::string_view name() const override {
    return "clone-broadcast-for-mutators";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int64_t min_bytes_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_CLONE_BROADCAST_FOR_MUTATORS_H_

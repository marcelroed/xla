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

#ifndef XLA_HLO_TRANSFORMS_PREOPT_HLO_CLEANUP_H_
#define XLA_HLO_TRANSFORMS_PREOPT_HLO_CLEANUP_H_

#include <cstdint>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

struct PreoptCleanupOptions {
  // Simplify identity broadcasts/reshapes/transposes/converts, compose
  // redundant view chains (reshape-of-reshape, transpose-of-transpose,
  // broadcast-of-broadcast), and remove lossless round-trip converts
  // (e.g., bf16 -> f32 -> bf16, f16 -> f32 -> f16).
  bool simplify_views_and_converts = true;

  // Deduplicate side-effect-free kCall instructions within the same
  // computation that invoke the identical callee with identical operands
  // (e.g., repeated causal mask `tril` calls across unrolled layers).
  bool cse_pure_calls = true;

  // Hoist bounded, non-trivial, side-effect-free loop-invariant computations
  // (such as `tril` / `iota`+`compare` masks, RoPE tables, or small invariant
  // casts) out of `while` bodies, while never hoisting pure constant
  // broadcasts or expanding broadcasts.
  bool hoist_while_invariants = true;

  // Maximum byte size of a single hoisted loop-invariant tensor.
  int64_t max_hoist_bytes = 4 * 1024 * 1024;

  // Maximum byte size for hoisting a loop-invariant strictly narrowing cast
  // (e.g., f32 -> bf16 weight cast) of a passthrough while tuple slot.
  int64_t max_narrowing_cast_hoist_bytes = 32 * 1024 * 1024;

  // Prune dead / unused while-loop tuple slots (including passthrough slots
  // made dead after hoisting invariant weight casts).
  bool prune_unused_while_slots = true;
};

struct PreoptCleanupReport {
  int64_t identity_or_composed_views = 0;
  int64_t lossless_chained_converts = 0;
  int64_t duplicate_pure_calls = 0;
  int64_t hoistable_while_invariants = 0;
  int64_t hoistable_while_invariant_bytes = 0;
  int64_t unused_while_slots = 0;
  int64_t unused_while_slot_bytes = 0;
};

// Read-only analysis reporting pre-opt HLO cleanup opportunities in `module`.
PreoptCleanupReport AnalyzePreoptCleanup(
    const HloModule& module, const PreoptCleanupOptions& options = {});

// General, semantics-preserving pre-optimization HLO cleanup pass:
//   1. Identity / composed view and lossless round-trip convert cleanup.
//   2. Same-callee pure `kCall` CSE.
//   3. Bounded non-trivial `while` loop-invariant hoisting.
class PreoptHloCleanupPass : public HloModulePass {
 public:
  explicit PreoptHloCleanupPass(PreoptCleanupOptions options = {})
      : options_(options) {}

  absl::string_view name() const override { return "preopt-hlo-cleanup"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  PreoptCleanupOptions options_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_PREOPT_HLO_CLEANUP_H_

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

#ifndef XLA_HLO_TRANSFORMS_PREPROCESS_UTILS_H_
#define XLA_HLO_TRANSFORMS_PREPROCESS_UTILS_H_

#include <cstdint>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"

namespace xla::preprocess {

using TopoIndex = absl::flat_hash_map<const HloInstruction*, int64_t>;

// Recognize a zero-input loop fusion containing only constant fills and
// shape or element type conversions.
bool IsConstantFillFusion(const HloInstruction* instr, bool allow_iota);

// Also accepts bare constants and broadcasts of converted constants.
bool IsConstantOrBroadcast(const HloInstruction* instr);

bool FeedsWhileLoop(const HloInstruction* instr);

// Order single-use fills after a consumer's other inputs. Each pass supplies
// its own predicate to exclude fills from the choice of anchor.
absl::Status AnchorFillToConsumer(
    HloInstruction* fill, const HloInstruction* consumer,
    const TopoIndex& topo_index,
    absl::FunctionRef<bool(const HloInstruction*)> is_fill);

bool IsCheapRematOpcode(HloOpcode op);

bool IsWhilePassthroughSlot(const HloInstruction* while_op, int64_t slot);

// Direct mutators and tuples feeding non-passthrough while slots.
bool IsInPlaceMutatingUse(const HloInstruction* user, int64_t op_idx);

absl::flat_hash_map<const HloComputation*, int> ComputeComputationUseCounts(
    const HloModule& module);

bool CanSafelyRebuildWhile(
    const HloInstruction* while_op,
    const absl::flat_hash_map<const HloComputation*, int>& comp_use_counts);

absl::Status RemoveDeadWhileBodyInstructions(
    HloComputation* body, absl::Span<HloInstruction* const> candidates);

// Requires CanSafelyRebuildWhile. Removes the specified slots, appends
// passthroughs to the remaining tuple, and remaps all surviving GTEs.
absl::StatusOr<HloInstruction*> RebuildWhileTuple(
    HloInstruction* while_op, const absl::flat_hash_set<int64_t>& drop_indices,
    absl::Span<HloInstruction* const> append_passthroughs);

}  // namespace xla::preprocess

#endif  // XLA_HLO_TRANSFORMS_PREPROCESS_UTILS_H_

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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_WHILE_RECURRENCE_EMITTER_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_WHILE_RECURRENCE_EMITTER_H_

#include <cstdint>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/shape.h"

namespace xla::gpu {

// Validated column-independent step DAG from WhileRecurrenceFusion. Each
// slice in the DAG is bound to a kernel argument by input_index. Argument 0
// is the initial carry. Outputs are the final carry followed by one stack
// per tape. All buffers use descending layout.
struct TritonRecurrence {
  static constexpr int64_t kColumns = 16;
  const HloInstruction& update;
  int32_t steps;
  bool reverse;
  absl::Span<const Shape> inputs;
  const absl::flat_hash_map<const HloInstruction*, int64_t>& input_index;
  absl::Span<const HloInstruction* const> tapes;
};

// Builds and verifies the TTIR and serializes an existing GPU Triton call
// backend config including its launch dimensions.
absl::StatusOr<std::string> EmitWhileRecurrence(const TritonRecurrence& plan);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_WHILE_RECURRENCE_EMITTER_H_

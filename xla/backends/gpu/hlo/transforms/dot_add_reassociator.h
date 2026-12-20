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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_DOT_ADD_REASSOCIATOR_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_DOT_ADD_REASSOCIATOR_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::gpu {

// Reassociates floating-point `kAdd` trees containing fusible `kDot` (or
// `beta == 0` cuBLASLt matmul) leaves into a right-deep accumulation chain so
// that `GemmRewriter` fuses the maximum possible number of additions into
// `beta = 1` GEMM epilogues without introducing extra `add` kernels or copies.
//
// Example:
//   add(add(dot1, dot2), grad_acc)
// Without reassociation, `GemmRewriter` fuses `dot1 + dot2` into a single
// `beta = 1` GEMM and leaves `+ grad_acc` as a separate unfused kernel.
// Reassociating to:
//   add(dot2, add(dot1, grad_acc))
// lets `GemmRewriter` fuse BOTH additions (`dot1` accumulates onto `grad_acc`,
// then `dot2` accumulates in-place onto `dot1`'s output).
//
// Similarly, balanced trees `add(add(d1, d2), add(d3, d4))` become linear
// chains `add(d4, add(d3, add(d2, d1)))` where all N-1 additions fuse.
//
// Already-optimal trees are left untouched.
class DotAddReassociator : public HloModulePass {
 public:
  DotAddReassociator() = default;

  absl::string_view name() const override { return "dot-add-reassociator"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_DOT_ADD_REASSOCIATOR_H_

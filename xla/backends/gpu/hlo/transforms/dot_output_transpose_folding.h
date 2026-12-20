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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_DOT_OUTPUT_TRANSPOSE_FOLDING_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_DOT_OUTPUT_TRANSPOSE_FOLDING_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::gpu {

// Folds a transpose that exchanges the non-contracting dimensions of a dot's
// result into the dot by swapping its operands:
//
//   transpose(f(dot(a, b)))  =>  f(dot(b, a))
//
// where `f` is a (possibly empty) chain of single-user unary elementwise
// instructions, e.g. the `convert` of a mixed precision matmul. Elementwise
// instructions commute with transposes, and `dot(b, a)` computes exactly the
// elements of `transpose(dot(a, b))`, so the rewrite does not change the
// result.
//
// The algebraic simplifier already handles the case of an empty `f`. With a
// non-empty `f` the transpose survives until fusion, where it is either
// materialized by a kernel of its own or fused into its consumer. The consumer
// then reads the result of the dot in a different order than it reads its other
// operands, which makes these reads uncoalesced.
//
// Only dots whose operands have their batch dimensions in front are rewritten:
// otherwise the swapped dot needs the batch dimensions of an operand
// rearranged, which costs a transpose of that operand. Dots whose operand or
// result layouts cuBLAS could handle before the rewrite are only rewritten if
// it can still handle them afterwards.
class DotOutputTransposeFolding : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "dot-output-transpose-folding";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_DOT_OUTPUT_TRANSPOSE_FOLDING_H_

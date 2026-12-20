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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_GEMM_CHAIN_FUSION_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_GEMM_CHAIN_FUSION_H_

#include <cstdint>
#include <optional>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {

struct GemmChainFusionOptions {
  // A dot only produces a transient if its result has more than this many
  // bytes. By default, this is the size of the L2 cache of the device, and at
  // least 32 MiB: the kernels that write a smaller result and read it back do
  // not wait for memory, so that computing it repeatedly is not faster.
  std::optional<int64_t> min_transient_bytes;
  // A dot only produces a transient if it contracts at most this many
  // elements, so that computing an element of the result again costs about as
  // much as reading it from memory.
  int64_t max_contracting_size = 256;
  // Fuse the chains that the cost model expects to be at most this much slower
  // than writing the transients to memory. Not writing them saves the memory
  // they would occupy.
  double max_slowdown = 1.0;
};

// Fuses chains of GEMMs that are connected through a large intermediate
// result, so that the intermediate result is never written to memory.
//
// A *transient* is a tensor that a dot with a small contracting dimension
// computes from much smaller operands, or that elementwise instructions
// compute from such a tensor. The scores `Q K^T` of an attention layer are the
// typical example: for 8192 queries and keys of dimension 128 they are 64
// times larger than `Q` and `K` together. Everything that the softmax and its
// derivatives compute from them is as large.
//
// A transient is not needed for itself: its *consumers* contract it again. A
// consumer is a reduction over a dimension of a transient, e.g. the maximum
// and the sum of the softmax, or a dot that contracts a dimension of it, e.g.
// `P V`, or `P^T dO` and `dS^T Q` in the backward pass.
//
// The native pipeline writes the results of the dots to memory, reads them in
// the kernels of the elementwise instructions, writes the results of these
// and reads them again in the consuming GEMMs. For a contracting dimension of
// 128, a tile of a transient is computed by the tensor cores about as fast as
// it is read from memory, and nothing has to be written.
//
// This pass therefore gives each consumer a fusion of its own that holds the
// consumer and all the transients it depends on. The Triton emitter computes
// such a fusion tile by tile: a consumer is a loop over the dimension it
// contracts, and each iteration computes a tile of the transients from the
// operands of their dots. The transients no longer have users and disappear.
//
// A transient with a user that is not a consumer has to be written to memory
// anyway. It is left alone, together with the transients it is computed from.
// The remaining chains are fused if the cost model expects that the dots which
// the consumers compute repeatedly take less time than the memory traffic they
// replace.
//
// A fusion also computes the operands of its instructions that are not worth
// a buffer of their own: the keys that are broadcast to all heads, slices of
// the keys, a mask that compares positions or segment ids. A dot of f32 values
// that are widened bf16 values multiplies the bf16 values, which the tensor
// cores do twice as fast and with the same result.
//
// The pass runs after SplitkRewriter, so that the consumers it fuses have
// their contracting dimension split already. Their fusions compute the split
// transient directly, without the transpose that a library GEMM needs to see
// the split dimension as a batch dimension.
//
// The environment variable XLA_DISABLE_GPU_GEMM_CHAIN_FUSION=1 disables the
// pass.
class GemmChainFusion : public HloModulePass {
 public:
  GemmChainFusion(const se::DeviceDescription& device_info,
                  mlir::MLIRContext* mlir_context,
                  GemmChainFusionOptions options = {})
      : device_info_(device_info),
        mlir_context_(mlir_context),
        options_(options) {}

  absl::string_view name() const override { return "gemm-chain-fusion"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  const se::DeviceDescription& device_info_;
  mlir::MLIRContext* mlir_context_;
  GemmChainFusionOptions options_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_GEMM_CHAIN_FUSION_H_

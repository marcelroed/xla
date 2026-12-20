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

#include "xla/backends/gpu/hlo/transforms/gemm_chain_fusion.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "tsl/platform/path.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/splitk_rewriter.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;

// The reducers of the tests.
constexpr absl::string_view kReducers = R"(
max {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT _ = f32[] maximum(x, y)
}

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT _ = f32[] add(x, y)
}

add_bf16 {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT _ = bf16[] add(x, y)
}
)";

// The forward pass of an attention layer with 2 batches, 2 heads, 64 queries
// and 128 keys of dimension 16. The keys and values are shared by the heads.
// The scores are masked with a causal mask.
constexpr absl::string_view kAttentionForward = R"(
ENTRY main {
  q = bf16[2,2,64,16] parameter(0)
  k = bf16[2,128,16] parameter(1)
  v = bf16[2,128,16] parameter(2)
  k_b = bf16[2,2,128,16] broadcast(k), dimensions={0,2,3}
  v_b = bf16[2,2,128,16] broadcast(v), dimensions={0,2,3}
  scores_bf16 = bf16[2,2,64,128] dot(q, k_b), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  scores = f32[2,2,64,128] convert(scores_bf16)
  k_index = s32[64,128] iota(), iota_dimension=1
  q_index = s32[64,128] iota(), iota_dimension=0
  causal = pred[64,128] compare(k_index, q_index), direction=LE
  mask = pred[2,2,64,128] broadcast(causal), dimensions={2,3}
  masked = f32[] constant(-1e+30)
  masked_b = f32[2,2,64,128] broadcast(masked), dimensions={}
  z = f32[2,2,64,128] select(mask, scores, masked_b)
  neg_inf = f32[] constant(-inf)
  row_max = f32[2,2,64] reduce(z, neg_inf), dimensions={3}, to_apply=max
  row_max_b = f32[2,2,64,128] broadcast(row_max), dimensions={0,1,2}
  shifted = f32[2,2,64,128] subtract(z, row_max_b)
  e = f32[2,2,64,128] exponential(shifted)
  zero = f32[] constant(0)
  row_sum = f32[2,2,64] reduce(e, zero), dimensions={3}, to_apply=add
  row_sum_b = f32[2,2,64,128] broadcast(row_sum), dimensions={0,1,2}
  p = f32[2,2,64,128] divide(e, row_sum_b)
  p_bf16 = bf16[2,2,64,128] convert(p)
  ROOT o = bf16[2,2,64,16] dot(p_bf16, v_b), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
})";

bool IsChainFusion(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kFusion &&
         instr->fusion_kind() == HloInstruction::FusionKind::kCustom &&
         IsGpuFusionKind(*instr, kTritonNestedGemmFusionKind);
}

std::vector<const HloFusionInstruction*> ChainFusions(const HloModule& module) {
  std::vector<const HloFusionInstruction*> fusions;
  for (const HloInstruction* instr :
       module.entry_computation()->MakeInstructionPostOrder()) {
    if (IsChainFusion(instr)) {
      fusions.push_back(Cast<HloFusionInstruction>(instr));
    }
  }
  return fusions;
}

int64_t CountOpcode(const HloComputation& computation, HloOpcode opcode) {
  return absl::c_count_if(
      computation.instructions(),
      [&](const HloInstruction* instr) { return instr->opcode() == opcode; });
}

// The number of elements of the largest array that `computation` writes to
// memory: the results of its instructions and the operands of its fusions.
int64_t LargestArrayInMemory(const HloComputation& computation) {
  int64_t largest = 0;
  for (const HloInstruction* instr : computation.instructions()) {
    if (instr->shape().IsArray()) {
      largest = std::max(largest, ShapeUtil::ElementsIn(instr->shape()));
    }
  }
  return largest;
}

xtile::BlockLevelParameters GetBlockLevelParameters(
    const HloFusionInstruction* fusion) {
  return xtile::BlockLevelParameters::FromBlockLevelFusionConfig(
      fusion->backend_config<GpuBackendConfig>()
          ->fusion_backend_config()
          .block_level_fusion_config());
}

class GemmChainFusionTest : public HloHardwareIndependentTestBase {
 protected:
  GemmChainFusionTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
    // The transients of the small shapes of these tests are neither larger
    // than the cache nor worth a kernel.
    options_.min_transient_bytes = 0;
    options_.max_slowdown = 1e6;
  }

  absl::StatusOr<bool> RunPass(HloModule* module) {
    return GemmChainFusion(device_info_, &mlir_context_, options_).Run(module);
  }

  std::unique_ptr<VerifiedHloModule> Parse(absl::string_view entry) {
    return ParseAndReturnVerifiedModule(absl::StrCat(kReducers, entry)).value();
  }

  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  mlir::MLIRContext mlir_context_;
  GemmChainFusionOptions options_;
};

TEST_F(GemmChainFusionTest, FusesEachConsumerOfTheScoresOfAttention) {
  std::unique_ptr<VerifiedHloModule> module = Parse(kAttentionForward);
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  // The maximum and the sum of the softmax and the product with the values
  // each compute the scores they need.
  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  ASSERT_EQ(fusions.size(), 3);
  const HloComputation* entry = module->entry_computation();
  EXPECT_EQ(CountOpcode(*entry, HloOpcode::kDot), 0);
  EXPECT_EQ(CountOpcode(*entry, HloOpcode::kReduce), 0);
  // Nothing of the size of the scores is written to memory: neither the
  // scores, nor the mask, nor the keys of all heads.
  EXPECT_EQ(LargestArrayInMemory(*entry), 2 * 2 * 64 * 16);

  for (const HloFusionInstruction* fusion : fusions) {
    const HloComputation* fused = fusion->fused_instructions_computation();
    // Each fusion computes the scores from the queries and the keys.
    EXPECT_GE(CountOpcode(*fused, HloOpcode::kDot), 1);
    EXPECT_EQ(CountOpcode(*fused, HloOpcode::kIota), 2);
    const xtile::BlockLevelParameters parameters =
        GetBlockLevelParameters(fusion);
    // One tile size for the dimension that the consumer contracts, and one for
    // the contracting dimension of each dot that produces the scores.
    EXPECT_EQ(parameters.sequential_tile_sizes.size(),
              CountOpcode(*fused, HloOpcode::kDot) +
                  CountOpcode(*fused, HloOpcode::kReduce));
  }
  // The root of the last fusion is the product with the values. Its result has
  // a tile for 32 queries and all 16 elements of a value.
  const HloFusionInstruction* output = fusions.back();
  EXPECT_EQ(output->fused_expression_root()->opcode(), HloOpcode::kDot);
  EXPECT_THAT(GetBlockLevelParameters(output).output_tile_sizes,
              ::testing::ElementsAre(::testing::ElementsAre(1, 1, 32, 16)));
  EXPECT_THAT(GetBlockLevelParameters(output).sequential_tile_sizes,
              ::testing::ElementsAre(64, 16));
}

TEST_F(GemmChainFusionTest, FusesConsumersThatContractTheQueries) {
  // The gradient of the values contracts the queries: p^T dO.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,2,64,16] parameter(0)
  k = bf16[2,2,128,16] parameter(1)
  d_o = bf16[2,2,64,16] parameter(2)
  scores = bf16[2,2,64,128] dot(q, k), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  p = bf16[2,2,64,128] exponential(scores)
  ROOT d_v = bf16[2,2,128,16] dot(p, d_o), lhs_batch_dims={0,1}, lhs_contracting_dims={2}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  ASSERT_EQ(fusions.size(), 1);
  EXPECT_EQ(module->entry_computation()->root_instruction(), fusions[0]);
  // The tiles of the result cover 32 keys, the loop walks over the 64 queries
  // in one step.
  EXPECT_THAT(GetBlockLevelParameters(fusions[0]).output_tile_sizes,
              ::testing::ElementsAre(::testing::ElementsAre(1, 1, 32, 16)));
  EXPECT_THAT(GetBlockLevelParameters(fusions[0]).sequential_tile_sizes,
              ::testing::ElementsAre(64, 16));
}

TEST_F(GemmChainFusionTest, PutsTheTransientOnTheLeftOfTheConsumer) {
  // The weights are the rhs of the product with the values. The fusion
  // multiplies them from the left, like the dot that produces the scores, and
  // transposes the tile of the result.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,2,64,16] parameter(0)
  k = bf16[2,2,128,16] parameter(1)
  v = bf16[2,2,16,128] parameter(2)
  scores = bf16[2,2,64,128] dot(q, k), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  p = bf16[2,2,64,128] exponential(scores)
  ROOT o = bf16[2,2,16,64] dot(v, p), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  ASSERT_EQ(fusions.size(), 1);
  const HloInstruction* root = fusions[0]->fused_expression_root();
  ASSERT_EQ(root->opcode(), HloOpcode::kTranspose);
  EXPECT_THAT(root->dimensions(), ::testing::ElementsAre(0, 1, 3, 2));
  const HloInstruction* dot = root->operand(0);
  ASSERT_EQ(dot->opcode(), HloOpcode::kDot);
  EXPECT_EQ(dot->operand(0)->opcode(), HloOpcode::kExp);
  EXPECT_EQ(dot->operand(1)->opcode(), HloOpcode::kParameter);
  EXPECT_THAT(dot->shape().dimensions(), ::testing::ElementsAre(2, 2, 64, 16));
  // The tiles of the result cover all 16 elements of a value and 32 queries.
  EXPECT_THAT(GetBlockLevelParameters(fusions[0]).output_tile_sizes,
              ::testing::ElementsAre(::testing::ElementsAre(1, 1, 16, 32)));
  EXPECT_THAT(GetBlockLevelParameters(fusions[0]).sequential_tile_sizes,
              ::testing::ElementsAre(64, 16));
}

TEST_F(GemmChainFusionTest, FusesConsumerWithSplitContractingDimension) {
  // SplitkRewriter splits the keys of a consumer into four parts that are
  // batch dimensions of the dot. A library GEMM needs the weights transposed
  // for that. The fusion computes the weights in the layout it needs.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,2,64,16] parameter(0)
  k = bf16[2,2,128,16] parameter(1)
  v = bf16[2,2,128,16] parameter(2)
  scores = bf16[2,2,64,128] dot(q, k), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  p = bf16[2,2,64,128] exponential(scores)
  p_split = bf16[2,2,64,4,32] reshape(p)
  v_split = bf16[2,2,4,32,16] reshape(v)
  o_split = bf16[2,2,4,64,16] dot(p_split, v_split), lhs_batch_dims={0,1,3}, lhs_contracting_dims={4}, rhs_batch_dims={0,1,2}, rhs_contracting_dims={3}
  zero = bf16[] constant(0)
  ROOT o = bf16[2,2,64,16] reduce(o_split, zero), dimensions={2}, to_apply=add_bf16
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  ASSERT_EQ(fusions.size(), 1);
  const HloComputation* fused = fusions[0]->fused_instructions_computation();
  EXPECT_EQ(CountOpcode(*fused, HloOpcode::kDot), 2);
  EXPECT_EQ(CountOpcode(*fused, HloOpcode::kReshape), 2);
  EXPECT_EQ(CountOpcode(*module->entry_computation(), HloOpcode::kReshape), 0);
  EXPECT_EQ(CountOpcode(*module->entry_computation(), HloOpcode::kTranspose),
            0);
  EXPECT_THAT(GetBlockLevelParameters(fusions[0]).output_tile_sizes,
              ::testing::ElementsAre(::testing::ElementsAre(1, 1, 1, 32, 16)));
}

TEST_F(GemmChainFusionTest, MultipliesWidenedBf16ValuesAsBf16) {
  // Both operands of the f32 dots hold bf16 values. The fusion reads the bf16
  // values and lets the tensor cores multiply them, which is twice as fast
  // and has the same result.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,2,64,16] parameter(0)
  k = bf16[2,128,16] parameter(1)
  v = bf16[2,2,128,16] parameter(2)
  q_f32 = f32[2,2,64,16] convert(q)
  k_f32 = f32[2,128,16] convert(k)
  k_b = f32[2,2,128,16] broadcast(k_f32), dimensions={0,2,3}
  v_f32 = f32[2,2,128,16] convert(v)
  scores = f32[2,2,64,128] dot(q_f32, k_b), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  p = f32[2,2,64,128] exponential(scores)
  p_bf16 = bf16[2,2,64,128] convert(p)
  p_rounded = f32[2,2,64,128] convert(p_bf16)
  ROOT o = f32[2,2,64,16] dot(p_rounded, v_f32), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  ASSERT_EQ(fusions.size(), 1);
  EXPECT_THAT(fusions[0]->operands(),
              ::testing::UnorderedElementsAre(
                  module->entry_computation()->parameter_instruction(0),
                  module->entry_computation()->parameter_instruction(1),
                  module->entry_computation()->parameter_instruction(2)));
  int64_t num_dots = 0;
  for (const HloInstruction* instr : fusions[0]->fused_instructions()) {
    if (instr->opcode() == HloOpcode::kDot) {
      ++num_dots;
      EXPECT_EQ(instr->shape().element_type(), F32);
      EXPECT_EQ(instr->operand(0)->shape().element_type(), BF16);
      EXPECT_EQ(instr->operand(1)->shape().element_type(), BF16);
    }
  }
  EXPECT_EQ(num_dots, 2);
}

TEST_F(GemmChainFusionTest, KeepsF32DotIfOneOperandIsNotBf16) {
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = f32[2,2,64,16] parameter(0)
  k = bf16[2,2,128,16] parameter(1)
  v = f32[2,2,128,16] parameter(2)
  k_f32 = f32[2,2,128,16] convert(k)
  scores = f32[2,2,64,128] dot(q, k_f32), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  p = f32[2,2,64,128] exponential(scores)
  ROOT o = f32[2,2,64,16] dot(p, v), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));

  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  ASSERT_EQ(fusions.size(), 1);
  for (const HloInstruction* instr : fusions[0]->fused_instructions()) {
    if (instr->opcode() == HloOpcode::kDot) {
      EXPECT_EQ(instr->operand(0)->shape().element_type(), F32);
      EXPECT_EQ(instr->operand(1)->shape().element_type(), F32);
    }
  }
}

TEST_F(GemmChainFusionTest, KeepsChainWithTransientThatIsNeededInMemory) {
  // The weights are a result of the computation, so they are written to
  // memory, and the scores are read by the kernel that computes them.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,2,64,16] parameter(0)
  k = bf16[2,2,128,16] parameter(1)
  v = bf16[2,2,128,16] parameter(2)
  scores = bf16[2,2,64,128] dot(q, k), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  p = bf16[2,2,64,128] exponential(scores)
  o = bf16[2,2,64,16] dot(p, v), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  ROOT result = (bf16[2,2,64,16], bf16[2,2,64,128]) tuple(o, p)
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmChainFusionTest, FusesTheTransientsBehindOneThatIsNeededInMemory) {
  // The scores are written to memory, but what the second dot computes from
  // them and other small operands is still not needed there.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,2,64,16] parameter(0)
  k = bf16[2,2,128,16] parameter(1)
  v = bf16[2,2,128,16] parameter(2)
  d_o = bf16[2,2,64,16] parameter(3)
  scores = bf16[2,2,64,128] dot(q, k), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  d_p = bf16[2,2,64,128] dot(d_o, v), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  d_s = bf16[2,2,64,128] multiply(d_p, d_p)
  d_q = bf16[2,2,64,16] dot(d_s, k), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  ROOT result = (bf16[2,2,64,16], bf16[2,2,64,128]) tuple(d_q, scores)
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  ASSERT_EQ(ChainFusions(*module).size(), 1);
  EXPECT_EQ(CountOpcode(*module->entry_computation(), HloOpcode::kDot), 1);
}

TEST_F(GemmChainFusionTest, KeepsDotWithLongContractingDimension) {
  // Computing an element of the scores again takes 512 multiplications. That
  // is slower than reading it from memory.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,4096,512] parameter(0)
  k = bf16[2,4096,512] parameter(1)
  v = bf16[2,4096,16] parameter(2)
  scores = bf16[2,4096,4096] dot(q, k), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={2}
  p = bf16[2,4096,4096] exponential(scores)
  ROOT o = bf16[2,4096,16] dot(p, v), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(false));

  // With keys of dimension 128 the same layer is fused.
  module = Parse(R"(
ENTRY main {
  q = bf16[2,4096,128] parameter(0)
  k = bf16[2,4096,128] parameter(1)
  v = bf16[2,4096,16] parameter(2)
  scores = bf16[2,4096,4096] dot(q, k), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={2}
  p = bf16[2,4096,4096] exponential(scores)
  ROOT o = bf16[2,4096,16] dot(p, v), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmChainFusionTest, KeepsDotWhoseResultIsNotLargerThanItsOperands) {
  // A batch of products of square matrices: the operands that a consumer would
  // read instead of the result are twice as large.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  a = bf16[64,32,32] parameter(0)
  b = bf16[64,32,32] parameter(1)
  c = bf16[64,32,32] parameter(2)
  ab = bf16[64,32,32] dot(a, b), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
  e = bf16[64,32,32] exponential(ab)
  ROOT abc = bf16[64,32,32] dot(e, c), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmChainFusionTest, KeepsTransientsThatFitInTheCache) {
  // By default, a transient has to be larger than the L2 cache.
  options_.min_transient_bytes = std::nullopt;
  std::unique_ptr<VerifiedHloModule> module = Parse(kAttentionForward);
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmChainFusionTest, KeepsChainThatIsFasterInMemory) {
  // The kernels of this small layer take longer to launch than to run. Three
  // fused kernels are not faster than the five kernels they would replace.
  options_.max_slowdown = 1.0;
  std::unique_ptr<VerifiedHloModule> module = Parse(kAttentionForward);
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmChainFusionTest, DoesNotFuseDotThatProducesATransientFromOne) {
  // The second dot computes a transient from the scores. It would have to
  // compute a tile of the scores for each of its own tiles, so the scores are
  // written to memory. The transient of the second dot is still fused.
  std::unique_ptr<VerifiedHloModule> module = Parse(R"(
ENTRY main {
  q = bf16[2,2,512,16] parameter(0)
  k = bf16[2,2,128,16] parameter(1)
  w = bf16[2,2,128,512] parameter(2)
  v = bf16[2,2,512,16] parameter(3)
  scores = bf16[2,2,512,128] dot(q, k), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  wide = bf16[2,2,512,512] dot(scores, w), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  e = bf16[2,2,512,512] exponential(wide)
  ROOT o = bf16[2,2,512,16] dot(e, v), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
})");
  EXPECT_THAT(RunPass(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  ASSERT_EQ(fusions.size(), 1);
  EXPECT_EQ(CountOpcode(*fusions[0]->fused_instructions_computation(),
                        HloOpcode::kDot),
            2);
  HloComputation* entry = module->entry_computation();
  ASSERT_EQ(CountOpcode(*entry, HloOpcode::kDot), 1);
  EXPECT_THAT(fusions[0]->operands(),
              ::testing::Contains(entry->GetInstructionWithName("scores")));
}

// The chunked attention of ttt-v0 d512 in the backward pass of the outer loop,
// as it reaches the pass in the pipeline: 256 queries, 7424 keys of dimension
// 128, 4 heads that share the keys, with the mask of the segment ids.
class GemmChainFusionTttTest : public HloHardwareIndependentTestBase {
 protected:
  GemmChainFusionTttTest() { RegisterSymbolicExprStorage(&mlir_context_); }

  std::unique_ptr<VerifiedHloModule> Load(absl::string_view name) {
    std::string hlo;
    CHECK_OK(tsl::ReadFileToString(
        tsl::Env::Default(),
        tsl::io::JoinPath(tsl::testing::XlaSrcRoot(), "backends", "gpu", "hlo",
                          "transforms", "testdata", name),
        &hlo));
    return ParseAndReturnVerifiedModule(hlo).value();
  }

  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  mlir::MLIRContext mlir_context_;
};

TEST_F(GemmChainFusionTttTest, FusesChunkedAttentionOfTheBackwardPass) {
  std::unique_ptr<VerifiedHloModule> module =
      Load("gemm_chain_fusion_ttt_chunk_backward.hlo");
  const HloComputation* entry = module->entry_computation();
  // Six tensors of 122 MB each per GEMM result and elementwise kernel.
  EXPECT_EQ(LargestArrayInMemory(*entry), 4 * 4 * 256 * 7424);

  EXPECT_THAT(SplitkRewriter(device_info_).Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(GemmChainFusion(device_info_, &mlir_context_).Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  // Four reductions and four dots contract the logits and the tensors that
  // are computed from them.
  const std::vector<const HloFusionInstruction*> fusions =
      ChainFusions(*module);
  EXPECT_EQ(fusions.size(), 8);
  // The largest tensors that are left are the results with one element per
  // key: 4 x 4 x 7424 x 128.
  EXPECT_EQ(LargestArrayInMemory(*entry), 4 * 4 * 7424 * 128);
  // No transpose is left over from the split of the keys.
  EXPECT_EQ(CountOpcode(*entry, HloOpcode::kTranspose), 0);
  for (const HloFusionInstruction* fusion : fusions) {
    for (const HloInstruction* operand : fusion->operands()) {
      EXPECT_LT(ShapeUtil::ElementsIn(operand->shape()), 4 * 4 * 256 * 7424)
          << operand->ToString();
    }
  }
}

TEST_F(GemmChainFusionTttTest, FusesPrefixAttentionOfTheBackwardPass) {
  std::unique_ptr<VerifiedHloModule> module =
      Load("gemm_chain_fusion_ttt_prefix_backward.hlo");
  const HloComputation* entry = module->entry_computation();
  // 2.15 GB per GEMM result and elementwise kernel.
  EXPECT_EQ(LargestArrayInMemory(*entry), int64_t{4} * 4 * 8192 * 8192);

  EXPECT_OK(SplitkRewriter(device_info_).Run(module.get()));
  EXPECT_THAT(GemmChainFusion(device_info_, &mlir_context_).Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());

  // The maximum and the sum of the softmax, the sum of its derivative, and
  // the dots for the output and for the gradients of Q, K and V.
  EXPECT_EQ(ChainFusions(*module).size(), 7);
  // Nothing with an element per query and key is left.
  EXPECT_LT(LargestArrayInMemory(*entry), 8192 * 8192);
}

}  // namespace
}  // namespace gpu
}  // namespace xla

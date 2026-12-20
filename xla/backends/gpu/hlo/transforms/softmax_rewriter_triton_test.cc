/* Copyright 2023 The OpenXLA Authors.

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
#include "xla/backends/gpu/hlo/transforms/softmax_rewriter_triton.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/pattern_matcher.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::HasSubstr;

bool HasBlockLevelFusionConfig(const HloInstruction* fusion) {
  return HloPredicateIsOp<HloOpcode::kFusion>(fusion) &&
         fusion->has_backend_config() &&
         fusion->backend_config<GpuBackendConfig>().ok() &&
         fusion->backend_config<GpuBackendConfig>()
             ->fusion_backend_config()
             .has_block_level_fusion_config();
}

// Tests the normalization diamonds, which the rewriter matches first. The row
// reduction regions that generalize them have their own tests below.
class SoftmaxRewriterTritonTest : public HloHardwareIndependentTestBase {
 protected:
  SoftmaxRewriterTritonTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
    fusion_rewriter_.set_fuse_row_reduction_regions(false);
  }
  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  mlir::MLIRContext mlir_context_;
  GpuAliasInfo alias_info_{device_info_};
  SoftmaxRewriterTriton fusion_rewriter_{
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/false};
};

TEST_F(SoftmaxRewriterTritonTest, CanFuseSingleNormalizationF32) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  VLOG(2) << module->ToString();

  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseSingleNormalizationWithNonF32DataType) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f16[] parameter(0)
  arg_1 = f16[] parameter(1)
  ROOT maximum = f16[] maximum(arg_0, arg_1)
}
add_computation {
  arg_0 = f16[] parameter(0)
  arg_1 = f16[] parameter(1)
  ROOT add = f16[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f16[127,125]{1,0} parameter(0)
  constant_neg_inf = f16[] constant(-inf)
  reduce = f16[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f16[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f16[127,125]{1,0} subtract(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseSingleNormalizationDiamond) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       DoesNotFuseDiamondInvolvingUnsupportedTritonInstruction) {
  const std::string hlo_string = R"(
HloModule softmax
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_zero = f32[] constant(0)
  reduce = f32[127]{0} reduce(param_0, constant_zero), dimensions={1}, to_apply=add_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT complex = c64[127,125]{1,0} complex(param_0, broadcast)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* complex =
      module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsTritonSupportedInstruction(
      *complex, device_info_.gpu_compute_capability()));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, DoesNotFuseDiamondWithParameterOnlyReducer) {
  // Regression test for #50830: the `(a, b) -> b` combiner of a "take last"
  // reduction has no neutral value, so padded lanes would be returned instead
  // of the last element. The diamond must not be fused.
  const std::string hlo_string = R"(
HloModule take_last_reducer
pick {
  arg_0 = f32[] parameter(0)
  ROOT arg_1 = f32[] parameter(1)
}
ENTRY main {
  param_0 = f32[128,256]{1,0} parameter(0)
  constant_0 = f32[] constant(0)
  reduce = f32[128]{0} reduce(param_0, constant_0), dimensions={1}, to_apply=pick
  broadcast = f32[128,256]{1,0} broadcast(reduce), dimensions={0}
  ROOT multiply = f32[128,256]{1,0} multiply(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* reduce =
      module->entry_computation()->GetInstructionWithName("reduce");
  ASSERT_NE(reduce, nullptr);
  EXPECT_FALSE(IsTritonSupportedInstruction(
      *reduce, device_info_.gpu_compute_capability()));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       DoesNotFuseInstructionsUnsupportedByTritonIntoDiamonds) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
  ROOT complex = c64[127,125]{1,0} complex(subtract, subtract)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  const HloInstruction* complex =
      module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsTritonSupportedInstruction(
      *complex, device_info_.gpu_compute_capability()));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Complex(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig),
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig))));
}

TEST_F(SoftmaxRewriterTritonTest, CanNotFuseSoftmaxDiamondWithWrongLayout) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{0,1} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseSoftmaxDiamondWithMajorReduceDimension) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[125]{0} reduce(param_0, constant_neg_inf), dimensions={0}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={1}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithWrongBroadcastDimension) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[125,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[125]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[125,125]{1,0} broadcast(reduce), dimensions={1}
  ROOT subtract = f32[125,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithExtraBroadcastUsage) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
  ROOT multiply = f32[127,125]{1,0} multiply(broadcast, subtract)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       DoesNotFuseReductionOnNonMinorAxisWithWrongBroadcastDimension) {
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,16,16]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8,16]{1,0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,16,16]{2,1,0} broadcast(reduce), dimensions={0,1}
  ROOT subtract = f32[8,16,16]{2,1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, DoesNotFuseReductionOnMultipleReductionAxes) {
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,16,16]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8]{0} reduce(param_0, constant_neg_inf), dimensions={2,1}, to_apply=max_computation
  broadcast = f32[8,16,16]{2,1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8,16,16]{2,1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseDiamondWithUnaryElementwisePrefix) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  abs = f32[127,125]{1,0} abs(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(abs, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseDiamondWithMultipleBroadcastDimensions) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[1,3,125,125]{3,2,1,0} parameter(0)
  bitcast = f32[3,125,125]{2,1,0} bitcast(f32[1,3,125,125]{3,2,1,0} param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[3,125]{1,0} reduce(f32[3,125,125]{2,1,0} bitcast, f32[] constant_neg_inf), dimensions={2}, to_apply=max_computation
  broadcast = f32[1,3,125,125]{3,2,1,0} broadcast(f32[3,125]{1,0} reduce), dimensions={1,2}
  ROOT subtract = f32[1,3,125,125]{3,2,1,0} subtract(f32[1,3,125,125]{3,2,1,0} param_0, f32[1,3,125,125]{3,2,1,0} broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithParameterReducerIdentity) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  identity = f32[] parameter(1)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, identity), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithTritonIncompatibleReducer) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  c = c64[] complex(arg_0, arg_1)
  r = f32[] real(c)
  ROOT maximum = f32[] maximum(r, arg_1)
}

ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseSoftmaxDiamondWithLastDimensionBitcastAfterReduce) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[3,127,125]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[3,127]{1,0} reduce(param_0, constant_neg_inf), dimensions={2}, to_apply=max_computation
  bitcasted_reduce = f32[381]{0} bitcast(reduce)
  broadcast = f32[381,125]{1,0} broadcast(bitcasted_reduce), dimensions={0}
  bitcasted_broadcast = f32[3,127,125]{2,1,0} bitcast(broadcast)
  ROOT subtract = f32[3,127,125]{2,1,0} subtract(param_0, bitcasted_broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool fused, fusion_rewriter_.Run(module.get()));
  EXPECT_TRUE(fused);
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseSoftmaxDiamondWithTransposeBitcast) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[1,127,125]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  // Physical: [1,127,125]
  bitcasted_param_0 = f32[127,1,125]{2,0,1} bitcast(param_0)
  // Physical: [1,127]
  reduce = f32[127,1]{0,1} reduce(bitcasted_param_0, constant_neg_inf), dimensions={2}, to_apply=max_computation
  broadcast = f32[127,1,125]{2,0,1} broadcast(reduce), dimensions={0,1}
  bitcasted_broadcast = f32[1,127,125]{2,1,0} bitcast(broadcast)
  ROOT subtract = f32[1,127,125]{2,1,0} subtract(param_0, bitcasted_broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanNotFuseSoftmaxDiamondWithNonFusibleBitcastBetweenReduceAndProducer) {
  const std::string hlo_string = R"(
HloModule softmax

max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[1,127,5,25]{3,2,1,0} parameter(0)
  bitcast_0 = f32[127,125] bitcast(param_0)
  bitcast_1 = f32[127,125] bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(bitcast_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(bitcast_1, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseSoftmaxDiamondWithBitcastsOnEachUse) {
  const std::string hlo_string = R"(
HloModule softmax

max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  bitcast_0 = f32[127,125]{1,0} bitcast(param_0)
  bitcast_1 = f32[127,125]{1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(bitcast_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(bitcast_1, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest, RewriterBailsOutOnPreAmpereCudaGpu) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = bf16[127,125]{1,0} parameter(0)
  param_0_f32 = f32[127,125]{1,0} convert(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0_f32, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0_f32, broadcast)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_THAT(
      SoftmaxRewriterTriton(
          TestGpuDeviceInfo::RTXA6000DeviceInfo(
              se::CudaComputeCapability{se::CudaComputeCapability::kVolta, 0}),
          HloCostAnalysis::DefaultShapeSize, &alias_info_, &mlir_context_,
          /*only_fuse_if_profitable=*/false)
          .Run(module.get()),
      absl_testing::StatusIs(
          tsl::error::FAILED_PRECONDITION,
          ::testing::HasSubstr("Triton support is only enabled for Ampere GPUs "
                               "(compute capability 8.0) and up, but got")));
}

TEST_F(SoftmaxRewriterTritonTest, RewriterSucceedsOnNonCudaGpu) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = bf16[127,125]{1,0} parameter(0)
  param_0_f32 = f32[127,125]{1,0} convert(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0_f32, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0_f32, broadcast)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  EXPECT_TRUE(SoftmaxRewriterTriton(TestGpuDeviceInfo::AMDMI210DeviceInfo(),
                                    HloCostAnalysis::DefaultShapeSize,
                                    &alias_info_, &mlir_context_,
                                    /*only_fuse_if_profitable=*/false)
                  .Run(module.get())
                  .ok());
}

TEST_F(
    SoftmaxRewriterTritonTest,
    CanFuseIntermediateBinaryElementwiseWithinDiamondWhenBothOperandsAreTheSame) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule fusible_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  multiply =  f32[127]{0} multiply(reduce, reduce)
  broadcast = f32[127,125]{1,0} broadcast(multiply), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    DoesNotFuseIntermediateBinaryElementwiseWithBothSplatOperandsIntoDiamond) {
  const std::string hlo_string = R"(
HloModule nonfusible_splat
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  constant_0 = f32[] constant(0.333333343)
  splat_0 = f32[127,125]{1,0} broadcast(constant_0), dimensions={}
  constant_1 = f32[] constant(0.66666)
  splat_1 = f32[127,125]{1,0} broadcast(constant_1), dimensions={}
  param_0 = f32[127,125]{1,0} parameter(0)
  multiply_splats = f32[127,125]{1,0} multiply(splat_0, splat_1)
  multiply_splat_param = f32[127,125]{1,0} multiply(multiply_splats, param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(multiply_splat_param, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    DoesNotFuseIntermediateBinaryElementwiseWithSameSplatOperandsIntoDiamond) {
  const std::string hlo_string = R"(
HloModule nonfusible_splat_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  constant_0 = f32[] constant(0.333333343)
  splat = f32[127,125]{1,0} broadcast(constant_0), dimensions={}
  param_0 = f32[127,125]{1,0} parameter(0)
  multiply = f32[127,125]{1,0} multiply(splat, splat)
  add = f32[127,125]{1,0} add(param_0, multiply)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(add, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  SoftmaxRewriterTriton fusion_rewriter(
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/false);
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseRMSNormDiamond) {
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add.1 = f32[] add(arg_0, arg_1)
}
ENTRY main.30 {
  param_0 = f32[10,10,10,128]{3,2,1,0} parameter(0)
  multiply_param = f32[10,10,10,128]{3,2,1,0} multiply(param_0, param_0)
  constant_0 = f32[] constant(0)
  reduce = f32[10,10,10]{2,1,0} reduce(multiply_param, constant_0), dimensions={3}, to_apply=add_computation
  constant_1 = f32[] constant(0.333333343)
  splat = f32[10,10,10]{2,1,0} broadcast(constant_1), dimensions={}
  multiply_splat = f32[10,10,10]{2,1,0} multiply(reduce, splat)
  epsilon = f32[] constant(1e-06)
  splat_epsilon = f32[10,10,10]{2,1,0} broadcast(epsilon), dimensions={}
  add = f32[10,10,10]{2,1,0} add(multiply_splat, splat_epsilon)
  rsqrt = f32[10,10,10]{2,1,0} rsqrt(add)
  broadcast = f32[10,10,10,128]{3,2,1,0} broadcast(rsqrt), dimensions={0,1,2}
  ROOT multiply = f32[10,10,10,128]{3,2,1,0} multiply(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    CanFuseBinaryElementwiseWhereTheFirstOperandIsASplatConstantWithinDiamond) {
  const std::string hlo_string = R"(
HloModule fusible_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  constant = f32[] constant(0.333333343)
  broadcast_splat = f32[127]{0} broadcast(constant), dimensions={}
  multiply = f32[127]{0} multiply(broadcast_splat, reduce)
  broadcast = f32[127,125]{1,0} broadcast(multiply), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseBinaryElementwiseOperationWhereOneOperandIsASharedSplatProducer) {
  const std::string hlo_string = R"(
HloModule nonfusible_diamond
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT max = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_2 = f32[] constant(0.333333343)
  broadcast_splat = f32[127,125]{1,0} broadcast(constant_2), dimensions={}
  param_1 = f32[127,125]{1,0} parameter(1)
  multiply_splat = f32[127,125]{1,0} multiply(broadcast_splat, param_1)
  multiply = f32[127,125]{1,0} multiply(param_0, broadcast_splat)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(multiply, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  VLOG(2) << module->ToString();
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    DoesNotFuseBinaryElementwiseOperationWhereFirstOperandIsASplatAndSecondOperandIsASharedSplatProducer) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule nonfusible_diamond
add_computation {
  arg_0.1 = f32[] parameter(0)
  arg_1.1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0.1, arg_1.1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_2 = f32[] constant(0.333333343)
  broadcast_splat_shared = f32[127,125]{1,0} broadcast(constant_2), dimensions={}
  param_1 = f32[127,125]{1,0} parameter(1)
  multiply_splat_shared = f32[127,125]{1,0} multiply(broadcast_splat_shared, param_1)
  constant_3 = f32[] constant(0.5)
  broadcast_splat = f32[127,125]{1,0} broadcast(constant_3), dimensions={}
  multiply_splat = f32[127,125]{1,0} multiply(broadcast_splat, broadcast_splat_shared)
  multiply = f32[127,125]{1,0} multiply(param_0, multiply_splat)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(multiply, constant_neg_inf), dimensions={1}, to_apply=add_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, FusionDecisionIsCapturedExplicitly) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  identity_f8 = f8e5m2[] parameter(1)
  identity = f32[] convert(identity_f8)
  reduce = f32[127]{0} reduce(param_0, identity), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  SoftmaxRewriterTriton softmax_rewriter_triton(
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/false);
  int unmatched = 0, matched = 0;
  for (HloInstruction* instruction :
       module->entry_computation()->MakeInstructionPostOrder()) {
    DiamondMatchingDecision decision =
        softmax_rewriter_triton.MatchesTritonCompatibleClosedReductionDiamond(
            instruction);
    if (std::holds_alternative<FusionDecision>(decision)) {
      std::string actual_decision =
          std::get<FusionDecision>(decision).Explain();
      EXPECT_THAT(
          actual_decision,
          AnyOf(
              HasSubstr("Root is not elementwise binary"),
              HasSubstr("identity is not a constant or a supported convert")));
      unmatched++;
    } else {
      matched++;
    }
  }
  EXPECT_EQ(unmatched, 6);
  EXPECT_EQ(matched, 0);
}

TEST_F(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithBroadcastAlongReductionDimAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[32]{0} parameter(0)
  p1 = f32[32,16]{1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[32]{0} reduce(p1, c), dimensions={1}, to_apply=add_computation
  b0 = f32[32,16]{1,0} broadcast(r0), dimensions={0}
  b1 = f32[32,16]{1,0} broadcast(p0), dimensions={0}
  add0 = f32[32,16]{1,0} add(b1, p1)
  ROOT add1 = f32[32,16]{1,0} add(add0, b0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithBroadcastAlongBatchDimAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[16]{0} parameter(0)
  p1 = f32[32,16]{1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[32]{0} reduce(p1, c), dimensions={1}, to_apply=add_computation
  b0 = f32[32,16]{1,0} broadcast(r0), dimensions={0}
  b1 = f32[32,16]{1,0} broadcast(p0), dimensions={1}
  add0 = f32[32,16]{1,0} add(b1, p1)
  ROOT add1 = f32[32,16]{1,0} add(add0, b0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithMultiDimTensorBroadcastAlongBatchDimAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[32,16]{1,0} parameter(0)
  p1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[64,32]{1,0} reduce(p1, c), dimensions={2}, to_apply=add_computation
  b0 = f32[64,32,16]{2,1,0} broadcast(r0), dimensions={0,1}
  b1 = f32[64,32,16]{2,1,0} broadcast(p0), dimensions={1,2}
  add0 = f32[64,32,16]{2,1,0} add(b1, p1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add0, b0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithZeroDimTensorBroadcastAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  parameter_0 = f32[] parameter(0)
  parameter_1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  reduce_0 = f32[64,32]{1,0} reduce(parameter_1, c), dimensions={2}, to_apply=add_computation
  broadcast_0 = f32[64,32,16]{2,1,0} broadcast(reduce_0), dimensions={0,1}
  broadcast_1 = f32[64,32,16]{2,1,0} broadcast(parameter_0), dimensions={}
  add_0 = f32[64,32,16]{2,1,0} add(broadcast_1, parameter_1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add_0, broadcast_0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpIsBroadcastOf1DParameterAlongNonReductionDimensions) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  parameter_0 = f32[16] parameter(0)
  parameter_1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  reduce_0 = f32[64,32]{1,0} reduce(parameter_1, c), dimensions={2}, to_apply=add_computation
  broadcast_0 = f32[64,32,16]{2,1,0} broadcast(reduce_0), dimensions={0,1}
  broadcast_1 = f32[64,32,16]{2,1,0} broadcast(parameter_0), dimensions={2}
  add_0 = f32[64,32,16]{2,1,0} add(broadcast_1, parameter_1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add_0, broadcast_0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_F(SoftmaxRewriterTritonTest,
       FusesBinaryElementwiseIfIntermediateDiamondOpIsBroadcastOfParameter) {
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  parameter_0 = f32[64] parameter(0)
  parameter_1 = f32[64,32,16]{2,1,0} parameter(1)
  c = f32[] constant(0)

  reduce_0 = f32[64,32]{1,0} reduce(parameter_1, c), dimensions={2}, to_apply=add_computation
  broadcast_0 = f32[64,32,16]{2,1,0} broadcast(reduce_0), dimensions={0,1}
  broadcast_1 = f32[64,32,16]{2,1,0} broadcast(parameter_0), dimensions={0}
  add_0 = f32[64,32,16]{2,1,0} add(broadcast_1, parameter_1)
  ROOT add1 = f32[64,32,16]{2,1,0} add(add_0, broadcast_0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

TEST_F(
    SoftmaxRewriterTritonTest,
    FusesBinaryElementwiseIfIntermediateDiamondOpWithMultipleDimensionsAsParameter) {  // NOLINT(whitespace/line_length)
  const std::string hlo_string = R"(
HloModule h1

add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[32,16]{1,0} parameter(0)
  p1 = f32[128,64,32,16]{3,2,1,0} parameter(1)
  c = f32[] constant(0)

  r0 = f32[128,64,32]{2,1,0} reduce(p1, c), dimensions={3}, to_apply=add_computation
  b0 = f32[128,64,32,16]{3,2,1,0} broadcast(r0), dimensions={0,1,2}
  b1 = f32[128,64,32,16]{3,2,1,0} broadcast(p0), dimensions={2,3}
  add0 = f32[128,64,32,16]{3,2,1,0} add(b1, p1)
  ROOT add1 = f32[128,64,32,16]{3,2,1,0} add(add0, b0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
}

// Triton has a requirement that any tile in the program should not have more
// than 1048576 elements.
TEST_F(SoftmaxRewriterTritonTest, DoesNotFuseIfResultingFusionCannotBeTiled) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,2097152] parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,2097152] broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8,2097152] subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, DoesNotFuseNormalizationWithVeryLongRows) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,262144] parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,262144] broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8,262144] subtract(param_0, broadcast)
})";

  {
    // Verify that SoftmaxRewriterTriton without Cost Model will not fuse the
    // normalization diamond, because the row size is too large to fit in
    // registers.
    SoftmaxRewriterTriton fusion_rewriter_without_cost_model{
        device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
        &mlir_context_,
        /*only_fuse_if_profitable=*/false};

    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    EXPECT_THAT(fusion_rewriter_without_cost_model.Run(module.get()),
                IsOkAndHolds(false));
  }

  {
    // SoftmaxRewriterTriton with Cost Model will discard the normalization
    // diamond, because row size is too large.
    SoftmaxRewriterTriton fusion_rewriter_with_cost_model{
        device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
        &mlir_context_,
        /*only_fuse_if_profitable=*/true};

    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    EXPECT_THAT(fusion_rewriter_with_cost_model.Run(module.get()),
                IsOkAndHolds(false));
  }
}

TEST_F(SoftmaxRewriterTritonTest, CostModelCountsKernelLaunches) {
  // The two kernels of the unfused diamond are estimated to run faster than
  // the fused one, but not by the cost of the extra launch.
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = bf16[4,4608]{1,0} parameter(0)
  square = bf16[4,4608]{1,0} multiply(param_0, param_0)
  square_f32 = f32[4,4608]{1,0} convert(square)
  constant_0 = f32[] constant(0)
  reduce = f32[4]{0} reduce(square_f32, constant_0), dimensions={1}, to_apply=add_computation
  constant_1 = f32[] constant(0.000217013891)
  splat = f32[4]{0} broadcast(constant_1), dimensions={}
  mean = f32[4]{0} multiply(reduce, splat)
  mean_bf16 = bf16[4]{0} convert(mean)
  epsilon = bf16[] constant(9.984e-07)
  splat_epsilon = bf16[4]{0} broadcast(epsilon), dimensions={}
  add = bf16[4]{0} add(mean_bf16, splat_epsilon)
  rsqrt = bf16[4]{0} rsqrt(add)
  broadcast = bf16[4,4608]{1,0} broadcast(rsqrt), dimensions={0}
  ROOT multiply = bf16[4,4608]{1,0} multiply(param_0, broadcast)
})";
  SoftmaxRewriterTriton fusion_rewriter_with_cost_model{
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/true};
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_with_cost_model.Run(module.get()),
              IsOkAndHolds(true));
}

TEST_F(SoftmaxRewriterTritonTest, DoesNotCrashOnScalarBroadcast) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  param_1 = f32[] parameter(1)
  broadcast_from_scalar = f32[127] broadcast(param_1), dimensions={}
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  add = f32[127]{0} add(broadcast_from_scalar, reduce)
  broadcast = f32[127,125]{1,0} broadcast(add), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())
                             .WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseWithParallelTilingSearch) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test_pool", 4);
  // Same contexts as GpuCompiler pools. They are single-threaded, so the cost
  // model must give each candidate its own context.
  MlirContextPool mlir_context_pool(CreateMlirContext, /*preallocate=*/4);
  SoftmaxRewriterTriton rewriter(
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_,
      /*only_fuse_if_profitable=*/false, &thread_pool, &mlir_context_pool);
  EXPECT_THAT(rewriter.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseDiamondWithScalarConstantOperand) {
  const std::string hlo_string = R"(
HloModule softmax
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[125]{0} parameter(0)
  constant_0 = f32[] constant(0)
  reduce = f32[] reduce(param_0, constant_0), dimensions={0}, to_apply=add_computation
  epsilon = f32[] constant(1e-06)
  maximum = f32[] maximum(reduce, epsilon)
  broadcast = f32[125]{0} broadcast(maximum), dimensions={}
  ROOT divide = f32[125]{0} divide(param_0, broadcast)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(verifier().Run(module.get()).status().ok());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseDiamondWithBroadcastOnFirstOperand) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[127,125]{1,0} subtract(broadcast, param_0)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(
      fusion,
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
  EXPECT_THAT(
      fusion->fused_expression_root(),
      GmockMatch(m::Subtract(m::Broadcast(m::Reduce()), m::Parameter())));
}

TEST_F(SoftmaxRewriterTritonTest,
       DoesNotFuseDiamondWithBroadcastOnFirstOperandAndSharedSecondOperand) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[127,125]{1,0} parameter(0)
  abs = f32[127,125]{1,0} abs(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[127,125]{1,0} broadcast(reduce), dimensions={0}
  subtract = f32[127,125]{1,0} subtract(broadcast, abs)
  ROOT tuple = (f32[127,125]{1,0}, f32[127,125]{1,0}) tuple(subtract, abs)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseReductionOnNonMinorAxis) {
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,16,32]{2,1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8,32]{1,0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,16,32]{2,1,0} broadcast(reduce), dimensions={0,2}
  ROOT subtract = f32[8,16,32]{2,1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseReductionOnNonMinorAxisWithBitcastBeforeReduce) {
  // The reduced dimension is dimension 1 of the reduce operand and dimension 2
  // of the broadcast.
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[1,8,16,32]{3,2,1,0} parameter(0)
  bitcast = f32[8,16,32]{2,1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8,32]{1,0} reduce(bitcast, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[1,8,16,32]{3,2,1,0} broadcast(reduce), dimensions={1,3}
  ROOT subtract = f32[1,8,16,32]{3,2,1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       DoesNotFuseBitcastNonMinorReductionWithWrongBroadcastDimension) {
  // The reduced dimension is dimension 2 of the broadcast, but the broadcast
  // expands dimension 3, which has the same size.
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[1,8,16,16]{3,2,1,0} parameter(0)
  bitcast = f32[8,16,16]{2,1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8,16]{1,0} reduce(bitcast, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[1,8,16,16]{3,2,1,0} broadcast(reduce), dimensions={1,2}
  ROOT subtract = f32[1,8,16,16]{3,2,1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseReductionOnNonMinorAxisSplitByBitcast) {
  // The reduced dimension of size 16 is dimensions 1 and 2 of the broadcast.
  const std::string hlo_string = R"(
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  param_0 = f32[8,4,4,32]{3,2,1,0} parameter(0)
  bitcast = f32[8,16,32]{2,1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8,32]{1,0} reduce(bitcast, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[8,4,4,32]{3,2,1,0} broadcast(reduce), dimensions={0,3}
  ROOT subtract = f32[8,4,4,32]{3,2,1,0} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseSoftmaxDiamondWithNonDefaultLayout) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [127,125]
  param_0 = f32[125,127]{0,1} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(param_0, constant_neg_inf), dimensions={0}, to_apply=max_computation
  broadcast = f32[125,127]{0,1} broadcast(reduce), dimensions={1}
  ROOT subtract = f32[125,127]{0,1} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  SoftmaxRewriterTriton fusion_rewriter_with_cost_model{
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/true};
  EXPECT_THAT(fusion_rewriter_with_cost_model.Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseNonDefaultLayoutDiamondAfterReductionLayoutNormalizer) {
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [16,32,8]
  param_0 = f32[8,16,32]{0,2,1} parameter(0)
  bitcast_in = f32[16,32,8]{2,1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[32,8]{1,0} reduce(bitcast_in, constant_neg_inf), dimensions={0}, to_apply=max_computation
  // Physical: [32,8]
  bitcast_out = f32[8,32]{0,1} bitcast(reduce)
  broadcast = f32[8,16,32]{0,2,1} broadcast(bitcast_out), dimensions={0,2}
  ROOT subtract = f32[8,16,32]{0,2,1} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseSquareNonDefaultLayoutDiamondWithBitcast) {
  // param_0 has physical layout (dim 1, dim 0). bitcast transposes logical
  // dims so reduce over dim 0 reduces physical dim 0 (= logical dim 1 of
  // param_0). broadcast expands logical dim 1 (= physical dim 0).
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [125,125] (dims 1, 0)
  param_0 = f32[125,125]{0,1} parameter(0)
  bitcast = f32[125,125]{1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[125]{0} reduce(bitcast, constant_neg_inf), dimensions={0}, to_apply=max_computation
  broadcast = f32[125,125]{0,1} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[125,125]{0,1} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       DoesNotFuseSquareNonDefaultLayoutDiamondWithWrongBroadcastDimension) {
  // Same as above, except broadcast expands logical dim 0 (= physical dim 1)
  // instead of logical dim 1 (= physical dim 0).
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [125,125] (dims 1, 0)
  param_0 = f32[125,125]{0,1} parameter(0)
  bitcast = f32[125,125]{1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[125]{0} reduce(bitcast, constant_neg_inf), dimensions={0}, to_apply=max_computation
  broadcast = f32[125,125]{0,1} broadcast(reduce), dimensions={1}
  ROOT subtract = f32[125,125]{0,1} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest, CanFuseRMSNormDiamondWithNonDefaultLayout) {
  // Exercises all elementwise branches of IsTriviallyFusible on non-default
  // layouts: binary op with identical operands (multiply_param), binary ops
  // with scalar-constant splats (multiply_splat, add), and unary op (rsqrt).
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add.1 = f32[] add(arg_0, arg_1)
}
ENTRY main {
  // Physical: [10,10,128] (dims 1, 2, 0)
  param_0 = f32[128,10,10]{0,2,1} parameter(0)
  multiply_param = f32[128,10,10]{0,2,1} multiply(param_0, param_0)
  constant_0 = f32[] constant(0)
  // Physical: [10,10] (dims 1, 0)
  reduce = f32[10,10]{0,1} reduce(multiply_param, constant_0), dimensions={0}, to_apply=add_computation
  constant_1 = f32[] constant(0.0078125)
  splat = f32[10,10]{0,1} broadcast(constant_1), dimensions={}
  multiply_splat = f32[10,10]{0,1} multiply(reduce, splat)
  epsilon = f32[] constant(1e-06)
  splat_epsilon = f32[10,10]{0,1} broadcast(epsilon), dimensions={}
  add = f32[10,10]{0,1} add(multiply_splat, splat_epsilon)
  rsqrt = f32[10,10]{0,1} rsqrt(add)
  broadcast = f32[128,10,10]{0,2,1} broadcast(rsqrt), dimensions={1,2}
  ROOT multiply = f32[128,10,10]{0,2,1} multiply(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseNonDefaultLayoutDiamondWithBroadcastOfParameterSplat) {
  // Exercises binary elementwise with a broadcast-of-parameter splat on a
  // non-default layout (add0) and a unary op on the broadcast-to-root edge.
  const std::string hlo_string = R"(
HloModule h1
add_computation {
  y = f32[] parameter(1)
  x = f32[] parameter(0)
  ROOT add = f32[] add(x, y)
}
ENTRY main {
  p0 = f32[32]{0} parameter(0)
  // Physical: [32,16]
  p1 = f32[16,32]{0,1} parameter(1)
  c = f32[] constant(0)
  r0 = f32[32]{0} reduce(p1, c), dimensions={0}, to_apply=add_computation
  b0 = f32[16,32]{0,1} broadcast(r0), dimensions={1}
  neg0 = f32[16,32]{0,1} negate(b0)
  b1 = f32[16,32]{0,1} broadcast(p0), dimensions={1}
  add0 = f32[16,32]{0,1} add(b1, p1)
  ROOT add1 = f32[16,32]{0,1} add(add0, neg0)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())
                             .WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseNonDefaultLayoutReduceOperandWithBitcastToDifferentShape) {
  // Reduce dim 2 (size 16) on a non-default-layout operand where 8 elements
  // precede it in physical order, with bitcasts changing shape/layout before
  // broadcast.
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [8,16,32]
  param_0 = f32[32,8,16]{0,2,1} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  // Physical: [8,32]
  reduce = f32[32,8]{0,1} reduce(param_0, constant_neg_inf), dimensions={2}, to_apply=max_computation
  bitcast_out = f32[8,32]{1,0} bitcast(reduce)
  broadcast = f32[8,16,32]{2,1,0} broadcast(bitcast_out), dimensions={0,2}
  bitcast_bcast = f32[32,8,16]{0,2,1} bitcast(broadcast)
  ROOT subtract = f32[32,8,16]{0,2,1} subtract(param_0, bitcast_bcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseSplitReducedDimAdjacentInPhysicalNonDefaultLayout) {
  // The reduced dimension (size 16) is split across logical dims 0 and 2,
  // which are adjacent in physical memory.
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [8,4,4,32] (dims 1, 0, 2, 3)
  param_0 = f32[4,8,4,32]{3,2,0,1} parameter(0)
  bitcast = f32[8,16,32]{2,1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[8,32]{1,0} reduce(bitcast, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[4,8,4,32]{3,2,0,1} broadcast(reduce), dimensions={1,3}
  ROOT subtract = f32[4,8,4,32]{3,2,0,1} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

TEST_F(SoftmaxRewriterTritonTest,
       DoesNotFuseSplitReducedDimNonAdjacentInPhysicalNonDefaultLayout) {
  // Broadcast expands logical dims 1 and 2, which are adjacent logically but
  // separated by dim 0 in physical memory.
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [4,2,4,32] (dims 2, 0, 1, 3)
  param_0 = f32[2,4,4,32]{3,1,0,2} parameter(0)
  bitcast = f32[2,16,32]{2,1,0} bitcast(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[2,32]{1,0} reduce(bitcast, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[2,4,4,32]{3,1,0,2} broadcast(reduce), dimensions={0,3}
  ROOT subtract = f32[2,4,4,32]{3,1,0,2} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SoftmaxRewriterTritonTest,
       CanFuseNonDefaultLayoutDiamondWithDifferentElementTypes) {
  // Exercises EqualIgnoringElementType when reduce operand (f32) and broadcast
  // (bf16) have matching dimensions and non-default layout but different types.
  const std::string hlo_string = R"(
HloModule softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
ENTRY main {
  // Physical: [127,125]
  param_0 = bf16[125,127]{0,1} parameter(0)
  convert_f32 = f32[125,127]{0,1} convert(param_0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[127]{0} reduce(convert_f32, constant_neg_inf), dimensions={0}, to_apply=max_computation
  convert_bf16 = bf16[127]{0} convert(reduce)
  broadcast = bf16[125,127]{0,1} broadcast(convert_bf16), dimensions={1}
  ROOT subtract = bf16[125,127]{0,1} subtract(param_0, broadcast)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(
          m::Fusion(m::Parameter()).WithPredicate(HasBlockLevelFusionConfig)));
}

bool IsTritonFusion(const HloInstruction* instr) {
  return HasBlockLevelFusionConfig(instr) &&
         instr->fusion_kind() == HloInstruction::FusionKind::kCustom;
}

int64_t CountOpcode(const HloComputation* computation, HloOpcode opcode) {
  return absl::c_count_if(
      computation->instructions(),
      [&](const HloInstruction* instr) { return instr->opcode() == opcode; });
}

// Tests the row reduction regions, which generalize normalization diamonds to
// any number of reductions over the same rows. The graphs are taken from the
// TTT inner loop of ttt-v0 d512.
class RowReductionRegionTest : public HloHardwareIndependentTestBase {
 protected:
  RowReductionRegionTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
    fusion_rewriter_.set_fuse_row_reduction_regions(true);
  }

  std::vector<const HloInstruction*> TritonFusions(const HloModule& module) {
    std::vector<const HloInstruction*> fusions;
    for (const HloInstruction* instr :
         module.entry_computation()->MakeInstructionPostOrder()) {
      if (IsTritonFusion(instr)) {
        fusions.push_back(instr);
      }
    }
    return fusions;
  }

  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  mlir::MLIRContext mlir_context_;
  GpuAliasInfo alias_info_{device_info_};
  SoftmaxRewriterTriton fusion_rewriter_{
      device_info_, HloCostAnalysis::DefaultShapeSize, &alias_info_,
      &mlir_context_, /*only_fuse_if_profitable=*/false};
};

// RMSNorm whose reciprocal norm is also used by the tangent of the forward
// pass. The diamond matcher gives up because the broadcast has two users.
constexpr absl::string_view kRmsNormWithSharedReciprocalNorm = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = f32[4,1024,192]{2,1,0} parameter(0)
  weight = f32[192]{0} parameter(1)
  tangent = f32[4,1024,192]{2,1,0} parameter(2)
  zero = f32[] constant(0)
  square = f32[4,1024,192]{2,1,0} multiply(x, x)
  sum = f32[4,1024]{1,0} reduce(square, zero), dimensions={2}, to_apply=add_computation
  inverse_size = f32[] constant(0.005208333)
  inverse_size_b = f32[4,1024]{1,0} broadcast(inverse_size), dimensions={}
  mean = f32[4,1024]{1,0} multiply(sum, inverse_size_b)
  epsilon = f32[] constant(1e-05)
  epsilon_b = f32[4,1024]{1,0} broadcast(epsilon), dimensions={}
  shifted = f32[4,1024]{1,0} add(mean, epsilon_b)
  rstd = f32[4,1024]{1,0} rsqrt(shifted)
  rstd_b = f32[4,1024,192]{2,1,0} broadcast(rstd), dimensions={0,1}
  normed = f32[4,1024,192]{2,1,0} multiply(x, rstd_b)
  weight_b = f32[4,1024,192]{2,1,0} broadcast(weight), dimensions={2}
  scaled = f32[4,1024,192]{2,1,0} multiply(normed, weight_b)
  out = bf16[4,1024,192]{2,1,0} convert(scaled)
  x_tangent = f32[4,1024,192]{2,1,0} multiply(x, tangent)
  tangent_scaled = f32[4,1024,192]{2,1,0} multiply(x_tangent, rstd_b)
  ROOT tuple = (bf16[4,1024,192]{2,1,0}, f32[4,1024,192]{2,1,0}) tuple(out, tangent_scaled)
})";

TEST_F(RowReductionRegionTest, DiamondMatcherRejectsSharedReciprocalNorm) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kRmsNormWithSharedReciprocalNorm));
  fusion_rewriter_.set_fuse_row_reduction_regions(false);
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(RowReductionRegionTest, FusesRmsNormWithSharedReciprocalNorm) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kRmsNormWithSharedReciprocalNorm));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());

  // Both users of the reciprocal norm read `x` anyway, so each of them
  // computes the norm itself, and nothing is left to compute outside.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::Tuple(m::Fusion(m::Parameter(0), m::Parameter(1))
                                      .WithPredicate(IsTritonFusion),
                                  m::Fusion().WithPredicate(IsTritonFusion))));
  EXPECT_EQ(CountOpcode(module->entry_computation(), HloOpcode::kReduce), 0);
  EXPECT_EQ(CountOpcode(module->entry_computation(), HloOpcode::kRsqrt), 0);
  for (const HloInstruction* fusion : TritonFusions(*module)) {
    EXPECT_EQ(CountOpcode(fusion->fused_instructions_computation(),
                          HloOpcode::kReduce),
              1);
  }
}

TEST_F(RowReductionRegionTest, DoesNotDuplicateReductionOfRowsItDoesNotRead) {
  // The user of the reciprocal norm does not read `x`. Computing the norm
  // there would read `x` a second time, the reduction would still be needed
  // for the result of the computation.
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = f32[4,1024,192]{2,1,0} parameter(0)
  tangent = f32[4,1024,192]{2,1,0} parameter(1)
  zero = f32[] constant(0)
  square = f32[4,1024,192]{2,1,0} multiply(x, x)
  sum = f32[4,1024]{1,0} reduce(square, zero), dimensions={2}, to_apply=add_computation
  rstd = f32[4,1024]{1,0} rsqrt(sum)
  rstd_b = f32[4,1024,192]{2,1,0} broadcast(rstd), dimensions={0,1}
  tangent_scaled = f32[4,1024,192]{2,1,0} multiply(tangent, rstd_b)
  ROOT tuple = (f32[4,1024,192]{2,1,0}, f32[4,1024]{1,0}) tuple(tangent_scaled, rstd)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

// The masked log-softmax of the chunked attention: the maximum and the sum of
// each row, and a select between the two reductions.
constexpr absl::string_view kMaskedLogSoftmax = R"(
HloModule masked_log_softmax
max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  logits = f32[4,4,256,7424]{3,2,1,0} parameter(0)
  mask = pred[4,256,7424]{2,1,0} parameter(1)
  scale = f32[] constant(0.0883883461)
  scale_b = f32[4,4,256,7424]{3,2,1,0} broadcast(scale), dimensions={}
  scaled = f32[4,4,256,7424]{3,2,1,0} multiply(logits, scale_b)
  mask_b = pred[4,4,256,7424]{3,2,1,0} broadcast(mask), dimensions={0,2,3}
  masked_value = f32[] constant(-1e+30)
  masked_value_b = f32[4,4,256,7424]{3,2,1,0} broadcast(masked_value), dimensions={}
  z = f32[4,4,256,7424]{3,2,1,0} select(mask_b, scaled, masked_value_b)
  neg_inf = f32[] constant(-inf)
  row_max = f32[4,4,256]{2,1,0} reduce(z, neg_inf), dimensions={3}, to_apply=max_computation
  is_finite = pred[4,4,256]{2,1,0} is-finite(row_max)
  zero = f32[] constant(0)
  zero_b = f32[4,4,256]{2,1,0} broadcast(zero), dimensions={}
  safe_max = f32[4,4,256]{2,1,0} select(is_finite, row_max, zero_b)
  safe_max_b = f32[4,4,256,7424]{3,2,1,0} broadcast(safe_max), dimensions={0,1,2}
  shifted = f32[4,4,256,7424]{3,2,1,0} subtract(z, safe_max_b)
  exp_shifted = f32[4,4,256,7424]{3,2,1,0} exponential(shifted)
  row_sum = f32[4,4,256]{2,1,0} reduce(exp_shifted, zero), dimensions={3}, to_apply=add_computation
  abs_sum = f32[4,4,256]{2,1,0} abs(row_sum)
  log_sum = f32[4,4,256]{2,1,0} log(abs_sum)
  lse = f32[4,4,256]{2,1,0} add(log_sum, safe_max)
  lse_b = f32[4,4,256,7424]{3,2,1,0} broadcast(lse), dimensions={0,1,2}
  log_p = f32[4,4,256,7424]{3,2,1,0} subtract(z, lse_b)
  p = f32[4,4,256,7424]{3,2,1,0} exponential(log_p)
  ROOT out = bf16[4,4,256,7424]{3,2,1,0} convert(p)
})";

TEST_F(RowReductionRegionTest, FusesMaskedLogSoftmaxWithTwoReductions) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kMaskedLogSoftmax));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());

  // One kernel reads the logits once, instead of once per reduction and once
  // for the result.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion(m::Parameter(), m::Parameter())
                                   .WithPredicate(IsTritonFusion)));
  EXPECT_EQ(
      CountOpcode(root->fused_instructions_computation(), HloOpcode::kReduce),
      2);
  EXPECT_EQ(module->entry_computation()->instruction_count(), 3);
}

TEST_F(RowReductionRegionTest, MaskedLogSoftmaxIsProfitable) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kMaskedLogSoftmax));
  SoftmaxRewriterTriton rewriter(device_info_,
                                 HloCostAnalysis::DefaultShapeSize,
                                 &alias_info_, &mlir_context_,
                                 /*only_fuse_if_profitable=*/true);
  rewriter.set_fuse_row_reduction_regions(true);
  EXPECT_THAT(rewriter.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion().WithPredicate(IsTritonFusion)));
}

// The tail of a sandwich norm block: gated RMSNorm of the short convolution,
// the residual, and the gated RMSNorm of the next block. Each norm uses its
// reciprocal norm twice, so neither is a diamond.
constexpr absl::string_view kPostNormResidualNextNorm = R"(
HloModule post_norm_residual_rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  conv = bf16[4,1024,512]{2,1,0} parameter(0)
  residual = bf16[4,1024,512]{2,1,0} parameter(1)
  post_weight = f32[512]{0} parameter(2)
  next_weight = f32[512]{0} parameter(3)
  zero = f32[] constant(0)
  inverse_size = f32[] constant(0.001953125)
  inverse_size_b = f32[4,1024]{1,0} broadcast(inverse_size), dimensions={}
  epsilon = f32[] constant(1e-05)
  epsilon_b = f32[4,1024]{1,0} broadcast(epsilon), dimensions={}

  conv_f32 = f32[4,1024,512]{2,1,0} convert(conv)
  conv_square = f32[4,1024,512]{2,1,0} multiply(conv_f32, conv_f32)
  post_sum = f32[4,1024]{1,0} reduce(conv_square, zero), dimensions={2}, to_apply=add_computation
  post_mean = f32[4,1024]{1,0} multiply(post_sum, inverse_size_b)
  post_shifted = f32[4,1024]{1,0} add(post_mean, epsilon_b)
  post_rstd = f32[4,1024]{1,0} rsqrt(post_shifted)
  post_rstd_b = f32[4,1024,512]{2,1,0} broadcast(post_rstd), dimensions={0,1}
  post_normed = f32[4,1024,512]{2,1,0} multiply(conv_f32, post_rstd_b)
  post_weight_b = f32[4,1024,512]{2,1,0} broadcast(post_weight), dimensions={2}
  post_scaled = f32[4,1024,512]{2,1,0} multiply(post_normed, post_weight_b)
  post_gate = f32[4,1024,512]{2,1,0} tanh(post_rstd_b)
  post_gated = f32[4,1024,512]{2,1,0} multiply(post_scaled, post_gate)
  post_out = bf16[4,1024,512]{2,1,0} convert(post_gated)

  residual_f32 = f32[4,1024,512]{2,1,0} convert(residual)
  post_out_f32 = f32[4,1024,512]{2,1,0} convert(post_out)
  x_new_f32 = f32[4,1024,512]{2,1,0} add(residual_f32, post_out_f32)
  x_new = bf16[4,1024,512]{2,1,0} convert(x_new_f32)

  x = f32[4,1024,512]{2,1,0} convert(x_new)
  x_square = f32[4,1024,512]{2,1,0} multiply(x, x)
  next_sum = f32[4,1024]{1,0} reduce(x_square, zero), dimensions={2}, to_apply=add_computation
  next_mean = f32[4,1024]{1,0} multiply(next_sum, inverse_size_b)
  next_shifted = f32[4,1024]{1,0} add(next_mean, epsilon_b)
  next_rstd = f32[4,1024]{1,0} rsqrt(next_shifted)
  next_rstd_b = f32[4,1024,512]{2,1,0} broadcast(next_rstd), dimensions={0,1}
  next_normed = f32[4,1024,512]{2,1,0} multiply(x, next_rstd_b)
  next_weight_b = f32[4,1024,512]{2,1,0} broadcast(next_weight), dimensions={2}
  next_scaled = f32[4,1024,512]{2,1,0} multiply(next_normed, next_weight_b)
  next_gate = f32[4,1024,512]{2,1,0} tanh(next_rstd_b)
  next_gated = f32[4,1024,512]{2,1,0} multiply(next_scaled, next_gate)
  ROOT normed = bf16[4,1024,512]{2,1,0} convert(next_gated)
})";

TEST_F(RowReductionRegionTest, FusesChainedRmsNormsOverTheSameRows) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kPostNormResidualNextNorm));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());

  // The second reduction is computed from the result of the first one in the
  // same kernel.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion(m::Parameter(), m::Parameter(),
                                         m::Parameter(), m::Parameter())
                                   .WithPredicate(IsTritonFusion)));
  EXPECT_EQ(
      CountOpcode(root->fused_instructions_computation(), HloOpcode::kReduce),
      2);
  EXPECT_EQ(module->entry_computation()->instruction_count(), 5);
}

TEST_F(RowReductionRegionTest, RowsWithAnotherUserAreAnOperand) {
  // As above, but the residual stream `x_new` is a result as well. A fusion has
  // one result, so `x_new` is an operand of the region of the next norm.
  //
  // `x_new` is not the root of a region itself: the native emitters can
  // compute it in one kernel with the instructions that use it.
  std::string hlo_string(kPostNormResidualNextNorm);
  const std::string old_root =
      "ROOT normed = bf16[4,1024,512]{2,1,0} convert(next_gated)";
  const size_t position = hlo_string.find(old_root);
  ASSERT_NE(position, std::string::npos);
  hlo_string.replace(
      position, old_root.size(),
      "normed = bf16[4,1024,512]{2,1,0} convert(next_gated)\n"
      "  ROOT tuple = (bf16[4,1024,512]{2,1,0}, bf16[4,1024,512]{2,1,0}) "
      "tuple(x_new, normed)");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());

  HloInstruction* x_new = nullptr;
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Convert(&x_new, m::Add()),
                          m::Fusion(m::Convert(m::Add()), m::Parameter(3))
                              .WithPredicate(IsTritonFusion))));
  ASSERT_NE(x_new, nullptr);
  EXPECT_EQ(
      module->entry_computation()->root_instruction()->operand(1)->operand(0),
      x_new);
  EXPECT_EQ(CountOpcode(module->entry_computation(), HloOpcode::kReduce), 1);
}

TEST_F(RowReductionRegionTest, DoesNotSplitElementwiseThatTritonCannotEmit) {
  // Triton does not support `logistic`. The gate would be computed by a kernel
  // of its own, which the native emitters fuse with the rest of the norm.
  std::string hlo_string(kPostNormResidualNextNorm);
  for (const std::string gate : {"post_gate", "next_gate"}) {
    const std::string old_gate = gate + " = f32[4,1024,512]{2,1,0} tanh(";
    const size_t position = hlo_string.find(old_gate);
    ASSERT_NE(position, std::string::npos);
    hlo_string.replace(position, old_gate.size(),
                       gate + " = f32[4,1024,512]{2,1,0} logistic(");
  }
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

// A gated RMSNorm whose result is only reduced to the gradient of a weight.
constexpr absl::string_view kGatedNormIntoColumnReduction = R"(
HloModule gated_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = f32[4,1024,192]{2,1,0} parameter(0)
  zero = f32[] constant(0)
  square = f32[4,1024,192]{2,1,0} multiply(x, x)
  sum = f32[4,1024]{1,0} reduce(square, zero), dimensions={2}, to_apply=add_computation
  rstd = f32[4,1024]{1,0} rsqrt(sum)
  rstd_b = f32[4,1024,192]{2,1,0} broadcast(rstd), dimensions={0,1}
  normed = f32[4,1024,192]{2,1,0} multiply(x, rstd_b)
  gate = f32[4,1024,192]{2,1,0} tanh(rstd_b)
  gated = f32[4,1024,192]{2,1,0} multiply(normed, gate)
  ROOT column_sum = f32[192]{0} reduce(gated, zero), dimensions={0,1}, to_apply=add_computation
})";

TEST_F(RowReductionRegionTest, DoesNotFuseRowsThatFuseIntoTheirUsers) {
  // The native emitters fuse `gated` into the column reduction. The fusion of
  // a region would write it to memory and read it back, which moves more bytes
  // than reading `x` for the reduction that the region replaces.
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kGatedNormIntoColumnReduction));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(RowReductionRegionTest, FusesRowsIfReplacedReductionsReadMoreThanThem) {
  // The native emitters fuse the result of the masked log-softmax into the
  // transpose that follows it in the chunked attention. Both reductions read
  // the logits though, which are twice as large as the result.
  std::string hlo_string(kMaskedLogSoftmax);
  const std::string old_root = "ROOT out";
  const size_t position = hlo_string.find(old_root);
  ASSERT_NE(position, std::string::npos);
  hlo_string.replace(position, old_root.size(), "out");
  hlo_string.replace(
      hlo_string.rfind('}'), 1,
      "  windows = bf16[4,4,256,4,1856]{4,3,2,1,0} bitcast(out)\n"
      "  ROOT transposed = bf16[4,4,4,256,1856]{4,3,2,1,0} "
      "transpose(windows), dimensions={0,3,1,2,4}\n}");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(
                  m::Bitcast(m::Fusion(m::Parameter(), m::Parameter())
                                 .WithPredicate(IsTritonFusion)))));
}

TEST_F(RowReductionRegionTest, DoesNotFuseRowsThatShareAKernelWithAUser) {
  // `gated` is a result of the computation as well, so it is written to
  // memory. The native emitters compute it and the column reduction in one
  // multi-output kernel though, which a Triton fusion cannot be part of.
  std::string hlo_string(kGatedNormIntoColumnReduction);
  const std::string old_root = "ROOT column_sum";
  const size_t position = hlo_string.find(old_root);
  ASSERT_NE(position, std::string::npos);
  hlo_string.replace(position, old_root.size(), "column_sum");
  hlo_string.replace(hlo_string.rfind('}'), 1,
                     "  ROOT tuple = (f32[192]{0}, f32[4,1024,192]{2,1,0}) "
                     "tuple(column_sum, gated)\n}");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(RowReductionRegionTest, FusesRowsThatOnlyFeedAGemm) {
  // The gated norm of the TTT inner loop feeds a projection. A GEMM reads its
  // operands from memory, and bitcasts do not change that.
  const std::string hlo_string = R"(
HloModule gated_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = f32[4,1024,192]{2,1,0} parameter(0)
  projection = bf16[192,512]{1,0} parameter(1)
  zero = f32[] constant(0)
  square = f32[4,1024,192]{2,1,0} multiply(x, x)
  sum = f32[4,1024]{1,0} reduce(square, zero), dimensions={2}, to_apply=add_computation
  rstd = f32[4,1024]{1,0} rsqrt(sum)
  rstd_b = f32[4,1024,192]{2,1,0} broadcast(rstd), dimensions={0,1}
  normed = f32[4,1024,192]{2,1,0} multiply(x, rstd_b)
  gate = f32[4,1024,192]{2,1,0} tanh(rstd_b)
  gated = f32[4,1024,192]{2,1,0} multiply(normed, gate)
  gated_bf16 = bf16[4,1024,192]{2,1,0} convert(gated)
  flat = bf16[4096,192]{1,0} bitcast(gated_bf16)
  ROOT gemm = (bf16[4096,512]{1,0}, s8[4194304]{0}) custom-call(flat, projection), custom_call_target="__cublas$lt$matmul"
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(verifier().Run(module.get()).status(), IsOk());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::CustomCall(
          m::Bitcast(m::Fusion(m::Parameter(0)).WithPredicate(IsTritonFusion)),
          m::Parameter(1))));
  EXPECT_EQ(CountOpcode(module->entry_computation(), HloOpcode::kReduce), 0);
}

TEST_F(RowReductionRegionTest, DoesNotFuseRowsWithNonDefaultLayout) {
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = f32[1024,192]{0,1} parameter(0)
  y = f32[1024,192]{0,1} parameter(1)
  zero = f32[] constant(0)
  sum = f32[1024]{0} reduce(x, zero), dimensions={1}, to_apply=add_computation
  rstd = f32[1024]{0} rsqrt(sum)
  log_sum = f32[1024]{0} log(sum)
  both = f32[1024]{0} add(rstd, log_sum)
  both_b = f32[1024,192]{0,1} broadcast(both), dimensions={0}
  ROOT out = f32[1024,192]{0,1} multiply(y, both_b)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(RowReductionRegionTest, DoesNotFuseOperandWithNonDefaultLayout) {
  const std::string hlo_string = R"(
HloModule rms_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = f32[1024,192]{0,1} parameter(0)
  y = f32[1024,192]{1,0} parameter(1)
  zero = f32[] constant(0)
  sum = f32[1024]{0} reduce(x, zero), dimensions={1}, to_apply=add_computation
  rstd = f32[1024]{0} rsqrt(sum)
  log_sum = f32[1024]{0} log(sum)
  both = f32[1024]{0} add(rstd, log_sum)
  both_b = f32[1024,192]{1,0} broadcast(both), dimensions={0}
  ROOT out = f32[1024,192]{1,0} multiply(y, both_b)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(RowReductionRegionTest, DoesNotFuseReductionAlongMajorDimension) {
  // The reduced values have two users, so this is not a diamond either.
  const std::string hlo_string = R"(
HloModule column_norm
add_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(arg_0, arg_1)
}
ENTRY main {
  x = f32[1024,192]{1,0} parameter(0)
  zero = f32[] constant(0)
  sum = f32[192]{0} reduce(x, zero), dimensions={0}, to_apply=add_computation
  rstd = f32[192]{0} rsqrt(sum)
  log_sum = f32[192]{0} log(sum)
  both = f32[192]{0} add(rstd, log_sum)
  both_b = f32[1024,192]{1,0} broadcast(both), dimensions={1}
  ROOT out = f32[1024,192]{1,0} multiply(x, both_b)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(RowReductionRegionTest, DoesNotFuseElementwiseWithoutReduction) {
  const std::string hlo_string = R"(
HloModule elementwise
ENTRY main {
  x = f32[1024,192]{1,0} parameter(0)
  scale = f32[1024]{0} parameter(1)
  scale_b = f32[1024,192]{1,0} broadcast(scale), dimensions={0}
  scaled = f32[1024,192]{1,0} multiply(x, scale_b)
  ROOT out = f32[1024,192]{1,0} tanh(scaled)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(fusion_rewriter_.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(RowReductionRegionTest, EnvironmentVariableRestrictsRewriterToDiamonds) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kMaskedLogSoftmax));
  ASSERT_EQ(setenv("XLA_DISABLE_GPU_ROW_REDUCTION_REGIONS", "1", 1), 0);
  SoftmaxRewriterTriton rewriter(device_info_,
                                 HloCostAnalysis::DefaultShapeSize,
                                 &alias_info_, &mlir_context_,
                                 /*only_fuse_if_profitable=*/false);
  ASSERT_EQ(unsetenv("XLA_DISABLE_GPU_ROW_REDUCTION_REGIONS"), 0);
  EXPECT_THAT(rewriter.Run(module.get()), IsOkAndHolds(false));
}

}  // anonymous namespace
}  // namespace gpu
}  // namespace xla

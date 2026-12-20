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

#include "xla/backends/gpu/hlo/transforms/dot_add_reassociator.h"

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/gemm_rewriter.h"
#include "xla/error_spec.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/literal.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

class DotAddReassociatorTest : public HloHardwareIndependentTestBase {
 protected:
  void VerifyNumericalParity(const HloModule& before, const HloModule& after,
                             ErrorSpec error_spec = ErrorSpec{1e-3, 1e-3}) {
    TF_ASSERT_OK_AND_ASSIGN(std::vector<Literal> fake_args,
                            MakeFakeArguments(&before));
    std::vector<const Literal*> arg_ptrs;
    arg_ptrs.reserve(fake_args.size());
    for (const Literal& lit : fake_args) {
      arg_ptrs.push_back(&lit);
    }
    HloEvaluator eval_before;
    HloEvaluator eval_after;
    TF_ASSERT_OK_AND_ASSIGN(Literal res_before,
                            eval_before.Evaluate(before, arg_ptrs));
    TF_ASSERT_OK_AND_ASSIGN(Literal res_after,
                            eval_after.Evaluate(after, arg_ptrs));
    EXPECT_TRUE(LiteralTestUtil::Near(res_before, res_after, error_spec));
  }

  int CountOpcodes(const HloModule& module, HloOpcode opcode) {
    int count = 0;
    for (const HloInstruction* instr :
         module.entry_computation()->instructions()) {
      if (instr->opcode() == opcode) {
        ++count;
      }
    }
    return count;
  }

  int CountBetaOneGemms(const HloModule& module) {
    int count = 0;
    for (const HloInstruction* instr :
         module.entry_computation()->instructions()) {
      if (instr->opcode() == HloOpcode::kCustomCall &&
          (IsCublasLtMatmul(*instr) || IsCublasLtMatmulF8(*instr))) {
        auto cfg = instr->backend_config<GpuBackendConfig>();
        if (cfg.ok() && cfg->has_gemm_backend_config() &&
            cfg->gemm_backend_config().beta() == 1.0) {
          ++count;
        }
      }
    }
    return count;
  }
};

TEST_F(DotAddReassociatorTest, ReassociatesDotPairPlusAccumulator) {
  // Matches the exact `add(grad_acc, add(dot1, dot2))` pattern seen across
  // checkpointed backward loops in `ttt-v0`.
  const absl::string_view hlo = R"(
HloModule m

ENTRY main {
  a1 = f32[16,32]{1,0} parameter(0)
  b1 = f32[32,24]{1,0} parameter(1)
  a2 = f32[16,32]{1,0} parameter(2)
  b2 = f32[32,24]{1,0} parameter(3)
  acc = f32[16,24]{1,0} parameter(4)
  d1 = f32[16,24]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = f32[16,24]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  sum_dots = f32[16,24]{1,0} add(d1, d2)
  ROOT out = f32[16,24]{1,0} add(acc, sum_dots)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto before = module->Clone();

  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);
  VerifyNumericalParity(*before, *module);

  // Verify right-deep chain: add(d2, add(d1, acc)).
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kDot);
  const HloInstruction* inner = root->operand(1);
  ASSERT_EQ(inner->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(inner->operand(0)->opcode(), HloOpcode::kDot);
  EXPECT_EQ(inner->operand(1)->opcode(), HloOpcode::kParameter);

  // End-to-end with GemmRewriter: both adds fuse into beta=1 GEMMs, 0 adds left.
  GemmRewriter gemm_rewriter(se::CudaComputeCapability::Hopper(),
                             se::SemanticVersion{12, 4, 0});
  TF_ASSERT_OK_AND_ASSIGN(bool rewritten, gemm_rewriter.Run(module.get()));
  EXPECT_TRUE(rewritten);
  EXPECT_EQ(CountOpcodes(*module, HloOpcode::kAdd), 0);
  EXPECT_EQ(CountBetaOneGemms(*module), 2);
}

TEST_F(DotAddReassociatorTest, ReassociatesLeftDeepMultiProjectionPlusRest) {
  // Standard JAX AD without `_ct_fork`: (((d1 + d2) + d3) + rest).
  const absl::string_view hlo = R"(
HloModule m

ENTRY main {
  a1 = bf16[16,32]{1,0} parameter(0)
  b1 = bf16[32,24]{1,0} parameter(1)
  a2 = bf16[16,32]{1,0} parameter(2)
  b2 = bf16[32,24]{1,0} parameter(3)
  a3 = bf16[16,32]{1,0} parameter(4)
  b3 = bf16[32,24]{1,0} parameter(5)
  rest = bf16[16,24]{1,0} parameter(6)
  d1 = bf16[16,24]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = bf16[16,24]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d3 = bf16[16,24]{1,0} dot(a3, b3), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  sum1 = bf16[16,24]{1,0} add(d1, d2)
  sum2 = bf16[16,24]{1,0} add(sum1, d3)
  ROOT out = bf16[16,24]{1,0} add(sum2, rest)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto before = module->Clone();

  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);
  VerifyNumericalParity(*before, *module, ErrorSpec{5e-2, 5e-2});

  GemmRewriter gemm_rewriter(se::CudaComputeCapability::Hopper(),
                             se::SemanticVersion{12, 4, 0});
  TF_ASSERT_OK_AND_ASSIGN(bool rewritten, gemm_rewriter.Run(module.get()));
  EXPECT_TRUE(rewritten);
  EXPECT_EQ(CountOpcodes(*module, HloOpcode::kAdd), 0);
  EXPECT_EQ(CountBetaOneGemms(*module), 3);
}

TEST_F(DotAddReassociatorTest, ReassociatesBalancedFourDotTree) {
  const absl::string_view hlo = R"(
HloModule m

ENTRY main {
  a1 = f32[8,16]{1,0} parameter(0)
  b1 = f32[16,8]{1,0} parameter(1)
  a2 = f32[8,16]{1,0} parameter(2)
  b2 = f32[16,8]{1,0} parameter(3)
  a3 = f32[8,16]{1,0} parameter(4)
  b3 = f32[16,8]{1,0} parameter(5)
  a4 = f32[8,16]{1,0} parameter(6)
  b4 = f32[16,8]{1,0} parameter(7)
  d1 = f32[8,8]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = f32[8,8]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d3 = f32[8,8]{1,0} dot(a3, b3), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d4 = f32[8,8]{1,0} dot(a4, b4), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  s12 = f32[8,8]{1,0} add(d1, d2)
  s34 = f32[8,8]{1,0} add(d3, d4)
  ROOT out = f32[8,8]{1,0} add(s12, s34)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto before = module->Clone();

  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);
  VerifyNumericalParity(*before, *module);

  GemmRewriter gemm_rewriter(se::CudaComputeCapability::Hopper(),
                             se::SemanticVersion{12, 4, 0});
  TF_ASSERT_OK_AND_ASSIGN(bool rewritten, gemm_rewriter.Run(module.get()));
  EXPECT_TRUE(rewritten);
  EXPECT_EQ(CountOpcodes(*module, HloOpcode::kAdd), 0);
  EXPECT_EQ(CountBetaOneGemms(*module), 3);
}

TEST_F(DotAddReassociatorTest, SkipsAlreadyOptimalChains) {
  const absl::string_view hlo = R"(
HloModule m

ENTRY main {
  a1 = f32[8,16]{1,0} parameter(0)
  b1 = f32[16,8]{1,0} parameter(1)
  a2 = f32[8,16]{1,0} parameter(2)
  b2 = f32[16,8]{1,0} parameter(3)
  acc = f32[8,8]{1,0} parameter(4)
  d1 = f32[8,8]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = f32[8,8]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  sum1 = f32[8,8]{1,0} add(d1, acc)
  ROOT out = f32[8,8]{1,0} add(d2, sum1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotAddReassociatorTest, TreatsMultiUseDotAsSeed) {
  const absl::string_view hlo = R"(
HloModule m

ENTRY main {
  a1 = f32[8,16]{1,0} parameter(0)
  b1 = f32[16,8]{1,0} parameter(1)
  a2 = f32[8,16]{1,0} parameter(2)
  b2 = f32[16,8]{1,0} parameter(3)
  a3 = f32[8,16]{1,0} parameter(4)
  b3 = f32[16,8]{1,0} parameter(5)
  d1 = f32[8,8]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = f32[8,8]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d3 = f32[8,8]{1,0} dot(a3, b3), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  s12 = f32[8,8]{1,0} add(d1, d2)
  s123 = f32[8,8]{1,0} add(s12, d3)
  ROOT out = (f32[8,8]{1,0}, f32[8,8]{1,0}) tuple(s123, d3)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto before = module->Clone();

  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);
  VerifyNumericalParity(*before, *module);

  GemmRewriter gemm_rewriter(se::CudaComputeCapability::Hopper(),
                             se::SemanticVersion{12, 4, 0});
  TF_ASSERT_OK_AND_ASSIGN(bool rewritten, gemm_rewriter.Run(module.get()));
  EXPECT_TRUE(rewritten);
  EXPECT_EQ(CountOpcodes(*module, HloOpcode::kAdd), 0);
  EXPECT_EQ(CountBetaOneGemms(*module), 2);
}

TEST_F(DotAddReassociatorTest, HandlesBitcastAndSliceWrappedDots) {
  const absl::string_view hlo = R"(
HloModule m

ENTRY main {
  a1 = f32[16,32]{1,0} parameter(0)
  b1 = f32[32,24]{1,0} parameter(1)
  a2 = f32[16,32]{1,0} parameter(2)
  b2 = f32[32,24]{1,0} parameter(3)
  acc = f32[2,8,20]{2,1,0} parameter(4)
  d1 = f32[16,24]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  sl1 = f32[16,20]{1,0} slice(d1), slice={[0:16], [0:20]}
  bc1 = f32[2,8,20]{2,1,0} bitcast(sl1)
  d2 = f32[16,24]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  sl2 = f32[16,20]{1,0} slice(d2), slice={[0:16], [0:20]}
  bc2 = f32[2,8,20]{2,1,0} bitcast(sl2)
  s12 = f32[2,8,20]{2,1,0} add(bc1, bc2)
  ROOT out = f32[2,8,20]{2,1,0} add(acc, s12)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto before = module->Clone();

  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);
  VerifyNumericalParity(*before, *module);
}

TEST_F(DotAddReassociatorTest, PreservesVectorBiasPairedWithDot) {
  const absl::string_view hlo = R"(
HloModule m

ENTRY main {
  a1 = f32[16,32]{1,0} parameter(0)
  b1 = f32[32,24]{1,0} parameter(1)
  a2 = f32[16,32]{1,0} parameter(2)
  b2 = f32[32,24]{1,0} parameter(3)
  vec = f32[24]{0} parameter(4)
  acc = f32[16,24]{1,0} parameter(5)
  d1 = f32[16,24]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  bcast = f32[16,24]{1,0} broadcast(vec), dimensions={1}
  d1_bias = f32[16,24]{1,0} add(d1, bcast)
  d2 = f32[16,24]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  s12 = f32[16,24]{1,0} add(d1_bias, d2)
  ROOT out = f32[16,24]{1,0} add(acc, s12)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  auto before = module->Clone();

  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);
  VerifyNumericalParity(*before, *module);

  GemmRewriter gemm_rewriter(se::CudaComputeCapability::Hopper(),
                             se::SemanticVersion{12, 4, 0});
  TF_ASSERT_OK_AND_ASSIGN(bool rewritten, gemm_rewriter.Run(module.get()));
  EXPECT_TRUE(rewritten);
  // Vector bias + both matrix adds all fuse: 0 adds left!
  EXPECT_EQ(CountOpcodes(*module, HloOpcode::kAdd), 0);
  EXPECT_EQ(CountBetaOneGemms(*module), 2);
}

TEST_F(DotAddReassociatorTest, RespectsIntegerTypesAndControlDependencies) {
  const absl::string_view int_hlo = R"(
HloModule m

ENTRY main {
  a1 = s32[8,8]{1,0} parameter(0)
  b1 = s32[8,8]{1,0} parameter(1)
  a2 = s32[8,8]{1,0} parameter(2)
  b2 = s32[8,8]{1,0} parameter(3)
  acc = s32[8,8]{1,0} parameter(4)
  d1 = s32[8,8]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = s32[8,8]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  s12 = s32[8,8]{1,0} add(d1, d2)
  ROOT out = s32[8,8]{1,0} add(acc, s12)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto int_mod, ParseAndReturnVerifiedModule(int_hlo));
  DotAddReassociator pass;
  TF_ASSERT_OK_AND_ASSIGN(bool int_changed, pass.Run(int_mod.get()));
  EXPECT_FALSE(int_changed);

  const absl::string_view ctrl_hlo = R"(
HloModule m

ENTRY main {
  a1 = f32[8,8]{1,0} parameter(0)
  b1 = f32[8,8]{1,0} parameter(1)
  a2 = f32[8,8]{1,0} parameter(2)
  b2 = f32[8,8]{1,0} parameter(3)
  acc = f32[8,8]{1,0} parameter(4)
  d1 = f32[8,8]{1,0} dot(a1, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = f32[8,8]{1,0} dot(a2, b2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  s12 = f32[8,8]{1,0} add(d1, d2), control-predecessors={acc}
  ROOT out = f32[8,8]{1,0} add(acc, s12)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto ctrl_mod,
                          ParseAndReturnVerifiedModule(ctrl_hlo));
  TF_ASSERT_OK_AND_ASSIGN(bool ctrl_changed, pass.Run(ctrl_mod.get()));
  EXPECT_FALSE(ctrl_changed);
}

}  // namespace
}  // namespace xla::gpu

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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/dot_bf16_demotion.h"
#include "xla/error_spec.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/simplifiers/convert_mover.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/tests/literal_test_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

namespace op = ::xla::testing::opcode_matchers;
using ::testing::HasSubstr;
using ::testing::Not;

class DotBf16DemotionWhileTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> RunPass(
      absl::string_view hlo, bool expect_changed) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo));
    ABSL_ASSIGN_OR_RETURN(
        bool changed,
        DotBf16Demotion(se::CudaComputeCapability::Ampere()).Run(module.get()));
    EXPECT_EQ(changed, expect_changed);
    return module;
  }
};

TEST_F(DotBf16DemotionWhileTest,
       ForwardsLoopInvariantBf16WeightAndDropsDeadF32Slot) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    body {
      t = (s32[], bf16[2,4,8], f32[8,16], f32[4,16]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      xs = bf16[2,4,8] get-tuple-element(t), index=1
      w_f32 = f32[8,16] get-tuple-element(t), index=2
      acc = f32[4,16] get-tuple-element(t), index=3
      c0 = s32[] constant(0)
      ds = bf16[1,4,8] dynamic-slice(xs, i, c0, c0), dynamic_slice_sizes={1,4,8}
      x_bf16 = bf16[4,8] reshape(ds)
      x_f32 = f32[4,8] convert(x_bf16)
      d = f32[4,16] dot(x_f32, w_f32), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      next_acc = f32[4,16] add(acc, d)
      c1 = s32[] constant(1)
      next_i = s32[] add(i, c1)
      ROOT out = (s32[], bf16[2,4,8], f32[8,16], f32[4,16]) tuple(next_i, xs, w_f32, next_acc)
    }

    cond {
      t = (s32[], bf16[2,4,8], f32[8,16], f32[4,16]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      dead_w = f32[8,16] get-tuple-element(t), index=2
      lim = s32[] constant(2)
      ROOT cmp = pred[] compare(i, lim), direction=LT
    }

    ENTRY main {
      c0 = s32[] constant(0)
      xs = bf16[2,4,8] parameter(0)
      w = bf16[8,16] parameter(1)
      acc0 = f32[4,16] parameter(2)
      w_f32 = f32[8,16] convert(w)
      init = (s32[], bf16[2,4,8], f32[8,16], f32[4,16]) tuple(c0, xs, w_f32, acc0)
      loop = (s32[], bf16[2,4,8], f32[8,16], f32[4,16]) while(init), condition=cond, body=body
      dead_w_out = f32[8,16] get-tuple-element(loop), index=2
      ROOT res = f32[4,16] get-tuple-element(loop), index=3
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto orig_module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto module, RunPass(kHlo, /*expect_changed=*/true));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(module->Verify());

  // The F32 weight slot and outer bf16->f32 convert must be completely gone,
  // and the dot inside `body` must take bf16 operands directly.
  EXPECT_THAT(module->ToString(), Not(HasSubstr("f32[8,16]")));
  EXPECT_THAT(module->ToString(), Not(HasSubstr("f32[4,8]")));
  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  const HloInstruction* dot = nullptr;
  for (const HloInstruction* inst : body->instructions()) {
    if (inst->opcode() == HloOpcode::kDot) {
      dot = inst;
    }
  }
  ASSERT_NE(dot, nullptr);
  EXPECT_EQ(dot->operand(0)->shape().element_type(), BF16);
  EXPECT_EQ(dot->operand(1)->shape().element_type(), BF16);
  EXPECT_EQ(dot->shape().element_type(), F32);

  // Verify bit-accurate numerical parity via HloEvaluator.
  Literal xs = LiteralUtil::CreateR3<bfloat16>(
      {{{bfloat16(0.5f), bfloat16(-1.0f), bfloat16(0.25f), bfloat16(1.5f),
         bfloat16(-0.5f), bfloat16(0.75f), bfloat16(0.125f), bfloat16(-0.25f)},
        {bfloat16(1.0f), bfloat16(0.5f), bfloat16(-0.5f), bfloat16(0.25f),
         bfloat16(0.5f), bfloat16(-0.25f), bfloat16(1.0f), bfloat16(0.5f)},
        {bfloat16(-0.75f), bfloat16(0.25f), bfloat16(0.5f), bfloat16(-1.0f),
         bfloat16(0.25f), bfloat16(0.5f), bfloat16(-0.5f), bfloat16(0.75f)},
        {bfloat16(0.25f), bfloat16(1.0f), bfloat16(-0.25f), bfloat16(0.5f),
         bfloat16(-0.75f), bfloat16(0.25f), bfloat16(0.5f), bfloat16(-1.0f)}},
       {{bfloat16(-0.25f), bfloat16(0.5f), bfloat16(1.0f), bfloat16(-0.5f),
         bfloat16(0.75f), bfloat16(-0.5f), bfloat16(0.25f), bfloat16(1.0f)},
        {bfloat16(0.5f), bfloat16(-0.75f), bfloat16(0.25f), bfloat16(1.0f),
         bfloat16(-0.25f), bfloat16(0.5f), bfloat16(-1.0f), bfloat16(0.25f)},
        {bfloat16(1.0f), bfloat16(0.25f), bfloat16(-0.75f), bfloat16(0.5f),
         bfloat16(0.5f), bfloat16(1.0f), bfloat16(-0.25f), bfloat16(-0.5f)},
        {bfloat16(-0.5f), bfloat16(0.75f), bfloat16(0.5f), bfloat16(-0.25f),
         bfloat16(1.0f), bfloat16(-0.75f), bfloat16(0.5f), bfloat16(0.25f)}}});
  Literal w = LiteralUtil::CreateFullWithDescendingLayout<bfloat16>(
      {8, 16}, bfloat16(0.25f));
  Literal acc0 = LiteralUtil::CreateFullWithDescendingLayout<float>(
      {4, 16}, 0.0f);
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       HloEvaluator().Evaluate(*orig_module, {&xs, &w, &acc0}));
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       HloEvaluator().Evaluate(*module, {&xs, &w, &acc0}));
  EXPECT_TRUE(LiteralTestUtil::Near(expected, actual, ErrorSpec{1e-5, 1e-5}));
}

TEST_F(DotBf16DemotionWhileTest,
       AppendsBf16PassthroughWhenF32SlotStillHasNonDemotableUser) {
  // Models region_420.656 (TTT cross-entropy backward-2): `w_f32` feeds both
  // `h @ w` (BOTH_BF16 -> demoted to bf16) and `z_bar @ w.T` (ONE_BF16 ->
  // keeps pre-converted `w_f32` so no convert is hoisted into the loop).
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    body {
      t = (s32[], bf16[4,8], f32[8,16], f32[4,8]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      x_bf16 = bf16[4,8] get-tuple-element(t), index=1
      w_f32 = f32[8,16] get-tuple-element(t), index=2
      acc = f32[4,8] get-tuple-element(t), index=3
      x_f32 = f32[4,8] convert(x_bf16)
      logits = f32[4,16] dot(x_f32, w_f32), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      p = f32[4,16] exponential(logits)
      dx = f32[4,8] dot(p, w_f32), lhs_contracting_dims={1}, rhs_contracting_dims={1}
      next_acc = f32[4,8] add(acc, dx)
      c1 = s32[] constant(1)
      next_i = s32[] add(i, c1)
      ROOT out = (s32[], bf16[4,8], f32[8,16], f32[4,8]) tuple(next_i, x_bf16, w_f32, next_acc)
    }

    cond {
      t = (s32[], bf16[4,8], f32[8,16], f32[4,8]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      lim = s32[] constant(2)
      ROOT cmp = pred[] compare(i, lim), direction=LT
    }

    ENTRY main {
      c0 = s32[] constant(0)
      x = bf16[4,8] parameter(0)
      w = bf16[8,16] parameter(1)
      acc0 = f32[4,8] parameter(2)
      w_f32 = f32[8,16] convert(w)
      init = (s32[], bf16[4,8], f32[8,16], f32[4,8]) tuple(c0, x, w_f32, acc0)
      loop = (s32[], bf16[4,8], f32[8,16], f32[4,8]) while(init), condition=cond, body=body
      ROOT res = f32[4,8] get-tuple-element(loop), index=3
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, RunPass(kHlo, /*expect_changed=*/true));
  ASSERT_OK(module->Verify());

  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  int bf16_dots = 0;
  int f32_dots = 0;
  for (const HloInstruction* inst : body->instructions()) {
    if (inst->opcode() == HloOpcode::kDot) {
      if (inst->operand(0)->shape().element_type() == BF16 &&
          inst->operand(1)->shape().element_type() == BF16) {
        ++bf16_dots;
      } else {
        ++f32_dots;
      }
    }
  }
  EXPECT_EQ(bf16_dots, 1);
  EXPECT_EQ(f32_dots, 1);
  // Tuple has 5 slots (original 4 + appended bf16[8,16] passthrough).
  EXPECT_EQ(body->parameter_instruction(0)->shape().tuple_shapes().size(), 5);
  EXPECT_EQ(body->parameter_instruction(0)->shape().tuple_shapes(4).element_type(),
            BF16);
}

TEST_F(DotBf16DemotionWhileTest,
       HandlesSharedDeduplicatedWhileBodyAcrossMultipleCallers) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    body {
      t = (s32[], bf16[4,8], f32[8,16], f32[4,16]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      x_bf16 = bf16[4,8] get-tuple-element(t), index=1
      w_f32 = f32[8,16] get-tuple-element(t), index=2
      acc = f32[4,16] get-tuple-element(t), index=3
      x_f32 = f32[4,8] convert(x_bf16)
      d = f32[4,16] dot(x_f32, w_f32), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      next_acc = f32[4,16] add(acc, d)
      c1 = s32[] constant(1)
      next_i = s32[] add(i, c1)
      ROOT out = (s32[], bf16[4,8], f32[8,16], f32[4,16]) tuple(next_i, x_bf16, w_f32, next_acc)
    }

    cond {
      t = (s32[], bf16[4,8], f32[8,16], f32[4,16]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      lim = s32[] constant(2)
      ROOT cmp = pred[] compare(i, lim), direction=LT
    }

    ENTRY main {
      c0 = s32[] constant(0)
      x0 = bf16[4,8] parameter(0)
      x1 = bf16[4,8] parameter(1)
      w0 = bf16[8,16] parameter(2)
      w1 = bf16[8,16] parameter(3)
      acc0 = f32[4,16] parameter(4)
      w0_f32 = f32[8,16] convert(w0)
      w1_f32 = f32[8,16] convert(w1)
      init0 = (s32[], bf16[4,8], f32[8,16], f32[4,16]) tuple(c0, x0, w0_f32, acc0)
      loop0 = (s32[], bf16[4,8], f32[8,16], f32[4,16]) while(init0), condition=cond, body=body
      res0 = f32[4,16] get-tuple-element(loop0), index=3
      init1 = (s32[], bf16[4,8], f32[8,16], f32[4,16]) tuple(c0, x1, w1_f32, res0)
      loop1 = (s32[], bf16[4,8], f32[8,16], f32[4,16]) while(init1), condition=cond, body=body
      ROOT res1 = f32[4,16] get-tuple-element(loop1), index=3
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, RunPass(kHlo, /*expect_changed=*/true));
  ASSERT_OK(HloDCE().Run(module.get()).status());
  ASSERT_OK(module->Verify());
  EXPECT_THAT(module->ToString(), Not(HasSubstr("f32[8,16]")));
}

TEST_F(DotBf16DemotionWhileTest,
       RespectsHighestPrecisionInsideWhileLoop) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    body {
      t = (s32[], bf16[4,8], f32[8,16], f32[4,16]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      x_bf16 = bf16[4,8] get-tuple-element(t), index=1
      w_f32 = f32[8,16] get-tuple-element(t), index=2
      acc = f32[4,16] get-tuple-element(t), index=3
      x_f32 = f32[4,8] convert(x_bf16)
      d = f32[4,16] dot(x_f32, w_f32), lhs_contracting_dims={1}, rhs_contracting_dims={0},
          operand_precision={HIGHEST, HIGHEST}
      next_acc = f32[4,16] add(acc, d)
      c1 = s32[] constant(1)
      next_i = s32[] add(i, c1)
      ROOT out = (s32[], bf16[4,8], f32[8,16], f32[4,16]) tuple(next_i, x_bf16, w_f32, next_acc)
    }

    cond {
      t = (s32[], bf16[4,8], f32[8,16], f32[4,16]) parameter(0)
      i = s32[] get-tuple-element(t), index=0
      lim = s32[] constant(2)
      ROOT cmp = pred[] compare(i, lim), direction=LT
    }

    ENTRY main {
      c0 = s32[] constant(0)
      x = bf16[4,8] parameter(0)
      w = bf16[8,16] parameter(1)
      acc0 = f32[4,16] parameter(2)
      w_f32 = f32[8,16] convert(w)
      init = (s32[], bf16[4,8], f32[8,16], f32[4,16]) tuple(c0, x, w_f32, acc0)
      loop = (s32[], bf16[4,8], f32[8,16], f32[4,16]) while(init), condition=cond, body=body
      ROOT res = f32[4,16] get-tuple-element(loop), index=3
    }
  )hlo";

  ASSERT_OK(RunPass(kHlo, /*expect_changed=*/false));
}

TEST_F(DotBf16DemotionWhileTest, DemotesDynamicSlicePadAndConcatChains) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m
    ENTRY main {
      p0 = bf16[4,8] parameter(0)
      p1 = bf16[4,8] parameter(1)
      idx = s32[] parameter(2)
      c0 = s32[] constant(0)
      z = f32[] constant(0)
      f0 = f32[4,8] convert(p0)
      f1 = f32[4,8] convert(p1)
      cat = f32[8,8] concatenate(f0, f1), dimensions={0}
      ds = f32[4,8] dynamic-slice(cat, idx, c0), dynamic_slice_sizes={4,8}
      padded = f32[8,8] pad(f0, z), padding=0_4x0_0
      ROOT dot = f32[4,8] dot(ds, padded), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, RunPass(kHlo, /*expect_changed=*/true));
  ASSERT_OK(module->Verify());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Dot(op::DynamicSlice(op::Concatenate(op::Parameter(0), op::Parameter(1)),
                               op::Parameter(2), op::Constant()),
              op::Pad(op::Parameter(0), op::Constant())));
}

TEST_F(DotBf16DemotionWhileTest,
       SecondPassAfterConvertMoverDemotesSharedTransposeOfConvert) {
  // Models attention remat2_203.571: `t0 = transpose(convert(q))` is shared
  // with both a BOTH_BF16 dot (`d0`) and a ONE_BF16 dot (`d1`). Pre-ConvertMover
  // DotBf16Demotion must skip `d0` to avoid duplicating `t0`; after ConvertMover
  // moves `convert` past `transpose`, a second DotBf16Demotion demotes `d0`
  // cleanly with zero extra transpose.
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m
    ENTRY main {
      q = bf16[4,8] parameter(0)
      k = bf16[8,16] parameter(1)
      p = f32[4,16] parameter(2)
      cq = f32[4,8] convert(q)
      tq = f32[8,4] transpose(cq), dimensions={1,0}
      ck = f32[8,16] convert(k)
      d0 = f32[4,16] dot(tq, ck), lhs_contracting_dims={0}, rhs_contracting_dims={0}
      d1 = f32[8,16] dot(tq, p), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT out = (f32[4,16], f32[8,16]) tuple(d0, d1)
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  // First pass blocked because `tq` is shared with `d1`.
  ASSERT_OK_AND_ASSIGN(
      bool first_changed,
      DotBf16Demotion(se::CudaComputeCapability::Ampere()).Run(module.get()));
  EXPECT_FALSE(first_changed);

  // ConvertMover turns `transpose(convert(q))` into `convert(transpose(q))`.
  ASSERT_OK(ConvertMover().Run(module.get()).status());

  // Second pass now sees a free BF16 bypass on both operands of `d0`.
  ASSERT_OK_AND_ASSIGN(
      bool second_changed,
      DotBf16Demotion(se::CudaComputeCapability::Ampere()).Run(module.get()));
  EXPECT_TRUE(second_changed);
  ASSERT_OK(module->Verify());

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* d0 = root->operand(0);
  const HloInstruction* d1 = root->operand(1);
  EXPECT_EQ(d0->operand(0)->shape().element_type(), BF16);
  EXPECT_EQ(d0->operand(1)->shape().element_type(), BF16);
  EXPECT_EQ(d1->operand(0)->shape().element_type(), F32);
}

}  // namespace
}  // namespace xla::gpu

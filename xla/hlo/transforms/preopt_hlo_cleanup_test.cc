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

#include "xla/hlo/transforms/preopt_hlo_cleanup.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/scan_tape_remat.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/types.h"

namespace xla {
namespace {

class PreoptHloCleanupTest : public HloHardwareIndependentTestBase {};

TEST_F(PreoptHloCleanupTest, SimplifiesIdentityAndComposedViews) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule view_cleanup

ENTRY main {
  p0 = f32[2,3] parameter(0)
  // Identity broadcast.
  b_id = f32[2,3] broadcast(p0), dimensions={0,1}
  // Composed transpose that cancels to identity.
  t1 = f32[3,2] transpose(b_id), dimensions={1,0}
  t2 = f32[2,3] transpose(t1), dimensions={1,0}
  // Composed reshape chain.
  r1 = f32[6] reshape(t2)
  r2 = f32[3,2] reshape(r1)
  // Broadcast of broadcast.
  s = f32[] constant(1.5)
  bs1 = f32[2] broadcast(s), dimensions={}
  bs2 = f32[3,2] broadcast(bs1), dimensions={1}
  ROOT out = f32[3,2] add(r2, bs2)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  PreoptCleanupReport report = AnalyzePreoptCleanup(*module);
  EXPECT_GT(report.identity_or_composed_views, 0);

  PreoptHloCleanupPass pass;
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  // Verify no transpose remains and only 1 broadcast remains.
  int transposes = 0;
  int broadcasts = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kTranspose) {
      transposes++;
    }
    if (inst->opcode() == HloOpcode::kBroadcast) {
      broadcasts++;
    }
  }
  EXPECT_EQ(transposes, 0);
  EXPECT_EQ(broadcasts, 1);

  Literal arg = LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f},
                                              {4.0f, 5.0f, 6.0f}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual, eval_opt.Evaluate(*module, {&arg}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(PreoptHloCleanupTest, SimplifiesLosslessConvertsAndPreservesLossy) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule convert_cleanup

ENTRY main {
  p_bf16 = bf16[4] parameter(0)
  p_f32 = f32[4] parameter(1)

  // Lossless round-trip: bf16 -> f32 -> bf16 (must be simplified to p_bf16).
  up = f32[4] convert(p_bf16)
  down = bf16[4] convert(up)

  // Lossy round-trip: f32 -> bf16 -> f32 (must NOT be simplified).
  lossy_down = bf16[4] convert(p_f32)
  lossy_up = f32[4] convert(lossy_down)

  ROOT out = (bf16[4], f32[4]) tuple(down, lossy_up)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  PreoptCleanupReport report = AnalyzePreoptCleanup(*module);
  EXPECT_EQ(report.lossless_chained_converts, 1);

  PreoptHloCleanupPass pass;
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  // Tuple elem 0 should be directly p_bf16; tuple elem 1 must remain convert.
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kConvert);

  Literal arg0 = LiteralUtil::CreateR1<bfloat16>(
      {bfloat16(1.0f), bfloat16(-2.5f), bfloat16(3.25f), bfloat16(0.125f)});
  Literal arg1 =
      LiteralUtil::CreateR1<float>({1.0001f, -2.5003f, 3.1415926f, 0.123456f});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg0, &arg1}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       eval_opt.Evaluate(*module, {&arg0, &arg1}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(PreoptHloCleanupTest, CsePureSameCalleeCalls) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule pure_call_cse

tril_helper {
  arg = pred[4,4] parameter(0)
  r = s32[4,4] iota(), iota_dimension=0
  c = s32[4,4] iota(), iota_dimension=1
  ge = pred[4,4] compare(r, c), direction=GE
  f = pred[] constant(false)
  fb = pred[4,4] broadcast(f), dimensions={}
  ROOT sel = pred[4,4] select(ge, arg, fb)
}

ENTRY main {
  t = pred[] constant(true)
  tb = pred[4,4] broadcast(t), dimensions={}
  c1 = pred[4,4] call(tb), to_apply=tril_helper
  c2 = pred[4,4] call(tb), to_apply=tril_helper
  c3 = pred[4,4] call(tb), to_apply=tril_helper
  a1 = pred[4,4] and(c1, c2)
  ROOT out = pred[4,4] and(a1, c3)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  PreoptCleanupReport report = AnalyzePreoptCleanup(*module);
  EXPECT_EQ(report.duplicate_pure_calls, 2);

  PreoptHloCleanupPass pass;
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  int call_count = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kCall) {
      call_count++;
    }
  }
  EXPECT_EQ(call_count, 1);
}

TEST_F(PreoptHloCleanupTest, HoistsCompactNonTrivialWhileLoopInvariant) {
  // Inside while body:
  // - `tril_helper` produces a compact [4,4] mask -> MUST be hoisted.
  // - Expanding `broadcast(mask)` to [2,4,4] -> must NOT be hoisted.
  // - Pure `broadcast(0.0)` zero buffer -> must NOT be hoisted.
  constexpr absl::string_view kHlo = R"hlo(
HloModule while_hoist_test

tril_helper {
  arg = pred[4,4] parameter(0)
  r = s32[4,4] iota(), iota_dimension=0
  c = s32[4,4] iota(), iota_dimension=1
  ge = pred[4,4] compare(r, c), direction=GE
  f = pred[] constant(false)
  fb = pred[4,4] broadcast(f), dimensions={}
  ROOT sel = pred[4,4] select(ge, arg, fb)
}

loop_cond {
  p = (s32[], f32[2,4,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

loop_body {
  p = (s32[], f32[2,4,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[2,4,4] get-tuple-element(p), index=1

  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)

  t = pred[] constant(true)
  tb = pred[4,4] broadcast(t), dimensions={}
  mask = pred[4,4] call(tb), to_apply=tril_helper
  mask_exp = pred[2,4,4] broadcast(mask), dimensions={1,2}

  z = f32[] constant(0.0)
  zb = f32[2,4,4] broadcast(z), dimensions={}
  masked = f32[2,4,4] select(mask_exp, x, zb)
  x_next = f32[2,4,4] add(masked, x)
  ROOT out = (s32[], f32[2,4,4]) tuple(i_next, x_next)
}

ENTRY main {
  x0 = f32[2,4,4] parameter(0)
  c0 = s32[] constant(0)
  init = (s32[], f32[2,4,4]) tuple(c0, x0)
  w = (s32[], f32[2,4,4]) while(init), condition=loop_cond, body=loop_body
  ROOT res = f32[2,4,4] get-tuple-element(w), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  PreoptCleanupReport report = AnalyzePreoptCleanup(*module);
  EXPECT_EQ(report.hoistable_while_invariants, 1);
  EXPECT_EQ(report.hoistable_while_invariant_bytes, 16);

  PreoptHloCleanupPass pass;
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  // `tril_helper` call should now live in ENTRY and no longer in `loop_body`.
  int entry_calls = 0;
  int body_calls = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kCall) {
      entry_calls++;
    }
    if (inst->opcode() == HloOpcode::kWhile) {
      // Tuple grew by exactly 1 slot (pred[4,4]), NOT the expanding [2,4,4]
      // broadcast or the zero broadcast.
      ASSERT_EQ(inst->shape().tuple_shapes().size(), 3);
      EXPECT_EQ(inst->shape().tuple_shapes(2).dimensions().size(), 2);
    }
  }
  for (const HloInstruction* inst :
       module->GetComputationWithName("loop_body")->instructions()) {
    if (inst->opcode() == HloOpcode::kCall) {
      body_calls++;
    }
  }
  EXPECT_EQ(entry_calls, 1);
  EXPECT_EQ(body_calls, 0);

  Literal arg = LiteralUtil::CreateR3<float>(
      {{{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}},
       {{-1, -2, -3, -4}, {2, 3, 4, 5}, {6, 7, 8, 9}, {10, 11, 12, 13}}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual, eval_opt.Evaluate(*module, {&arg}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(PreoptHloCleanupTest, RespectsMaxHoistBytesBound) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule max_hoist_bound

loop_cond {
  p = (s32[], f32[4,4], bf16[4,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

loop_body {
  p = (s32[], f32[4,4], bf16[4,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[4,4] get-tuple-element(p), index=1
  w_bf16 = bf16[4,4] get-tuple-element(p), index=2
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  w_f32 = f32[4,4] convert(w_bf16)
  x_next = f32[4,4] add(x, w_f32)
  ROOT out = (s32[], f32[4,4], bf16[4,4]) tuple(i_next, x_next, w_bf16)
}

ENTRY main {
  x0 = f32[4,4] parameter(0)
  w0 = bf16[4,4] parameter(1)
  c0 = s32[] constant(0)
  init = (s32[], f32[4,4], bf16[4,4]) tuple(c0, x0, w0)
  w = (s32[], f32[4,4], bf16[4,4]) while(init), condition=loop_cond, body=loop_body
  ROOT res = f32[4,4] get-tuple-element(w), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  // f32[4,4] is 64 bytes; bound to 32 bytes so it must NOT be hoisted.
  PreoptCleanupOptions opts;
  opts.max_hoist_bytes = 32;
  PreoptHloCleanupPass pass(opts);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(PreoptHloCleanupTest, ComposesCleanlyWithScanTapeRemat) {
  // PreoptHloCleanupPass hoists tril out of fwd_body, then ScanTapeRematPass
  // still eliminates the mask tape in bwd_body by reusing the hoisted mask!
  constexpr absl::string_view kHlo = R"hlo(
HloModule compose_cleanup_and_remat

tril_helper {
  arg = pred[2,2] parameter(0)
  r = s32[2,2] iota(), iota_dimension=0
  c = s32[2,2] iota(), iota_dimension=1
  ge = pred[2,2] compare(r, c), direction=GE
  f = pred[] constant(false)
  fb = pred[2,2] broadcast(f), dimensions={}
  ROOT sel = pred[2,2] select(ge, arg, fb)
}

fwd_cond {
  p = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

fwd_body {
  p = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[2,2] get-tuple-element(p), index=1
  t_x = f32[3,2,2] get-tuple-element(p), index=2
  t_m = pred[3,2,2] get-tuple-element(p), index=3

  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c0 = s32[] constant(0)

  t = pred[] constant(true)
  tb = pred[2,2] broadcast(t), dimensions={}
  mask = pred[2,2] call(tb), to_apply=tril_helper
  z = f32[] constant(0.0)
  zb = f32[2,2] broadcast(z), dimensions={}
  masked = f32[2,2] select(mask, x, zb)
  x_next = f32[2,2] add(masked, x)

  xr = f32[1,2,2] reshape(x)
  mr = pred[1,2,2] reshape(mask)
  t_x_next = f32[3,2,2] dynamic-update-slice(t_x, xr, i, c0, c0)
  t_m_next = pred[3,2,2] dynamic-update-slice(t_m, mr, i, c0, c0)
  ROOT out = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) tuple(i_next, x_next, t_x_next, t_m_next)
}

bwd_cond {
  p = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

bwd_body {
  p = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[2,2] get-tuple-element(p), index=1
  t_x = f32[3,2,2] get-tuple-element(p), index=2
  t_m = pred[3,2,2] get-tuple-element(p), index=3

  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c0 = s32[] constant(0)
  sx = f32[1,2,2] dynamic-slice(t_x, i, c0, c0), dynamic_slice_sizes={1,2,2}
  sm = pred[1,2,2] dynamic-slice(t_m, i, c0, c0), dynamic_slice_sizes={1,2,2}
  rx = f32[2,2] reshape(sx)
  rm = pred[2,2] reshape(sm)
  z = f32[] constant(0.0)
  zb = f32[2,2] broadcast(z), dimensions={}
  sel = f32[2,2] select(rm, rx, zb)
  acc_next = f32[2,2] add(acc, sel)
  ROOT out = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) tuple(i_next, acc_next, t_x, t_m)
}

ENTRY main {
  x0 = f32[2,2] parameter(0)
  c0 = s32[] constant(0)
  zf = f32[] constant(0.0)
  zb = pred[] constant(false)
  tx0 = f32[3,2,2] broadcast(zf), dimensions={}
  tm0 = pred[3,2,2] broadcast(zb), dimensions={}
  f_init = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) tuple(c0, x0, tx0, tm0)
  w_fwd = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) while(f_init), condition=fwd_cond, body=fwd_body
  x_end = f32[2,2] get-tuple-element(w_fwd), index=1
  tx = f32[3,2,2] get-tuple-element(w_fwd), index=2
  tm = pred[3,2,2] get-tuple-element(w_fwd), index=3
  b_init = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) tuple(c0, x_end, tx, tm)
  w_bwd = (s32[], f32[2,2], f32[3,2,2], pred[3,2,2]) while(b_init), condition=bwd_cond, body=bwd_body
  ROOT res = f32[2,2] get-tuple-element(w_bwd), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  PreoptHloCleanupPass cleanup;
  ASSERT_OK_AND_ASSIGN(bool c1, RunHloPass(&cleanup, module.get()));
  EXPECT_TRUE(c1);

  ScanTapeRematPass remat(/*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  ASSERT_OK_AND_ASSIGN(bool c2, RunHloPass(&remat, module.get()));
  EXPECT_TRUE(c2);

  // Mask tape pred[3,2,2] must be completely gone from both while loops!
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kWhile) {
      for (const Shape& elem : inst->shape().tuple_shapes()) {
        if (elem.dimensions().size() == 3) {
          EXPECT_EQ(elem.element_type(), F32)
              << "Only f32[3,2,2] tape should remain, not pred[3,2,2]";
        }
      }
    }
  }

  Literal arg = LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual, eval_opt.Evaluate(*module, {&arg}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(PreoptHloCleanupTest, EliminatesLosslessConvertAcrossView) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule convert_across_view

ENTRY main {
  p = bf16[2,4] parameter(0)
  up = f32[2,4] convert(p)
  t = f32[4,2] transpose(up), dimensions={1,0}
  ROOT back = bf16[4,2] convert(t)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  PreoptHloCleanupPass pass;
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  int convert_count = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kConvert) {
      ++convert_count;
    }
  }
  EXPECT_EQ(convert_count, 0);

  Literal arg = LiteralUtil::CreateR2<bfloat16>(
      {{bfloat16(1.0f), bfloat16(-2.5f), bfloat16(3.25f), bfloat16(0.5f)},
       {bfloat16(4.0f), bfloat16(5.5f), bfloat16(-6.0f), bfloat16(7.0f)}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual, eval_opt.Evaluate(*module, {&arg}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(PreoptHloCleanupTest,
       HoistsNarrowingWeightCastAndPrunesNowUnusedF32Slot) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule hoist_narrowing_cast_and_prune

loop_cond {
  p = (s32[], bf16[4,4], f32[4,4], f32[4,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

loop_body {
  p = (s32[], bf16[4,4], f32[4,4], f32[4,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = bf16[4,4] get-tuple-element(p), index=1
  w_f32 = f32[4,4] get-tuple-element(p), index=2
  unused_pass = f32[4,4] get-tuple-element(p), index=3
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  w_bf16 = bf16[4,4] convert(w_f32)
  x_next = bf16[4,4] add(x, w_bf16)
  ROOT out = (s32[], bf16[4,4], f32[4,4], f32[4,4]) tuple(i_next, x_next, w_f32, unused_pass)
}

ENTRY main {
  x0 = bf16[4,4] parameter(0)
  w0 = f32[4,4] parameter(1)
  unused0 = f32[4,4] parameter(2)
  c0 = s32[] constant(0)
  init = (s32[], bf16[4,4], f32[4,4], f32[4,4]) tuple(c0, x0, w0, unused0)
  w = (s32[], bf16[4,4], f32[4,4], f32[4,4]) while(init), condition=loop_cond, body=loop_body
  res_x = bf16[4,4] get-tuple-element(w), index=1
  res_unused = f32[4,4] get-tuple-element(w), index=3
  ROOT out = (bf16[4,4], f32[4,4]) tuple(res_x, res_unused)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  // bf16[4,4] is 32 bytes; set general max_hoist_bytes=16 so ONLY the
  // narrowing cast bound (64 bytes) permits hoisting `w_bf16 = convert(w_f32)`.
  // Then Sub-pass 4 prunes BOTH `w_f32` (now dead) AND `unused_pass`
  // (bypassing `res_unused` directly to `unused0`).
  PreoptCleanupOptions opts;
  opts.max_hoist_bytes = 16;
  opts.max_narrowing_cast_hoist_bytes = 64;
  PreoptHloCleanupPass pass(opts);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* while_op = nullptr;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kWhile) {
      while_op = inst;
      break;
    }
  }
  ASSERT_NE(while_op, nullptr);
  // Only (i, x, hoisted w_bf16) remain: 3 slots instead of 4, and no f32 slot!
  EXPECT_EQ(while_op->shape().tuple_shapes().size(), 3);
  for (const Shape& elem : while_op->shape().tuple_shapes()) {
    EXPECT_NE(elem.element_type(), F32);
  }

  Literal x0 = LiteralUtil::CreateFullWithDescendingLayout<bfloat16>(
      {4, 4}, bfloat16(1.0f));
  Literal w0 = LiteralUtil::CreateFullWithDescendingLayout<float>({4, 4}, 2.0f);
  Literal u0 = LiteralUtil::CreateFullWithDescendingLayout<float>({4, 4}, 7.0f);
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&x0, &w0, &u0}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       eval_opt.Evaluate(*module, {&x0, &w0, &u0}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

}  // namespace
}  // namespace xla

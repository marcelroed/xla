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

#include "xla/hlo/transforms/scan_tape_remat.h"

#include <cstdint>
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
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/literal_test_util.h"

namespace xla {
namespace {

class ScanTapeRematTest : public HloHardwareIndependentTestBase {};

TEST_F(ScanTapeRematTest, CrossWhileElementwiseAndCastRemat) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule cross_while_remat

fwd_cond {
  p = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c4 = s32[] constant(4)
  ROOT lt = pred[] compare(i, c4), direction=LT
}

fwd_body {
  p = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[2,3] get-tuple-element(p), index=1
  t_base = f32[4,2,3] get-tuple-element(p), index=2
  t_derived = f32[4,2,3] get-tuple-element(p), index=3

  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c0 = s32[] constant(0)
  scale_s = f32[] constant(2.0)
  scale = f32[2,3] broadcast(scale_s), dimensions={}
  derived = f32[2,3] multiply(x, scale)
  bias_s = f32[] constant(0.5)
  bias = f32[2,3] broadcast(bias_s), dimensions={}
  x_next = f32[2,3] add(derived, bias)

  x_r = f32[1,2,3] reshape(x)
  d_r = f32[1,2,3] reshape(derived)
  t_base_next = f32[4,2,3] dynamic-update-slice(t_base, x_r, i, c0, c0)
  t_derived_next = f32[4,2,3] dynamic-update-slice(t_derived, d_r, i, c0, c0)
  ROOT out = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) tuple(i_next, x_next, t_base_next, t_derived_next)
}

bwd_cond {
  p = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c4 = s32[] constant(4)
  ROOT lt = pred[] compare(i, c4), direction=LT
}

bwd_body {
  p = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[2,3] get-tuple-element(p), index=1
  t_base = f32[4,2,3] get-tuple-element(p), index=2
  t_derived = f32[4,2,3] get-tuple-element(p), index=3

  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c3 = s32[] constant(3)
  rev_i = s32[] subtract(c3, i)
  c0 = s32[] constant(0)

  s_base = f32[1,2,3] dynamic-slice(t_base, rev_i, c0, c0), dynamic_slice_sizes={1,2,3}
  s_derived = f32[1,2,3] dynamic-slice(t_derived, rev_i, c0, c0), dynamic_slice_sizes={1,2,3}
  r_base = f32[2,3] reshape(s_base)
  r_derived = f32[2,3] reshape(s_derived)
  sum = f32[2,3] add(r_base, r_derived)
  acc_next = f32[2,3] add(acc, sum)
  ROOT out = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) tuple(i_next, acc_next, t_base, t_derived)
}

ENTRY main {
  x0 = f32[2,3] parameter(0)
  c0 = s32[] constant(0)
  z = f32[] constant(0.0)
  t0 = f32[4,2,3] broadcast(z), dimensions={}
  t1 = f32[4,2,3] broadcast(z), dimensions={}
  f_init = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) tuple(c0, x0, t0, t1)
  w_fwd = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) while(f_init), condition=fwd_cond, body=fwd_body
  x_out = f32[2,3] get-tuple-element(w_fwd), index=1
  tb = f32[4,2,3] get-tuple-element(w_fwd), index=2
  td = f32[4,2,3] get-tuple-element(w_fwd), index=3
  b_init = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) tuple(c0, x_out, tb, td)
  w_bwd = (s32[], f32[2,3], f32[4,2,3], f32[4,2,3]) while(b_init), condition=bwd_cond, body=bwd_body
  ROOT res = f32[2,3] get-tuple-element(w_bwd), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  ScanTapeAnalysisReport report =
      AnalyzeScanTapes(*module, /*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  EXPECT_EQ(report.cross_while_redundant_tapes, 1);
  EXPECT_EQ(report.intra_while_duplicate_tapes, 0);
  EXPECT_EQ(report.channels.size(), 1);
  EXPECT_EQ(report.channels[0].slice_dim, 0);

  ScanTapeRematPass pass(/*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  // Both while loops should have dropped from 4 tuple elements to 3.
  int while_count = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kWhile) {
      while_count++;
      EXPECT_EQ(inst->shape().tuple_shapes().size(), 3);
    }
  }
  EXPECT_EQ(while_count, 2);

  // Verify exact numerical equivalence via HloEvaluator.
  Literal arg = LiteralUtil::CreateR2<float>({{1.0f, -2.0f, 3.0f},
                                              {0.5f, 4.0f, -1.5f}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual, eval_opt.Evaluate(*module, {&arg}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(ScanTapeRematTest, NonDimZeroSliceDimension) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule non_dim0_slice

fwd_cond {
  p = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c4 = s32[] constant(4)
  ROOT lt = pred[] compare(i, c4), direction=LT
}

fwd_body {
  p = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[2,3] get-tuple-element(p), index=1
  t_base = f32[2,4,3] get-tuple-element(p), index=2
  t_der = f32[2,4,3] get-tuple-element(p), index=3

  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c0 = s32[] constant(0)
  der = f32[2,3] negate(x)
  one_s = f32[] constant(1.0)
  one = f32[2,3] broadcast(one_s), dimensions={}
  x_next = f32[2,3] add(x, one)

  x_r = f32[2,1,3] reshape(x)
  der_r = f32[2,1,3] reshape(der)
  t_base_next = f32[2,4,3] dynamic-update-slice(t_base, x_r, c0, i, c0)
  t_der_next = f32[2,4,3] dynamic-update-slice(t_der, der_r, c0, i, c0)
  ROOT out = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) tuple(i_next, x_next, t_base_next, t_der_next)
}

bwd_cond {
  p = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c4 = s32[] constant(4)
  ROOT lt = pred[] compare(i, c4), direction=LT
}

bwd_body {
  p = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[2,3] get-tuple-element(p), index=1
  t_base = f32[2,4,3] get-tuple-element(p), index=2
  t_der = f32[2,4,3] get-tuple-element(p), index=3

  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c3 = s32[] constant(3)
  rev_i = s32[] subtract(c3, i)
  c0 = s32[] constant(0)

  s_base = f32[2,1,3] dynamic-slice(t_base, c0, rev_i, c0), dynamic_slice_sizes={2,1,3}
  s_der = f32[2,1,3] dynamic-slice(t_der, c0, rev_i, c0), dynamic_slice_sizes={2,1,3}
  r_base = f32[2,3] reshape(s_base)
  r_der = f32[2,3] reshape(s_der)
  diff = f32[2,3] subtract(r_base, r_der)
  acc_next = f32[2,3] add(acc, diff)
  ROOT out = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) tuple(i_next, acc_next, t_base, t_der)
}

ENTRY main {
  x0 = f32[2,3] parameter(0)
  c0 = s32[] constant(0)
  z = f32[] constant(0.0)
  t0 = f32[2,4,3] broadcast(z), dimensions={}
  t1 = f32[2,4,3] broadcast(z), dimensions={}
  f_init = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) tuple(c0, x0, t0, t1)
  w_fwd = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) while(f_init), condition=fwd_cond, body=fwd_body
  x_out = f32[2,3] get-tuple-element(w_fwd), index=1
  tb = f32[2,4,3] get-tuple-element(w_fwd), index=2
  td = f32[2,4,3] get-tuple-element(w_fwd), index=3
  b_init = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) tuple(c0, x_out, tb, td)
  w_bwd = (s32[], f32[2,3], f32[2,4,3], f32[2,4,3]) while(b_init), condition=bwd_cond, body=bwd_body
  ROOT res = f32[2,3] get-tuple-element(w_bwd), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  ScanTapeAnalysisReport report = AnalyzeScanTapes(*module, 0, 24);
  EXPECT_EQ(report.cross_while_redundant_tapes, 1);
  ASSERT_EQ(report.channels.size(), 1);
  EXPECT_EQ(report.channels[0].slice_dim, 1);

  ScanTapeRematPass pass(/*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  Literal arg = LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f},
                                              {-1.0f, 0.5f, 2.5f}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual, eval_opt.Evaluate(*module, {&arg}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(ScanTapeRematTest, IntraWhileDuplicateTapeAcrossMultipleConsumers) {
  // Mirrors metagrad_*_scan's 2nd-order HVP pattern: one producer while writes
  // the exact same per-layer hidden state into two separate tape slots via
  // dynamic_update_index_in_dim helper calls, consumed by two distinct
  // downstream while loops inside a non-entry callee computation.
  constexpr absl::string_view kHlo = R"hlo(
HloModule intra_while_dup

dus_helper {
  base = f32[3,2,4] parameter(0)
  val = f32[2,4] parameter(1)
  idx = s32[] parameter(2)
  r = f32[1,2,4] reshape(val)
  c0 = s32[] constant(0)
  ROOT dus = f32[3,2,4] dynamic-update-slice(base, r, idx, c0, c0)
}

fwd_cond {
  p = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

fwd_body {
  p = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[2,4] get-tuple-element(p), index=1
  t1 = f32[3,2,4] get-tuple-element(p), index=2
  t2 = f32[3,2,4] get-tuple-element(p), index=3
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  two_s = f32[] constant(2.0)
  two = f32[2,4] broadcast(two_s), dimensions={}
  x_next = f32[2,4] multiply(x, two)
  t1_next = f32[3,2,4] call(t1, x, i), to_apply=dus_helper
  t2_next = f32[3,2,4] call(t2, x, i), to_apply=dus_helper
  ROOT out = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) tuple(i_next, x_next, t1_next, t2_next)
}

cons1_cond {
  p = (s32[], f32[2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

cons1_body {
  p = (s32[], f32[2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[2,4] get-tuple-element(p), index=1
  t = f32[3,2,4] get-tuple-element(p), index=2
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c0 = s32[] constant(0)
  s = f32[1,2,4] dynamic-slice(t, i, c0, c0), dynamic_slice_sizes={1,2,4}
  r = f32[2,4] reshape(s)
  acc_next = f32[2,4] add(acc, r)
  ROOT out = (s32[], f32[2,4], f32[3,2,4]) tuple(i_next, acc_next, t)
}

cons2_cond {
  p = (s32[], f32[2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

cons2_body {
  p = (s32[], f32[2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[2,4] get-tuple-element(p), index=1
  t = f32[3,2,4] get-tuple-element(p), index=2
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c2 = s32[] constant(2)
  rev = s32[] subtract(c2, i)
  c0 = s32[] constant(0)
  s = f32[1,2,4] dynamic-slice(t, rev, c0, c0), dynamic_slice_sizes={1,2,4}
  r = f32[2,4] reshape(s)
  acc_next = f32[2,4] subtract(acc, r)
  ROOT out = (s32[], f32[2,4], f32[3,2,4]) tuple(i_next, acc_next, t)
}

remat_callee {
  x0 = f32[2,4] parameter(0)
  c0 = s32[] constant(0)
  z = f32[] constant(0.0)
  tb1 = f32[3,2,4] broadcast(z), dimensions={}
  tb2 = f32[3,2,4] broadcast(z), dimensions={}
  f_init = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) tuple(c0, x0, tb1, tb2)
  w_fwd = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) while(f_init), condition=fwd_cond, body=fwd_body
  x_end = f32[2,4] get-tuple-element(w_fwd), index=1
  tape1 = f32[3,2,4] get-tuple-element(w_fwd), index=2
  tape2 = f32[3,2,4] get-tuple-element(w_fwd), index=3

  c1_init = (s32[], f32[2,4], f32[3,2,4]) tuple(c0, x_end, tape1)
  w_c1 = (s32[], f32[2,4], f32[3,2,4]) while(c1_init), condition=cons1_cond, body=cons1_body
  r1 = f32[2,4] get-tuple-element(w_c1), index=1

  c2_init = (s32[], f32[2,4], f32[3,2,4]) tuple(c0, r1, tape2)
  w_c2 = (s32[], f32[2,4], f32[3,2,4]) while(c2_init), condition=cons2_cond, body=cons2_body
  ROOT res = f32[2,4] get-tuple-element(w_c2), index=1
}

ENTRY main {
  p0 = f32[2,4] parameter(0)
  ROOT out = f32[2,4] call(p0), to_apply=remat_callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  ScanTapeAnalysisReport report = AnalyzeScanTapes(*module, 0, 24);
  EXPECT_EQ(report.intra_while_duplicate_tapes, 1);
  EXPECT_EQ(report.intra_while_duplicate_bytes, 3 * 2 * 4 * sizeof(float));
  ASSERT_EQ(report.channels.size(), 1);
  EXPECT_TRUE(report.channels[0].is_intra_while_duplicate);
  EXPECT_EQ(report.channels[0].producer_slot, 3);
  EXPECT_EQ(report.channels[0].consumer_slot, 2);

  ScanTapeRematPass pass(/*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  // Producer while inside remat_callee should now have 3 tuple slots instead
  // of 4.
  HloComputation* callee = module->GetComputationWithName("remat_callee");
  ASSERT_NE(callee, nullptr);
  HloInstruction* fwd_while = nullptr;
  for (HloInstruction* inst : callee->instructions()) {
    if (inst->opcode() == HloOpcode::kWhile &&
        inst->while_body()->name() == "fwd_body") {
      fwd_while = inst;
    }
  }
  ASSERT_NE(fwd_while, nullptr);
  EXPECT_EQ(fwd_while->shape().tuple_shapes().size(), 3);

  Literal arg = LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f, 4.0f},
                                              {-0.5f, 1.5f, -2.0f, 0.25f}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&arg}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual, eval_opt.Evaluate(*module, {&arg}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(ScanTapeRematTest, IntraWhileDuplicateTapeSkipsMutatedOutput) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule intra_while_dup_mutated

fwd_cond {
  p = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

fwd_body {
  p = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[2,4] get-tuple-element(p), index=1
  t1 = f32[3,2,4] get-tuple-element(p), index=2
  t2 = f32[3,2,4] get-tuple-element(p), index=3
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c0 = s32[] constant(0)
  r = f32[1,2,4] reshape(x)
  t1_next = f32[3,2,4] dynamic-update-slice(t1, r, i, c0, c0)
  t2_next = f32[3,2,4] dynamic-update-slice(t2, r, i, c0, c0)
  ROOT out = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) tuple(i_next, x, t1_next, t2_next)
}

ENTRY main {
  x0 = f32[2,4] parameter(0)
  c0 = s32[] constant(0)
  z = f32[] constant(0.0)
  tb1 = f32[3,2,4] broadcast(z), dimensions={}
  tb2 = f32[3,2,4] broadcast(z), dimensions={}
  f_init = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) tuple(c0, x0, tb1, tb2)
  w_fwd = (s32[], f32[2,4], f32[3,2,4], f32[3,2,4]) while(f_init), condition=fwd_cond, body=fwd_body
  tape1 = f32[3,2,4] get-tuple-element(w_fwd), index=2
  tape2 = f32[3,2,4] get-tuple-element(w_fwd), index=3
  // Mutate tape2 in-place via DUS: must NOT merge tape2 into tape1.
  r0 = f32[1,2,4] reshape(x0)
  mut = f32[3,2,4] dynamic-update-slice(tape2, r0, c0, c0, c0)
  ROOT res = f32[3,2,4] add(tape1, mut)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ScanTapeAnalysisReport report = AnalyzeScanTapes(*module, 0, 24);
  EXPECT_EQ(report.intra_while_duplicate_tapes, 0);

  ScanTapeRematPass pass(/*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ScanTapeRematTest, LoopInvariantConstantAndPassthroughTapeElimination) {
  // Tape 2 holds a loop-invariant passthrough input (scaled), tape 3 holds an
  // iota/compare causal mask, and tape 4 is read TWICE in bwd_body via helper
  // calls with S64 loop indices.
  constexpr absl::string_view kHlo = R"hlo(
HloModule loop_inv_and_s64

where_helper {
  mask_in = pred[2,2] parameter(0)
  scores = f32[2,2] parameter(1)
  zero_s = f32[] constant(0.0)
  zero = f32[2,2] broadcast(zero_s), dimensions={}
  sel = f32[2,2] select(mask_in, scores, zero)
  ROOT t = (f32[2,2], pred[2,2]) tuple(sel, mask_in)
}

fwd_cond {
  p = (s64[], f32[2,2], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) parameter(0)
  i = s64[] get-tuple-element(p), index=0
  c3 = s64[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

fwd_body {
  p = (s64[], f32[2,2], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) parameter(0)
  i = s64[] get-tuple-element(p), index=0
  x = f32[2,2] get-tuple-element(p), index=1
  inv_in = f32[2,2] get-tuple-element(p), index=2
  t_inv = f32[3,2,2] get-tuple-element(p), index=3
  t_mask = pred[3,2,2] get-tuple-element(p), index=4
  t_x = f32[3,2,2] get-tuple-element(p), index=5

  c1 = s64[] constant(1)
  i_next = s64[] add(i, c1)
  c0 = s64[] constant(0)

  // Loop-invariant causal mask via iota + compare + multi-output helper.
  r_idx = s32[2,2] iota(), iota_dimension=0
  c_idx = s32[2,2] iota(), iota_dimension=1
  tril = pred[2,2] compare(r_idx, c_idx), direction=GE
  w = (f32[2,2], pred[2,2]) call(tril, x), to_apply=where_helper
  w_scores = f32[2,2] get-tuple-element(w), index=0
  w_mask = pred[2,2] get-tuple-element(w), index=1

  two_s = f32[] constant(2.0)
  two = f32[2,2] broadcast(two_s), dimensions={}
  inv_scaled = f32[2,2] multiply(inv_in, two)
  x_next = f32[2,2] add(w_scores, inv_scaled)

  inv_r = f32[1,2,2] reshape(inv_scaled)
  mask_r = pred[1,2,2] reshape(w_mask)
  x_r = f32[1,2,2] reshape(x)
  t_inv_next = f32[3,2,2] dynamic-update-slice(t_inv, inv_r, i, c0, c0)
  t_mask_next = pred[3,2,2] dynamic-update-slice(t_mask, mask_r, i, c0, c0)
  t_x_next = f32[3,2,2] dynamic-update-slice(t_x, x_r, i, c0, c0)
  ROOT out = (s64[], f32[2,2], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) tuple(i_next, x_next, inv_in, t_inv_next, t_mask_next, t_x_next)
}

bwd_cond {
  p = (s64[], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) parameter(0)
  i = s64[] get-tuple-element(p), index=0
  c3 = s64[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

bwd_body {
  p = (s64[], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) parameter(0)
  i = s64[] get-tuple-element(p), index=0
  acc = f32[2,2] get-tuple-element(p), index=1
  t_inv = f32[3,2,2] get-tuple-element(p), index=2
  t_mask = pred[3,2,2] get-tuple-element(p), index=3
  t_x = f32[3,2,2] get-tuple-element(p), index=4

  c1 = s64[] constant(1)
  i_next = s64[] add(i, c1)
  c2 = s64[] constant(2)
  rev = s64[] subtract(c2, i)
  c0 = s64[] constant(0)

  // Multi-read of t_inv at the same index rev!
  si1 = f32[1,2,2] dynamic-slice(t_inv, rev, c0, c0), dynamic_slice_sizes={1,2,2}
  si2 = f32[1,2,2] dynamic-slice(t_inv, rev, c0, c0), dynamic_slice_sizes={1,2,2}
  sm = pred[1,2,2] dynamic-slice(t_mask, rev, c0, c0), dynamic_slice_sizes={1,2,2}
  sx = f32[1,2,2] dynamic-slice(t_x, rev, c0, c0), dynamic_slice_sizes={1,2,2}

  ri1 = f32[2,2] reshape(si1)
  ri2 = f32[2,2] reshape(si2)
  rm = pred[2,2] reshape(sm)
  rx = f32[2,2] reshape(sx)
  sum_inv = f32[2,2] add(ri1, ri2)
  chosen = f32[2,2] select(rm, rx, sum_inv)
  acc_next = f32[2,2] add(acc, chosen)
  ROOT out = (s64[], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) tuple(i_next, acc_next, t_inv, t_mask, t_x)
}

ENTRY main {
  x0 = f32[2,2] parameter(0)
  inv0 = f32[2,2] parameter(1)
  c0 = s64[] constant(0)
  zf = f32[] constant(0.0)
  zb = pred[] constant(false)
  t_inv0 = f32[3,2,2] broadcast(zf), dimensions={}
  t_mask0 = pred[3,2,2] broadcast(zb), dimensions={}
  t_x0 = f32[3,2,2] broadcast(zf), dimensions={}
  f_init = (s64[], f32[2,2], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) tuple(c0, x0, inv0, t_inv0, t_mask0, t_x0)
  w_fwd = (s64[], f32[2,2], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) while(f_init), condition=fwd_cond, body=fwd_body
  x_end = f32[2,2] get-tuple-element(w_fwd), index=1
  ti = f32[3,2,2] get-tuple-element(w_fwd), index=3
  tm = pred[3,2,2] get-tuple-element(w_fwd), index=4
  tx = f32[3,2,2] get-tuple-element(w_fwd), index=5
  b_init = (s64[], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) tuple(c0, x_end, ti, tm, tx)
  w_bwd = (s64[], f32[2,2], f32[3,2,2], pred[3,2,2], f32[3,2,2]) while(b_init), condition=bwd_cond, body=bwd_body
  ROOT res = f32[2,2] get-tuple-element(w_bwd), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> reference = module->Clone("ref");

  ScanTapeAnalysisReport report = AnalyzeScanTapes(*module, 0, 24);
  EXPECT_EQ(report.cross_while_redundant_tapes, 2);
  for (const RedundantTapeChannelSummary& ch : report.channels) {
    EXPECT_TRUE(ch.is_loop_invariant);
  }

  ScanTapeRematPass pass(/*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  // w_fwd drops 2 tapes (6 -> 4). w_bwd drops 2 tapes and appends inv0 (5 -> 4).
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kWhile) {
      EXPECT_EQ(inst->shape().tuple_shapes().size(), 4);
    }
  }

  Literal x0 = LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  Literal inv0 = LiteralUtil::CreateR2<float>({{0.5f, -1.0f}, {2.0f, 0.25f}});
  HloEvaluator eval_ref;
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       eval_ref.Evaluate(*reference, {&x0, &inv0}));
  HloEvaluator eval_opt;
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       eval_opt.Evaluate(*module, {&x0, &inv0}));
  EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
}

TEST_F(ScanTapeRematTest, NoOpOnIrreducibleSingleTapeLeavesModuleUntouched) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule irreducible_single_tape

dus_helper {
  base = f32[3,2,2] parameter(0)
  val = f32[2,2] parameter(1)
  idx = s32[] parameter(2)
  r = f32[1,2,2] reshape(val)
  c0 = s32[] constant(0)
  ROOT dus = f32[3,2,2] dynamic-update-slice(base, r, idx, c0, c0)
}

fwd_cond {
  p = (s32[], f32[2,2], f32[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

fwd_body {
  p = (s32[], f32[2,2], f32[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[2,2] get-tuple-element(p), index=1
  t = f32[3,2,2] get-tuple-element(p), index=2
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  x_next = f32[2,2] dot(x, x), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  t_next = f32[3,2,2] call(t, x, i), to_apply=dus_helper
  ROOT out = (s32[], f32[2,2], f32[3,2,2]) tuple(i_next, x_next, t_next)
}

bwd_cond {
  p = (s32[], f32[2,2], f32[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c3 = s32[] constant(3)
  ROOT lt = pred[] compare(i, c3), direction=LT
}

bwd_body {
  p = (s32[], f32[2,2], f32[3,2,2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[2,2] get-tuple-element(p), index=1
  t = f32[3,2,2] get-tuple-element(p), index=2
  c1 = s32[] constant(1)
  i_next = s32[] add(i, c1)
  c0 = s32[] constant(0)
  s = f32[1,2,2] dynamic-slice(t, i, c0, c0), dynamic_slice_sizes={1,2,2}
  r = f32[2,2] reshape(s)
  acc_next = f32[2,2] add(acc, r)
  ROOT out = (s32[], f32[2,2], f32[3,2,2]) tuple(i_next, acc_next, t)
}

ENTRY main {
  x0 = f32[2,2] parameter(0)
  c0 = s32[] constant(0)
  z = f32[] constant(0.0)
  t0 = f32[3,2,2] broadcast(z), dimensions={}
  f_init = (s32[], f32[2,2], f32[3,2,2]) tuple(c0, x0, t0)
  w_fwd = (s32[], f32[2,2], f32[3,2,2]) while(f_init), condition=fwd_cond, body=fwd_body
  x_end = f32[2,2] get-tuple-element(w_fwd), index=1
  t_out = f32[3,2,2] get-tuple-element(w_fwd), index=2
  b_init = (s32[], f32[2,2], f32[3,2,2]) tuple(c0, x_end, t_out)
  w_bwd = (s32[], f32[2,2], f32[3,2,2]) while(b_init), condition=bwd_cond, body=bwd_body
  ROOT res = f32[2,2] get-tuple-element(w_bwd), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ScanTapeAnalysisReport report = AnalyzeScanTapes(*module, 0, 24);
  EXPECT_EQ(report.total_redundant_tapes(), 0);

  ScanTapeRematPass pass(/*min_tape_bytes=*/0, /*max_remat_ops=*/24);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
  // Helper call must not have been speculatively inlined.
  bool found_call = false;
  for (const HloInstruction* inst :
       module->GetComputationWithName("fwd_body")->instructions()) {
    if (inst->opcode() == HloOpcode::kCall) {
      found_call = true;
    }
  }
  EXPECT_TRUE(found_call);
}

}  // namespace
}  // namespace xla

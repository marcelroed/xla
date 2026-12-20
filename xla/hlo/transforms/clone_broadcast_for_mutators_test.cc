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

#include "xla/hlo/transforms/clone_broadcast_for_mutators.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/service/buffer_value.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

int64_t CountCopiesInComputation(const HloComputation& comp) {
  int64_t copies = 0;
  for (const HloInstruction* inst : comp.instructions()) {
    if (inst->opcode() == HloOpcode::kCopy) {
      copies++;
    }
  }
  return copies;
}

int64_t CountCopies(const HloModule& module) {
  int64_t copies = 0;
  for (const HloComputation* comp : module.MakeNonfusionComputations()) {
    copies += CountCopiesInComputation(*comp);
  }
  return copies;
}

class CloneBroadcastForMutatorsTest : public HloHardwareIndependentTestBase {};

TEST_F(CloneBroadcastForMutatorsTest,
       ClonesSharedFillForTwoScattersAndEliminatesCopy) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

fill_body {
  zero = f32[] constant(0)
  ROOT bcast = f32[256,256]{1,0} broadcast(zero), dimensions={}
}

ENTRY main {
  idx = s32[1,1]{1,0} parameter(0)
  upd1 = f32[1,256]{1,0} parameter(1)
  upd2 = f32[1,256]{1,0} parameter(2)
  fill = f32[256,256]{1,0} fusion(), kind=kLoop, calls=fill_body
  computed_upd1 = f32[1,256]{1,0} negate(upd1)
  scatter_a = f32[256,256]{1,0} scatter(fill, idx, computed_upd1),
      update_window_dims={1}, inserted_window_dims={0},
      scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_f32
  computed_upd2 = f32[1,256]{1,0} add(upd2, computed_upd1)
  scatter_b = f32[256,256]{1,0} scatter(fill, idx, computed_upd2),
      update_window_dims={1}, inserted_window_dims={0},
      scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_f32
  ROOT out = (f32[256,256]{1,0}, f32[256,256]{1,0}) tuple(scatter_a, scatter_b)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  HloComputation* entry = module->entry_computation();
  const HloInstruction* scatter_a = entry->GetInstructionWithName("scatter_a");
  const HloInstruction* scatter_b = entry->GetInstructionWithName("scatter_b");
  const HloInstruction* computed_upd1 =
      entry->GetInstructionWithName("computed_upd1");
  const HloInstruction* computed_upd2 =
      entry->GetInstructionWithName("computed_upd2");
  ASSERT_NE(scatter_a, nullptr);
  ASSERT_NE(scatter_b, nullptr);
  EXPECT_NE(scatter_a->operand(0), scatter_b->operand(0));
  EXPECT_EQ(scatter_a->operand(0)->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(scatter_b->operand(0)->opcode(), HloOpcode::kFusion);
  // Both fills are anchored to the latest computed operand of their scatter.
  EXPECT_THAT(scatter_a->operand(0)->control_predecessors(),
              ElementsAre(computed_upd1));
  EXPECT_THAT(scatter_b->operand(0)->control_predecessors(),
              ElementsAre(computed_upd2));

  // Idempotent on second run.
  ASSERT_OK_AND_ASSIGN(changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);

  // CopyInsertion should now insert zero copies for the two scatters.
  AliasInfo alias_info;
  CopyInsertion copy_insertion(&alias_info);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CloneBroadcastForMutatorsTest,
       ClonesWhileInitBroadcastsAndAnchorsAfterPriorWhile) {
  // Models region_264.1333.sunk: while_1 runs first, then while_2 initializes
  // multiple mutated accumulator slots from a shared zero-broadcast fusion.
  // Without anchoring to while_1, ListMemoryScheduler hoists while_2's smaller
  // 0-operand fills before while_1.
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

fill_big_body {
  zero = f32[] constant(0)
  ROOT bcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

fill_med_body {
  zero = f32[] constant(0)
  ROOT bcast = f32[256,256]{1,0} broadcast(zero), dimensions={}
}

cond_1 {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  limit = s32[] constant(2)
  ROOT cmp = pred[] compare(i, limit), direction=LT
}

body_1 {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[512,512]{1,0} get-tuple-element(p), index=1
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  next_x = f32[512,512]{1,0} negate(x)
  ROOT out = (s32[], f32[512,512]{1,0}) tuple(next_i, next_x)
}

cond_2 {
  p = (s32[], f32[512,512]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  limit = s32[] constant(2)
  ROOT cmp = pred[] compare(i, limit), direction=LT
}

body_2 {
  p = (s32[], f32[512,512]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[512,512]{1,0} get-tuple-element(p), index=1
  a0 = f32[256,256]{1,0} get-tuple-element(p), index=2
  a1 = f32[256,256]{1,0} get-tuple-element(p), index=3
  a2 = f32[256,256]{1,0} get-tuple-element(p), index=4
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  na0 = f32[256,256]{1,0} negate(a0)
  na1 = f32[256,256]{1,0} negate(a1)
  na2 = f32[256,256]{1,0} negate(a2)
  ROOT out = (s32[], f32[512,512]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0})
      tuple(next_i, x, na0, na1, na2)
}

ENTRY main {
  zero_i = s32[] constant(0)
  fill_big = f32[512,512]{1,0} fusion(), kind=kLoop, calls=fill_big_body
  init_1 = (s32[], f32[512,512]{1,0}) tuple(zero_i, fill_big)
  while_1 = (s32[], f32[512,512]{1,0}) while(init_1), condition=cond_1, body=body_1
  w1_out = f32[512,512]{1,0} get-tuple-element(while_1), index=1
  fill_med = f32[256,256]{1,0} fusion(), kind=kLoop, calls=fill_med_body
  init_2 = (s32[], f32[512,512]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0})
      tuple(zero_i, w1_out, fill_med, fill_med, fill_med)
  ROOT while_2 = (s32[], f32[512,512]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0})
      while(init_2), condition=cond_2, body=body_2
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  HloComputation* entry = module->entry_computation();
  const HloInstruction* while_1 = entry->GetInstructionWithName("while_1");
  const HloInstruction* init_2 = entry->GetInstructionWithName("init_2");
  ASSERT_NE(while_1, nullptr);
  ASSERT_NE(init_2, nullptr);

  // All 3 medium fills feeding init_2 must be distinct and anchored after
  // while_1.
  const HloInstruction* f0 = init_2->operand(2);
  const HloInstruction* f1 = init_2->operand(3);
  const HloInstruction* f2 = init_2->operand(4);
  EXPECT_NE(f0, f1);
  EXPECT_NE(f1, f2);
  EXPECT_NE(f0, f2);
  EXPECT_THAT(f0->control_predecessors(), Contains(while_1));
  EXPECT_THAT(f1->control_predecessors(), Contains(while_1));
  EXPECT_THAT(f2->control_predecessors(), Contains(while_1));

  // Verify ListMemoryScheduler never hoists any of init_2's fills before
  // while_1.
  AliasInfo alias_info;
  auto size_fn = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), /*pointer_size=*/8);
  };
  ListMemoryScheduler list_scheduler(&alias_info, size_fn);
  ASSERT_OK_AND_ASSIGN(HloSchedule schedule,
                       ScheduleModule(module.get(), list_scheduler));
  ASSERT_OK(schedule.Verify());
  const std::vector<HloInstruction*>& seq =
      schedule.sequence(entry).instructions();
  int pos_w1 = -1;
  int pos_f0 = -1;
  int pos_f1 = -1;
  int pos_f2 = -1;
  for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
    if (seq[i] == while_1) {
      pos_w1 = i;
    } else if (seq[i] == f0) {
      pos_f0 = i;
    } else if (seq[i] == f1) {
      pos_f1 = i;
    } else if (seq[i] == f2) {
      pos_f2 = i;
    }
  }
  ASSERT_GE(pos_w1, 0);
  EXPECT_GT(pos_f0, pos_w1);
  EXPECT_GT(pos_f1, pos_w1);
  EXPECT_GT(pos_f2, pos_w1);
}

TEST_F(CloneBroadcastForMutatorsTest,
       SkipsPassthroughWhileSlotsAndKeepsOriginalForNonMutatingReader) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

cond {
  p = (f32[256,256]{1,0}, f32[256,256]{1,0}) parameter(0)
  ROOT stop = pred[] constant(false)
}

body {
  p = (f32[256,256]{1,0}, f32[256,256]{1,0}) parameter(0)
  pass_through = f32[256,256]{1,0} get-tuple-element(p), index=0
  mutated = f32[256,256]{1,0} get-tuple-element(p), index=1
  updated = f32[256,256]{1,0} negate(mutated)
  ROOT out = (f32[256,256]{1,0}, f32[256,256]{1,0}) tuple(pass_through, updated)
}

ENTRY main {
  zero = f32[] constant(0)
  bcast = f32[256,256]{1,0} broadcast(zero), dimensions={}
  init = (f32[256,256]{1,0}, f32[256,256]{1,0}) tuple(bcast, bcast)
  ROOT loop = (f32[256,256]{1,0}, f32[256,256]{1,0}) while(init),
      condition=cond, body=body
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* orig_bcast =
      module->entry_computation()->GetInstructionWithName("bcast");
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* init =
      module->entry_computation()->GetInstructionWithName("init");
  // Slot 0 is passthrough (non-mutating), so it keeps the original broadcast.
  EXPECT_EQ(init->operand(0), orig_bcast);
  // Slot 1 is mutated, so it gets a fresh cloned broadcast.
  EXPECT_NE(init->operand(1), orig_bcast);
  EXPECT_EQ(init->operand(1)->opcode(), HloOpcode::kBroadcast);
  EXPECT_NE(init->operand(1)->operand(0), orig_bcast->operand(0));
}

TEST_F(CloneBroadcastForMutatorsTest,
       ClonesThroughSingleUserBitcastForDynamicUpdateSlice) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

fill_body {
  zero = f32[] constant(0)
  ROOT bcast = f32[256,256]{1,0} broadcast(zero), dimensions={}
}

ENTRY main {
  upd_a = f32[1,256]{1,0} parameter(0)
  upd_b = f32[256]{0} parameter(1)
  zero_i = s32[] constant(0)
  fill = f32[256,256]{1,0} fusion(), kind=kLoop, calls=fill_body
  flat = f32[65536]{0} bitcast(fill)
  d1 = f32[256,256]{1,0} dynamic-update-slice(fill, upd_a, zero_i, zero_i)
  d2 = f32[65536]{0} dynamic-update-slice(flat, upd_b, zero_i)
  ROOT out = (f32[256,256]{1,0}, f32[65536]{0}) tuple(d1, d2)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  HloComputation* entry = module->entry_computation();
  const HloInstruction* d1 = entry->GetInstructionWithName("d1");
  const HloInstruction* d2 = entry->GetInstructionWithName("d2");
  ASSERT_EQ(d2->operand(0)->opcode(), HloOpcode::kBitcast);
  EXPECT_NE(d1->operand(0), d2->operand(0)->operand(0));

  AliasInfo alias_info;
  CopyInsertion copy_insertion(&alias_info);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CloneBroadcastForMutatorsTest, ClonesForFusedDynamicUpdateSlice) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

fill_body {
  zero = f32[] constant(0)
  ROOT bcast = f32[256,256]{1,0} broadcast(zero), dimensions={}
}

dus_fusion_1 {
  base = f32[256,256]{1,0} parameter(0)
  upd = f32[1,256]{1,0} parameter(1)
  zero = s32[] constant(0)
  flat = f32[65536]{0} bitcast(base)
  flat_upd = f32[256]{0} bitcast(upd)
  ROOT dus = f32[65536]{0} dynamic-update-slice(flat, flat_upd, zero)
}

dus_fusion_2 {
  base = f32[256,256]{1,0} parameter(0)
  upd = f32[1,256]{1,0} parameter(1)
  zero = s32[] constant(0)
  ROOT dus = f32[256,256]{1,0} dynamic-update-slice(base, upd, zero, zero)
}

ENTRY main {
  upd_a = f32[1,256]{1,0} parameter(0)
  upd_b = f32[1,256]{1,0} parameter(1)
  fill = f32[256,256]{1,0} fusion(), kind=kLoop, calls=fill_body
  f1 = f32[65536]{0} fusion(fill, upd_a), kind=kLoop, calls=dus_fusion_1
  f2 = f32[256,256]{1,0} fusion(fill, upd_b), kind=kLoop, calls=dus_fusion_2
  ROOT out = (f32[65536]{0}, f32[256,256]{1,0}) tuple(f1, f2)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  HloComputation* entry = module->entry_computation();
  EXPECT_NE(entry->GetInstructionWithName("f1")->operand(0),
            entry->GetInstructionWithName("f2")->operand(0));
}

TEST_F(CloneBroadcastForMutatorsTest, ClonesForAliasedCustomCall) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

ENTRY main {
  zero = f32[] constant(0)
  bcast = f32[256,256]{1,0} broadcast(zero), dimensions={}
  c1 = f32[256,256]{1,0} custom-call(bcast), custom_call_target="inplace_op",
      output_to_operand_aliasing={{}: (0, {})}
  c2 = f32[256,256]{1,0} custom-call(bcast), custom_call_target="inplace_op",
      output_to_operand_aliasing={{}: (0, {})}
  ROOT out = (f32[256,256]{1,0}, f32[256,256]{1,0}) tuple(c1, c2)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  HloComputation* entry = module->entry_computation();
  EXPECT_NE(entry->GetInstructionWithName("c1")->operand(0),
            entry->GetInstructionWithName("c2")->operand(0));
}

TEST_F(CloneBroadcastForMutatorsTest, ClonesIotaAndConvertedConstantBroadcast) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

ENTRY main {
  u_i = s32[1,256]{1,0} parameter(0)
  u_f = f32[1,256]{1,0} parameter(1)
  zero_i = s32[] constant(0)
  idx = s32[256,256]{1,0} iota(), iota_dimension=0
  d_i1 = s32[256,256]{1,0} dynamic-update-slice(idx, u_i, zero_i, zero_i)
  d_i2 = s32[256,256]{1,0} dynamic-update-slice(idx, u_i, zero_i, zero_i)

  zero_bf16 = bf16[] constant(0)
  zero_f32 = f32[] convert(zero_bf16)
  bcast = f32[256,256]{1,0} broadcast(zero_f32), dimensions={}
  d_f1 = f32[256,256]{1,0} dynamic-update-slice(bcast, u_f, zero_i, zero_i)
  d_f2 = f32[256,256]{1,0} dynamic-update-slice(bcast, u_f, zero_i, zero_i)
  ROOT out = (s32[256,256]{1,0}, s32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,256]{1,0})
      tuple(d_i1, d_i2, d_f1, d_f2)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);

  HloComputation* entry = module->entry_computation();
  EXPECT_NE(entry->GetInstructionWithName("d_i1")->operand(0),
            entry->GetInstructionWithName("d_i2")->operand(0));
  EXPECT_NE(entry->GetInstructionWithName("d_f1")->operand(0),
            entry->GetInstructionWithName("d_f2")->operand(0));
}

TEST_F(CloneBroadcastForMutatorsTest,
       SkipsSmallZeroElementControlDependentAndExcludedThreadFills) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

ENTRY main {
  u_small = f32[1,16]{1,0} parameter(0)
  u_zero = f32[0,256]{1,0} parameter(1)
  u_big = f32[1,256]{1,0} parameter(2)
  zero_i = s32[] constant(0)
  zero_f = f32[] constant(0)

  small_bcast = f32[16,16]{1,0} broadcast(zero_f), dimensions={}
  small_a = f32[16,16]{1,0} dynamic-update-slice(small_bcast, u_small, zero_i, zero_i)
  small_b = f32[16,16]{1,0} dynamic-update-slice(small_bcast, u_small, zero_i, zero_i)

  zero_bcast = f32[0,256]{1,0} broadcast(zero_f), dimensions={}
  z1 = f32[0,256]{1,0} dynamic-update-slice(zero_bcast, u_zero, zero_i, zero_i)
  z2 = f32[0,256]{1,0} dynamic-update-slice(zero_bcast, u_zero, zero_i, zero_i)

  ctrl_bcast = f32[256,256]{1,0} broadcast(zero_f), dimensions={},
      control-predecessors={u_big}
  c1 = f32[256,256]{1,0} dynamic-update-slice(ctrl_bcast, u_big, zero_i, zero_i)
  c2 = f32[256,256]{1,0} dynamic-update-slice(ctrl_bcast, u_big, zero_i, zero_i)

  ROOT out = (f32[16,16]{1,0}, f32[16,16]{1,0}, f32[0,256]{1,0}, f32[0,256]{1,0},
              f32[256,256]{1,0}, f32[256,256]{1,0}) tuple(small_a, small_b, z1, z2, c1, c2)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
  EXPECT_THAT(module->entry_computation()
                  ->GetInstructionWithName("small_bcast")
                  ->control_predecessors(),
              IsEmpty());

  // Also verify execution thread filtering on a cloneable module.
  constexpr absl::string_view kCloneableHlo = R"hlo(
HloModule test_threads
ENTRY main {
  u = f32[1,256]{1,0} parameter(0)
  zero_i = s32[] constant(0)
  zero_f = f32[] constant(0)
  bcast = f32[256,256]{1,0} broadcast(zero_f), dimensions={}
  d1 = f32[256,256]{1,0} dynamic-update-slice(bcast, u, zero_i, zero_i)
  d2 = f32[256,256]{1,0} dynamic-update-slice(bcast, u, zero_i, zero_i)
  ROOT out = (f32[256,256]{1,0}, f32[256,256]{1,0}) tuple(d1, d2)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto thread_mod,
                       ParseAndReturnVerifiedModule(kCloneableHlo));
  ASSERT_OK_AND_ASSIGN(changed, pass.Run(thread_mod.get(), {"other"}));
  EXPECT_FALSE(changed);
}

TEST_F(CloneBroadcastForMutatorsTest,
       ClonesSharedFillInsideWhileBodyAndReducesScheduledPeak) {
  // Models region_608.1330: a shared zero fill inside a while body feeds an
  // early scatter and a late scatter separated by a large intermediate buffer.
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

sum_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

fill_body {
  zero = f32[] constant(0)
  ROOT bcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

cond {
  p = (f32[1,512]{1,0}, f32[]) parameter(0)
  ROOT stop = pred[] constant(false)
}

body {
  p = (f32[1,512]{1,0}, f32[]) parameter(0)
  upd = f32[1,512]{1,0} get-tuple-element(p), index=0
  zero_i = s32[] constant(0)
  one_i = s32[] constant(1)
  init_sum = f32[] constant(0)
  fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=fill_body
  early = f32[512,512]{1,0} dynamic-update-slice(fill, upd, zero_i, zero_i)
  early_sum = f32[] reduce(early, init_sum), dimensions={0,1}, to_apply=sum_f32
  middle = f32[1024,1024]{1,0} broadcast(early_sum), dimensions={}
  middle_sum = f32[] reduce(middle, init_sum), dimensions={0,1}, to_apply=sum_f32
  late_upd = f32[1,512]{1,0} broadcast(middle_sum), dimensions={}
  late = f32[512,512]{1,0} dynamic-update-slice(fill, late_upd, one_i, zero_i)
  late_sum = f32[] reduce(late, init_sum), dimensions={0,1}, to_apply=sum_f32
  ROOT out = (f32[1,512]{1,0}, f32[]) tuple(upd, late_sum)
}

ENTRY main {
  upd = f32[1,512]{1,0} parameter(0)
  acc = f32[] parameter(1)
  init = (f32[1,512]{1,0}, f32[]) tuple(upd, acc)
  ROOT loop = (f32[1,512]{1,0}, f32[]) while(init), condition=cond, body=body
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  AliasInfo alias_info;
  auto size_fn = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), /*pointer_size=*/8);
  };

  auto baseline = module->Clone();
  CopyInsertion baseline_ci(&alias_info);
  ASSERT_OK(baseline_ci.Run(baseline.get()).status());
  const HloComputation* baseline_body = nullptr;
  for (const HloComputation* comp : baseline->MakeNonfusionComputations()) {
    if (comp->name().find("body") == 0) {
      baseline_body = comp;
      break;
    }
  }
  ASSERT_NE(baseline_body, nullptr);
  EXPECT_EQ(CountCopiesInComputation(*baseline_body), 1);
  int64_t baseline_peak = 0;
  ASSERT_OK_AND_ASSIGN(
      HloSchedule baseline_schedule,
      ScheduleModule(baseline.get(), &alias_info, size_fn, {}, &baseline_peak));
  ASSERT_OK(baseline_schedule.Verify());

  CloneBroadcastForMutatorsPass pass(/*min_bytes=*/64 * 1024);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  ASSERT_TRUE(changed);
  CopyInsertion ci(&alias_info);
  ASSERT_OK(ci.Run(module.get()).status());
  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  EXPECT_EQ(CountCopiesInComputation(*body), 0);

  int64_t peak = 0;
  ASSERT_OK_AND_ASSIGN(
      HloSchedule schedule,
      ScheduleModule(module.get(), &alias_info, size_fn, {}, &peak));
  ASSERT_OK(schedule.Verify());
  EXPECT_LT(peak, baseline_peak);
}

}  // namespace
}  // namespace xla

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

#include "xla/backends/gpu/hlo/transforms/while_recurrence_fusion.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/hlo_verifier.h"
#include "xla/literal.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tests/literal_test_util.h"

namespace xla::gpu {
namespace {
using ::testing::HasSubstr;

// Two column tiles per head. The final product contracts across both tiles
// and must be lifted, using a tape of the pre-update state.
constexpr absl::string_view kLoop = R"hlo(
HloModule recurrence

sum {
  l = f32[] parameter(0)
  r = f32[] parameter(1)
  ROOT s = f32[] add(l,r)
}

cond {
  p = (s32[], f32[1,2,128,32], f32[3,1,2,16,32], f32[3,1,2,16,128], f32[3,1,2,16,128], f32[3,1,2,16,32], f32[3,1,2,128], f32[3,1,2,16,16], f32[3,1,2,128]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  limit = s32[] constant(3)
  ROOT keep = pred[] compare(i,limit), direction=LT
}
body {
  p = (s32[], f32[1,2,128,32], f32[3,1,2,16,32], f32[3,1,2,16,128], f32[3,1,2,16,128], f32[3,1,2,16,32], f32[3,1,2,128], f32[3,1,2,16,16], f32[3,1,2,128]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  s = f32[1,2,128,32] get-tuple-element(p), index=1
  o = f32[3,1,2,16,32] get-tuple-element(p), index=2
  grad = f32[3,1,2,16,128] get-tuple-element(p), index=3
  a = f32[3,1,2,16,128] get-tuple-element(p), index=4
  v = f32[3,1,2,16,32] get-tuple-element(p), index=5
  stats = f32[3,1,2,128] get-tuple-element(p), index=6
  weights = f32[3,1,2,16,16] get-tuple-element(p), index=7
  gate = f32[3,1,2,128] get-tuple-element(p), index=8
  z = s32[] constant(0)
  one = s32[] constant(1)
  last = s32[] constant(2)
  rev = s32[] subtract(last,i)
  next = s32[] add(i,one)
  w0 = f32[1,1,2,16,128] dynamic-slice(a,rev,z,z,z,z), dynamic_slice_sizes={1,1,2,16,128}
  w = f32[1,2,16,128] reshape(w0)
  v0 = f32[1,1,2,16,32] dynamic-slice(v,rev,z,z,z,z), dynamic_slice_sizes={1,1,2,16,32}
  value = f32[1,2,16,32] reshape(v0)
  ws = f32[1,2,16,32] dot(w,s), lhs_batch_dims={0,1}, rhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_contracting_dims={2}
  u = f32[1,2,16,32] subtract(value,ws)
  ktu = f32[1,2,128,32] dot(w,u), lhs_batch_dims={0,1}, rhs_batch_dims={0,1}, lhs_contracting_dims={2}, rhs_contracting_dims={2}
  scale0 = f32[1,1,2,128] dynamic-slice(gate,rev,z,z,z), dynamic_slice_sizes={1,1,2,128}
  scale = f32[1,2,128] reshape(scale0)
  factor = f32[1,2,128,32] broadcast(scale), dimensions={0,1,2}
  scaled = f32[1,2,128,32] multiply(s,factor)
  carry = f32[1,2,128,32] add(scaled,ktu)
  us = f32[1,2,16,128] dot(value,s), lhs_batch_dims={0,1}, rhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_contracting_dims={3}
  g = f32[1,1,2,16,128] reshape(us)
  g1 = f32[3,1,2,16,128] dynamic-update-slice(grad,g,rev,z,z,z,z)
  w1 = f32[1,1,2,16,16] dynamic-slice(weights,rev,z,z,z,z), dynamic_slice_sizes={1,1,2,16,16}
  rounded0 = bf16[1,1,2,16,16] convert(w1)
  rounded = bf16[1,2,16,16] reshape(rounded0)
  ub = bf16[1,2,16,32] convert(u)
  projected = bf16[1,2,16,32] dot(rounded,ub), lhs_batch_dims={0,1}, rhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_contracting_dims={2}
  result32 = f32[1,2,16,32] convert(projected)
  t = f32[1,1,2,16,32] reshape(result32)
  prod = f32[1,2,128,32] multiply(s,s)
  fzero = f32[] constant(0)
  stat = f32[1,2,128] reduce(prod,fzero), dimensions={3}, to_apply=sum
  r = f32[1,1,2,128] reshape(stat)
  stats1 = f32[3,1,2,128] dynamic-update-slice(stats,r,rev,z,z,z)
  o1 = f32[3,1,2,16,32] dynamic-update-slice(o,t,rev,z,z,z,z)
  ROOT result = (s32[], f32[1,2,128,32], f32[3,1,2,16,32], f32[3,1,2,16,128], f32[3,1,2,16,128], f32[3,1,2,16,32], f32[3,1,2,128], f32[3,1,2,16,16], f32[3,1,2,128]) tuple(next,carry,o1,g1,a,v,stats1,weights,gate)
}
ENTRY main {
  zero = s32[] constant(0)
  s = f32[1,2,128,32] parameter(0)
  a = f32[3,1,2,16,128] parameter(1)
  v = f32[3,1,2,16,32] parameter(2)
  weights = f32[3,1,2,16,16] parameter(3)
  gate = f32[3,1,2,128] parameter(4)
  init = (s32[], f32[1,2,128,32], f32[3,1,2,16,32], f32[3,1,2,16,128], f32[3,1,2,16,128], f32[3,1,2,16,32], f32[3,1,2,128], f32[3,1,2,16,16], f32[3,1,2,128]) tuple(zero,s,v,a,a,v,gate,weights,gate)
  loop = (s32[], f32[1,2,128,32], f32[3,1,2,16,32], f32[3,1,2,16,128], f32[3,1,2,16,128], f32[3,1,2,16,32], f32[3,1,2,128], f32[3,1,2,16,16], f32[3,1,2,128]) while(init), condition=cond, body=body
  final = f32[1,2,128,32] get-tuple-element(loop), index=1
  out = f32[3,1,2,16,32] get-tuple-element(loop), index=2
  gradients = f32[3,1,2,16,128] get-tuple-element(loop), index=3
  sums = f32[3,1,2,128] get-tuple-element(loop), index=6
  ROOT result = (f32[1,2,128,32], f32[3,1,2,16,32], f32[3,1,2,16,128], f32[3,1,2,128]) tuple(final,out,gradients,sums)
}
)hlo";

class WhileRecurrenceFusionTest : public HloPjRtGpuTestBase {};

TEST_F(WhileRecurrenceFusionTest, PreservesAllOutputsInBothDirections) {
  if (!IsTritonEnabledInBuild() ||
      !device_description().cuda_compute_capability().IsAtLeastAmpere()) {
    GTEST_SKIP() << "Requires Triton and Ampere or newer.";
  }
  for (bool reverse : {false, true}) {
    SCOPED_TRACE(reverse);
    std::string hlo =
        reverse ? std::string(kLoop)
                : absl::StrReplaceAll(
                      kLoop, {{",rev,", ",i,"},
                              {"factor = f32[1,2,128,32] broadcast(scale)",
                               "decay = f32[1,2,128] exponential(scale)\n"
                               "  factor = f32[1,2,128,32] broadcast(decay)"}});
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    // Small dyadic inputs and a time-dependent signed projection keep
    // every product and sum exactly representable, including in TF32.
    std::vector<Literal> args;
    for (auto* parameter :
         module->entry_computation()->parameter_instructions()) {
      args.emplace_back(parameter->shape());
      ASSERT_OK(args.back().PopulateLinear<float>([&](int64_t i) {
        if (parameter->parameter_number() == 4) {
          // exp(0) keeps the forward gate exact.
          if (!reverse) {
            return 0.f;
          }
          return i % 3 == 0 ? -1.f : 1.f;
        }
        if (parameter->parameter_number() == 1 ||
            parameter->parameter_number() == 3) {
          int width = parameter->shape().dimensions(4);
          int row = i / width % 16;
          int head_step = i / (16 * width);
          if (i % width != (row * 7 + head_step + 1) % width) {
            return 0.f;
          }
          return (row + head_step) % 2 == 0 ? 1.f : -1.f;
        }
        return static_cast<float>(i % 17 - 8) / 16;
      }));
    }
    std::vector<const Literal*> inputs = {&args[0], &args[1], &args[2],
                                          &args[3], &args[4]};
    ASSERT_OK_AND_ASSIGN(Literal reference,
                         HloEvaluator().Evaluate(*module, inputs));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         WhileRecurrenceFusion().Run(module.get()));
    ASSERT_TRUE(changed);
    ASSERT_OK(verifier().Run(module.get()).status());
    int kernels = 0;
    for (const HloInstruction* x :
         module->entry_computation()->instructions()) {
      EXPECT_NE(x->opcode(), HloOpcode::kWhile);
      if (x->opcode() != HloOpcode::kCustomCall) {
        continue;
      }
      ++kernels;
      EXPECT_EQ(x->custom_call_target(), "__gpu$xla.gpu.triton");
      EXPECT_THAT(x->raw_backend_config_string(), HasSubstr("scf.for"));
      EXPECT_THAT(x->raw_backend_config_string(), HasSubstr("tt.dot"));
      EXPECT_THAT(x->raw_backend_config_string(), HasSubstr("grid_x = 4"));
      if (!reverse) {
        EXPECT_THAT(x->raw_backend_config_string(), HasSubstr("math.exp"));
      }
    }
    EXPECT_EQ(kernels, 1);
    ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), inputs));
    EXPECT_TRUE(LiteralTestUtil::Equal(reference, result));
  }
}

TEST_F(WhileRecurrenceFusionTest, RoundTripsThroughGpuAot) {
  if (!IsTritonEnabledInBuild() ||
      !device_description().cuda_compute_capability().IsAtLeastAmpere()) {
    GTEST_SKIP() << "Requires Triton and Ampere or newer.";
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kLoop));
  ASSERT_OK_AND_ASSIGN(bool changed, WhileRecurrenceFusion().Run(module.get()));
  ASSERT_TRUE(changed);
  AotCompilationOptions options(stream_executor_platform_id());
  options.set_gpu_topology(GetSingleDeviceGpuTopology("", gpu_target_config()));
  ASSERT_OK_AND_ASSIGN(
      auto results, compiler()->CompileAheadOfTime(std::move(module), options));
  ASSERT_EQ(results.size(), 1);
  ASSERT_OK_AND_ASSIGN(std::string serialized, results[0]->SerializeAsString());
  ASSERT_OK_AND_ASSIGN(auto restored,
                       compiler()->LoadAotCompilationResult(serialized));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       std::move(*restored).LoadExecutable(
                           stream_executor_platform_id(), device_description(),
                           GetDebugOptionsForTest()));
  EXPECT_NE(executable, nullptr);
}

TEST_F(WhileRecurrenceFusionTest, RejectsUnsafeLoops) {
  for (const auto& [from, to] :
       std::vector<std::pair<std::string, std::string>>{
           {"limit = s32[] constant(3)", "limit = s32[] constant(2)"},
           {"last = s32[] constant(2)", "last = s32[] constant(3)"},
           {"next = s32[] add(i,one)", "next = s32[] add(i,last)"},
           {"slice(o,t,rev", "slice(o,t,i"},
           {"slice(v,rev", "slice(v,i"},
           {"slice(v,rev", "slice(o,rev"},
           {"dot(w,s),", "dot(w,s), operand_precision={highest,highest},"},
           {"add(scaled,ktu)", "divide(scaled,ktu)"},
           {"tuple(next,carry,o1,g1,a,v,stats1,weights,gate)",
            "tuple(next,carry,o1,g1,g1,v,stats1,weights,gate)"}}) {
    SCOPED_TRACE(from);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(absl::StrReplaceAll(kLoop, {{from, to}})));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         WhileRecurrenceFusion().Run(module.get()));
    EXPECT_FALSE(changed);
  }
}

}  // namespace
}  // namespace xla::gpu

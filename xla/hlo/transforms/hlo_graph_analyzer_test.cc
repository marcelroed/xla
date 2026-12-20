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

#include "xla/hlo/transforms/hlo_graph_analyzer.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/unrolled_subgraph_outliner.h"
#include "xla/service/hlo_verifier.h"

namespace xla {
namespace {

using ::testing::HasSubstr;

// Strict RFC 8259 JSON syntax validator for verifying HloGraphAnalysisReport::
// ToJson() output without external dependencies.
class SimpleJsonValidator {
 public:
  explicit SimpleJsonValidator(absl::string_view input) : s_(input) {}

  bool Validate() {
    SkipWs();
    if (!ParseValue()) {
      return false;
    }
    SkipWs();
    return pos_ == s_.size();
  }

 private:
  void SkipWs() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' ||
            s_[pos_] == '\t')) {
      ++pos_;
    }
  }

  bool Consume(char c) {
    if (pos_ < s_.size() && s_[pos_] == c) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool ParseValue() {
    SkipWs();
    if (pos_ >= s_.size()) {
      return false;
    }
    char c = s_[pos_];
    if (c == '{') {
      return ParseObject();
    }
    if (c == '[') {
      return ParseArray();
    }
    if (c == '"') {
      return ParseString();
    }
    if (c == 't') {
      return ParseLiteral("true");
    }
    if (c == 'f') {
      return ParseLiteral("false");
    }
    if (c == 'n') {
      return ParseLiteral("null");
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return ParseNumber();
    }
    return false;
  }

  bool ParseLiteral(absl::string_view lit) {
    if (s_.substr(pos_, lit.size()) == lit) {
      pos_ += lit.size();
      return true;
    }
    return false;
  }

  bool ParseString() {
    if (!Consume('"')) {
      return false;
    }
    while (pos_ < s_.size()) {
      unsigned char c = static_cast<unsigned char>(s_[pos_++]);
      if (c == '"') {
        return true;
      }
      if (c < 0x20) {
        return false;
      }
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          return false;
        }
        char esc = s_[pos_++];
        switch (esc) {
          case '"':
          case '\\':
          case '/':
          case 'b':
          case 'f':
          case 'n':
          case 'r':
          case 't':
            break;
          case 'u':
            if (pos_ + 4 > s_.size()) {
              return false;
            }
            for (int i = 0; i < 4; ++i) {
              if (!std::isxdigit(static_cast<unsigned char>(s_[pos_++]))) {
                return false;
              }
            }
            break;
          default:
            return false;
        }
      }
    }
    return false;
  }

  bool ParseNumber() {
    Consume('-');
    if (pos_ >= s_.size()) {
      return false;
    }
    if (s_[pos_] == '0') {
      ++pos_;
    } else if (std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    } else {
      return false;
    }
    if (Consume('.')) {
      if (pos_ >= s_.size() ||
          !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        return false;
      }
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
        ++pos_;
      }
      if (pos_ >= s_.size() ||
          !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        return false;
      }
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    }
    return true;
  }

  bool ParseObject() {
    if (!Consume('{')) {
      return false;
    }
    SkipWs();
    if (Consume('}')) {
      return true;
    }
    while (true) {
      SkipWs();
      if (!ParseString()) {
        return false;
      }
      SkipWs();
      if (!Consume(':')) {
        return false;
      }
      if (!ParseValue()) {
        return false;
      }
      SkipWs();
      if (Consume('}')) {
        return true;
      }
      if (!Consume(',')) {
        return false;
      }
    }
  }

  bool ParseArray() {
    if (!Consume('[')) {
      return false;
    }
    SkipWs();
    if (Consume(']')) {
      return true;
    }
    while (true) {
      if (!ParseValue()) {
        return false;
      }
      SkipWs();
      if (Consume(']')) {
        return true;
      }
      if (!Consume(',')) {
        return false;
      }
    }
  }

  absl::string_view s_;
  size_t pos_ = 0;
};

class HloGraphAnalyzerTest : public HloHardwareIndependentTestBase {};

TEST_F(HloGraphAnalyzerTest, OutlinerPrunesCheapBoundaryOutputsAndVerifies) {
  // 4 identical unrolled layers where each layer computes a heavy dot plus
  // cheap cast/scale/elementwise ops that are ALSO read externally by a
  // downstream consumer. Frontier pruning must evict/rematerialize the cheap
  // boundary outputs so only the materialized dot/residual tensors cross the
  // compilation_unit call boundary.
  constexpr absl::string_view kHlo = R"hlo(
HloModule unrolled_frontier_test

ENTRY main {
  x0 = bf16[8,32] parameter(0)
  w0 = bf16[32,64] parameter(1)
  w1 = bf16[32,64] parameter(2)
  w2 = bf16[32,64] parameter(3)
  w3 = bf16[32,64] parameter(4)
  v0 = bf16[64,32] parameter(5)
  v1 = bf16[64,32] parameter(6)
  v2 = bf16[64,32] parameter(7)
  v3 = bf16[64,32] parameter(8)
  c2 = f32[] constant(2.0)
  b2 = f32[8,32] broadcast(c2), dimensions={}
  c1 = bf16[] constant(1.0)
  b1 = bf16[8,64] broadcast(c1), dimensions={}

  // Layer 0
  x0_f32 = f32[8,32] convert(x0)
  x0_2 = f32[8,32] multiply(x0_f32, b2)
  d0a = bf16[8,64] dot(x0, w0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d0a_f32 = f32[8,64] convert(d0a)
  d0a_s = bf16[8,64] logistic(d0a)
  d0a_silu = bf16[8,64] multiply(d0a, d0a_s)
  d0a_p1 = bf16[8,64] add(d0a_silu, b1)
  d0b = bf16[8,32] dot(d0a_p1, v0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  x1 = bf16[8,32] add(x0, d0b)

  // Layer 1
  x1_f32 = f32[8,32] convert(x1)
  x1_2 = f32[8,32] multiply(x1_f32, b2)
  d1a = bf16[8,64] dot(x1, w1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d1a_f32 = f32[8,64] convert(d1a)
  d1a_s = bf16[8,64] logistic(d1a)
  d1a_silu = bf16[8,64] multiply(d1a, d1a_s)
  d1a_p1 = bf16[8,64] add(d1a_silu, b1)
  d1b = bf16[8,32] dot(d1a_p1, v1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  x2 = bf16[8,32] add(x1, d1b)

  // Layer 2
  x2_f32 = f32[8,32] convert(x2)
  x2_2 = f32[8,32] multiply(x2_f32, b2)
  d2a = bf16[8,64] dot(x2, w2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2a_f32 = f32[8,64] convert(d2a)
  d2a_s = bf16[8,64] logistic(d2a)
  d2a_silu = bf16[8,64] multiply(d2a, d2a_s)
  d2a_p1 = bf16[8,64] add(d2a_silu, b1)
  d2b = bf16[8,32] dot(d2a_p1, v2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  x3 = bf16[8,32] add(x2, d2b)

  // Layer 3
  x3_f32 = f32[8,32] convert(x3)
  x3_2 = f32[8,32] multiply(x3_f32, b2)
  d3a = bf16[8,64] dot(x3, w3), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d3a_f32 = f32[8,64] convert(d3a)
  d3a_s = bf16[8,64] logistic(d3a)
  d3a_silu = bf16[8,64] multiply(d3a, d3a_s)
  d3a_p1 = bf16[8,64] add(d3a_silu, b1)
  d3b = bf16[8,32] dot(d3a_p1, v3), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  x4 = bf16[8,32] add(x3, d3b)

  // Cross-layer external consumers reading BOTH materialized (d*a) AND cheap
  // intermediate (d*a_f32, d*a_s, d*a_silu) tensors from each layer.
  s_da_01 = bf16[8,64] add(d0a, d1a)
  s_da_23 = bf16[8,64] add(d2a, d3a)
  s_da = bf16[8,64] add(s_da_01, s_da_23)

  s_f32_01 = f32[8,64] add(d0a_f32, d1a_f32)
  s_f32_23 = f32[8,64] add(d2a_f32, d3a_f32)
  s_f32 = f32[8,64] add(s_f32_01, s_f32_23)

  s_silu_01 = bf16[8,64] add(d0a_silu, d1a_silu)
  s_silu_23 = bf16[8,64] add(d2a_silu, d3a_silu)
  s_silu = bf16[8,64] add(s_silu_01, s_silu_23)

  s_sig_01 = bf16[8,64] add(d0a_s, d1a_s)
  s_sig_23 = bf16[8,64] add(d2a_s, d3a_s)
  s_sig = bf16[8,64] add(s_sig_01, s_sig_23)

  s_x01 = f32[8,32] add(x0_2, x1_2)
  s_x23 = f32[8,32] add(x2_2, x3_2)
  s_x = f32[8,32] add(s_x01, s_x23)

  ROOT out = (bf16[8,32], bf16[8,64], f32[8,64], bf16[8,64], bf16[8,64], f32[8,32])
             tuple(x4, s_da, s_f32, s_silu, s_sig, s_x)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  UnrolledSubgraphOutlinerConfig cfg;
  cfg.min_block_ops = 5;
  cfg.min_occurrences = 4;
  cfg.min_total_saved_ops = 12;
  cfg.prune_cheap_output_frontier = true;

  UnrolledSubgraphOutliner outliner(cfg);
  ASSERT_OK_AND_ASSIGN(bool changed, outliner.Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_EQ(outliner.last_outlined_blocks().size(), 1);

  const OutlinedBlockSummary& blk = outliner.last_outlined_blocks()[0];
  EXPECT_EQ(blk.instance_count, 4);
  EXPECT_TRUE(blk.profitable);
  // Raw frontier included x_2, d_a, d_a_f32, d_a_silu, x_next (5 outputs);
  // pruned frontier must keep ONLY materialized d_a and x_next (2 outputs).
  EXPECT_GT(blk.raw_output_count, blk.materialized_output_count);
  EXPECT_EQ(blk.materialized_output_count, 2);
  EXPECT_LT(blk.materialized_output_bytes, blk.raw_output_bytes);
  EXPECT_GE(blk.evicted_sink_ops + blk.rematerialized_boundary_outputs, 3);

  // Verify 4 compilation_unit="true" calls exist in ENTRY and HloVerifier
  // passes.
  int outlined_calls = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (inst->opcode() == HloOpcode::kCall &&
        inst->has_frontend_attributes() &&
        inst->frontend_attributes().map().contains("compilation_unit")) {
      outlined_calls++;
    }
  }
  EXPECT_EQ(outlined_calls, 4);

  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision=*/true);
  EXPECT_OK(verifier.Run(module.get()).status());
}

TEST_F(HloGraphAnalyzerTest, OutlinerOutlinesBothForwardAndBackwardLayers) {
  // 4 unrolled FWD layers followed by 4 unrolled BWD layers.
  constexpr absl::string_view kHlo = R"hlo(
HloModule unrolled_fwd_bwd_test

ENTRY main {
  x0 = bf16[8,16] parameter(0)
  dy4 = bf16[8,16] parameter(1)
  w0 = bf16[16,16] parameter(2)
  w1 = bf16[16,16] parameter(3)
  w2 = bf16[16,16] parameter(4)
  w3 = bf16[16,16] parameter(5)
  c = bf16[] constant(0.5)
  bc = bf16[8,16] broadcast(c), dimensions={}

  // 4 FWD layers
  f0_d = bf16[8,16] dot(x0, w0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  f0_t = bf16[8,16] tanh(f0_d)
  f0_m = bf16[8,16] multiply(f0_t, bc)
  f0_a = bf16[8,16] add(f0_m, x0)
  f0_n = bf16[8,16] negate(f0_a)
  x1 = bf16[8,16] subtract(f0_a, f0_n)

  f1_d = bf16[8,16] dot(x1, w1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  f1_t = bf16[8,16] tanh(f1_d)
  f1_m = bf16[8,16] multiply(f1_t, bc)
  f1_a = bf16[8,16] add(f1_m, x1)
  f1_n = bf16[8,16] negate(f1_a)
  x2 = bf16[8,16] subtract(f1_a, f1_n)

  f2_d = bf16[8,16] dot(x2, w2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  f2_t = bf16[8,16] tanh(f2_d)
  f2_m = bf16[8,16] multiply(f2_t, bc)
  f2_a = bf16[8,16] add(f2_m, x2)
  f2_n = bf16[8,16] negate(f2_a)
  x3 = bf16[8,16] subtract(f2_a, f2_n)

  f3_d = bf16[8,16] dot(x3, w3), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  f3_t = bf16[8,16] tanh(f3_d)
  f3_m = bf16[8,16] multiply(f3_t, bc)
  f3_a = bf16[8,16] add(f3_m, x3)
  f3_n = bf16[8,16] negate(f3_a)
  x4 = bf16[8,16] subtract(f3_a, f3_n)

  // 4 BWD layers consuming saved f*_d and cheap f*_t, passing dy backwards.
  b3_m = bf16[8,16] multiply(dy4, f3_t)
  b3_s = bf16[8,16] add(b3_m, f3_d)
  b3_k = bf16[8,16] multiply(b3_s, bc)
  b3_dx = bf16[8,16] dot(b3_k, w3), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  b3_dw = bf16[16,16] dot(x3, b3_k), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  dy3 = bf16[8,16] add(dy4, b3_dx)

  b2_m = bf16[8,16] multiply(dy3, f2_t)
  b2_s = bf16[8,16] add(b2_m, f2_d)
  b2_k = bf16[8,16] multiply(b2_s, bc)
  b2_dx = bf16[8,16] dot(b2_k, w2), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  b2_dw = bf16[16,16] dot(x2, b2_k), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  dy2 = bf16[8,16] add(dy3, b2_dx)

  b1_m = bf16[8,16] multiply(dy2, f1_t)
  b1_s = bf16[8,16] add(b1_m, f1_d)
  b1_k = bf16[8,16] multiply(b1_s, bc)
  b1_dx = bf16[8,16] dot(b1_k, w1), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  b1_dw = bf16[16,16] dot(x1, b1_k), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  dy1 = bf16[8,16] add(dy2, b1_dx)

  b0_m = bf16[8,16] multiply(dy1, f0_t)
  b0_s = bf16[8,16] add(b0_m, f0_d)
  b0_k = bf16[8,16] multiply(b0_s, bc)
  b0_dx = bf16[8,16] dot(b0_k, w0), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  b0_dw = bf16[16,16] dot(x0, b0_k), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  dy0 = bf16[8,16] add(dy1, b0_dx)

  ROOT out = (bf16[8,16], bf16[8,16], bf16[16,16], bf16[16,16], bf16[16,16], bf16[16,16])
             tuple(x4, dy0, b0_dw, b1_dw, b2_dw, b3_dw)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  UnrolledSubgraphOutlinerConfig cfg;
  cfg.min_block_ops = 5;
  cfg.min_occurrences = 4;
  cfg.min_total_saved_ops = 12;

  UnrolledSubgraphOutliner outliner(cfg);
  ASSERT_OK_AND_ASSIGN(bool changed, outliner.Run(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_EQ(outliner.last_outlined_blocks().size(), 2);
  EXPECT_EQ(outliner.last_outlined_blocks()[0].instance_count, 4);
  EXPECT_EQ(outliner.last_outlined_blocks()[1].instance_count, 4);

  // FWD block should prune cheap f*_t (tanh(f*_d)) from its boundary outputs.
  bool saw_pruned_fwd = false;
  for (const OutlinedBlockSummary& blk : outliner.last_outlined_blocks()) {
    if (blk.raw_output_count > blk.materialized_output_count) {
      saw_pruned_fwd = true;
    }
  }
  EXPECT_TRUE(saw_pruned_fwd);

  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision=*/true);
  EXPECT_OK(verifier.Run(module.get()).status());
}

TEST_F(HloGraphAnalyzerTest, ProfitabilityGateRejectsHighOutputBytesAndTiny) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule profitability_gate_test

helper_act {
  p = bf16[8,32] parameter(0)
  a = bf16[8,32] abs(p)
  ROOT out = bf16[8,32] multiply(p, a)
}

ENTRY main {
  x0 = bf16[8,32] parameter(0)
  w0 = bf16[32,32] parameter(1)
  w1 = bf16[32,32] parameter(2)
  w2 = bf16[32,32] parameter(3)

  d0 = bf16[8,32] dot(x0, w0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  a0 = bf16[8,32] call(d0), to_apply=helper_act
  x1 = bf16[8,32] add(x0, a0)

  d1 = bf16[8,32] dot(x1, w1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  a1 = bf16[8,32] call(d1), to_apply=helper_act
  x2 = bf16[8,32] add(x1, a1)

  d2 = bf16[8,32] dot(x2, w2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  a2 = bf16[8,32] call(d2), to_apply=helper_act
  x3 = bf16[8,32] add(x2, a2)

  ROOT out = bf16[8,32] copy(x3)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const std::string before_hlo = module->ToString();

  // Tight output byte cap (256 bytes < 512 bytes for bf16[8,32]) must reject
  // outlining AND leave the module completely unmutated (even helper calls).
  UnrolledSubgraphOutlinerConfig tight_bytes_cfg;
  tight_bytes_cfg.min_block_ops = 3;
  tight_bytes_cfg.min_occurrences = 3;
  tight_bytes_cfg.min_total_saved_ops = 6;
  tight_bytes_cfg.max_output_bytes_per_block = 256;

  ASSERT_OK_AND_ASSIGN(
      std::vector<OutlinedBlockSummary> discovered,
      DiscoverRepeatedUnrolledBlocks(*module, tight_bytes_cfg));
  ASSERT_EQ(discovered.size(), 1);
  EXPECT_FALSE(discovered[0].profitable);
  EXPECT_THAT(discovered[0].profitability_reason,
              HasSubstr("max_output_bytes_per_block"));

  UnrolledSubgraphOutliner outliner(tight_bytes_cfg);
  ASSERT_OK_AND_ASSIGN(bool changed, outliner.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->ToString(), before_hlo);

  // Also verify min_total_saved_ops gate rejects small blocks.
  UnrolledSubgraphOutlinerConfig high_saved_cfg = tight_bytes_cfg;
  high_saved_cfg.max_output_bytes_per_block = 1024 * 1024;
  high_saved_cfg.min_total_saved_ops = 500;
  ASSERT_OK_AND_ASSIGN(std::vector<OutlinedBlockSummary> discovered_small,
                       DiscoverRepeatedUnrolledBlocks(*module, high_saved_cfg));
  ASSERT_EQ(discovered_small.size(), 1);
  EXPECT_FALSE(discovered_small[0].profitable);
  EXPECT_THAT(discovered_small[0].profitability_reason,
              HasSubstr("min_total_saved_ops"));
}

TEST_F(HloGraphAnalyzerTest, DetectsRedundantScanTapes) {
  // Producer while saves BOTH `h` (from dot) AND `h_scaled = 2 * convert(h)`
  // onto tapes read by consumer while. `h_scaled` is redundant and cheaply
  // recomputable from `h`.
  constexpr absl::string_view kHlo = R"hlo(
HloModule scan_tape_test

fwd_cond {
  p = (s32[], bf16[4,64], bf16[4,4,64], f32[4,4,64], bf16[4,64,64]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  lim = s32[] constant(4)
  ROOT lt = pred[] compare(i, lim), direction=LT
}

fwd_body {
  p = (s32[], bf16[4,64], bf16[4,4,64], f32[4,4,64], bf16[4,64,64]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = bf16[4,64] get-tuple-element(p), index=1
  t_h = bf16[4,4,64] get-tuple-element(p), index=2
  t_h2 = f32[4,4,64] get-tuple-element(p), index=3
  ws = bf16[4,64,64] get-tuple-element(p), index=4
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  w_sl = bf16[1,64,64] dynamic-slice(ws, i, c0, c0), dynamic_slice_sizes={1,64,64}
  w = bf16[64,64] reshape(w_sl)
  h = bf16[4,64] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  h_f32 = f32[4,64] convert(h)
  c2 = f32[] constant(2.0)
  b2 = f32[4,64] broadcast(c2), dimensions={}
  h2 = f32[4,64] multiply(h_f32, b2)
  h_r = bf16[1,4,64] reshape(h)
  h2_r = f32[1,4,64] reshape(h2)
  t_h_n = bf16[4,4,64] dynamic-update-slice(t_h, h_r, i, c0, c0)
  t_h2_n = f32[4,4,64] dynamic-update-slice(t_h2, h2_r, i, c0, c0)
  inext = s32[] add(i, c1)
  ROOT out = (s32[], bf16[4,64], bf16[4,4,64], f32[4,4,64], bf16[4,64,64])
             tuple(inext, h, t_h_n, t_h2_n, ws)
}

bwd_cond {
  p = (s32[], f32[4,64], bf16[4,4,64], f32[4,4,64]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  lim = s32[] constant(4)
  ROOT lt = pred[] compare(i, lim), direction=LT
}

bwd_body {
  p = (s32[], f32[4,64], bf16[4,4,64], f32[4,4,64]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[4,64] get-tuple-element(p), index=1
  t_h = bf16[4,4,64] get-tuple-element(p), index=2
  t_h2 = f32[4,4,64] get-tuple-element(p), index=3
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  h_sl = bf16[1,4,64] dynamic-slice(t_h, i, c0, c0), dynamic_slice_sizes={1,4,64}
  h2_sl = f32[1,4,64] dynamic-slice(t_h2, i, c0, c0), dynamic_slice_sizes={1,4,64}
  h = bf16[4,64] reshape(h_sl)
  h_f = f32[4,64] convert(h)
  h2 = f32[4,64] reshape(h2_sl)
  sum1 = f32[4,64] add(h_f, h2)
  acc_n = f32[4,64] add(acc, sum1)
  inext = s32[] add(i, c1)
  ROOT out = (s32[], f32[4,64], bf16[4,4,64], f32[4,4,64])
             tuple(inext, acc_n, t_h, t_h2)
}

ENTRY main {
  x = bf16[4,64] parameter(0)
  ws = bf16[4,64,64] parameter(1)
  c0 = s32[] constant(0)
  z_bf = bf16[] constant(0)
  z_f = f32[] constant(0)
  t_h0 = bf16[4,4,64] broadcast(z_bf), dimensions={}
  t_h20 = f32[4,4,64] broadcast(z_f), dimensions={}
  acc0 = f32[4,64] broadcast(z_f), dimensions={}
  init_f = (s32[], bf16[4,64], bf16[4,4,64], f32[4,4,64], bf16[4,64,64])
           tuple(c0, x, t_h0, t_h20, ws)
  wf = (s32[], bf16[4,64], bf16[4,4,64], f32[4,4,64], bf16[4,64,64])
       while(init_f), condition=fwd_cond, body=fwd_body
  th_out = bf16[4,4,64] get-tuple-element(wf), index=2
  th2_out = f32[4,4,64] get-tuple-element(wf), index=3
  init_b = (s32[], f32[4,64], bf16[4,4,64], f32[4,4,64])
           tuple(c0, acc0, th_out, th2_out)
  wb = (s32[], f32[4,64], bf16[4,4,64], f32[4,4,64])
       while(init_b), condition=bwd_cond, body=bwd_body
  ROOT res = f32[4,64] get-tuple-element(wb), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloGraphAnalyzerConfig cfg;
  cfg.min_scan_tape_bytes = 1024;
  HloGraphAnalyzer analyzer(cfg);
  ASSERT_OK_AND_ASSIGN(HloGraphAnalysisReport rep, analyzer.Analyze(*module));

  EXPECT_EQ(rep.redundant_scan_tapes, 1);
  EXPECT_EQ(rep.redundant_scan_tape_bytes, 4 * 4 * 64 * 4);
  EXPECT_EQ(rep.redundant_scan_hbm_bytes_per_step, 3 * 4 * 4 * 64 * 4);
  ASSERT_EQ(rep.scan_tape_findings.size(), 1);
  EXPECT_EQ(rep.scan_tape_findings[0].fwd_slot, 3);
  EXPECT_EQ(rep.scan_tape_findings[0].bwd_slot, 3);

  bool recommended_scan_remat = false;
  for (const PassRecommendation& rec : rep.RecommendedPasses()) {
    if (rec.pass_name == "scan-tape-remat") {
      recommended_scan_remat = true;
      EXPECT_TRUE(rec.auto_applicable);
      EXPECT_EQ(rec.cli_flag, "--scan_tape_remat");
    }
  }
  EXPECT_TRUE(recommended_scan_remat);
}

TEST_F(HloGraphAnalyzerTest, DetectsSharedBroadcastMutators) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule shared_broadcast_test

ENTRY main {
  upd0 = f32[1,128] parameter(0)
  upd1 = f32[1,128] parameter(1)
  idx = s32[] parameter(2)
  c0 = s32[] constant(0)
  z = f32[] constant(0)
  zeros = f32[256,128] broadcast(z), dimensions={}
  d0 = f32[256,128] dynamic-update-slice(zeros, upd0, idx, c0)
  d1 = f32[256,128] dynamic-update-slice(zeros, upd1, idx, c0)
  ROOT out = (f32[256,128], f32[256,128]) tuple(d0, d1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloGraphAnalyzer analyzer;
  ASSERT_OK_AND_ASSIGN(HloGraphAnalysisReport rep, analyzer.Analyze(*module));

  const int64_t expected_bytes = 256LL * 128 * 4;
  EXPECT_EQ(rep.shared_broadcast_mutator_sites, 1);
  EXPECT_EQ(rep.shared_broadcast_copy_bytes, expected_bytes);
  EXPECT_EQ(rep.shared_broadcast_pinned_vram_bytes, expected_bytes);
  ASSERT_EQ(rep.broadcast_mutator_findings.size(), 1);
  EXPECT_EQ(rep.broadcast_mutator_findings[0].total_uses, 2);
  EXPECT_EQ(rep.broadcast_mutator_findings[0].mutating_uses, 2);

  ASSERT_FALSE(rep.RecommendedPasses().empty());
  EXPECT_EQ(rep.RecommendedPasses()[0].pass_name,
            "clone-broadcast-for-mutators");
  EXPECT_TRUE(rep.RecommendedPasses()[0].auto_applicable);
}

TEST_F(HloGraphAnalyzerTest, DetectsBeta1CublasLtAliasingCopies) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule beta1_alias_copy_test

ENTRY main {
  a = bf16[64,64] parameter(0)
  b = bf16[64,64] parameter(1)
  c = bf16[64,64] parameter(2)
  c_copy = bf16[64,64] copy(c)
  mm = bf16[64,64] custom-call(a, b, c_copy),
       custom_call_target="__cublas$lt$matmul",
       output_to_operand_aliasing={{}: (2, {})}
  ROOT out = (bf16[64,64], bf16[64,64]) tuple(mm, c)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloGraphAnalyzer analyzer;
  ASSERT_OK_AND_ASSIGN(HloGraphAnalysisReport rep, analyzer.Analyze(*module));

  EXPECT_EQ(rep.live_beta1_gemm_copies, 1);
  EXPECT_EQ(rep.live_beta1_gemm_copy_bytes, 64 * 64 * 2);
  ASSERT_EQ(rep.beta1_alias_copy_findings.size(), 1);
  EXPECT_EQ(rep.beta1_alias_copy_findings[0].aliased_operand_index, 2);
  EXPECT_EQ(rep.beta1_alias_copy_findings[0].copy_name, "c_copy");

  bool found_rec = false;
  for (const PassRecommendation& rec : rep.RecommendedPasses()) {
    if (rec.pass_name == "cublaslt-beta1-aliasing-avoidance") {
      found_rec = true;
      EXPECT_FALSE(rec.auto_applicable);
    }
  }
  EXPECT_TRUE(found_rec);
}

TEST_F(HloGraphAnalyzerTest, DetectsLoopInvariantWhileOpsAndTupleHygiene) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule while_hygiene_test

cond {
  p = (s32[], f32[64,64], bf16[64,64], f32[64,64]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  lim = s32[] constant(4)
  ROOT lt = pred[] compare(i, lim), direction=LT
}

body {
  p = (s32[], f32[64,64], bf16[64,64], f32[64,64]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[64,64] get-tuple-element(p), index=1
  w_bf16 = bf16[64,64] get-tuple-element(p), index=2
  unused = f32[64,64] get-tuple-element(p), index=3

  // Repeated cast of loop-invariant passthrough weight.
  w_f32 = f32[64,64] convert(w_bf16)
  // Loop-invariant constant broadcast.
  c2 = f32[] constant(2.0)
  b2 = f32[64,64] broadcast(c2), dimensions={}
  // Loop-invariant iota mask.
  io = s32[64,64] iota(), iota_dimension=0
  io_f = f32[64,64] convert(io)

  t0 = f32[64,64] multiply(w_f32, b2)
  t1 = f32[64,64] add(t0, io_f)
  acc_n = f32[64,64] add(acc, t1)
  c1 = s32[] constant(1)
  inext = s32[] add(i, c1)
  ROOT out = (s32[], f32[64,64], bf16[64,64], f32[64,64])
             tuple(inext, acc_n, w_bf16, unused)
}

ENTRY main {
  acc0 = f32[64,64] parameter(0)
  w = bf16[64,64] parameter(1)
  dead = f32[64,64] parameter(2)
  c0 = s32[] constant(0)
  init = (s32[], f32[64,64], bf16[64,64], f32[64,64]) tuple(c0, acc0, w, dead)
  wloop = (s32[], f32[64,64], bf16[64,64], f32[64,64])
          while(init), condition=cond, body=body
  ROOT res = f32[64,64] get-tuple-element(wloop), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloGraphAnalyzer analyzer;
  ASSERT_OK_AND_ASSIGN(HloGraphAnalysisReport rep, analyzer.Analyze(*module));

  EXPECT_EQ(rep.loop_invariant_constant_broadcasts, 1);
  EXPECT_EQ(rep.loop_invariant_iotas_or_trils, 1);
  EXPECT_EQ(rep.loop_invariant_weight_casts, 1);
  EXPECT_GT(rep.loop_invariant_total_bytes, 0);

  // Slot 3 is completely unused; slots 2 and 3 are passthrough.
  EXPECT_EQ(rep.while_unused_tuple_slots, 1);
  EXPECT_EQ(rep.while_unused_tuple_bytes, 64 * 64 * 4);
  EXPECT_EQ(rep.while_passthrough_tuple_slots, 2);
}

TEST_F(HloGraphAnalyzerTest, DetectsLosslessChainedConvertsAndValidatesJson) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule chained_converts_and_json

ENTRY main {
  x_bf16 = bf16[32,64] parameter(0)
  x_f16 = f16[32,64] parameter(1)
  x_f32 = f32[32,64] parameter(2)

  // Lossless: bf16 -> f32 -> bf16
  bf_mid = f32[32,64] convert(x_bf16)
  bf_back = bf16[32,64] convert(bf_mid)

  // Lossless: f16 -> f32 -> f16
  f16_mid = f32[32,64] convert(x_f16)
  f16_back = f16[32,64] convert(f16_mid)

  // Lossy: f32 -> bf16 -> f32 (must NOT be flagged as lossless!)
  f32_mid = bf16[32,64] convert(x_f32)
  f32_back = f32[32,64] convert(f32_mid)

  ROOT out = (bf16[32,64], f16[32,64], f32[32,64])
             tuple(bf_back, f16_back, f32_back)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloGraphAnalyzer analyzer;
  ASSERT_OK_AND_ASSIGN(HloGraphAnalysisReport rep, analyzer.Analyze(*module));

  EXPECT_EQ(rep.lossless_chained_converts, 2);
  EXPECT_EQ(rep.lossless_chained_convert_bytes, 2 * 32 * 64 * 4);

  std::string text = rep.ToString();
  EXPECT_THAT(text, HasSubstr("[1] Redundant Scan Tapes"));
  EXPECT_THAT(text, HasSubstr("[2] Shared Broadcast Mutators"));
  EXPECT_THAT(text, HasSubstr("[3] Repeated Unrolled Blocks"));
  EXPECT_THAT(text, HasSubstr("[4] Live-Operand beta=1 Copies"));
  EXPECT_THAT(text, HasSubstr("[5] Loop-Invariant While Ops"));
  EXPECT_THAT(text, HasSubstr("[6] Pre-Opt & While Hygiene"));
  EXPECT_THAT(text, HasSubstr("Recommended Passes"));
  EXPECT_THAT(text, HasSubstr("chained-convert-simplifier"));

  std::string json = rep.ToJson();
  SimpleJsonValidator validator(json);
  EXPECT_TRUE(validator.Validate()) << "Invalid JSON:\n" << json;
  EXPECT_THAT(json, HasSubstr("\"module_name\": \"chained_converts_and_json\""));
  EXPECT_THAT(json, HasSubstr("\"lossless_chained_converts\": 2"));
  EXPECT_THAT(json, HasSubstr("\"recommended_passes\":"));
  EXPECT_THAT(json, HasSubstr("\"bf16->f32->bf16\""));
  EXPECT_THAT(json, HasSubstr("\"f16->f32->f16\""));

  // Verify recommendations are sorted in descending impact_score order.
  const std::vector<PassRecommendation>& recs = rep.RecommendedPasses();
  for (size_t i = 1; i < recs.size(); ++i) {
    EXPECT_GE(recs[i - 1].impact_score, recs[i].impact_score);
  }
}

TEST_F(HloGraphAnalyzerTest, HeterogeneousLayersProduceNoFalsePositives) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule hetero_layers_test

ENTRY main {
  x0 = bf16[8,16] parameter(0)
  w0 = bf16[16,24] parameter(1)
  w1 = bf16[24,32] parameter(2)
  w2 = bf16[32,48] parameter(3)
  w3 = bf16[48,64] parameter(4)

  d0 = bf16[8,24] dot(x0, w0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  a0 = bf16[8,24] tanh(d0)
  d1 = bf16[8,32] dot(a0, w1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  a1 = bf16[8,32] tanh(d1)
  d2 = bf16[8,48] dot(a1, w2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  a2 = bf16[8,48] tanh(d2)
  d3 = bf16[8,64] dot(a2, w3), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT out = bf16[8,64] tanh(d3)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  HloGraphAnalyzerConfig cfg;
  cfg.outliner_config.min_block_ops = 2;
  cfg.outliner_config.min_occurrences = 3;
  cfg.outliner_config.min_total_saved_ops = 4;

  HloGraphAnalyzer analyzer(cfg);
  ASSERT_OK_AND_ASSIGN(HloGraphAnalysisReport rep, analyzer.Analyze(*module));
  EXPECT_EQ(rep.unrolled_block_groups, 0);
  EXPECT_EQ(rep.profitable_unrolled_block_groups, 0);
  EXPECT_TRUE(rep.RecommendedPasses().empty());

  UnrolledSubgraphOutliner outliner(cfg.outliner_config);
  ASSERT_OK_AND_ASSIGN(bool changed, outliner.Run(module.get()));
  EXPECT_FALSE(changed);
}

}  // namespace
}  // namespace xla

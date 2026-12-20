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

#include "xla/backends/gpu/hlo/transforms/dot_output_transpose_folding.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;

class DotOutputTransposeFoldingTest : public HloHardwareIndependentTestBase {
 protected:
  void ExpectFolded(absl::string_view hlo, absl::string_view expected) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    EXPECT_THAT(DotOutputTransposeFolding().Run(module.get()),
                IsOkAndHolds(true));
    EXPECT_THAT(RunFileCheck(module->ToString(), expected), IsOkAndHolds(true));
  }

  void ExpectNotFolded(absl::string_view hlo) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    EXPECT_THAT(DotOutputTransposeFolding().Run(module.get()),
                IsOkAndHolds(false));
  }
};

// The attention backward pass of ttt-v0 d512: an f32 GEMM is narrowed to bf16
// and transposed before it is accumulated into a cotangent.
TEST_F(DotOutputTransposeFoldingTest, FoldsThroughConvertOfBatchedDot) {
  ExpectFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[4,4,256,8192]{3,2,1,0} parameter(0)
      rhs = f32[4,4,256,128]{3,2,1,0} parameter(1)
      dot = f32[4,4,8192,128]{3,2,1,0} dot(lhs, rhs),
        lhs_batch_dims={0,1}, lhs_contracting_dims={2},
        rhs_batch_dims={0,1}, rhs_contracting_dims={2}
      convert = bf16[4,4,8192,128]{3,2,1,0} convert(dot)
      ROOT transpose = bf16[4,4,128,8192]{3,2,1,0} transpose(convert),
        dimensions={0,1,3,2}
    })",
               R"(
    // CHECK-DAG:  %[[LHS:.*]] = {{.*}} parameter(0)
    // CHECK-DAG:  %[[RHS:.*]] = {{.*}} parameter(1)
    // CHECK:      %[[DOT:.*]] = f32[4,4,128,8192]{3,2,1,0} dot(%[[RHS]], %[[LHS]]),
    // CHECK-SAME:   lhs_batch_dims={0,1}, lhs_contracting_dims={2},
    // CHECK-SAME:   rhs_batch_dims={0,1}, rhs_contracting_dims={2}
    // CHECK:      ROOT {{.*}} = bf16[4,4,128,8192]{3,2,1,0} convert(%[[DOT]])
    // CHECK-NOT:  transpose
    )");
}

TEST_F(DotOutputTransposeFoldingTest, FoldsThroughSeveralElementwiseLinks) {
  ExpectFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[8,16]{1,0} parameter(0)
      rhs = f32[16,32]{1,0} parameter(1)
      dot = f32[8,32]{1,0} dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      negate = f32[8,32]{1,0} negate(dot)
      convert = bf16[8,32]{1,0} convert(negate)
      ROOT transpose = bf16[32,8]{1,0} transpose(convert), dimensions={1,0}
    })",
               R"(
    // CHECK-DAG:  %[[LHS:.*]] = {{.*}} parameter(0)
    // CHECK-DAG:  %[[RHS:.*]] = {{.*}} parameter(1)
    // CHECK:      %[[DOT:.*]] = f32[32,8]{1,0} dot(%[[RHS]], %[[LHS]]),
    // CHECK-SAME:   lhs_contracting_dims={0}, rhs_contracting_dims={1}
    // CHECK:      %[[NEG:.*]] = f32[32,8]{1,0} negate(%[[DOT]])
    // CHECK:      ROOT {{.*}} = bf16[32,8]{1,0} convert(%[[NEG]])
    )");
}

TEST_F(DotOutputTransposeFoldingTest, FoldsTransposeAppliedToTheDotItself) {
  // The algebraic simplifier folds these as well, as long as the dot is in
  // the form that it considers canonical.
  ExpectFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[4,4,128,64]{3,2,1,0} parameter(0)
      rhs = f32[4,4,256,64]{3,2,1,0} parameter(1)
      dot = f32[4,4,128,256]{3,2,1,0} dot(lhs, rhs),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
      ROOT transpose = f32[4,4,256,128]{3,2,1,0} transpose(dot),
        dimensions={0,1,3,2}
    })",
               R"(
    // CHECK-DAG:  %[[LHS:.*]] = {{.*}} parameter(0)
    // CHECK-DAG:  %[[RHS:.*]] = {{.*}} parameter(1)
    // CHECK:      ROOT {{.*}} = f32[4,4,256,128]{3,2,1,0} dot(%[[RHS]], %[[LHS]]),
    // CHECK-SAME:   lhs_batch_dims={0,1}, lhs_contracting_dims={3},
    // CHECK-SAME:   rhs_batch_dims={0,1}, rhs_contracting_dims={3}
    )");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotFoldIfBatchDimensionsDiffer) {
  // The chunked attention of ttt-v0 d512 without TTT chunking. The batch
  // dimensions of the result follow the lhs. After swapping the operands the
  // dot would need the batch dimensions of an operand rearranged, a transpose
  // of 67 MB that costs more than the one that is folded.
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[4,64,4,128]{3,2,1,0} parameter(0)
      rhs = f32[4,4,256,64]{3,2,1,0} parameter(1)
      dot = f32[4,4,128,256]{3,2,1,0} dot(lhs, rhs),
        lhs_batch_dims={0,2}, lhs_contracting_dims={1},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
      convert = bf16[4,4,128,256]{3,2,1,0} convert(dot)
      ROOT transpose = bf16[4,4,256,128]{3,2,1,0} transpose(convert),
        dimensions={0,1,3,2}
    })");
}

TEST_F(DotOutputTransposeFoldingTest, KeepsOperandPrecisionWithItsOperand) {
  ExpectFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[8,16]{1,0} parameter(0)
      rhs = f32[16,32]{1,0} parameter(1)
      dot = f32[8,32]{1,0} dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        operand_precision={highest,default}
      convert = bf16[8,32]{1,0} convert(dot)
      ROOT transpose = bf16[32,8]{1,0} transpose(convert), dimensions={1,0}
    })",
               R"(
    // CHECK: dot({{.*}}), lhs_contracting_dims={0}, rhs_contracting_dims={1}, operand_precision={default,highest}
    )");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotFoldTransposeOfBatchDimensions) {
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[4,2,256,64]{3,2,1,0} parameter(0)
      rhs = f32[4,2,64,128]{3,2,1,0} parameter(1)
      dot = f32[4,2,256,128]{3,2,1,0} dot(lhs, rhs),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={2}
      convert = bf16[4,2,256,128]{3,2,1,0} convert(dot)
      ROOT transpose = bf16[2,4,256,128]{3,2,1,0} transpose(convert),
        dimensions={1,0,2,3}
    })");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotFoldIfBatchMovesIntoTheMatrix) {
  // The first chunked attention dot of ttt-v0: the transpose interleaves a
  // batch dimension with the non-contracting ones.
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[4,64,4,128]{3,2,1,0} parameter(0)
      rhs = f32[4,4,256,64]{3,2,1,0} parameter(1)
      dot = f32[4,4,128,256]{3,2,1,0} dot(lhs, rhs),
        lhs_batch_dims={0,2}, lhs_contracting_dims={1},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
      ROOT transpose = f32[4,256,4,128]{3,2,1,0} transpose(dot),
        dimensions={0,3,1,2}
    })");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotFoldIfDotHasAnotherUser) {
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[8,16]{1,0} parameter(0)
      rhs = f32[16,32]{1,0} parameter(1)
      dot = f32[8,32]{1,0} dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      convert = bf16[8,32]{1,0} convert(dot)
      transpose = bf16[32,8]{1,0} transpose(convert), dimensions={1,0}
      ROOT tuple = (bf16[32,8]{1,0}, f32[8,32]{1,0}) tuple(transpose, dot)
    })");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotFoldIfLinkHasAnotherUser) {
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[8,16]{1,0} parameter(0)
      rhs = f32[16,32]{1,0} parameter(1)
      dot = f32[8,32]{1,0} dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      convert = bf16[8,32]{1,0} convert(dot)
      transpose = bf16[32,8]{1,0} transpose(convert), dimensions={1,0}
      ROOT tuple = (bf16[32,8]{1,0}, bf16[8,32]{1,0}) tuple(transpose, convert)
    })");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotFoldThroughBinaryElementwise) {
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[8,16]{1,0} parameter(0)
      rhs = f32[16,32]{1,0} parameter(1)
      bias = f32[8,32]{1,0} parameter(2)
      dot = f32[8,32]{1,0} dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      add = f32[8,32]{1,0} add(dot, bias)
      ROOT transpose = f32[32,8]{1,0} transpose(add), dimensions={1,0}
    })");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotFoldMatrixVectorProduct) {
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[4,8,16]{2,1,0} parameter(0)
      rhs = f32[4,16]{1,0} parameter(1)
      dot = f32[4,8]{1,0} dot(lhs, rhs),
        lhs_batch_dims={0}, lhs_contracting_dims={2},
        rhs_batch_dims={0}, rhs_contracting_dims={1}
      convert = bf16[4,8]{1,0} convert(dot)
      ROOT transpose = bf16[8,4]{1,0} transpose(convert), dimensions={1,0}
    })");
}

TEST_F(DotOutputTransposeFoldingTest, DoesNotGiveUpCublasCompatibleLayouts) {
  // cuBLAS can read `lhs` as it is: the batch dimension is physically the most
  // major one. As the rhs of the swapped dot the same holds, but the result of
  // the swapped dot would need the layout of the transpose, which puts the
  // batch dimension in the middle.
  ExpectNotFolded(R"(
    HloModule m
    ENTRY e {
      lhs = f32[4,8,16]{2,1,0} parameter(0)
      rhs = f32[4,16,32]{2,1,0} parameter(1)
      dot = f32[4,8,32]{2,1,0} dot(lhs, rhs),
        lhs_batch_dims={0}, lhs_contracting_dims={2},
        rhs_batch_dims={0}, rhs_contracting_dims={1}
      convert = bf16[4,8,32]{2,1,0} convert(dot)
      ROOT transpose = bf16[4,32,8]{0,2,1} transpose(convert),
        dimensions={0,2,1}
    })");
}

}  // namespace
}  // namespace xla::gpu

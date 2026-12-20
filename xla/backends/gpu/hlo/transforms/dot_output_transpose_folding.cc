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

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// Returns whether `instr` can be recreated on top of a transposed operand: a
// unary elementwise instruction whose only user is the next link of the chain.
bool IsTransposableLink(const HloInstruction* instr) {
  return instr->IsElementwise() && instr->operand_count() == 1 &&
         instr->user_count() == 1 && !instr->HasSideEffect() &&
         instr->shape().IsArray() && !instr->shape().is_unbounded_dynamic() &&
         !instr->HasControlDependencies();
}

// Returns the dimension numbers of the dot with swapped operands if
// `transpose(dot)` with the given permutation equals that dot, i.e. if the
// permutation keeps the batch dimensions in place and exchanges the
// non-contracting dimensions of the lhs with those of the rhs.
//
// The result of a dot holds the batch dimensions, then the non-contracting
// dimensions of the lhs, then those of the rhs.
std::optional<DotDimensionNumbers> SwappedDimensionNumbers(
    const HloDotInstruction& dot, absl::Span<const int64_t> permutation) {
  const DotDimensionNumbers& dnums = dot.dot_dimension_numbers();
  const int64_t num_batch = dnums.lhs_batch_dimensions_size();
  if (dnums.rhs_batch_dimensions_size() != num_batch) {
    return std::nullopt;
  }
  // The batch dimensions of the result are in the order of those of the lhs.
  // If the operands disagree on where their batch dimensions are, the dot with
  // swapped operands needs the batch dimensions of the other operand
  // rearranged, i.e. a transpose of a whole operand instead of the one that is
  // folded.
  for (int64_t i = 0; i < num_batch; ++i) {
    if (dnums.lhs_batch_dimensions(i) != i ||
        dnums.rhs_batch_dimensions(i) != i) {
      return std::nullopt;
    }
  }
  const int64_t num_lhs_free =
      static_cast<int64_t>(dot.operand(0)->shape().dimensions().size()) -
      num_batch - dnums.lhs_contracting_dimensions_size();
  const int64_t num_rhs_free =
      static_cast<int64_t>(dot.operand(1)->shape().dimensions().size()) -
      num_batch - dnums.rhs_contracting_dimensions_size();
  // Only matrix products have anything to exchange.
  if (num_lhs_free <= 0 || num_rhs_free <= 0 ||
      permutation.size() != num_batch + num_lhs_free + num_rhs_free) {
    return std::nullopt;
  }
  for (int64_t i = 0; i < num_batch; ++i) {
    if (permutation[i] != i) {
      return std::nullopt;
    }
  }
  for (int64_t i = 0; i < num_rhs_free; ++i) {
    if (permutation[num_batch + i] != num_batch + num_lhs_free + i) {
      return std::nullopt;
    }
  }
  for (int64_t i = 0; i < num_lhs_free; ++i) {
    if (permutation[num_batch + num_rhs_free + i] != num_batch + i) {
      return std::nullopt;
    }
  }
  DotDimensionNumbers swapped;
  *swapped.mutable_lhs_batch_dimensions() = dnums.rhs_batch_dimensions();
  *swapped.mutable_rhs_batch_dimensions() = dnums.lhs_batch_dimensions();
  *swapped.mutable_lhs_contracting_dimensions() =
      dnums.rhs_contracting_dimensions();
  *swapped.mutable_rhs_contracting_dimensions() =
      dnums.lhs_contracting_dimensions();
  return swapped;
}

// Returns whether cuBLAS can handle the operand and result layouts of `dot` as
// they are. Shapes without a layout use the default one.
bool CublasSupportsLayouts(const HloInstruction* dot) {
  absl::StatusOr<std::array<DotOperandDims, 2>> dims =
      DotOperandDims::FromDot(dot);
  if (!dims.ok()) {
    return false;
  }
  auto supports = [](const DotOperandDims& d) {
    return MatrixLayout::For(d.shape(), d.Indices(DotOperandDims::kBatch),
                             d.Indices(DotOperandDims::kNonContracting),
                             d.Indices(DotOperandDims::kContracting))
        .ok();
  };
  return supports((*dims)[0]) && supports((*dims)[1]) &&
         MatrixLayout::For(dot->shape(),
                           (*dims)[0].Rank(DotOperandDims::kBatch),
                           (*dims)[0].Rank(DotOperandDims::kNonContracting),
                           (*dims)[1].Rank(DotOperandDims::kBatch),
                           (*dims)[1].Rank(DotOperandDims::kNonContracting))
             .ok();
}

// Returns `shape` with the element type of `type_source`. `shape` is the shape
// of the transpose, so the result is the shape that `type_source` has after it
// moved above the transpose.
Shape TransposedShape(const Shape& shape, const HloInstruction* type_source) {
  return ShapeUtil::ChangeElementType(shape,
                                      type_source->shape().element_type());
}

absl::StatusOr<bool> TryFold(HloInstruction* transpose) {
  if (!transpose->shape().IsArray() ||
      transpose->shape().is_unbounded_dynamic() ||
      transpose->HasControlDependencies()) {
    return false;
  }
  // Innermost link first once reversed below.
  std::vector<HloInstruction*> chain;
  HloInstruction* source = transpose->mutable_operand(0);
  while (IsTransposableLink(source)) {
    chain.push_back(source);
    source = source->mutable_operand(0);
  }
  // The algebraic simplifier folds transposes that are applied to the dot
  // directly, but only for dots in a canonical form, so handle them as well.
  auto* dot = DynCast<HloDotInstruction>(source);
  if (dot == nullptr || dot->opcode() != HloOpcode::kDot ||
      dot->operand_count() != 2 || dot->user_count() != 1 ||
      dot->HasControlDependencies() || !dot->shape().IsArray() ||
      dot->shape().is_unbounded_dynamic() ||
      dot->precision_config().operand_precision_size() != 2) {
    return false;
  }
  // Sub-byte element types keep their bit width in the layout, which
  // ChangeElementType does not update.
  auto has_plain_type = [](const HloInstruction* instr) {
    return primitive_util::BitWidth(instr->shape().element_type()) >= 8;
  };
  if (!has_plain_type(dot) || !absl::c_all_of(chain, has_plain_type)) {
    return false;
  }
  std::optional<DotDimensionNumbers> swapped_dnums =
      SwappedDimensionNumbers(*dot, transpose->dimensions());
  if (!swapped_dnums.has_value()) {
    return false;
  }

  PrecisionConfig precision_config = dot->precision_config();
  std::swap(precision_config.mutable_operand_precision()->at(0),
            precision_config.mutable_operand_precision()->at(1));

  HloComputation* computation = transpose->parent();
  HloInstruction* swapped_dot =
      computation->AddInstruction(HloInstruction::CreateDot(
          TransposedShape(transpose->shape(), dot), dot->mutable_operand(1),
          dot->mutable_operand(0), *swapped_dnums, precision_config));
  // Do not turn a dot that maps onto a GEMM into one that needs an explicit
  // layout change of an operand or of the result first.
  if (CublasSupportsLayouts(dot) && !CublasSupportsLayouts(swapped_dot)) {
    ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(swapped_dot));
    return false;
  }
  dot->SetupDerivedInstruction(swapped_dot);

  HloInstruction* replacement = swapped_dot;
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    HloInstruction* link = *it;
    replacement = computation->AddInstruction(link->CloneWithNewOperands(
        TransposedShape(transpose->shape(), link), {replacement}));
  }
  ABSL_RETURN_IF_ERROR(computation->ReplaceInstruction(transpose, replacement));
  return true;
}

}  // namespace

absl::StatusOr<bool> DotOutputTransposeFolding::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    // Collect first: folding removes the transpose, its chain and the dot.
    std::vector<HloInstruction*> transposes;
    for (HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() == HloOpcode::kTranspose) {
        transposes.push_back(instr);
      }
    }
    for (HloInstruction* transpose : transposes) {
      ABSL_ASSIGN_OR_RETURN(bool folded, TryFold(transpose));
      changed |= folded;
    }
  }
  return changed;
}

}  // namespace xla::gpu

/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/simplify_fp_conversions.h"

#include <cstddef>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/errors.h"
#include "tsl/platform/statusor.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

// Strips transparent unary shape/copy ops so we can detect when two operands
// originate from the same underlying value.
const HloInstruction* StripTransparentUnaryOps(const HloInstruction* inst) {
  while (inst != nullptr &&
         (inst->opcode() == HloOpcode::kBitcast ||
          inst->opcode() == HloOpcode::kCopy ||
          inst->opcode() == HloOpcode::kReshape ||
          inst->opcode() == HloOpcode::kTranspose)) {
    inst = inst->operand(0);
  }
  return inst;
}

// Returns true if `rounded` (a lossy narrowing-then-widening round-trip of
// `source`) is combined with `source` in a cancellation or comparison op
// (e.g., `x - f32(bf16(x))`, `f32(bf16(x)) - x`, `x + (-f32(bf16(x)))`,
// `(-x) + f32(bf16(x))`, or `compare(x, f32(bf16(x)))`). Folding `rounded` to
// `source` in these patterns collapses the rounding residual to zero (100%
// relative error) rather than merely providing excess precision.
bool IsUsedAsResidualAgainstSource(const HloInstruction* rounded,
                                   const HloInstruction* source) {
  const HloInstruction* base_source = StripTransparentUnaryOps(source);
  auto matches_source = [base_source](const HloInstruction* op) {
    return StripTransparentUnaryOps(op) == base_source;
  };
  auto is_negated_source = [&](const HloInstruction* op) {
    const HloInstruction* stripped = StripTransparentUnaryOps(op);
    return stripped->opcode() == HloOpcode::kNegate &&
           matches_source(stripped->operand(0));
  };

  std::vector<std::pair<const HloInstruction*, bool>> stack;
  stack.emplace_back(rounded, /*is_negated=*/false);
  absl::flat_hash_set<std::pair<const HloInstruction*, bool>> visited;
  visited.emplace(rounded, false);

  while (!stack.empty()) {
    const auto [cur, negated] = stack.back();
    stack.pop_back();
    for (const HloInstruction* user : cur->users()) {
      switch (user->opcode()) {
        case HloOpcode::kBitcast:
        case HloOpcode::kCopy:
        case HloOpcode::kReshape:
        case HloOpcode::kTranspose:
          if (visited.emplace(user, negated).second) {
            stack.emplace_back(user, negated);
          }
          break;
        case HloOpcode::kNegate:
          if (visited.emplace(user, !negated).second) {
            stack.emplace_back(user, !negated);
          }
          break;
        case HloOpcode::kSubtract: {
          if (user->operand_count() != 2) {
            break;
          }
          const HloInstruction* other =
              (user->operand(0) == cur) ? user->operand(1) : user->operand(0);
          if ((!negated && matches_source(other)) ||
              (negated && is_negated_source(other))) {
            return true;
          }
          break;
        }
        case HloOpcode::kAdd: {
          if (user->operand_count() != 2) {
            break;
          }
          const HloInstruction* other =
              (user->operand(0) == cur) ? user->operand(1) : user->operand(0);
          if ((negated && matches_source(other)) ||
              (!negated && is_negated_source(other))) {
            return true;
          }
          break;
        }
        case HloOpcode::kCompare: {
          if (user->operand_count() != 2) {
            break;
          }
          const HloInstruction* other =
              (user->operand(0) == cur) ? user->operand(1) : user->operand(0);
          if (!negated && matches_source(other)) {
            return true;
          }
          break;
        }
        default:
          break;
      }
    }
  }
  return false;
}

// Simplifies floating-point conversions `A -> B -> C -> D` as `A -> D`.
absl::StatusOr<bool> RunOnComputation(HloComputation& computation) {
  bool changed = false;
  for (HloInstruction* instruction : computation.MakeInstructionPostOrder()) {
    HloInstruction* input = instruction;
    size_t convert_chain_length = 0;
    bool has_8_bit_intermediate = false;
    std::vector<PrimitiveType> intermediate_types;

    while (input->opcode() == HloOpcode::kConvert &&
           primitive_util::IsFloatingPointType(input->shape().element_type())) {
      if (input != instruction) {
        const PrimitiveType mid_type = input->shape().element_type();
        has_8_bit_intermediate |= primitive_util::BitWidth(mid_type) <= 8;
        intermediate_types.push_back(mid_type);
      }
      input = input->mutable_operand(0);
      ++convert_chain_length;
    }

    if (convert_chain_length < 2) {
      continue;
    }
    // Chains of wider floating-point types (>8-bit) through an <=8-bit float
    // (e.g. FP8, FP4, FP8xN dot emulation) are deliberate quantization, not
    // excess precision, so keep them.
    auto is_wider_float = [](PrimitiveType type) {
      return primitive_util::IsFloatingPointType(type) &&
             primitive_util::BitWidth(type) > 8;
    };
    if (has_8_bit_intermediate &&
        is_wider_float(instruction->shape().element_type()) &&
        is_wider_float(input->shape().element_type())) {
      continue;
    }

    // Preserve lossy rounding round-trips whose output is subtracted from or
    // compared against the pre-rounding source (e.g., `x - f32(bf16(x))` in
    // multi-slice BF16 splitting or quantization residual computations).
    const PrimitiveType input_type = input->shape().element_type();
    bool has_lossy_intermediate = false;
    for (PrimitiveType mid_type : intermediate_types) {
      if (!primitive_util::CastPreservesValues(input_type, mid_type)) {
        has_lossy_intermediate = true;
        break;
      }
    }
    if (has_lossy_intermediate &&
        IsUsedAsResidualAgainstSource(instruction, input)) {
      continue;
    }

    if (instruction->shape().element_type() == input->shape().element_type()) {
      ABSL_RETURN_IF_ERROR(
          instruction->parent()->ReplaceInstruction(instruction, input));
    } else {
      ABSL_RETURN_IF_ERROR(instruction->parent()->ReplaceWithNewInstruction(
          instruction,
          HloInstruction::CreateConvert(instruction->shape(), input)));
    }
    changed = true;
  }
  return changed;
}

}  // namespace

absl::StatusOr<bool> SimplifyFPConversions::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_VLOG_LINES(
      2, absl::StrFormat("SimplifyFPConversions::RunImpl() with before:\n%s",
                         module->ToString()));
  bool changed = false;
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool comp_changed, RunOnComputation(*computation));
    changed |= comp_changed;
  }
  XLA_VLOG_LINES(
      2, absl::StrFormat("SimplifyFPConversions::RunImpl() with after:\n%s",
                         module->ToString()));
  return changed;
}

}  // namespace xla

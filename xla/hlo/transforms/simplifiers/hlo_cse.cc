/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/hlo_cse.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse_constant_key.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

// Find and combine identical constants. Constants are identical if they have
// the same type and value.
//
// While we're here, also combine identical iota instructions, since they need
// similar treatment.
template <bool kIsLayoutSensitive>
absl::StatusOr<bool> CombineConstants(
    HloComputation* computation,
    absl::AnyInvocable<bool(const HloInstruction*)>& should_combine_constant) {
  // Map from the literal hash of a constant or the shape hash of an iota all
  // equivalent instructions. This avoids extreme quadratic behavior with many
  // scalar constants. Lazily populated only when >= 2 eligible constants exist.
  absl::flat_hash_map<CseConstantKey<kIsLayoutSensitive>,
                      HloConstantInstruction*>
      constants;
  HloConstantInstruction* first_constant = nullptr;
  int64_t combined = 0;
  auto inst_it = computation->instructions().begin();
  while (inst_it != computation->instructions().end()) {
    HloInstruction* instruction = *inst_it;

    // Advance list iterator before loop body because iterator may be
    // invalidated due to deletion.
    ++inst_it;

    auto* constant_inst = DynCast<HloConstantInstruction>(instruction);
    if (constant_inst == nullptr) {
      continue;
    }

    if (should_combine_constant != nullptr &&
        !should_combine_constant(instruction)) {
      continue;
    }

    if (first_constant == nullptr) {
      first_constant = constant_inst;
      continue;
    }
    if (constants.empty()) {
      constants.emplace(CseConstantKey<kIsLayoutSensitive>{
                            first_constant->literal(), first_constant->shape()},
                        first_constant);
    }

    HloInstruction* match = nullptr;
    auto [it, did_insert] = constants.insert(
        {CseConstantKey<kIsLayoutSensitive>{constant_inst->literal(),
                                            constant_inst->shape()},
         constant_inst});
    if (!did_insert) {
      match = it->second;
    }

    if (match != nullptr) {
      // Match found, replace this instruction with the one in the set.
      CHECK_OK(instruction->ReplaceAllUsesWith(match));
      CHECK_OK(computation->RemoveInstruction(instruction));
      ++combined;
    }
  }
  VLOG(4) << "Combined " << combined << " constants and iotas in "
          << computation->name() << " computation";
  return combined > 0;
}

constexpr absl::string_view kAllocateBufferTarget = "AllocateBuffer";

// Returns true if operand `operand_index` of `instruction` may be a fresh
// output buffer.
bool MayBeFreshRaggedAllToAllOutputBuffer(const HloInstruction* instruction,
                                          int64_t operand_index) {
  const HloInstruction* operand = instruction->operand(operand_index);
  return instruction->opcode() == HloOpcode::kRaggedAllToAll &&
         operand_index == 1 && operand->operand_count() == 0 &&
         operand->IsCustomCall(kAllocateBufferTarget);
}

// Returns true if `instruction` is an AllocateBuffer that is only used as the
// output buffer of a single ragged-all-to-all.
bool IsFreshRaggedAllToAllOutputBuffer(const HloInstruction* instruction) {
  if (instruction->user_count() != 1 || instruction->HasControlDependencies()) {
    return false;
  }
  const HloInstruction* user = instruction->users().front();
  return user->OperandIndices(instruction).size() == 1 &&
         user->operand_index(instruction) == 1 &&
         MayBeFreshRaggedAllToAllOutputBuffer(user, 1);
}

// This differs from "normal" HLO Instruction hashing because it takes the
// operands of an instruction into account. For the purposes of CSEs, two
// instructions that have different operands are never equivalent, so
// disambiguating by operands is always useful - but not always sufficient.
struct CseInstructionRef {
  template <typename H>
  static H HashInstruction(H h, const HloInstruction* instruction,
                           bool hash_operands) {
    h = instruction->shape().IsArray()
            ? H::combine(std::move(h), instruction->opcode(),
                         instruction->shape().dimensions())
            : H::combine(std::move(h), instruction->opcode());
    auto window_hash = [](H h, const Window& window) {
      const auto& window_dims = window.dimensions();
      for (const auto& window_dim : window_dims) {
        h = H::combine(std::move(h), window_dim.size(), window_dim.stride(),
                       window_dim.padding_low(), window_dim.padding_high(),
                       window_dim.window_dilation(), window_dim.base_dilation(),
                       window_dim.window_reversal());
      }
      return H::combine(std::move(h), window_dims.size());
    };

    if (instruction->has_result_accuracy()) {
      const ResultAccuracy& result_accuracy = instruction->result_accuracy();
      if (result_accuracy.has_tolerance()) {
        h = H::combine(std::move(h), result_accuracy.tolerance().atol(),
                       result_accuracy.tolerance().rtol(),
                       result_accuracy.tolerance().ulps());
      } else {
        h = H::combine(std::move(h), result_accuracy.mode());
      }
    } else {
      h = H::combine(std::move(h), ResultAccuracy::DEFAULT);
    }

    // Hash operands, ignoring operand order on commutative ops.
    if (hash_operands) {
      if (HloOpcodeIsBinaryCommutative(instruction->opcode())) {
        CHECK_EQ(instruction->operand_count(), 2);
        auto id0 = instruction->operand(0)->unique_id();
        if (instruction->operand(0)->opcode() == HloOpcode::kIota) {
          id0 = 0;
        }
        auto id1 = instruction->operand(1)->unique_id();
        if (instruction->operand(1)->opcode() == HloOpcode::kIota) {
          id1 = 0;
        }
        if (id0 > id1) {
          std::swap(id0, id1);
        }
        h = H::combine(std::move(h), id0, id1);
      } else {
        for (int64_t i = 0; i < instruction->operand_count(); ++i) {
          // Equivalent iotas and fresh output buffers may be distinct
          // instructions (see `eq_instructions` in RunOnComputation).
          if (instruction->operand(i)->opcode() == HloOpcode::kIota ||
              MayBeFreshRaggedAllToAllOutputBuffer(instruction, i)) {
            continue;
          }
          h = H::combine(std::move(h), instruction->operand(i)->unique_id());
        }
      }
    }

    if (HloInstruction::MightHaveCalledComputations(instruction->opcode())) {
      for (auto c : instruction->called_computations()) {
        h = H::combine(std::move(h), c->root_instruction()->opcode());
      }
    }
    switch (instruction->opcode()) {
      case HloOpcode::kFusion: {
        // The return post-order for two equal computations will always be the
        // same, since it's determined purely by operand order, so we should
        // never expect to hash two equal computations to different values. Note
        // that the reasons this works are somewhat subtle: (a) We never
        // consider kFusion commutative, so a dependency on operand order is
        // safe. (b) Control dependencies may make the post-order traversal
        // order depend on insertion order, but that's not an issue for fusion
        // computations. (c) The post-order returned by
        // HloComputation::MakeInstructionPostOrder() can depend on insertion
        // order if dead instructions are present, which is why we use
        // MakeInstructionPostOrderFrom() on the root.
        const HloComputation* fused_comp =
            instruction->fused_instructions_computation();
        HloInstruction* fused_root = fused_comp->root_instruction();
        // Zero-allocation fast path for small fusions without control
        // dependencies (computes deterministic operand-order post-order on the
        // stack without heap-allocating MakeInstructionPostOrderFrom). Depends
        // only on the live subgraph reachable from fused_root so dead
        // instructions cannot change the hash.
        constexpr int kSmallFusionLimit = 32;
        bool hashed_fast = false;
        if (!fused_root->HasControlDependencies()) {
          struct DfsFrame {
            const HloInstruction* inst;
            int64_t next_operand;
          };
          DfsFrame stack[kSmallFusionLimit];
          const HloInstruction* visited[kSmallFusionLimit];
          const HloInstruction* post_order[kSmallFusionLimit];
          int stack_size = 0;
          int visited_size = 0;
          int post_order_size = 0;
          bool fallback = false;
          stack[stack_size++] = {fused_root, 0};
          visited[visited_size++] = fused_root;
          while (stack_size > 0) {
            DfsFrame& top = stack[stack_size - 1];
            const HloInstruction* curr = top.inst;
            if (top.next_operand < curr->operand_count()) {
              const HloInstruction* op = curr->operand(top.next_operand++);
              bool seen = false;
              for (int i = 0; i < visited_size; ++i) {
                if (visited[i] == op) {
                  seen = true;
                  break;
                }
              }
              if (!seen) {
                if (op->HasControlDependencies() ||
                    visited_size >= kSmallFusionLimit ||
                    stack_size >= kSmallFusionLimit) {
                  fallback = true;
                  break;
                }
                visited[visited_size++] = op;
                stack[stack_size++] = {op, 0};
              }
            } else {
              post_order[post_order_size++] = curr;
              --stack_size;
            }
          }
          if (!fallback) {
            for (int i = 0; i < post_order_size; ++i) {
              h = HashInstruction(std::move(h), post_order[i],
                                  /*hash_operands=*/false);
            }
            hashed_fast = true;
          }
        }
        if (!hashed_fast) {
          for (const HloInstruction* fused_instruction :
               fused_comp->MakeInstructionPostOrderFrom(*fused_root)) {
            // Internal instructions of equivalent fusions belong to different
            // HloComputations (whose IDs are encoded into
            // HloInstruction::unique_id()), so we can only hash operand
            // unique_ids for top-level instructions.
            h = HashInstruction(std::move(h), fused_instruction,
                                /*hash_operands=*/false);
          }
        }
        return H::combine(std::move(h), instruction->fusion_kind());
      }
      case HloOpcode::kSlice:
        return H::combine(std::move(h), instruction->slice_starts(),
                          instruction->slice_strides());
      case HloOpcode::kPad: {
        const auto& padding_dims = instruction->padding_config().dimensions();
        for (const auto& padding_dim : padding_dims) {
          h = H::combine(std::move(h), padding_dim.edge_padding_low(),
                         padding_dim.edge_padding_high(),
                         padding_dim.interior_padding());
        }
        h = H::combine(std::move(h), padding_dims.size());
        return std::move(h);
      }
      case HloOpcode::kDot: {
        const auto& dot_dimension_numbers =
            instruction->dot_dimension_numbers();
        h = H::combine(
            std::move(h),
            absl::MakeSpan(dot_dimension_numbers.lhs_contracting_dimensions()),
            absl::MakeSpan(dot_dimension_numbers.rhs_contracting_dimensions()),
            absl::MakeSpan(dot_dimension_numbers.lhs_batch_dimensions()),
            absl::MakeSpan(dot_dimension_numbers.rhs_batch_dimensions()));
        return std::move(h);
      }
      case HloOpcode::kConvolution: {
        const auto& conv_dimension_numbers =
            instruction->convolution_dimension_numbers();
        h = H::combine(
            std::move(h), conv_dimension_numbers.input_batch_dimension(),
            conv_dimension_numbers.input_feature_dimension(),
            absl::MakeSpan(conv_dimension_numbers.input_spatial_dimensions()),
            conv_dimension_numbers.kernel_input_feature_dimension(),
            conv_dimension_numbers.kernel_output_feature_dimension(),
            absl::MakeSpan(conv_dimension_numbers.kernel_spatial_dimensions()),
            conv_dimension_numbers.output_batch_dimension(),
            conv_dimension_numbers.output_feature_dimension(),
            absl::MakeSpan(conv_dimension_numbers.output_spatial_dimensions()));
        return window_hash(std::move(h), instruction->window());
      }
      case HloOpcode::kReduceWindow:
        return window_hash(std::move(h), instruction->window());
      case HloOpcode::kConcatenate:
      case HloOpcode::kBroadcast:
      case HloOpcode::kTranspose:
      case HloOpcode::kReduce:
        return H::combine(std::move(h), instruction->dimensions());
      case HloOpcode::kGetTupleElement:
        return H::combine(std::move(h), instruction->tuple_index());
      case HloOpcode::kCompare: {
        const auto* cmp = Cast<HloCompareInstruction>(instruction);
        return H::combine(std::move(h), cmp->direction(), cmp->order());
      }
      default:
        return std::move(h);
    }
  }

  template <typename H>
  friend H AbslHashValue(H h, const CseInstructionRef& ref) {
    return HashInstruction(std::move(h), ref.hlo, /*hash_operands=*/true);
  }
  const HloInstruction* hlo;
};

struct CseKey {
  static CseKey Create(HloInstruction* hlo) {
    return CseKey{hlo, absl::Hash<CseInstructionRef>{}(CseInstructionRef{hlo})};
  }
  HloInstruction* hlo;
  size_t hash;
};

struct CseKeyHash {
  size_t operator()(const CseKey& key) const { return key.hash; }
};

}  // namespace

/*static*/
bool HloCSE::ShouldEliminateInstruction(const HloInstruction* instruction) {
  const bool has_fe = instruction->has_frontend_attributes();

  // If the instruction has zero operands (constants, parameters, etc.) skip
  // over it.
  if (instruction->operand_count() == 0 &&
      instruction->opcode() != HloOpcode::kPartitionId &&
      instruction->opcode() != HloOpcode::kReplicaId &&
      (!has_fe ||
       !instruction->has_frontend_attribute(kXlaCseSafeZeroOperandAttr))) {
    return false;
  }

  if (has_fe && instruction->has_frontend_attribute(kMustFuseAttr)) {
    return false;
  }

  // Skip instructions which have side effects.
  if (instruction->HasSideEffect()) {
    return false;
  }

  return true;
}

absl::StatusOr<bool> HloCSE::RunOnComputation(HloComputation* computation) {
  if (should_eliminate_computation_ &&
      !should_eliminate_computation_(computation)) {
    return false;
  }

  // Fast single-pass pre-scan over the computation with zero heap allocations:
  // count constants and iotas, and record opcodes that appear at least twice
  // (both overall and among instructions whose operands all have >= 2 users).
  // Two instructions with different opcodes can never be CSE-equivalent, and
  // the very first CSE pair (absent constant merging, >= 2 iotas, or
  // ragged-all-to-all fresh output buffers) must consist of two same-opcode
  // instructions whose operands all have user_count() >= 2.
  int64_t constant_count = 0;
  int64_t iota_count = 0;
  bool has_ragged_all_to_all = false;
  uint64_t seen_opcodes[4] = {};
  uint64_t dup_opcodes[4] = {};
  uint64_t seen_shared_opcodes[4] = {};
  uint64_t dup_shared_opcodes[4] = {};
  int64_t dup_opcode_instr_count = 0;
  const bool has_custom_instr_filter =
      (should_eliminate_instruction_ != nullptr) ||
      (should_combine_constant_ != nullptr);
  for (const HloInstruction* instruction : computation->instructions()) {
    const HloOpcode opcode = instruction->opcode();
    if (opcode == HloOpcode::kParameter) {
      // Parameters have distinct parameter numbers and can never be CSE'd.
      continue;
    }
    if (opcode == HloOpcode::kConstant) {
      ++constant_count;
      if (!has_custom_instr_filter && !instruction->has_frontend_attributes()) {
        continue;
      }
    } else if (opcode == HloOpcode::kIota) {
      ++iota_count;
      if (!has_custom_instr_filter && !instruction->has_frontend_attributes()) {
        continue;
      }
    } else if (opcode == HloOpcode::kRaggedAllToAll) {
      has_ragged_all_to_all = true;
    }
    const uint32_t op = static_cast<uint32_t>(opcode);
    const uint64_t bit = uint64_t{1} << (op & 63);
    const uint32_t word = op >> 6;
    if ((seen_opcodes[word] & bit) != 0) {
      if ((dup_opcodes[word] & bit) == 0) {
        dup_opcodes[word] |= bit;
        dup_opcode_instr_count += 2;
      } else {
        ++dup_opcode_instr_count;
      }
    } else {
      seen_opcodes[word] |= bit;
    }
    bool all_operands_shared = true;
    for (const HloInstruction* operand : instruction->operands()) {
      if (operand->user_count() <= 1) {
        all_operands_shared = false;
        break;
      }
    }
    if (all_operands_shared) {
      if ((seen_shared_opcodes[word] & bit) != 0) {
        dup_shared_opcodes[word] |= bit;
      } else {
        seen_shared_opcodes[word] |= bit;
      }
    }
  }

  bool changed = false;
  if (constant_count >= 2) {
    ABSL_ASSIGN_OR_RETURN(
        changed, is_layout_sensitive_
                     ? CombineConstants<true>(computation,
                                              should_combine_constant_)
                     : CombineConstants<false>(computation,
                                               should_combine_constant_));
  }

  const bool has_dup_shared_opcode =
      (dup_shared_opcodes[0] | dup_shared_opcodes[1] | dup_shared_opcodes[2] |
       dup_shared_opcodes[3]) != 0;
  const bool need_main_cse =
      iota_count >= 2 ||
      (dup_opcode_instr_count > 0 &&
       (changed || has_ragged_all_to_all || has_dup_shared_opcode));

  if (need_main_cse) {
    const auto eq_instructions = [&](const HloInstruction* a,
                                     const HloInstruction* b) {
      if (a == b) {
        return true;
      }
      const auto eq_shapes = [&] {
        return is_layout_sensitive_
                   ? ShapeUtil::Equal(a->shape(), b->shape())
                   : ShapeUtil::Compatible(a->shape(), b->shape());
      };
      if (IsFreshRaggedAllToAllOutputBuffer(a) &&
          IsFreshRaggedAllToAllOutputBuffer(b)) {
        return eq_shapes();
      }
      if (a->opcode() != b->opcode() || a->opcode() != HloOpcode::kIota) {
        return false;
      }
      return a->dimensions(0) == b->dimensions(0) && eq_shapes();
    };
    const auto eq_computations = [](const HloComputation* lhs,
                                    const HloComputation* rhs) {
      return *lhs == *rhs;
    };

    auto cse_equal = [&](const CseKey& lhs, const CseKey& rhs) {
      if (lhs.hash != rhs.hash) {
        return false;
      }
      return lhs.hlo->IdenticalIgnoringCommutativeOperandOrder(
          *rhs.hlo, eq_instructions, eq_computations, is_layout_sensitive_,
          /*sharding_sensitive=*/true);
    };

    // HLO instructions are grouped into equivalency classes by using the
    // cse_equal predicate defined above. This set holds a representative
    // instruction for each class.
    absl::flat_hash_set<CseKey, CseKeyHash, decltype(cse_equal)>
        representatives(/*N=*/std::min<int64_t>(dup_opcode_instr_count + 1, 256),
                        CseKeyHash{}, cse_equal);
    // Tracks instructions inserted into `representatives` (which may later gain
    // new users if an equivalent instruction is replaced with them). In post-
    // order, any instruction with an operand that has user_count() <= 1, is not
    // an iota (when iota_count >= 2), and is not in `may_gain_users` can never
    // match any past or future instruction, so we skip hashing and inserting it.
    absl::flat_hash_set<const HloInstruction*> may_gain_users;
    // Removed instructions must not stay in `representatives`, otherwise an
    // equivalent instruction visited later would be replaced with an
    // instruction that is no longer part of the computation.
    const auto erase_representative = [&](HloInstruction* removed) {
      if (!may_gain_users.erase(removed)) {
        return;
      }
      auto it = representatives.find(CseKey::Create(removed));
      if (it != representatives.end() && it->hlo == removed) {
        representatives.erase(it);
      }
    };
    for (auto instruction : computation->MakeInstructionPostOrder()) {
      if (should_eliminate_instruction_ != nullptr
              ? !should_eliminate_instruction_(instruction)
              : !ShouldEliminateInstruction(instruction)) {
        continue;
      }

      // Skip instructions that cannot be safely removed, regardless if they
      // were requested to be removed or not.
      if (!computation->IsSafelyRemovable(instruction,
                                          ignore_control_dependencies_)) {
        continue;
      }

      const uint32_t op = static_cast<uint32_t>(instruction->opcode());
      if ((dup_opcodes[op >> 6] & (uint64_t{1} << (op & 63))) != 0) {
        bool can_match = true;
        if (instruction->operand_count() > 0 &&
            instruction->opcode() != HloOpcode::kRaggedAllToAll) {
          for (const HloInstruction* operand : instruction->operands()) {
            if (operand->user_count() <= 1 &&
                !(iota_count >= 2 && operand->opcode() == HloOpcode::kIota) &&
                !may_gain_users.contains(operand)) {
              can_match = false;
              break;
            }
          }
        }
        if (can_match) {
          auto pair = representatives.insert(CseKey::Create(instruction));
          if (!pair.second) {
            HloInstruction* equivalent_instruction = pair.first->hlo;
            ABSL_RETURN_IF_ERROR(
                instruction->ReplaceAllUsesWith(equivalent_instruction));
            ABSL_RETURN_IF_ERROR(
                computation->RemoveInstructionAndUnusedOperands(
                    instruction,
                    /*cleanup=*/
                    [&](HloInstruction* removed) {
                      // `instruction` itself was not inserted into
                      // `representatives`.
                      if (removed != instruction) {
                        erase_representative(removed);
                      }
                    },
                    ignore_control_dependencies_));
            VLOG(4) << "Replaced " << instruction->name() << " with "
                    << equivalent_instruction->name();
            changed = true;
            continue;
          }
          may_gain_users.insert(instruction);
        }
      }
      if (iota_count >= 2) {
        for (int64_t i = 0; i < instruction->operand_count(); ++i) {
          HloInstruction* a = instruction->mutable_operand(i);
          if (a->opcode() != HloOpcode::kIota) {
            continue;
          }
          for (int64_t j = i + 1; j < instruction->operand_count(); ++j) {
            HloInstruction* b = instruction->mutable_operand(j);
            if (a == b || !eq_instructions(a, b)) {
              continue;
            }
            ABSL_RETURN_IF_ERROR(instruction->ReplaceOperandWith(j, a));
            changed = true;
            if (b->IsDead()) {
              erase_representative(b);
              ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(b));
            }
          }
        }
      }
    }
  }
  if (auto fusion = computation->FusionInstruction()) {
    if (fusion->IsMultiOutputFusion()) {
      // Attach users to the representative instruction, thus making the
      // duplicate fusion roots unused. HloDCE can then cleanup the unused
      // fusion roots.
      absl::flat_hash_map<const HloInstruction*, int64_t> root_to_unique_index;
      int64_t root_index = 0;
      HloInstruction* root = computation->root_instruction();
      for (const HloInstruction* hlo : root->operands()) {
        if (!root_to_unique_index.contains(hlo)) {
          root_to_unique_index[hlo] = root_index;
        }
        ++root_index;
      }
      if (root_to_unique_index.size() < root->operand_count()) {
        for (HloInstruction* user : fusion->users()) {
          if (user->opcode() == HloOpcode::kGetTupleElement) {
            const HloInstruction* fusion_root =
                root->operand(user->tuple_index());
            user->set_tuple_index(root_to_unique_index[fusion_root]);
          }
        }
      }
    }
  }
  return changed;
}

absl::StatusOr<bool> HloCSE::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  for (auto* computation : module->computations(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool computation_changed,
                          RunOnComputation(computation));
    changed |= computation_changed;
  }
  return changed;
}

}  // namespace xla

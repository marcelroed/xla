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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/preprocess_utils.h"
#include "xla/hlo/transforms/scan_tape_remat.h"
#include "xla/hlo/transforms/unrolled_subgraph_outliner.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using preprocess::IsWhilePassthroughSlot;

int64_t SafeShapeBytes(const Shape& shape) {
  int64_t total = 0;
  ShapeUtil::ForEachLeafShape(
      shape, [&](const Shape& subshape, const ShapeIndex& /*index*/) {
        if (subshape.IsArray()) {
          total += ShapeUtil::ByteSizeOf(subshape);
        }
      });
  return total;
}

bool IsPureConstantBroadcast(const HloInstruction* inst) {
  return inst->opcode() != HloOpcode::kConstant &&
         preprocess::IsConstantOrBroadcast(inst);
}

bool IsInPlaceMutatingUse(const HloInstruction* user, int64_t op_idx,
                          int depth = 0) {
  if (depth > 3) {
    return false;
  }
  switch (user->opcode()) {
    case HloOpcode::kFusion: {
      const HloComputation* body = user->fused_instructions_computation();
      if (op_idx >= body->num_parameters()) {
        return false;
      }
      const HloInstruction* p = body->parameter_instruction(op_idx);
      for (const HloInstruction* pu : p->users()) {
        if (pu->opcode() == HloOpcode::kScatter &&
            pu->operand_index(p) <
                Cast<HloScatterInstruction>(pu)->scatter_operand_count()) {
          return true;
        }
        if (pu->opcode() == HloOpcode::kDynamicUpdateSlice &&
            pu->operand(0) == p) {
          return true;
        }
      }
      return false;
    }
    case HloOpcode::kCall: {
      const HloComputation* callee = user->to_apply();
      if (op_idx >= callee->num_parameters()) {
        return false;
      }
      const HloInstruction* p = callee->parameter_instruction(op_idx);
      for (const HloInstruction* pu : p->users()) {
        for (int64_t i = 0; i < pu->operand_count(); ++i) {
          if (pu->operand(i) == p && IsInPlaceMutatingUse(pu, i, depth + 1)) {
            return true;
          }
        }
      }
      return false;
    }
    default:
      return preprocess::IsInPlaceMutatingUse(user, op_idx);
  }
}

bool ComputationContainsIota(const HloComputation* comp, int depth = 0) {
  if (depth > 3) {
    return false;
  }
  for (const HloInstruction* inst : comp->instructions()) {
    if (inst->opcode() == HloOpcode::kIota) {
      return true;
    }
    if (inst->opcode() == HloOpcode::kCall &&
        ComputationContainsIota(inst->to_apply(), depth + 1)) {
      return true;
    }
  }
  return false;
}

bool IsLosslessWideningRoundTrip(PrimitiveType src, PrimitiveType mid,
                                 PrimitiveType dst) {
  if (src != dst) {
    return false;
  }
  if (src == mid) {
    return true;
  }
  if ((src == BF16 || src == F16) && (mid == F32 || mid == F64)) {
    return true;
  }
  if (src == F32 && mid == F64) {
    return true;
  }
  if (primitive_util::IsSignedIntegralType(src) &&
      primitive_util::IsSignedIntegralType(mid) &&
      primitive_util::BitWidth(mid) > primitive_util::BitWidth(src)) {
    return true;
  }
  if (primitive_util::IsUnsignedIntegralType(src) &&
      primitive_util::IsUnsignedIntegralType(mid) &&
      primitive_util::BitWidth(mid) > primitive_util::BitWidth(src)) {
    return true;
  }
  return false;
}

void AnalyzeWhileBodyAndTupleHygiene(const HloComputation* parent_comp,
                                     const HloInstruction* while_op,
                                     const HloGraphAnalyzerConfig& cfg,
                                     HloGraphAnalysisReport* rep) {
  const HloComputation* body = while_op->while_body();
  const HloComputation* cond = while_op->while_condition();
  if (body == nullptr || cond == nullptr) {
    return;
  }

  // Analyze tuple slot hygiene (unused and passthrough slots).
  absl::flat_hash_set<int64_t> passthrough_slots;
  if (while_op->shape().IsTuple() &&
      body->root_instruction()->opcode() == HloOpcode::kTuple) {
    const int64_t tuple_size = while_op->shape().tuple_shapes().size();
    const HloInstruction* body_param = body->parameter_instruction(0);
    const HloInstruction* cond_param = cond->parameter_instruction(0);

    absl::flat_hash_set<int64_t> body_read_slots;
    bool body_param_escaped = false;
    for (const HloInstruction* u : body_param->users()) {
      if (u->opcode() != HloOpcode::kGetTupleElement) {
        body_param_escaped = true;
        break;
      }
      int64_t slot = u->tuple_index();
      for (const HloInstruction* gu : u->users()) {
        // Ignore the trivial passthrough edge into body_root[slot].
        if (gu == body->root_instruction() &&
            body->root_instruction()->operand(slot) == u) {
          continue;
        }
        body_read_slots.insert(slot);
      }
    }

    absl::flat_hash_set<int64_t> cond_read_slots;
    bool cond_param_escaped = false;
    for (const HloInstruction* u : cond_param->users()) {
      if (u->opcode() != HloOpcode::kGetTupleElement) {
        cond_param_escaped = true;
        break;
      }
      if (u->user_count() > 0) {
        cond_read_slots.insert(u->tuple_index());
      }
    }

    absl::flat_hash_set<int64_t> live_out_slots;
    bool while_out_escaped = false;
    for (const HloInstruction* u : while_op->users()) {
      if (u->opcode() != HloOpcode::kGetTupleElement) {
        while_out_escaped = true;
        break;
      }
      if (u->user_count() > 0) {
        live_out_slots.insert(u->tuple_index());
      }
    }

    int64_t unused_count = 0;
    int64_t unused_bytes = 0;
    for (int64_t s = 0; s < tuple_size; ++s) {
      if (IsWhilePassthroughSlot(while_op, s)) {
        passthrough_slots.insert(s);
      }
      if (!body_param_escaped && !cond_param_escaped && !while_out_escaped &&
          !body_read_slots.contains(s) && !cond_read_slots.contains(s) &&
          !live_out_slots.contains(s)) {
        unused_count++;
        unused_bytes += SafeShapeBytes(while_op->shape().tuple_shapes(s));
      }
    }

    rep->while_unused_tuple_slots += unused_count;
    rep->while_unused_tuple_bytes += unused_bytes;
    rep->while_passthrough_tuple_slots +=
        static_cast<int64_t>(passthrough_slots.size());
    if ((unused_count > 0 || !passthrough_slots.empty()) &&
        static_cast<int>(rep->while_tuple_hygiene_findings.size()) <
            cfg.max_details_per_category) {
      rep->while_tuple_hygiene_findings.push_back(WhileTupleHygieneFinding{
          std::string(parent_comp->name()), std::string(while_op->name()),
          tuple_size, unused_count,
          static_cast<int64_t>(passthrough_slots.size()), unused_bytes});
    }
  }

  // Analyze loop-invariant ops inside while_body() via topological dataflow.
  const HloInstruction* body_param = body->parameter_instruction(0);
  absl::flat_hash_set<const HloInstruction*> loop_invariant;
  absl::flat_hash_set<const HloInstruction*> derived_from_passthrough;

  for (const HloInstruction* inst : body->MakeInstructionPostOrder()) {
    if (inst->opcode() == HloOpcode::kParameter ||
        inst->opcode() == HloOpcode::kTuple) {
      continue;
    }
    if (inst->opcode() == HloOpcode::kGetTupleElement &&
        inst->operand(0) == body_param) {
      if (passthrough_slots.contains(inst->tuple_index())) {
        loop_invariant.insert(inst);
        derived_from_passthrough.insert(inst);
      }
      continue;
    }
    if (inst->HasSideEffect()) {
      continue;
    }
    if (inst->opcode() == HloOpcode::kConstant ||
        inst->opcode() == HloOpcode::kIota) {
      loop_invariant.insert(inst);
    } else if (inst->operand_count() > 0 &&
               absl::c_all_of(inst->operands(), [&](const HloInstruction* op) {
                 return loop_invariant.contains(op);
               })) {
      loop_invariant.insert(inst);
      if (absl::c_any_of(inst->operands(), [&](const HloInstruction* op) {
            return derived_from_passthrough.contains(op);
          })) {
        derived_from_passthrough.insert(inst);
      }
    }

    if (!loop_invariant.contains(inst)) {
      continue;
    }

    const int64_t bytes = SafeShapeBytes(inst->shape());
    std::string category;
    if (inst->opcode() == HloOpcode::kIota ||
        (inst->opcode() == HloOpcode::kCall &&
         ComputationContainsIota(inst->to_apply()))) {
      category = "iota_or_tril";
      rep->loop_invariant_iotas_or_trils++;
    } else if (IsPureConstantBroadcast(inst) &&
               !ShapeUtil::IsScalar(inst->shape()) &&
               bytes >= cfg.min_loop_invariant_bytes) {
      category = "constant_broadcast";
      rep->loop_invariant_constant_broadcasts++;
    } else if (inst->opcode() == HloOpcode::kConvert &&
               derived_from_passthrough.contains(inst->operand(0)) &&
               bytes >= cfg.min_loop_invariant_bytes) {
      category = "repeated_weight_cast";
      rep->loop_invariant_weight_casts++;
    }

    if (!category.empty()) {
      rep->loop_invariant_total_bytes += bytes;
      if (static_cast<int>(rep->loop_invariant_while_findings.size()) <
          cfg.max_details_per_category) {
        rep->loop_invariant_while_findings.push_back(
            LoopInvariantWhileOpFinding{
                std::string(while_op->name()), std::string(body->name()),
                std::string(inst->name()), std::move(category),
                inst->shape().ToString(false), bytes});
      }
    }
  }
}

void BuildPassRecommendations(HloGraphAnalysisReport* rep) {
  std::vector<PassRecommendation>& recs = rep->recommendations;
  recs.clear();

  // 1. ScanTapeRematPass
  if (rep->redundant_scan_tapes > 0) {
    double vram_mb = rep->redundant_scan_tape_bytes / 1e6;
    double hbm_mb = rep->redundant_scan_hbm_bytes_per_step / 1e6;
    recs.push_back(PassRecommendation{
        "scan-tape-remat",
        "--scan_tape_remat",
        /*auto_applicable=*/true,
        vram_mb >= 1.0 ? RecommendationConfidence::kHigh
                       : RecommendationConfidence::kMedium,
        100.0 + vram_mb,
        absl::StrFormat("saves ~%.2f MB VRAM and ~%.2f MB HBM/step across %d "
                        "redundant tape channel(s)",
                        vram_mb, hbm_mb, rep->redundant_scan_tapes),
        "Producer-to-consumer scan while pair saves values on tape that are "
        "cheaply recomputable from kept tapes or loop-invariant inputs."});
  }

  // 2. CloneBroadcastForMutatorsPass
  if (rep->shared_broadcast_mutator_sites > 0) {
    double copy_mb = rep->shared_broadcast_copy_bytes / 1e6;
    double pinned_mb = rep->shared_broadcast_pinned_vram_bytes / 1e6;
    recs.push_back(PassRecommendation{
        "clone-broadcast-for-mutators",
        "--clone_broadcast",
        /*auto_applicable=*/true,
        copy_mb >= 1.0 ? RecommendationConfidence::kHigh
                       : RecommendationConfidence::kMedium,
        90.0 + copy_mb,
        absl::StrFormat("eliminates ~%.2f MB copy traffic and ~%.2f MB pinned "
                        "zero-buffer VRAM across %d mutator site(s)",
                        copy_mb, pinned_mb,
                        rep->shared_broadcast_mutator_sites),
        "Shared constant/zero broadcasts feeding in-place mutators force "
        "CopyInsertion to materialize large aliasing copies and pin zero "
        "buffers."});
  }

  // 3. UnrolledSubgraphOutliner
  if (rep->unrolled_block_groups > 0) {
    if (rep->profitable_unrolled_block_groups > 0) {
      double saved_kops = rep->unrolled_estimated_saved_ops / 1000.0;
      recs.push_back(PassRecommendation{
          "unrolled-subgraph-outliner",
          "--outline_unrolled",
          /*auto_applicable=*/true,
          rep->unrolled_estimated_saved_ops >= 500
              ? RecommendationConfidence::kHigh
              : RecommendationConfidence::kMedium,
          80.0 + saved_kops * 10.0,
          absl::StrFormat(
              "deduplicates ~%d compile ops across %d profitable group(s) "
              "(frontier pruned: %d -> %d materialized outputs)",
              rep->unrolled_estimated_saved_ops,
              rep->profitable_unrolled_block_groups,
              rep->unrolled_raw_frontier_outputs,
              rep->unrolled_materialized_frontier_outputs),
          "Repeated isomorphic unrolled layer blocks pass the cost-model "
          "profitability gate with pruned materialized-only cut frontiers."});
    } else {
      recs.push_back(PassRecommendation{
          "unrolled-subgraph-outliner",
          "--outline_unrolled",
          /*auto_applicable=*/false,
          RecommendationConfidence::kLow,
          10.0,
          absl::StrFormat("skipped by profitability gate (%d candidate group "
                          "rejected: %s)",
                          rep->unrolled_block_groups,
                          rep->unrolled_block_findings.empty()
                              ? "unprofitable"
                              : rep->unrolled_block_findings[0]
                                    .profitability_reason),
          "Repeated unrolled block(s) were found but rejected by the "
          "profitability gate to avoid VRAM bloat or insufficient compile "
          "savings."});
    }
  }

  // 4. Post-opt beta=1 cuBLASLt aliasing copy avoidance (advisory).
  if (rep->live_beta1_gemm_copies > 0) {
    double copy_mb = rep->live_beta1_gemm_copy_bytes / 1e6;
    recs.push_back(PassRecommendation{
        "cublaslt-beta1-aliasing-avoidance",
        "",
        /*auto_applicable=*/false,
        copy_mb >= 1.0 ? RecommendationConfidence::kHigh
                       : RecommendationConfidence::kMedium,
        70.0 + copy_mb,
        absl::StrFormat("eliminates %d aliased GEMM copy(ies) (~%.2f MB)",
                        rep->live_beta1_gemm_copies, copy_mb),
        "Post-opt cuBLASLt matmul custom-calls alias a live operand that "
        "required CopyInsertion to emit an explicit kCopy."});
  }

  // 5. While loop-invariant code motion (advisory).
  const int64_t total_licm = rep->loop_invariant_constant_broadcasts +
                             rep->loop_invariant_iotas_or_trils +
                             rep->loop_invariant_weight_casts;
  if (total_licm > 0) {
    double licm_mb = rep->loop_invariant_total_bytes / 1e6;
    recs.push_back(PassRecommendation{
        "while-loop-invariant-code-motion",
        "",
        /*auto_applicable=*/false,
        (rep->loop_invariant_weight_casts > 0 || licm_mb >= 1.0)
            ? RecommendationConfidence::kMedium
            : RecommendationConfidence::kLow,
        40.0 + licm_mb,
        absl::StrFormat("hoists %d loop-invariant op(s) (~%.2f MB: %d "
                        "broadcasts, %d iota/tril, %d weight casts)",
                        total_licm, licm_mb,
                        rep->loop_invariant_constant_broadcasts,
                        rep->loop_invariant_iotas_or_trils,
                        rep->loop_invariant_weight_casts),
        "Loop-invariant constant broadcasts, iota/tril masks, or weight casts "
        "are recomputed on every while loop iteration."});
  }

  // 6. Hygiene: chained converts and unused while tuple slots (advisory).
  if (rep->lossless_chained_converts > 0) {
    double mb = rep->lossless_chained_convert_bytes / 1e6;
    recs.push_back(PassRecommendation{
        "chained-convert-simplifier",
        "",
        /*auto_applicable=*/false,
        RecommendationConfidence::kMedium,
        30.0 + mb,
        absl::StrFormat("removes %d lossless chained convert(s) (~%.2f MB "
                        "intermediate precision expansion)",
                        rep->lossless_chained_converts, mb),
        "Lossless widening/narrowing convert round-trips (e.g., "
        "bf16->f32->bf16) can be folded directly to the source tensor."});
  }
  if (rep->while_unused_tuple_slots > 0) {
    double mb = rep->while_unused_tuple_bytes / 1e6;
    recs.push_back(PassRecommendation{
        "while-loop-tuple-simplifier",
        "",
        /*auto_applicable=*/false,
        RecommendationConfidence::kMedium,
        25.0 + mb,
        absl::StrFormat("prunes %d unused while tuple slot(s) (~%.2f MB)",
                        rep->while_unused_tuple_slots, mb),
        "While loop carries tuple slots that are never read in the body, "
        "condition, or after loop exit."});
  }

  // Sort deterministically by descending impact_score, then pass_name.
  absl::c_sort(recs,
               [](const PassRecommendation& a, const PassRecommendation& b) {
                 if (a.impact_score != b.impact_score) {
                   return a.impact_score > b.impact_score;
                 }
                 return a.pass_name < b.pass_name;
               });
}

}  // namespace

absl::string_view ConfidenceToString(RecommendationConfidence confidence) {
  switch (confidence) {
    case RecommendationConfidence::kLow:
      return "low";
    case RecommendationConfidence::kMedium:
      return "medium";
    case RecommendationConfidence::kHigh:
      return "high";
  }
  return "medium";
}

std::string HloGraphAnalysisReport::ToString() const {
  std::string s;
  absl::StrAppendFormat(
      &s,
      "=== HLO Graph Analysis Report (%s) ===\n"
      "Computations: %d | Instructions: %d | While loops: %d\n",
      module_name, total_computations, total_instructions, while_loops);

  absl::StrAppendFormat(
      &s,
      "[1] Redundant Scan Tapes        : %d channels, %.2f MB VRAM "
      "(~%.2f MB HBM/step)\n",
      redundant_scan_tapes, redundant_scan_tape_bytes / 1e6,
      redundant_scan_hbm_bytes_per_step / 1e6);
  for (const ScanTapeFinding& f : scan_tape_findings) {
    absl::StrAppendFormat(
        &s, "      - %s[%d] -> %s[%d]: %s (%.2f MB, remat=%d ops) from %s\n",
        f.fwd_while_name, f.fwd_slot, f.bwd_while_name, f.bwd_slot, f.shape_str,
        f.tape_bytes / 1e6, f.remat_ops, f.source_name);
  }

  absl::StrAppendFormat(
      &s,
      "[2] Shared Broadcast Mutators   : %d sites, %.2f MB copy traffic, "
      "%.2f MB pinned VRAM\n",
      shared_broadcast_mutator_sites, shared_broadcast_copy_bytes / 1e6,
      shared_broadcast_pinned_vram_bytes / 1e6);
  for (const BroadcastMutatorFinding& f : broadcast_mutator_findings) {
    absl::StrAppendFormat(
        &s,
        "      - %s (%s, %.2f MB) in %s: %d uses (%d mutators, %d clones)\n",
        f.instruction_name, f.shape_str, f.tensor_bytes / 1e6,
        f.computation_name, f.total_uses, f.mutating_uses,
        f.extra_clones_needed);
  }

  absl::StrAppendFormat(
      &s,
      "[3] Repeated Unrolled Blocks    : %d groups (%d profitable, %d total "
      "instances, ~%d saved ops, frontier %d -> %d materialized / %d pruned)\n",
      unrolled_block_groups, profitable_unrolled_block_groups,
      unrolled_total_instances, unrolled_estimated_saved_ops,
      unrolled_raw_frontier_outputs, unrolled_materialized_frontier_outputs,
      unrolled_non_materialized_frontier_outputs);
  for (const OutlinedBlockSummary& f : unrolled_block_findings) {
    absl::StrAppendFormat(
        &s,
        "      - %s (seed=%s): %dx %d ops (raw %d), outputs %d -> %d "
        "materialized (%.2f -> %.2f MB), saved=%d ops [%s]\n",
        f.computation_name, f.seed_name, f.instance_count, f.pruned_block_ops,
        f.raw_block_ops, f.raw_output_count, f.materialized_output_count,
        f.raw_output_bytes / 1e6, f.materialized_output_bytes / 1e6,
        f.estimated_saved_ops, f.profitability_reason);
  }

  absl::StrAppendFormat(
      &s, "[4] Live-Operand beta=1 Copies  : %d copies, %.2f MB\n",
      live_beta1_gemm_copies, live_beta1_gemm_copy_bytes / 1e6);
  for (const Beta1AliasCopyFinding& f : beta1_alias_copy_findings) {
    absl::StrAppendFormat(&s,
                          "      - %s operand[%d] <- %s (%s, %.2f MB) in %s\n",
                          f.gemm_name, f.aliased_operand_index, f.copy_name,
                          f.shape_str, f.copy_bytes / 1e6, f.computation_name);
  }

  absl::StrAppendFormat(
      &s,
      "[5] Loop-Invariant While Ops    : %d constant broadcasts, %d iota/tril, "
      "%d repeated weight casts (%.2f MB)\n",
      loop_invariant_constant_broadcasts, loop_invariant_iotas_or_trils,
      loop_invariant_weight_casts, loop_invariant_total_bytes / 1e6);
  for (const LoopInvariantWhileOpFinding& f : loop_invariant_while_findings) {
    absl::StrAppendFormat(&s, "      - [%s] %s in %s (%s): %s (%.2f MB)\n",
                          f.category, f.instruction_name, f.body_name,
                          f.while_name, f.shape_str, f.tensor_bytes / 1e6);
  }

  absl::StrAppendFormat(
      &s,
      "[6] Pre-Opt & While Hygiene     : %d lossless chained converts (%.2f "
      "MB), %d unused while slots (%.2f MB), %d passthrough while slots\n",
      lossless_chained_converts, lossless_chained_convert_bytes / 1e6,
      while_unused_tuple_slots, while_unused_tuple_bytes / 1e6,
      while_passthrough_tuple_slots);

  absl::StrAppend(&s, "=== Recommended Passes ===\n");
  if (recommendations.empty()) {
    absl::StrAppend(&s, "  (none - module looks clean)\n");
  } else {
    for (size_t i = 0; i < recommendations.size(); ++i) {
      const PassRecommendation& r = recommendations[i];
      absl::StrAppendFormat(
          &s, "  %d. %s [confidence=%s, auto=%s, score=%.1f]%s%s\n", i + 1,
          r.pass_name, ConfidenceToString(r.confidence),
          r.auto_applicable ? "yes" : "no", r.impact_score,
          r.cli_flag.empty() ? "" : " flag=", r.cli_flag);
      absl::StrAppendFormat(&s, "     Impact: %s\n", r.estimated_impact);
    }
  }
  return s;
}

std::string HloGraphAnalysisReport::ToJson() const {
  std::string out;
  llvm::raw_string_ostream os(out);
  llvm::json::OStream j(os, /*IndentSize=*/2);
  auto fixed = [&](llvm::StringRef key, double value) {
    j.attributeBegin(key);
    j.rawValue(std::isfinite(value) ? absl::StrFormat("%.4f", value) : "0.0");
    j.attributeEnd();
  };
  auto findings = [&](llvm::StringRef key, const auto& items, auto emit) {
    j.attributeArray(key, [&] {
      for (const auto& item : items) {
        j.object([&] { emit(item); });
      }
    });
  };

  j.object([&] {
    j.attribute("module_name", module_name);
    j.attributeObject("summary", [&] {
      j.attribute("total_computations", total_computations);
      j.attribute("total_instructions", total_instructions);
      j.attribute("while_loops", while_loops);
    });

    j.attributeObject("redundant_scan_tapes", [&] {
      j.attribute("count", redundant_scan_tapes);
      j.attribute("vram_bytes", redundant_scan_tape_bytes);
      fixed("vram_mb", redundant_scan_tape_bytes / 1e6);
      j.attribute("hbm_bytes_per_step", redundant_scan_hbm_bytes_per_step);
      fixed("hbm_mb_per_step", redundant_scan_hbm_bytes_per_step / 1e6);
      findings("findings", scan_tape_findings, [&](const ScanTapeFinding& f) {
        j.attribute("computation", f.computation_name);
        j.attribute("fwd_while", f.fwd_while_name);
        j.attribute("bwd_while", f.bwd_while_name);
        j.attribute("fwd_slot", f.fwd_slot);
        j.attribute("bwd_slot", f.bwd_slot);
        j.attribute("shape", f.shape_str);
        j.attribute("source", f.source_name);
        j.attribute("tape_bytes", f.tape_bytes);
        j.attribute("estimated_hbm_bytes_per_step",
                    f.estimated_hbm_bytes_per_step);
        j.attribute("remat_ops", f.remat_ops);
      });
    });

    j.attributeObject("shared_broadcast_mutators", [&] {
      j.attribute("sites", shared_broadcast_mutator_sites);
      j.attribute("copy_bytes", shared_broadcast_copy_bytes);
      fixed("copy_mb", shared_broadcast_copy_bytes / 1e6);
      j.attribute("pinned_vram_bytes", shared_broadcast_pinned_vram_bytes);
      fixed("pinned_vram_mb", shared_broadcast_pinned_vram_bytes / 1e6);
      findings("findings", broadcast_mutator_findings,
               [&](const BroadcastMutatorFinding& f) {
                 j.attribute("computation", f.computation_name);
                 j.attribute("instruction", f.instruction_name);
                 j.attribute("shape", f.shape_str);
                 j.attribute("tensor_bytes", f.tensor_bytes);
                 j.attribute("total_uses", f.total_uses);
                 j.attribute("mutating_uses", f.mutating_uses);
                 j.attribute("extra_clones_needed", f.extra_clones_needed);
                 j.attribute("estimated_copy_bytes", f.estimated_copy_bytes);
                 j.attribute("estimated_pinned_vram_bytes",
                             f.estimated_pinned_vram_bytes);
               });
    });

    j.attributeObject("repeated_unrolled_blocks", [&] {
      j.attribute("groups", unrolled_block_groups);
      j.attribute("profitable_groups", profitable_unrolled_block_groups);
      j.attribute("total_instances", unrolled_total_instances);
      j.attribute("estimated_saved_ops", unrolled_estimated_saved_ops);
      j.attribute("raw_frontier_outputs", unrolled_raw_frontier_outputs);
      j.attribute("materialized_frontier_outputs",
                  unrolled_materialized_frontier_outputs);
      j.attribute("non_materialized_frontier_outputs",
                  unrolled_non_materialized_frontier_outputs);
      findings("findings", unrolled_block_findings,
               [&](const OutlinedBlockSummary& f) {
                 j.attribute("computation", f.computation_name);
                 j.attribute("seed", f.seed_name);
                 j.attribute("instance_count", f.instance_count);
                 j.attribute("input_count", f.input_count);
                 j.attribute("raw_block_ops", f.raw_block_ops);
                 j.attribute("pruned_block_ops", f.pruned_block_ops);
                 j.attribute("raw_output_count", f.raw_output_count);
                 j.attribute("materialized_output_count",
                             f.materialized_output_count);
                 j.attribute("non_materialized_output_count",
                             f.non_materialized_output_count);
                 j.attribute("evicted_sink_ops", f.evicted_sink_ops);
                 j.attribute("rematerialized_boundary_outputs",
                             f.rematerialized_boundary_outputs);
                 j.attribute("raw_output_bytes", f.raw_output_bytes);
                 j.attribute("materialized_output_bytes",
                             f.materialized_output_bytes);
                 j.attribute("estimated_saved_ops", f.estimated_saved_ops);
                 j.attribute("profitable", f.profitable);
                 j.attribute("profitability_reason", f.profitability_reason);
               });
    });

    j.attributeObject("live_beta1_gemm_copies", [&] {
      j.attribute("count", live_beta1_gemm_copies);
      j.attribute("copy_bytes", live_beta1_gemm_copy_bytes);
      fixed("copy_mb", live_beta1_gemm_copy_bytes / 1e6);
      findings("findings", beta1_alias_copy_findings,
               [&](const Beta1AliasCopyFinding& f) {
                 j.attribute("computation", f.computation_name);
                 j.attribute("gemm", f.gemm_name);
                 j.attribute("copy", f.copy_name);
                 j.attribute("shape", f.shape_str);
                 j.attribute("aliased_operand_index", f.aliased_operand_index);
                 j.attribute("copy_bytes", f.copy_bytes);
               });
    });

    j.attributeObject("loop_invariant_while_ops", [&] {
      j.attribute("constant_broadcasts", loop_invariant_constant_broadcasts);
      j.attribute("iotas_or_trils", loop_invariant_iotas_or_trils);
      j.attribute("repeated_weight_casts", loop_invariant_weight_casts);
      j.attribute("total_bytes", loop_invariant_total_bytes);
      fixed("total_mb", loop_invariant_total_bytes / 1e6);
      findings("findings", loop_invariant_while_findings,
               [&](const LoopInvariantWhileOpFinding& f) {
                 j.attribute("while_op", f.while_name);
                 j.attribute("body", f.body_name);
                 j.attribute("instruction", f.instruction_name);
                 j.attribute("category", f.category);
                 j.attribute("shape", f.shape_str);
                 j.attribute("tensor_bytes", f.tensor_bytes);
               });
    });

    j.attributeObject("hygiene", [&] {
      j.attribute("lossless_chained_converts", lossless_chained_converts);
      j.attribute("lossless_chained_convert_bytes",
                  lossless_chained_convert_bytes);
      j.attribute("while_unused_tuple_slots", while_unused_tuple_slots);
      j.attribute("while_unused_tuple_bytes", while_unused_tuple_bytes);
      j.attribute("while_passthrough_tuple_slots",
                  while_passthrough_tuple_slots);
      findings("chained_convert_findings", chained_convert_findings,
               [&](const LosslessChainedConvertFinding& f) {
                 j.attribute("computation", f.computation_name);
                 j.attribute("instruction", f.instruction_name);
                 j.attribute("shape", f.shape_str);
                 j.attribute("chain", f.chain_str);
                 j.attribute("intermediate_bytes", f.intermediate_bytes);
               });
      findings("while_tuple_findings", while_tuple_hygiene_findings,
               [&](const WhileTupleHygieneFinding& f) {
                 j.attribute("computation", f.computation_name);
                 j.attribute("while_op", f.while_name);
                 j.attribute("tuple_size", f.tuple_size);
                 j.attribute("unused_slots", f.unused_slots);
                 j.attribute("passthrough_slots", f.passthrough_slots);
                 j.attribute("unused_slot_bytes", f.unused_slot_bytes);
               });
    });

    findings("recommended_passes", recommendations,
             [&](const PassRecommendation& r) {
               j.attribute("pass_name", r.pass_name);
               j.attribute("cli_flag", r.cli_flag);
               j.attribute("auto_applicable", r.auto_applicable);
               j.attribute("confidence",
                           std::string(ConfidenceToString(r.confidence)));
               fixed("impact_score", r.impact_score);
               j.attribute("estimated_impact", r.estimated_impact);
               j.attribute("rationale", r.rationale);
             });
  });
  os << "\n";
  return out;
}

absl::StatusOr<HloGraphAnalysisReport> HloGraphAnalyzer::Analyze(
    const HloModule& module) const {
  HloGraphAnalysisReport rep;
  rep.module_name = std::string(module.name());
  rep.total_computations = module.computation_count();

  for (const HloComputation* comp : module.computations()) {
    rep.total_instructions += comp->instruction_count();

    for (const HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      // Count while loops and analyze while body loop-invariants & tuple slots.
      if (inst->opcode() == HloOpcode::kWhile) {
        rep.while_loops++;
        if (!comp->IsFusionComputation()) {
          AnalyzeWhileBodyAndTupleHygiene(comp, inst, config_, &rep);
        }
      }

      // [2] Shared zero/constant broadcast mutators.
      if (!comp->IsFusionComputation() && IsPureConstantBroadcast(inst)) {
        const int64_t bytes = SafeShapeBytes(inst->shape());
        if (bytes >= config_.min_broadcast_mutator_bytes) {
          int total_uses = 0;
          int mut_uses = 0;
          for (const HloInstruction* u : inst->users()) {
            for (int64_t i = 0; i < u->operand_count(); ++i) {
              if (u->operand(i) == inst) {
                total_uses++;
                if (IsInPlaceMutatingUse(u, i)) {
                  mut_uses++;
                }
              }
            }
          }
          if (total_uses >= 2 && mut_uses >= 1) {
            int extra = std::max(mut_uses - (total_uses == mut_uses ? 1 : 0), 1);
            const int64_t copy_bytes = bytes * extra;
            rep.shared_broadcast_mutator_sites += extra;
            rep.shared_broadcast_copy_bytes += copy_bytes;
            rep.shared_broadcast_pinned_vram_bytes += copy_bytes;
            if (static_cast<int>(rep.broadcast_mutator_findings.size()) <
                config_.max_details_per_category) {
              rep.broadcast_mutator_findings.push_back(BroadcastMutatorFinding{
                  std::string(comp->name()), std::string(inst->name()),
                  inst->shape().ToString(false), bytes, total_uses, mut_uses,
                  extra, copy_bytes, copy_bytes});
            }
          }
        }
      }

      // [4] Live-operand beta=1 cuBLASLt / cuBLAS aliasing copies (post-opt).
      if (inst->opcode() == HloOpcode::kCustomCall &&
          (inst->custom_call_target() == "__cublas$lt$matmul" ||
           inst->custom_call_target() == "__cublas$gemm")) {
        const auto* cc = Cast<HloCustomCallInstruction>(inst);
        for (const auto& pair : cc->output_to_operand_aliasing()) {
          const int64_t op_i = pair.second.first;
          if (op_i >= 0 && op_i < inst->operand_count() &&
              inst->operand(op_i)->opcode() == HloOpcode::kCopy) {
            const HloInstruction* copy_op = inst->operand(op_i);
            const int64_t copy_bytes = SafeShapeBytes(copy_op->shape());
            rep.live_beta1_gemm_copies++;
            rep.live_beta1_gemm_copy_bytes += copy_bytes;
            if (static_cast<int>(rep.beta1_alias_copy_findings.size()) <
                config_.max_details_per_category) {
              rep.beta1_alias_copy_findings.push_back(Beta1AliasCopyFinding{
                  std::string(comp->name()), std::string(inst->name()),
                  std::string(copy_op->name()), copy_op->shape().ToString(false),
                  op_i, copy_bytes});
            }
          }
        }
      }

      // [6] Lossless chained converts (e.g., bf16->f32->bf16, f16->f32->f16).
      if (inst->opcode() == HloOpcode::kConvert &&
          inst->operand(0)->opcode() == HloOpcode::kConvert) {
        const HloInstruction* mid_inst = inst->operand(0);
        const PrimitiveType dst = inst->shape().element_type();
        const PrimitiveType mid = mid_inst->shape().element_type();
        const PrimitiveType src = mid_inst->operand(0)->shape().element_type();
        if (IsLosslessWideningRoundTrip(src, mid, dst)) {
          const int64_t mid_bytes = SafeShapeBytes(mid_inst->shape());
          rep.lossless_chained_converts++;
          rep.lossless_chained_convert_bytes += mid_bytes;
          if (static_cast<int>(rep.chained_convert_findings.size()) <
              config_.max_details_per_category) {
            std::string chain_str = absl::StrCat(
                primitive_util::LowercasePrimitiveTypeName(src), "->",
                primitive_util::LowercasePrimitiveTypeName(mid), "->",
                primitive_util::LowercasePrimitiveTypeName(dst));
            rep.chained_convert_findings.push_back(
                LosslessChainedConvertFinding{
                    std::string(comp->name()), std::string(inst->name()),
                    inst->shape().ToString(false), std::move(chain_str),
                    mid_bytes});
          }
        }
      }
    }
  }

  // Use the pass's eligibility checks and cost limits, including helper
  // calls, non-leading slice dimensions, and intra-while duplicate tapes.
  if (rep.while_loops > 0) {
    const ScanTapeAnalysisReport tapes = AnalyzeScanTapes(
        module, config_.min_scan_tape_bytes, config_.max_scan_remat_ops);
    rep.redundant_scan_tapes = tapes.total_redundant_tapes();
    rep.redundant_scan_tape_bytes = tapes.total_redundant_bytes();
    rep.redundant_scan_hbm_bytes_per_step = 3 * rep.redundant_scan_tape_bytes;
    for (const auto& ch : tapes.channels) {
      if (static_cast<int>(rep.scan_tape_findings.size()) >=
          config_.max_details_per_category) {
        break;
      }
      rep.scan_tape_findings.push_back(ScanTapeFinding{
          ch.computation_name, ch.producer_while_name, ch.consumer_while_name,
          ch.producer_slot, ch.consumer_slot, ch.tape_shape,
          ch.source_instruction_name, ch.tape_bytes, 3 * ch.tape_bytes,
          ch.remat_op_count});
    }
  }

  // [3] Repeated isomorphic unrolled blocks discovery (with frontier pruning
  // and profitability scoring).
  ABSL_ASSIGN_OR_RETURN(
      std::vector<OutlinedBlockSummary> blocks,
      DiscoverRepeatedUnrolledBlocks(module, config_.outliner_config));
  for (const OutlinedBlockSummary& blk : blocks) {
    rep.unrolled_block_groups++;
    rep.unrolled_total_instances += blk.instance_count;
    rep.unrolled_raw_frontier_outputs += blk.raw_output_count;
    rep.unrolled_materialized_frontier_outputs += blk.materialized_output_count;
    rep.unrolled_non_materialized_frontier_outputs +=
        blk.non_materialized_output_count;
    if (blk.profitable) {
      rep.profitable_unrolled_block_groups++;
      rep.unrolled_estimated_saved_ops += blk.estimated_saved_ops;
    }
  }
  rep.unrolled_block_findings = std::move(blocks);

  BuildPassRecommendations(&rep);
  return rep;
}

}  // namespace xla

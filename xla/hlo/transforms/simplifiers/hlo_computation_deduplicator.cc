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

#include "xla/hlo/transforms/simplifiers/hlo_computation_deduplicator.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/logging.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/shape_util.h"

namespace xla {

bool HloComputationDeduplicator::ContainsLargeConstants(HloComputation* comp) {
  int64_t total_size = 0;
  for (HloInstruction* instruction : comp->instructions()) {
    if (instruction->IsConstant()) {
      total_size += ShapeUtil::ArrayDataSize(instruction->literal().shape());
      if (total_size > 1024) {
        return true;
      }
    }
  }
  return false;
}

absl::StatusOr<bool> HloComputationDeduplicator::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Bucket by canonical string (which omits callee names under kOff) so two
  // computations with identical outer instructions but different callees never
  // overwrite each other and hide later duplicates of the first representative.
  absl::flat_hash_map<std::string, std::vector<HloComputation*>> unique_comps;
  absl::flat_hash_map<HloComputation*, HloComputation*> replacement;

  // Options to produce a String representation that is similar to
  // HloPrintOptions::Fingerprint() but does not eliminate constants and not
  // dive into sub-computations.
  HloPrintOptions options = HloPrintOptions::Canonical();
  options.set_print_subcomputation_mode(
      HloPrintOptions::PrintSubcomputationMode::kOff);
  options.set_print_infeed_outfeed_config(false);
  options.set_print_only_essential_constants(true);
  options.set_print_operand_shape(!deduplicate_large_computations_);
  options.set_print_ids(false);
  options.set_print_backend_config(true);
  options.set_canonicalize_computations(true);

  // Structural equivalence table for fusion callees when
  // `!mark_fusion_duplications_`. Fusion computations themselves are never
  // added to `replacement` (to preserve their 1:1 caller relationship), but
  // recognizing structurally identical fusion callees allows identical parent
  // computations (e.g. while bodies containing Triton/loop fusions) to be
  // deduplicated cleanly.
  absl::flat_hash_map<const HloComputation*, int64_t> fusion_equiv_id;
  absl::flat_hash_map<std::string, std::vector<const HloComputation*>>
      unique_fusions;
  int64_t next_fusion_equiv_id = 0;

  // Compare two called subcomputations. Since the outer loop visits
  // computations in post-order, non-fusion callees have already been processed
  // into `replacement`.
  auto non_fusion_comp_eq = [&replacement](const HloComputation* a,
                                           const HloComputation* b) {
    const HloComputation* canon_a = a;
    if (auto it = replacement.find(a); it != replacement.end()) {
      canon_a = it->second;
    }
    const HloComputation* canon_b = b;
    if (auto it = replacement.find(b); it != replacement.end()) {
      canon_b = it->second;
    }
    return canon_a->unique_id() == canon_b->unique_id();
  };

  auto get_fusion_equiv_id = [&](const HloComputation* fusion) -> int64_t {
    if (auto it = fusion_equiv_id.find(fusion); it != fusion_equiv_id.end()) {
      return it->second;
    }
    std::string f_str = fusion->ToString(options);
    std::vector<const HloComputation*>& bucket = unique_fusions[f_str];
    for (const HloComputation* cand : bucket) {
      if (cand->Equal(*fusion, /*is_layout_sensitive=*/true,
                      non_fusion_comp_eq)) {
        const int64_t id = fusion_equiv_id.at(cand);
        fusion_equiv_id.emplace(fusion, id);
        return id;
      }
    }
    const int64_t id = next_fusion_equiv_id++;
    bucket.push_back(fusion);
    fusion_equiv_id.emplace(fusion, id);
    return id;
  };

  auto comp_eq = [&](const HloComputation* a, const HloComputation* b) {
    if (non_fusion_comp_eq(a, b)) {
      return true;
    }
    if (!mark_fusion_duplications_ && a->IsFusionComputation() &&
        b->IsFusionComputation()) {
      if (a->instruction_count() != b->instruction_count() ||
          a->num_parameters() != b->num_parameters()) {
        return false;
      }
      return get_fusion_equiv_id(a) == get_fusion_equiv_id(b);
    }
    return false;
  };

  std::vector<HloComputation*> post_order =
      module->MakeComputationPostOrder(execution_threads);
  absl::flat_hash_map<std::pair<int64_t, int64_t>, int> signature_counts;
  if (deduplicate_large_computations_) {
    signature_counts.reserve(post_order.size());
    for (HloComputation* comp : post_order) {
      if (!comp->IsEntryComputation()) {
        ++signature_counts[{comp->instruction_count(), comp->num_parameters()}];
      }
    }
  }

  for (HloComputation* comp : post_order) {
    // Ignore entry computation since it is called from outside and computations
    // with large number of instructions or large-size constants due to increase
    // in time taken to stringify. Also ignore fusion computations, which need
    // to have a 1:1 relationship between caller and computation, except if we
    // run in the mode where we want to annotate duplicate fusion computations.
    if (comp->IsEntryComputation() ||
        (deduplicate_large_computations_ &&
         signature_counts[{comp->instruction_count(), comp->num_parameters()}] <
             2) ||
        (!deduplicate_large_computations_ &&
         (comp->instruction_count() > 128 || ContainsLargeConstants(comp))) ||
        (!mark_fusion_duplications_ && comp->IsFusionComputation())) {
      continue;
    }
    // Don't deduplicate collectives and non-collectives.
    if (absl::c_any_of(
            comp->caller_instructions(), [](const HloInstruction* instr) {
              return hlo_query::IsCollectiveCommunicationOp(instr->opcode());
            })) {
      continue;
    }

    std::string comp_str = comp->ToString(options);

    // HloDataflowAnalysis::IsRegularCallComputation requires that a computation
    // called by a kCall has only kCall callers; keep call targets apart.
    if (absl::c_any_of(comp->caller_instructions(),
                       [](const HloInstruction* instr) {
                         return instr->opcode() == HloOpcode::kCall;
                       })) {
      comp_str += " (call target)";
    }

    std::vector<HloComputation*>& bucket = unique_comps[std::move(comp_str)];
    HloComputation* matched = nullptr;
    for (HloComputation* candidate : bucket) {
      if (candidate->Equal(*comp, /*is_layout_sensitive=*/true, comp_eq)) {
        matched = candidate;
        break;
      }
    }
    if (matched != nullptr) {
      VLOG(2) << "Replacing " << comp->name() << " with " << matched->name();
      replacement[comp] = matched;
    } else {
      bucket.push_back(comp);
    }
  }
  if (mark_fusion_duplications_) {
    module->MarkFusionDuplications(replacement);
  } else {
    module->ReplaceComputations(replacement);
  }
  return !replacement.empty();
}
}  // namespace xla

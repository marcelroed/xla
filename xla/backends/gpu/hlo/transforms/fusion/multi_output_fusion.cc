/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/fusion/multi_output_fusion.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/analysis/reduction_utils.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/hlo_dfs_reachability.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/service/hlo_graph_dumper.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace gpu {

namespace {

bool IsProfitableOperand(HloInstruction* instr) {
  // Effective scalars are not a profitable shared operand. Skip them.
  return !ShapeUtil::IsEffectiveScalar(instr->shape());
}

// Finds and returns the unique `slice` op where `parent` is used in `instr`.
// Returns `nullptr` if no such `slice` exists.
const HloSliceInstruction* FindUniqueSlice(const HloInstruction* parent,
                                           const HloInstruction* instr) {
  if (const auto* slice = DynCast<HloSliceInstruction>(instr)) {
    return slice;
  }
  if (const auto* fusion = DynCast<HloFusionInstruction>(instr)) {
    const HloSliceInstruction* result = nullptr;
    for (size_t i = 0; i < fusion->operand_count(); ++i) {
      if (fusion->operand(i) == parent) {
        // Parameter used more than once -> there's no unique slice.
        if (result) {
          return nullptr;
        }

        auto* called_param = fusion->fused_parameter(i);
        if (called_param->user_count() != 1) {
          return nullptr;
        }

        result = FindUniqueSlice(called_param, called_param->users()[0]);
        if (!result) {
          return nullptr;
        }
      }
    }
    return result;
  }
  return nullptr;
}

FusionDecision ParameterSlicesAreNonOverlapping(const HloInstruction& instr1,
                                                const HloInstruction& instr2,
                                                const HloInstruction* parent) {
  if (parent->shape().IsTuple()) {
    return FusionDecision::Allow();
  }
  // Allow MOF if the parameter is small, even if there's no overlap. 1024 bytes
  // were arbitrarily chosen as the threshold.
  if (ShapeUtil::ByteSizeOfElements(parent->shape()) < 1024) {
    return FusionDecision::Allow();
  }

  const HloSliceInstruction* slice1 = FindUniqueSlice(parent, &instr1);
  const HloSliceInstruction* slice2 = FindUniqueSlice(parent, &instr2);
  if (!slice1 || !slice2) {
    return FusionDecision::Allow();
  }

  // TODO(jreiffers): Check strides as well.
  auto& starts1 = slice1->slice_starts();
  auto& starts2 = slice2->slice_starts();
  auto& limits1 = slice1->slice_limits();
  auto& limits2 = slice2->slice_limits();

  for (int64_t dim = 0; dim < parent->shape().dimensions().size(); ++dim) {
    bool overlap = starts1[dim] < limits2[dim] && starts2[dim] < limits1[dim];
    if (!overlap) {
      return FusionDecision::Forbid("slices are non-overlapping");
    }
  }
  return FusionDecision::Allow();
}

FusionDecision LegalToFuse(const HloInstruction& instr1,
                           const HloInstruction& instr2,
                           const se::DeviceDescription& device_info,
                           FusionInfoCache* fusion_info_cache) {
  CHECK(instr1.opcode() == HloOpcode::kFusion);

  // The emitter only supports in-place DUS for fusions with a single DUS at the
  // root. Don't sibling fuse DUS for now.
  // TODO(b/119178699): Multi-output fusing DUS can improve performance if we
  // share the input and output buffers and add support to the emitter.
  if (instr1.fused_expression_root()->opcode() ==
          HloOpcode::kDynamicUpdateSlice ||
      (instr2.opcode() == HloOpcode::kFusion &&
       instr2.fused_expression_root()->opcode() ==
           HloOpcode::kDynamicUpdateSlice)) {
    return FusionDecision::Forbid("can't fuse multiple DUSs");
  }

  if (ContainsScan(instr1, fusion_info_cache) ||
      ContainsScan(instr2, fusion_info_cache)) {
    return FusionDecision::Forbid(
        "multi-output fusion for scan is not supported");
  }

  // Do this check last, as it may be expensive.
  return FusionFitsInBudget(instr1, instr2, device_info,
                            /*is_consumer_producer_fusion=*/false,
                            fusion_info_cache);
}

// We prefer multi-output fusions over other fusions over unfused ops, because
// we want to preserve fusion opportunities if possible.
int FusionPriority(const HloInstruction* instr) {
  if (instr->IsMultiOutputFusion()) {
    return 2;
  }
  if (HloPredicateIsOp<HloOpcode::kFusion>(instr)) {
    return 1;
  }
  return 0;
}

HloInstruction* SelectPreferredFusionCandidate(
    const std::vector<HloInstruction*> candidates) {
  if (candidates.empty()) {
    return nullptr;
  }
  return *std::max_element(
      candidates.begin(), candidates.end(),
      [](const HloInstruction* a, const HloInstruction* b) {
        return FusionPriority(a) < FusionPriority(b);
      });
}

// Maintains exact reachability over a sequence of vertex contractions (merges)
// on top of a static `HloReachabilityMap`, avoiding O(N^2/64) full-bitset
// descendant sweeps (`UpdateReachabilityForMerge`) on every merge.
//
// Up to `kMaxSupernodes` merged supernodes are tracked in an L1-resident
// 512x512 transitive closure bitmatrix. Any path in the contracted graph either
// uses no supernode (checked in O(1) via `base_map_`) or enters a supernode,
// follows `closure_`, and exits a supernode. Once `kMaxSupernodes` distinct
// supernodes are created, `needs_rebuild()` signals the caller to rebuild
// `base_map_` once after completing the HLO merge.
class BatchedReachability {
 public:
  using Index = HloReachabilityMap::Index;
  static constexpr int kMaxWords = 8;
  static constexpr int kMaxSupernodes = kMaxWords * 64;

  struct Mask {
    std::array<uint64_t, kMaxWords> w = {};

    void Set(int bit) { w[bit >> 6] |= (uint64_t{1} << (bit & 63)); }
    bool Test(int bit) const {
      return (w[bit >> 6] & (uint64_t{1} << (bit & 63))) != 0;
    }
    void operator|=(const Mask& other) {
      for (int i = 0; i < kMaxWords; ++i) {
        w[i] |= other.w[i];
      }
    }
    Mask Difference(const Mask& already_set) const {
      Mask diff;
      for (int i = 0; i < kMaxWords; ++i) {
        diff.w[i] = w[i] & ~already_set.w[i];
      }
      return diff;
    }
    bool Intersects(const Mask& other) const {
      uint64_t acc = 0;
      for (int i = 0; i < kMaxWords; ++i) {
        acc |= (w[i] & other.w[i]);
      }
      return acc != 0;
    }
    bool Empty() const {
      uint64_t acc = 0;
      for (int i = 0; i < kMaxWords; ++i) {
        acc |= w[i];
      }
      return acc == 0;
    }
    template <typename Fn>
    void ForEachBit(Fn&& fn) const {
      for (int i = 0; i < kMaxWords; ++i) {
        uint64_t word = w[i];
        while (word != 0) {
          int bit = std::countr_zero(word);
          fn((i << 6) | bit);
          word &= (word - 1);
        }
      }
    }
  };

  void Reset(HloReachabilityMap* base_map, int64_t num_instructions) {
    base_map_ = base_map;
    num_supernodes_ = 0;
    needs_rebuild_ = false;
    global_min_member_ = std::numeric_limits<Index>::max();
    index_to_super_.assign(static_cast<size_t>(num_instructions), -1);
  }

  bool active() const { return base_map_ != nullptr; }
  bool needs_rebuild() const { return needs_rebuild_; }
  bool has_supernodes() const { return num_supernodes_ > 0; }

  bool IsPresent(const HloInstruction* instr) const {
    return base_map_->IsPresent(instr);
  }

  void Replace(const HloInstruction* original,
               const HloInstruction* replacement) {
    base_map_->Replace(original, replacement);
  }

  // Records that `remove` is about to be merged into `keep`. Must be called
  // BEFORE the HLO merge removes `remove` and clears its `local_id_`.
  void PrepareMerge(const HloInstruction* keep, const HloInstruction* remove,
                    bool is_producer_consumer) {
    if (needs_rebuild_) {
      return;
    }
    const Index idx_keep = base_map_->GetIndex(keep);
    const Index idx_rem = base_map_->GetIndex(remove);
    if (idx_keep == idx_rem) {
      return;
    }
    const int s_keep = SuperOf(idx_keep);
    const int s_rem = SuperOf(idx_rem);
    // If `remove` is a direct operand of `keep` with no other outgoing edges
    // and is not already part of a supernode, merging it into `keep` cannot
    // introduce any new reachability paths between surviving instructions.
    if (is_producer_consumer && s_rem == -1 && remove->user_count() == 1 &&
        remove->control_successors().empty()) {
      return;
    }
    if (s_keep != -1 && s_keep == s_rem) {
      return;
    }
    if (s_keep == -1 && s_rem == -1) {
      if (num_supernodes_ == kMaxSupernodes) {
        needs_rebuild_ = true;
        return;
      }
      const int s = num_supernodes_++;
      members_[s].clear();
      min_member_[s] = std::numeric_limits<Index>::max();
      max_member_[s] = 0;
      closure_[s] = Mask{};
      closure_[s].Set(s);
      rev_closure_[s] = Mask{};
      rev_closure_[s].Set(s);
      AddMemberToSupernode(s, idx_keep);
      AddMemberToSupernode(s, idx_rem);
    } else if (s_keep != -1 && s_rem == -1) {
      AddMemberToSupernode(s_keep, idx_rem);
    } else if (s_keep == -1 && s_rem != -1) {
      AddMemberToSupernode(s_rem, idx_keep);
    } else {
      // Merge supernode `s_rem` into `s_keep`.
      for (Index m : members_[s_rem]) {
        members_[s_keep].push_back(m);
        index_to_super_[m] = static_cast<int16_t>(s_keep);
      }
      min_member_[s_keep] = std::min(min_member_[s_keep], min_member_[s_rem]);
      max_member_[s_keep] = std::max(max_member_[s_keep], max_member_[s_rem]);
      members_[s_rem].clear();
      min_member_[s_rem] = std::numeric_limits<Index>::max();
      max_member_[s_rem] = 0;
      Mask merged_out = closure_[s_keep];
      merged_out |= closure_[s_rem];
      Mask either;
      either.Set(s_keep);
      either.Set(s_rem);
      for (int i = 0; i < num_supernodes_; ++i) {
        if (closure_[i].Intersects(either)) {
          Mask added = merged_out.Difference(closure_[i]);
          closure_[i] |= merged_out;
          added.ForEachBit([&](int k) { rev_closure_[k].Set(i); });
        }
      }
    }
  }

  Mask ComputeSuperReachesTo(const HloInstruction* v) const {
    const Index iv = base_map_->GetIndex(v);
    const int sv = SuperOf(iv);
    if (sv != -1) {
      Mask result;
      result.Set(sv);
      return result;
    }
    Mask result;
    // `base_map_` indices are assigned in post-order (defs before uses), so
    // `base_map_->IsReachable(m, iv)` can only be true when `m <= iv`.
    if (num_supernodes_ == 0 || iv < global_min_member_) {
      return result;
    }
    for (int j = 0; j < num_supernodes_; ++j) {
      if (members_[j].empty() || min_member_[j] > iv) {
        continue;
      }
      for (Index m : members_[j]) {
        if (m <= iv && base_map_->IsReachable(m, iv)) {
          result.Set(j);
          break;
        }
      }
    }
    return result;
  }

  // Checks if `u` reaches `v` through one or more merged supernodes. Checks
  // `v_to` first (which reads at most one L1-hot row `iv` of `base_map_`, and
  // is empty whenever `iv < global_min_member_`), then only probes the reverse-
  // closure supernodes `j` that can actually reach `v_to`.
  bool IsReachableViaSupernodes(const HloInstruction* u,
                                const HloInstruction* v,
                                const Mask* precomputed_v_to = nullptr) const {
    if (num_supernodes_ == 0) {
      return false;
    }
    Mask local_v_to;
    const Mask& v_to = precomputed_v_to != nullptr
                           ? *precomputed_v_to
                           : (local_v_to = ComputeSuperReachesTo(v));
    if (v_to.Empty()) {
      return false;
    }
    const Index iu = base_map_->GetIndex(u);
    const int su = SuperOf(iu);
    if (su != -1) {
      return closure_[su].Intersects(v_to);
    }
    Mask need_from;
    v_to.ForEachBit([&](int k) { need_from |= rev_closure_[k]; });
    bool reachable = false;
    need_from.ForEachBit([&](int j) {
      if (reachable || members_[j].empty() || max_member_[j] < iu) {
        return;
      }
      for (Index m : members_[j]) {
        if (m >= iu && base_map_->IsReachable(iu, m)) {
          reachable = true;
          return;
        }
      }
    });
    return reachable;
  }

  bool IsReachable(const HloInstruction* u, const HloInstruction* v,
                   const Mask* precomputed_v_to = nullptr) const {
    if (u == v) {
      return true;
    }
    const Index iu = base_map_->GetIndex(u);
    const Index iv = base_map_->GetIndex(v);
    if (iu == iv || (iu < iv && base_map_->IsReachable(iu, iv))) {
      return true;
    }
    return IsReachableViaSupernodes(u, v, precomputed_v_to);
  }

  bool IsBaseConnected(const HloInstruction* a, const HloInstruction* b) const {
    return base_map_->IsConnected(a, b);
  }

 private:
  int SuperOf(Index idx) const {
    return idx < index_to_super_.size() ? index_to_super_[idx] : -1;
  }

  void AddMemberToSupernode(int s, Index w) {
    if (w >= index_to_super_.size()) {
      index_to_super_.resize(w + 1, -1);
    }
    members_[s].push_back(w);
    index_to_super_[w] = static_cast<int16_t>(s);
    min_member_[s] = std::min(min_member_[s], w);
    max_member_[s] = std::max(max_member_[s], w);
    global_min_member_ = std::min(global_min_member_, w);

    Mask in_from;
    Mask out_to;
    in_from.Set(s);
    out_to.Set(s);
    for (int j = 0; j < num_supernodes_; ++j) {
      if (j == s || members_[j].empty()) {
        continue;
      }
      if (min_member_[j] <= w) {
        for (Index m : members_[j]) {
          if (m <= w && base_map_->IsReachable(m, w)) {
            in_from.Set(j);
            break;
          }
        }
      }
      if (max_member_[j] >= w) {
        for (Index m : members_[j]) {
          if (m >= w && base_map_->IsReachable(w, m)) {
            out_to.Set(j);
            break;
          }
        }
      }
    }

    Mask total_out = closure_[s];
    out_to.ForEachBit([&](int j) { total_out |= closure_[j]; });
    {
      Mask added = total_out.Difference(closure_[s]);
      closure_[s] = total_out;
      added.ForEachBit([&](int k) { rev_closure_[k].Set(s); });
    }
    for (int i = 0; i < num_supernodes_; ++i) {
      if (closure_[i].Intersects(in_from)) {
        Mask added = total_out.Difference(closure_[i]);
        closure_[i] |= total_out;
        added.ForEachBit([&](int k) { rev_closure_[k].Set(i); });
      }
    }
  }

  HloReachabilityMap* base_map_ = nullptr;
  int num_supernodes_ = 0;
  bool needs_rebuild_ = false;
  Index global_min_member_ = std::numeric_limits<Index>::max();
  std::vector<int16_t> index_to_super_;
  std::array<std::vector<Index>, kMaxSupernodes> members_;
  std::array<Index, kMaxSupernodes> min_member_;
  std::array<Index, kMaxSupernodes> max_member_;
  std::array<Mask, kMaxSupernodes> closure_;
  std::array<Mask, kMaxSupernodes> rev_closure_;
};

// Local-id-indexed cache for expensive per-instruction MOF eligibility and
// loop-shape metadata (invalidated whenever an instruction is modified).
class MofInstructionCache {
 public:
  bool IsFusibleRoot(const HloInstruction* instr,
                     const se::DeviceDescription& device_info) {
    Entry* entry = GetOrCreateEntry(instr);
    if (entry != nullptr) {
      if (entry->is_fusible_root == -1) {
        entry->is_fusible_root =
            IsFusibleAsMultiOutputFusionRoot(*instr, device_info) ? 1 : 0;
      }
      return entry->is_fusible_root == 1;
    }
    return IsFusibleAsMultiOutputFusionRoot(*instr, device_info);
  }

  bool IsSiblingCandidate(const HloInstruction* instr,
                          const se::DeviceDescription& device_info) {
    if (instr->users().empty()) {
      return false;
    }
    if (instr->IsMultiOutputFusion() &&
        !absl::c_all_of(instr->users(),
                        HloPredicateIsOp<HloOpcode::kGetTupleElement>)) {
      return false;
    }
    Entry* entry = GetOrCreateEntry(instr);
    if (entry != nullptr) {
      if (entry->is_sibling_body == -1) {
        const bool root_ok = IsFusibleRoot(instr, device_info);
        entry->is_sibling_body =
            (root_ok && !IsNestableVariadicReduction(*instr, device_info)) ? 1
                                                                           : 0;
      }
      return entry->is_sibling_body == 1;
    }
    return IsFusibleAsMultiOutputFusionRoot(*instr, device_info) &&
           !IsNestableVariadicReduction(*instr, device_info);
  }

  // O(1) necessary check for `ShapesCompatibleForMultiOutputFusion(a, b)`:
  // returns false only when `a` and `b` are guaranteed to have incompatible
  // loop shapes (tuple vs non-tuple, or distinct static element counts).
  bool CanPossiblyHaveCompatibleLoopShapes(
      const HloInstruction* a, const HloInstruction* b,
      const se::DeviceDescription& device_info) {
    const Entry* ea = EnsureLoopInfo(a, device_info);
    const Entry* eb = EnsureLoopInfo(b, device_info);
    if (ea == nullptr || eb == nullptr) {
      return true;
    }
    if (ea->is_tuple_loop != eb->is_tuple_loop) {
      return false;
    }
    if (!ea->is_tuple_loop && ea->loop_num_elements >= 0 &&
        eb->loop_num_elements >= 0 &&
        ea->loop_num_elements != eb->loop_num_elements) {
      return false;
    }
    return true;
  }

  bool IsDusRoot(const HloInstruction* instr) {
    return instr->opcode() == HloOpcode::kFusion &&
           instr->fused_expression_root()->opcode() ==
               HloOpcode::kDynamicUpdateSlice;
  }

  void Invalidate(const HloInstruction* instr) {
    const int32_t id = instr->local_id();
    if (id >= 0 && static_cast<size_t>(id) < entries_.size()) {
      Entry& e = entries_[static_cast<size_t>(id)];
      if (e.instr == instr) {
        e = Entry{};
      }
    }
  }

 private:
  struct Entry {
    const HloInstruction* instr = nullptr;
    int8_t is_fusible_root = -1;
    int8_t is_sibling_body = -1;
    int8_t has_loop_info = 0;
    bool is_tuple_loop = false;
    int64_t loop_num_elements = -1;
  };

  Entry* GetOrCreateEntry(const HloInstruction* instr) {
    const int32_t id = instr->local_id();
    if (id < 0) {
      return nullptr;
    }
    const size_t idx = static_cast<size_t>(id);
    if (idx >= entries_.size()) {
      entries_.resize(idx + 1);
    }
    Entry& entry = entries_[idx];
    if (entry.instr != instr) {
      entry = Entry{};
      entry.instr = instr;
    }
    return &entry;
  }

  const Entry* EnsureLoopInfo(const HloInstruction* instr,
                              const se::DeviceDescription& device_info) {
    Entry* entry = GetOrCreateEntry(instr);
    if (entry == nullptr) {
      return nullptr;
    }
    if (!entry->has_loop_info) {
      const HloInstruction* hero =
          GetRealHeroForMultiOutputFusion(*instr, device_info);
      const HloInstruction& inner_hero =
          hero->parent()->IsFusionComputation() ? FindNonTrivialHero(*hero)
                                                : *hero;
      const Shape& loop_shape =
          (IsReductionFromOrToContiguousDimensions(*hero, device_info) ||
           GetDescriptionForTiledTransposeEmitter(inner_hero).has_value())
              ? inner_hero.operand(0)->shape()
              : hero->shape();
      entry->is_tuple_loop = loop_shape.IsTuple();
      entry->loop_num_elements =
          (!loop_shape.IsTuple() && loop_shape.IsArray() &&
           !loop_shape.is_unbounded_dynamic())
              ? ShapeUtil::ElementsIn(loop_shape)
              : -1;
      entry->has_loop_info = 1;
    }
    return entry;
  }

  std::vector<Entry> entries_;
};

// Do not fuse a producer if the other operands of the fusion are
// reachable from the producer, this would create a cycle.
FusionDecision OperandReachableFromProducer(
    const HloInstruction& producer, const HloInstruction& consumer,
    const BatchedReachability* batched_reachability,
    const HloDfsReachability* dfs_reachability) {
  const bool use_batched =
      batched_reachability != nullptr && batched_reachability->active();
  auto is_present = [&](const HloInstruction* instr) {
    return use_batched ? batched_reachability->IsPresent(instr)
                       : dfs_reachability->IsPresent(instr);
  };
  auto is_reachable = [&](const HloInstruction* from,
                          const HloInstruction* to) {
    return use_batched ? batched_reachability->IsReachable(from, to)
                       : dfs_reachability->IsReachable(from, to);
  };
  CHECK(is_present(&producer))
      << "Reachability map is incomplete. This should never happen.";
  for (const auto* operand : consumer.operands()) {
    // If a get-tuple-element instruction is not in the reachability
    // map, it has been created by fusion in this pass. Simply move
    // on to its operand, which is in the reachability map.
    while (!is_present(operand) &&
           HloPredicateIsOp<HloOpcode::kGetTupleElement>(operand)) {
      operand = operand->operand(0);
    }
    CHECK(is_present(operand))
        << "Reachability map is incomplete. This should never "
           "happen.";
    if (&producer != operand && is_reachable(&producer, operand)) {
      return FusionDecision::Forbid(
          absl::StrCat(producer.name(), " would introduce a cycle when fused"));
    }
  }
  return FusionDecision::Allow();
}

FusionDecision ProducerCandidateIsFusible(
    const HloInstruction& producer, const HloInstruction& consumer,
    const BatchedReachability* batched_reachability,
    const HloDfsReachability* dfs_reachability,
    MofInstructionCache* mof_cache, FusionInfoCache* fusion_info_cache,
    const se::DeviceDescription& device_info,
    GpuPerformanceModel& gpu_performance_model,
    GpuHloCostAnalysis* cost_analysis,
    absl::FunctionRef<void(const HloInstruction*)> ensure_cost_analyzed) {
  const bool fast_reachability =
      batched_reachability != nullptr && batched_reachability->active();
  if (!mof_cache->IsFusibleRoot(&consumer, device_info)) {
    return FusionDecision::Forbid(
        "consumer not eligible as multi-output fusion root.");
  }

  if (ContainsScan(producer, fusion_info_cache) ||
      ContainsScan(consumer, fusion_info_cache)) {
    return FusionDecision::Forbid(
        "multi-output fusion for scan is not supported");
  }

  if (fast_reachability) {
    RETURN_IF_NOT_FUSIBLE(OperandReachableFromProducer(
        producer, consumer, batched_reachability, dfs_reachability));
  }

  if (!mof_cache->CanPossiblyHaveCompatibleLoopShapes(&consumer, &producer,
                                                      device_info)) {
    return FusionDecision::Forbid("different loop shapes");
  }

  RETURN_IF_NOT_FUSIBLE(
      ShapesCompatibleForMultiOutputFusion(consumer, producer, device_info));

  RETURN_IF_NOT_FUSIBLE(FusionFitsInBudget(
      producer, consumer, device_info,
      /*is_consumer_producer_fusion=*/false, fusion_info_cache));

  ensure_cost_analyzed(&producer);
  ensure_cost_analyzed(&consumer);

  if (cost_analysis->ProducerConsumerMergedTooLarge(producer, consumer)) {
    return FusionDecision::Forbid("will generate too large IR");
  }

  if (!fast_reachability) {
    RETURN_IF_NOT_FUSIBLE(OperandReachableFromProducer(
        producer, consumer, batched_reachability, dfs_reachability));
  }

  GpuPerformanceModel::RunTimes t =
      gpu_performance_model.EstimateRunTimesForMultiOutputFusion(
          &producer, &consumer, cost_analysis);
  if (t.time_fused > t.time_unfused) {
    return FusionDecision::Forbid("will execute slower if fused");
  }

  return FusionDecision::Allow();
}

std::vector<HloInstruction*> GetProducerConsumerMultiOutputFusionCandidates(
    const HloInstruction* producer,
    const BatchedReachability* batched_reachability,
    const HloDfsReachability* dfs_reachability,
    MofInstructionCache* mof_cache, FusionInfoCache* fusion_info_cache,
    const se::DeviceDescription& device_info, const GpuAliasInfo* alias_info,
    GpuPerformanceModel& gpu_performance_model,
    GpuHloCostAnalysis* cost_analysis,
    absl::FunctionRef<void(const HloInstruction*)> ensure_cost_analyzed) {
  std::vector<HloInstruction*> fusion_candidates;
  if (producer->user_count() == 0) {
    return fusion_candidates;
  }

  // If there is only one user, and it is not a multi-output fusion node, this
  // fusion possibility was already considered and rejected by the FusionMerger
  // pass. No need to try again!
  if (producer->user_count() == 1 &&
      !producer->users()[0]->IsMultiOutputFusion()) {
    return fusion_candidates;
  }

  // Fast O(1) rejection before querying `alias_info` or scanning users.
  if (producer->IsMultiOutputFusion() || producer->IsCustomFusion() ||
      !producer->IsFusible()) {
    return fusion_candidates;
  }

  const HloComputation* computation = producer->parent();
  const HloModule* module = computation->parent();
  bool dump_fusion =
      module->config().debug_options().xla_dump_fusion_visualization();

  // If no user can be a MOF root (e.g. all users are Triton/cuBLAS custom
  // fusions or root tuple), skip `IsProducerMultiOutputFusible` entirely.
  if (!dump_fusion &&
      !absl::c_any_of(producer->users(), [&](const HloInstruction* consumer) {
        return mof_cache->IsFusibleRoot(consumer, device_info);
      })) {
    return fusion_candidates;
  }

  // If the producer is not a valid candidate for MOF, no need to check any of
  // its users.
  if (!IsProducerMultiOutputFusible(*producer, alias_info, device_info)) {
    return fusion_candidates;
  }

  for (HloInstruction* consumer : producer->users()) {
    VLOG(3) << "Looking at producer " << producer->name()
            << " and its consumer " << consumer->name();

    if (auto decision = ProducerCandidateIsFusible(
            *producer, *consumer, batched_reachability, dfs_reachability,
            mof_cache, fusion_info_cache, device_info, gpu_performance_model,
            cost_analysis, ensure_cost_analyzed)) {
      fusion_candidates.push_back(consumer);
    } else if (dump_fusion) {
      RegisterFusionState(
          *computation,
          absl::StrCat("Not considering fusion of producer |", producer->name(),
                       "| into consumer |", consumer->name(),
                       "| due to: ", decision.Explain()),
          *consumer, producer);
    }
  }
  return fusion_candidates;
}

bool IsSiblingFusionCandidate(const HloInstruction* instr,
                              const se::DeviceDescription& device_info) {
  if (instr->users().empty() ||
      !IsFusibleAsMultiOutputFusionRoot(*instr, device_info) ||
      IsNestableVariadicReduction(*instr, device_info)) {
    return false;
  }
  // Check if the users of multioutput fusion is not a get-tuple-element.
  // If this is the case, we bail out because the transformation assumes
  // the users are get-tuple-element.
  return (!instr->IsMultiOutputFusion() ||
          absl::c_all_of(instr->users(),
                         HloPredicateIsOp<HloOpcode::kGetTupleElement>));
}

// A column reduction emitted in one pass gets a grid sized for its output,
// often far fewer blocks than cores. Merging a sibling that is not a reduction
// runs the sibling on that grid too, which is slower than two kernels, unless
// the sibling is too small to fill the GPU on its own either. Grids that fill
// every core still merge well.
FusionDecision ColumnReductionDoesNotStarveSibling(
    const HloInstruction& sibling_consumer_1,
    const HloInstruction& sibling_consumer_2,
    const se::DeviceDescription& device_info,
    FusionInfoCache* fusion_info_cache,
    HloFusionAnalysisCache* fusion_analysis_cache) {
  // Fast O(1) skip when neither sibling has an unnested reduction (already
  // cached in `fusion_info_cache` by `LegalToFuse` / `FusionFitsInBudget`):
  // `FindHeroReduction()` can only be non-null when `NumUnnestedReductions > 0`,
  // so skipping avoids constructing two `HloFusionAnalysis` objects for every
  // non-reduction sibling pair.
  if (fusion_info_cache != nullptr) {
    const int64_t r1 =
        fusion_info_cache->GetNumUnnestedReductions(sibling_consumer_1);
    const int64_t r2 =
        fusion_info_cache->GetNumUnnestedReductions(sibling_consumer_2);
    if (r1 == 0 && r2 == 0) {
      return FusionDecision::Allow();
    }
  }
  const HloInstruction* reduction = &sibling_consumer_1;
  const HloInstruction* other = &sibling_consumer_2;
  if (fusion_info_cache != nullptr &&
      fusion_info_cache->GetNumUnnestedReductions(*reduction) == 0) {
    std::swap(reduction, other);
  } else if (fusion_analysis_cache->Get(*reduction).FindHeroReduction() ==
             nullptr) {
    std::swap(reduction, other);
  }
  const HloFusionAnalysis& reduction_analysis =
      fusion_analysis_cache->Get(*reduction);
  const HloInstruction* hero = reduction_analysis.FindHeroReduction();
  if (hero == nullptr) {
    return FusionDecision::Allow();
  }
  if ((fusion_info_cache == nullptr ||
       fusion_info_cache->GetNumUnnestedReductions(*other) > 0) &&
      fusion_analysis_cache->Get(*other).FindHeroReduction() != nullptr) {
    return FusionDecision::Allow();
  }
  const ReductionDimensions reduction_dimensions =
      GetReductionKindAndContiguousComponents(*hero);
  // TreeReductionRewriter has already split reductions that are not race
  // free. This guard only keeps unsplit input, e.g. in tests, away from the
  // emitter query.
  if (reduction_dimensions.is_row_reduction ||
      !ReductionIsRaceFree(reduction_dimensions, device_info)) {
    return FusionDecision::Allow();
  }
  // The sibling joins a single reduction group, so only one blockIdx.z slice
  // of the grid runs it.
  const se::BlockDim reduction_grid =
      GpuPerformanceModelBase::EstimateFusionLaunchDimensions(
          reduction_analysis)
          .block_counts();
  const int64_t num_blocks = reduction_grid.x * reduction_grid.y;
  const int64_t other_num_blocks =
      GpuPerformanceModelBase::EstimateFusionLaunchDimensions(
          fusion_analysis_cache->Get(*other))
          .num_blocks();
  if (num_blocks < device_info.core_count() &&
      other_num_blocks >= device_info.core_count()) {
    return FusionDecision::Forbid(absl::StrCat(
        "column reduction ", reduction->name(), " runs on ", num_blocks,
        " blocks, too few for sibling ", other->name()));
  }
  return FusionDecision::Allow();
}

FusionDecision CanFuseSiblings(
    const HloInstruction& sibling_consumer_1,
    const HloInstruction& sibling_consumer_2,
    const HloInstruction& common_producer,
    absl::FunctionRef<bool()> are_siblings_connected,
    bool fast_reachability_check, FusionInfoCache* fusion_info_cache,
    HloFusionAnalysisCache* fusion_analysis_cache,
    const se::DeviceDescription& device_info) {
  if (fast_reachability_check && are_siblings_connected()) {
    return FusionDecision::Forbid(
        absl::StrCat(sibling_consumer_1.name(), " and ",
                     sibling_consumer_2.name(), " are connected"));
  }

  RETURN_IF_NOT_FUSIBLE(ShapesCompatibleForMultiOutputFusion(
      sibling_consumer_1, sibling_consumer_2, device_info));

  // Technically, this check is order-dependent (e.g. siblings A, B, C where
  // {A, B} and {B, C} overlap, but {A, C} do not. If the priority order is
  // [C, A, B], only {C, B} will be fused, and A will only be fused in the
  // next iteration of the fusion pipeline, potentially requiring several
  // iterations to converge. We assume this case to be very rare in
  // practice.
  RETURN_IF_NOT_FUSIBLE(ParameterSlicesAreNonOverlapping(
      sibling_consumer_1, sibling_consumer_2, &common_producer));

  RETURN_IF_NOT_FUSIBLE(LegalToFuse(sibling_consumer_1, sibling_consumer_2,
                                    device_info, fusion_info_cache));

  if (!fast_reachability_check && are_siblings_connected()) {
    return FusionDecision::Forbid(
        absl::StrCat(sibling_consumer_1.name(), " and ",
                     sibling_consumer_2.name(), " are connected"));
  }

  // Builds a fusion emitter, so it only runs for pairs that are legal to fuse.
  RETURN_IF_NOT_FUSIBLE(ColumnReductionDoesNotStarveSibling(
      sibling_consumer_1, sibling_consumer_2, device_info, fusion_info_cache,
      fusion_analysis_cache));
  return FusionDecision::Allow();
}

class OptionalMutexLock {
 public:
  explicit OptionalMutexLock(std::mutex* mu) : mu_(mu) {
    if (mu_ != nullptr) {
      mu_->lock();
    }
  }
  ~OptionalMutexLock() {
    if (mu_ != nullptr) {
      mu_->unlock();
    }
  }
  OptionalMutexLock(const OptionalMutexLock&) = delete;
  OptionalMutexLock& operator=(const OptionalMutexLock&) = delete;

 private:
  std::mutex* mu_;
};

// Runs multi-output fusion on a single non-fusion `computation` using purely
// local analysis/reachability/cost-model state. When running concurrently
// across independent computations, `module_mutation_mu` serializes only
// HloModule-level mutations (`AddInstruction(CreateFusion)`,
// `ReplaceInstruction`, `MergeFusionInstructionIntoMultiOutput`,
// `FuseInstructionIntoMultiOutput`, `RemoveInstruction`, and `ConsumeFuel`).
absl::StatusOr<bool> DoMultiOutputFusionForComputation(
    HloComputation* computation, const se::DeviceDescription& device_info,
    const GpuAliasInfo* alias_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size_function,
    absl::string_view pass_name, int64_t max_instructions_for_reachability_map,
    std::mutex* module_mutation_mu) {
  bool changed = false;
  std::vector<HloInstruction*> defs_before_uses =
      computation->MakeInstructionPostOrder();

  MofInstructionCache mof_cache;
  bool has_any_mof_root = false;
  for (const HloInstruction* instr : defs_before_uses) {
    if (mof_cache.IsFusibleRoot(instr, device_info)) {
      has_any_mof_root = true;
      break;
    }
  }
  if (!has_any_mof_root) {
    return false;
  }

  std::unique_ptr<HloReachabilityMap> reachability_map;
  std::unique_ptr<HloDfsReachability> dfs_reachability;
  auto recompute_reachability = [&]() {
    if (computation->instruction_count() <=
        max_instructions_for_reachability_map) {
      reachability_map = HloReachabilityMap::Build(computation);
      dfs_reachability.reset();
    } else {
      dfs_reachability = HloDfsReachability::Build(computation);
      reachability_map.reset();
    }
  };

  recompute_reachability();
  BatchedReachability batched_reachability;
  if (reachability_map != nullptr) {
    batched_reachability.Reset(reachability_map.get(),
                               computation->instruction_count());
  }
  // Lazily populate `cost_analysis` only for instructions that actually reach
  // `ProducerConsumerMergedTooLarge` / `EstimateRunTimesForMultiOutputFusion`,
  // avoiding full-computation traversal over Triton/cuBLAS fusions and sibling-
  // only ops.
  GpuHloCostAnalysis cost_analysis({shape_size_function,
                                    /*per_second_rates=*/{},
                                    /*min_latencies_seconds=*/{},
                                    /*count_multiple_input_accesses=*/true},
                                   device_info);
  absl::flat_hash_set<const HloInstruction*> cost_analyzed;
  auto ensure_cost_analyzed = [&](const HloInstruction* instr) {
    if (cost_analyzed.insert(instr).second) {
      CHECK_OK(cost_analysis.RevisitInstruction(instr));
    }
  };
  auto remove_from_cost_analysis = [&](const HloInstruction* instr) {
    if (cost_analyzed.erase(instr) > 0) {
      CHECK_OK(cost_analysis.RemoveInstruction(instr));
    }
  };

  FusionInfoCache fusion_info_cache(device_info);
  GpuPerformanceModelCache gpu_performance_model_cache;
  HloFusionAnalysisCache fusion_analysis_cache(device_info);
  GpuPerformanceModel gpu_performance_model(device_info, fusion_analysis_cache,
                                            gpu_performance_model_cache);

  const HloModule* module = computation->parent();
  const bool dump_fusion =
      module->config().debug_options().xla_dump_fusion_visualization();

  auto dump_fusion_state = [&](const HloInstruction& consumer,
                               absl::string_view label,
                               const HloInstruction* producer = nullptr) {
    if (dump_fusion) {
      RegisterFusionState(*computation, label, consumer, producer);
    }
  };

  auto invalidate_all_caches = [&](const HloInstruction* instr) {
    gpu_performance_model_cache.Invalidate(*instr);
    fusion_analysis_cache.Invalidate(instr->unique_id());
    fusion_info_cache.Invalidate(instr);
    mof_cache.Invalidate(instr);
  };

  auto maybe_rebuild_batched_reachability = [&]() {
    if (reachability_map == nullptr) {
      recompute_reachability();
      if (reachability_map != nullptr) {
        batched_reachability.Reset(reachability_map.get(),
                                   computation->instruction_count());
      }
    } else if (batched_reachability.needs_rebuild()) {
      recompute_reachability();
      if (reachability_map != nullptr) {
        batched_reachability.Reset(reachability_map.get(),
                                   computation->instruction_count());
      } else {
        batched_reachability.Reset(nullptr, 0);
      }
    }
  };

  auto fuse_siblings_batched = [&](HloInstruction* parent) -> bool {
    if (parent->user_count() < 2 || !IsProfitableOperand(parent)) {
      VLOG(3) << "Operand " << parent->ToShortString() << " is not profitable";
      return false;
    }
    bool siblings_changed = false;
    std::vector<HloInstruction*> siblings;
    siblings.reserve(parent->user_count());
    for (HloInstruction* user : parent->users()) {
      if (mof_cache.IsSiblingCandidate(user, device_info)) {
        siblings.push_back(user);
      }
    }
    if (siblings.size() < 2) {
      return false;
    }
    absl::c_stable_sort(siblings,
                        [](const HloInstruction* a, const HloInstruction* b) {
                          return FusionPriority(a) > FusionPriority(b);
                        });

    // Per-sibling lazy caches of supernode incoming reachability masks
    // (each computed by scanning a single L1-hot row of `base_map_`). Cleared
    // whenever a sibling merge modifies `batched_reachability`.
    std::vector<std::optional<BatchedReachability::Mask>> sib_to(
        siblings.size());

    for (size_t i = 0; i < siblings.size(); ++i) {
      VLOG(3) << "Considering " << siblings[i]->name();
      if (siblings[i]->opcode() != HloOpcode::kFusion) {
        // `siblings` is sorted by `FusionPriority` descending, so no remaining
        // element is a `kFusion`.
        break;
      }
      if (!dump_fusion && mof_cache.IsDusRoot(siblings[i])) {
        continue;
      }
      // Lazily populated only in the HloDfsReachability fallback path (large
      // computations).
      std::optional<absl::flat_hash_set<const HloInstruction*>> connected;
      for (size_t j = i + 1; j < siblings.size();) {
        VLOG(3) << "Considering " << siblings[i]->name() << " and "
                << siblings[j]->name();
        const bool fast_reach = batched_reachability.active();

        if (!dump_fusion) {
          if (fast_reach &&
              batched_reachability.IsBaseConnected(siblings[i], siblings[j])) {
            ++j;
            continue;
          }
          if (mof_cache.IsDusRoot(siblings[j]) ||
              !mof_cache.CanPossiblyHaveCompatibleLoopShapes(
                  siblings[i], siblings[j], device_info)) {
            ++j;
            continue;
          }
        }

        auto are_siblings_connected = [&]() {
          if (fast_reach) {
            if (batched_reachability.IsBaseConnected(siblings[i],
                                                     siblings[j])) {
              return true;
            }
            if (!batched_reachability.has_supernodes()) {
              return false;
            }
            if (!sib_to[j].has_value()) {
              sib_to[j] =
                  batched_reachability.ComputeSuperReachesTo(siblings[j]);
            }
            if (!sib_to[j]->Empty() &&
                batched_reachability.IsReachableViaSupernodes(
                    siblings[i], siblings[j], &*sib_to[j])) {
              return true;
            }
            if (!sib_to[i].has_value()) {
              sib_to[i] =
                  batched_reachability.ComputeSuperReachesTo(siblings[i]);
            }
            if (!sib_to[i]->Empty() &&
                batched_reachability.IsReachableViaSupernodes(
                    siblings[j], siblings[i], &*sib_to[i])) {
              return true;
            }
            return false;
          }
          if (!connected.has_value()) {
            connected = dfs_reachability->FindConnected(
                siblings[i], absl::MakeConstSpan(siblings).subspan(j));
          }
          return connected->contains(siblings[j]);
        };

        if (auto fusible = CanFuseSiblings(
                *siblings[i], *siblings[j], *parent, are_siblings_connected,
                fast_reach, &fusion_info_cache, &fusion_analysis_cache,
                device_info);
            !fusible) {
          if (dump_fusion) {
            RegisterFusionState(
                *computation,
                absl::StrCat("Not fusing siblings |", siblings[i]->name(),
                             "| and |", siblings[j]->name(),
                             "| due to: ", fusible.Explain()),
                /*consumer=*/*siblings[i],
                /*producer=*/parent);
          }
          ++j;
          continue;
        }
        {
          OptionalMutexLock lock(module_mutation_mu);
          if (!ConsumeFuel(pass_name, [&] {
                return absl::StrFormat("Not fusing siblings %s and %s.",
                                       siblings[i]->name(),
                                       siblings[j]->name());
              })) {
            ++j;
            continue;
          }
        }
        VLOG(2) << "Fuse siblings " << siblings[i]->name() << " and "
                << siblings[j]->name();
        invalidate_all_caches(siblings[i]);
        invalidate_all_caches(siblings[j]);
        HloInstruction* remaining = siblings[i];
        HloInstruction* fused = siblings[j];
        remove_from_cost_analysis(remaining);
        remove_from_cost_analysis(fused);

        dump_fusion_state(*remaining,
                          absl::StrCat("About to fuse sibling |", fused->name(),
                                       "| into sibling |", remaining->name(),
                                       "| inside multi-output fusion"),
                          /*producer=*/fused);

        if (batched_reachability.active()) {
          batched_reachability.PrepareMerge(remaining, fused,
                                            /*is_producer_consumer=*/false);
        }

        {
          OptionalMutexLock lock(module_mutation_mu);
          if (HloPredicateIsOp<HloOpcode::kFusion>(fused)) {
            remaining->MergeFusionInstructionIntoMultiOutput(fused);
            if (fused->IsInputFusion()) {
              remaining->set_fusion_kind(HloInstruction::FusionKind::kInput);
            }
          } else {
            remaining->FuseInstructionIntoMultiOutput(fused);
            CHECK_EQ(0, fused->user_count());
            CHECK_OK(computation->RemoveInstruction(fused));
          }
        }
        dump_fusion_state(*remaining,
                          absl::StrCat("Fused into |", remaining->name(),
                                       "| inside multi-output fusion"));
        siblings_changed = true;
        siblings.erase(siblings.begin() + j);
        sib_to.assign(siblings.size(), std::nullopt);
        maybe_rebuild_batched_reachability();
        connected.reset();
      }
    }
    return siblings_changed;
  };

  // Traverse the HLO in uses-before-defs order.
  for (auto it = defs_before_uses.rbegin(); it != defs_before_uses.rend();
       ++it) {
    auto* producer = *it;
    // Never multi-output fuse constants.  To the extent that we want to fuse
    // constants, that should be handled by the regular fusion pass.
    if (HloPredicateIsOp<HloOpcode::kConstant>(producer)) {
      VLOG(3) << producer->name() << " is a constant.";
      continue;
    }
    // First, fuse the consumer ops of the current op, which are siblings.
    // Sibling fusion does not modify the producer, so it also applies to
    // custom fusions (e.g. Triton GEMM fusions), whose consumers would
    // otherwise each read the producer's output separately.
    if (fuse_siblings_batched(/*parent=*/producer)) {
      changed = true;
    }
    // Second, perform producer-consumer multi-output fusion. This order will
    // ensure that all get-tuple-element ops inserted as a by-product of
    // multi-output fusion will occur before the current op in the order of
    // traversal, and hence, not get into the way of subsequent fusion attempts.
    const auto candidates = GetProducerConsumerMultiOutputFusionCandidates(
        producer, &batched_reachability, dfs_reachability.get(), &mof_cache,
        &fusion_info_cache, device_info, alias_info, gpu_performance_model,
        &cost_analysis, ensure_cost_analyzed);
    auto* consumer_for_fusion = SelectPreferredFusionCandidate(candidates);
    if (consumer_for_fusion == nullptr) {
      continue;
    }
    {
      OptionalMutexLock lock(module_mutation_mu);
      if (!ConsumeFuel(pass_name, [&] {
            return absl::StrFormat("Not fusing %s and %s.", producer->name(),
                                   consumer_for_fusion->name());
          })) {
        continue;
      }
    }
    changed = true;
    invalidate_all_caches(producer);
    invalidate_all_caches(consumer_for_fusion);
    remove_from_cost_analysis(producer);
    remove_from_cost_analysis(consumer_for_fusion);

    HloInstruction* input_fusion;
    if (HloPredicateIsOp<HloOpcode::kFusion>(consumer_for_fusion)) {
      input_fusion = consumer_for_fusion;
      VLOG(2) << "Fuse producer " << producer->name() << " into its consumer "
              << consumer_for_fusion->name();
    } else {
      const HloInstruction::FusionKind fusion_kind =
          ChooseFusionKind(*producer, *consumer_for_fusion, device_info);
      OptionalMutexLock lock(module_mutation_mu);
      input_fusion = computation->AddInstruction(HloInstruction::CreateFusion(
          consumer_for_fusion->shape(), fusion_kind, consumer_for_fusion));
      VLOG(2) << "Fuse producer " << producer->name() << " and its consumer "
              << consumer_for_fusion->name() << " into "
              << input_fusion->name();
      // Replace in reachability_map_ BEFORE ReplaceInstruction removes
      // consumer_for_fusion and resets its local_id_.
      if (batched_reachability.active()) {
        batched_reachability.Replace(consumer_for_fusion, input_fusion);
      }
      CHECK_OK(
          computation->ReplaceInstruction(consumer_for_fusion, input_fusion));
    }

    dump_fusion_state(*input_fusion,
                      absl::StrCat("About to fuse producer |", producer->name(),
                                   "| into consumer |", input_fusion->name(),
                                   "| inside multi-output fusion"),
                      /*producer=*/producer);

    // Record the merge BEFORE merging removes `producer` and disconnects its
    // users / resets its local_id_.
    if (batched_reachability.active()) {
      batched_reachability.PrepareMerge(input_fusion, producer,
                                        /*is_producer_consumer=*/true);
    }

    {
      OptionalMutexLock lock(module_mutation_mu);
      if (HloPredicateIsOp<HloOpcode::kFusion>(producer)) {
        input_fusion->MergeFusionInstructionIntoMultiOutput(producer);
      } else {
        input_fusion->FuseInstructionIntoMultiOutput(producer);
        CHECK_EQ(0, producer->user_count());
        CHECK_OK(computation->RemoveInstruction(producer));
      }
    }

    dump_fusion_state(*input_fusion,
                      absl::StrCat("Fused into |", input_fusion->name(),
                                   "| inside multi-output fusion"));
    maybe_rebuild_batched_reachability();
  }
  return changed;
}

}  // namespace

void MultiOutputFusion::RecomputeReachability() {
  if (computation_->instruction_count() <= kMaxInstructionsForReachabilityMap) {
    reachability_map_ = HloReachabilityMap::Build(computation_);
    dfs_reachability_.reset();
  } else {
    dfs_reachability_ = HloDfsReachability::Build(computation_);
    reachability_map_.reset();
  }
}

bool MultiOutputFusion::FuseSiblings(
    HloInstruction* parent,
    const std::function<void(const HloInstruction*)>&
        invalidate_caches_callback,
    FusionInfoCache* fusion_info_cache,
    HloFusionAnalysisCache* fusion_analysis_cache,
    GpuHloCostAnalysis* cost_analysis) {
  const HloComputation* computation = parent->parent();
  const HloModule* module = computation->parent();
  bool dump_fusion =
      module->config().debug_options().xla_dump_fusion_visualization();

  if (parent->user_count() < 2 || !IsProfitableOperand(parent)) {
    VLOG(3) << "Operand " << parent->ToShortString() << " is not profitable";
    return false;
  }
  bool changed = false;
  std::vector<HloInstruction*> siblings;
  // Only consider siblings that are fusion candidates.
  absl::c_copy_if(parent->users(), std::back_inserter(siblings),
                  [&](const HloInstruction* instr) {
                    return IsSiblingFusionCandidate(instr, device_info_);
                  });
  if (siblings.size() < 2) {
    return false;
  }
  // Sort the siblings such that multi-output fusion ops occur first, followed
  // by fusion ops, followed by unfused ops.
  absl::c_stable_sort(siblings,
                      [](const HloInstruction* a, const HloInstruction* b) {
                        return FusionPriority(a) > FusionPriority(b);
                      });

  for (auto i = siblings.begin(); i != siblings.end(); ++i) {
    VLOG(3) << "Considering " << (*i)->name();
    if ((*i)->opcode() != HloOpcode::kFusion) {
      continue;
    }
    // Lazily populated only in the HloDfsReachability fallback path (large
    // computations). For HloReachabilityMap, IsConnected is an O(1) lookup.
    std::optional<absl::flat_hash_set<const HloInstruction*>> connected;
    for (auto j = i + 1; j != siblings.end();) {
      VLOG(3) << "Considering " << (*i)->name() << " and " << (*j)->name();
      const bool fast_reach = reachability_map_ != nullptr;

      auto are_siblings_connected = [&]() {
        if (reachability_map_ != nullptr) {
          return reachability_map_->IsConnected(*i, *j);
        }
        if (!connected.has_value()) {
          connected = dfs_reachability_->FindConnected(
              *i, absl::MakeConstSpan(siblings).subspan(j - siblings.begin()));
        }
        return connected->contains(*j);
      };

      if (auto fusible = CanFuseSiblings(
              **i, **j, *parent, are_siblings_connected, fast_reach,
              fusion_info_cache, fusion_analysis_cache, device_info_);
          !fusible) {
        // We pick `j` arbitrarily as a consumer.
        if (dump_fusion) {
          RegisterFusionState(
              *computation,
              absl::StrCat("Not fusing siblings |", (**i).name(), "| and |",
                           (**j).name(), "| due to: ", fusible.Explain()),
              // Randomly pick one consumer.
              /*consumer=*/**i,
              /*producer=*/parent);
        }
        ++j;
        continue;
      }
      if (!ConsumeFuel(name(), [&] {
            return absl::StrFormat("Not fusing siblings %s and %s.",
                                   (*i)->name(), (*j)->name());
          })) {
        ++j;
        continue;
      }
      VLOG(2) << "Fuse siblings " << (*i)->name() << " and " << (*j)->name();
      invalidate_caches_callback(*i);
      invalidate_caches_callback(*j);
      HloInstruction* remaining = *i;
      HloInstruction* fused = *j;
      CHECK_OK(cost_analysis->RemoveInstruction(remaining));
      CHECK_OK(cost_analysis->RemoveInstruction(fused));

      DumpFusionState(*remaining,
                      absl::StrCat("About to fuse sibling |", fused->name(),
                                   "| into sibling |", remaining->name(),
                                   "| inside multi-output fusion"),
                      /*producer=*/fused);

      if (reachability_map_ != nullptr) {
        reachability_map_->UpdateReachabilityForMerge(remaining, fused);
      }

      if (HloPredicateIsOp<HloOpcode::kFusion>(fused)) {
        remaining->MergeFusionInstructionIntoMultiOutput(fused);
        if (fused->IsInputFusion()) {
          remaining->set_fusion_kind(HloInstruction::FusionKind::kInput);
        }
      } else {
        remaining->FuseInstructionIntoMultiOutput(fused);
        CHECK_EQ(0, fused->user_count());
        CHECK_OK(computation_->RemoveInstruction(fused));
      }
      DumpFusionState(*remaining,
                      absl::StrCat("Fused into |", remaining->name(),
                                   "| inside multi-output fusion"));
      CHECK_OK(cost_analysis->RevisitInstruction(remaining));
      changed = true;
      j = siblings.erase(j);
      if (reachability_map_ == nullptr) {
        RecomputeReachability();
        connected.reset();
      }
    }
  }
  return changed;
}

absl::StatusOr<bool> MultiOutputFusion::DoMultiOutputFusion() {
  return DoMultiOutputFusionForComputation(
      computation_, device_info_, alias_info_, shape_size_function_, name(),
      kMaxInstructionsForReachabilityMap, /*module_mutation_mu=*/nullptr);
}

void MultiOutputFusion::DumpFusionState(const HloInstruction& consumer,
                                        absl::string_view label,
                                        const HloInstruction* producer) {
  if (consumer.GetModule()
          ->config()
          .debug_options()
          .xla_dump_fusion_visualization()) {
    RegisterFusionState(*computation_, label, consumer, producer);
  }
}

absl::StatusOr<bool> MultiOutputFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto fusible_computations =
      GetFusibleComputations(*module, execution_threads);
  if (fusible_computations.empty()) {
    return false;
  }

  const bool dump_fusion =
      module->config().debug_options().xla_dump_fusion_visualization();
  const size_t num_large_computations = absl::c_count_if(
      fusible_computations, [](const HloComputation* comp) {
        return comp->instruction_count() >= 128;
      });
  const unsigned int hw_threads = std::thread::hardware_concurrency();
  const bool parallelize = !dump_fusion && fusible_computations.size() >= 2 &&
                           num_large_computations >= 2 && hw_threads >= 2;

  bool changed = false;
  if (parallelize) {
    // Sort descending by instruction count so the largest computation starts
    // immediately on the calling thread while remaining computations run
    // concurrently on background worker threads.
    absl::c_stable_sort(fusible_computations, [](const HloComputation* a,
                                                 const HloComputation* b) {
      return a->instruction_count() > b->instruction_count();
    });

    const size_t num_comps = fusible_computations.size();
    const size_t max_bg_workers = std::min<size_t>(
        size_t{8}, std::max<size_t>(1, static_cast<size_t>(hw_threads) / 2));
    const size_t num_bg_workers = std::min(num_comps - 1, max_bg_workers);

    std::mutex module_mutation_mu;
    std::vector<absl::StatusOr<bool>> comp_results(num_comps, false);
    std::atomic<size_t> next_comp_index{1};
    std::vector<std::thread> workers;
    workers.reserve(num_bg_workers);

    for (size_t w = 0; w < num_bg_workers; ++w) {
      workers.emplace_back([&]() {
        while (true) {
          const size_t idx =
              next_comp_index.fetch_add(1, std::memory_order_relaxed);
          if (idx >= num_comps) {
            break;
          }
          comp_results[idx] = DoMultiOutputFusionForComputation(
              fusible_computations[idx], device_info_, alias_info_,
              shape_size_function_, name(), kMaxInstructionsForReachabilityMap,
              &module_mutation_mu);
        }
      });
    }

    // Run the largest computation on the calling thread, then help drain any
    // remaining computations before joining background workers.
    comp_results[0] = DoMultiOutputFusionForComputation(
        fusible_computations[0], device_info_, alias_info_,
        shape_size_function_, name(), kMaxInstructionsForReachabilityMap,
        &module_mutation_mu);
    while (true) {
      const size_t idx =
          next_comp_index.fetch_add(1, std::memory_order_relaxed);
      if (idx >= num_comps) {
        break;
      }
      comp_results[idx] = DoMultiOutputFusionForComputation(
          fusible_computations[idx], device_info_, alias_info_,
          shape_size_function_, name(), kMaxInstructionsForReachabilityMap,
          &module_mutation_mu);
    }

    for (std::thread& worker : workers) {
      worker.join();
    }

    for (size_t i = 0; i < num_comps; ++i) {
      ABSL_ASSIGN_OR_RETURN(bool computation_changed, comp_results[i]);
      changed |= computation_changed;
    }
    return changed;
  }

  for (auto* computation : fusible_computations) {
    computation_ = computation;
    ABSL_ASSIGN_OR_RETURN(bool computation_changed, DoMultiOutputFusion());
    changed |= computation_changed;
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla

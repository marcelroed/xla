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

#include "xla/hlo/transforms/unrolled_subgraph_outliner.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/fingerprint.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/hlo/transforms/preprocess_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using preprocess::IsCheapRematOpcode;

constexpr absl::string_view kOutlinedBlockPrefix = "outlined_block_";
constexpr int kMaxTrivialHelperOps = 36;
constexpr int kMaxExpansionFanout = 16;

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

bool IsHeavyComputeOpcode(HloOpcode op) {
  return op == HloOpcode::kDot || op == HloOpcode::kConvolution ||
         op == HloOpcode::kReduce;
}

bool IsOutlineableCollective(const HloInstruction* inst) {
  switch (inst->opcode()) {
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllGather:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kAllToAll:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectivePermute:
      return true;
    default:
      return false;
  }
}

// Returns true for cheap elementwise, cast, view, broadcast, and iota ops that
// PriorityFusion can freely fuse or rematerialize without pinning extra HBM
// across a compilation_unit call boundary.
bool IsCheapBoundaryOp(const HloInstruction* inst) {
  return preprocess::IsCheapRematOpcode(inst->opcode());
}

bool IsOutlinedOrCompilationUnitCall(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kCall) {
    return false;
  }
  if (absl::StartsWith(inst->to_apply()->name(), kOutlinedBlockPrefix)) {
    return true;
  }
  if (inst->has_frontend_attributes()) {
    const auto& attrs = inst->frontend_attributes().map();
    if (attrs.contains("compilation_unit")) {
      return true;
    }
    auto it = attrs.find("inlineable");
    if (it != attrs.end() && it->second == "false") {
      return true;
    }
  }
  return false;
}

bool IsTrivialPureHelperCall(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kCall) {
    return false;
  }
  if (IsOutlinedOrCompilationUnitCall(inst)) {
    return false;
  }
  const HloComputation* callee = inst->to_apply();
  if (callee->instruction_count() > kMaxTrivialHelperOps) {
    return false;
  }
  for (const HloInstruction* sub : callee->instructions()) {
    if (sub->HasSideEffect()) {
      return false;
    }
    if (sub->opcode() == HloOpcode::kParameter ||
        sub->opcode() == HloOpcode::kTuple ||
        sub->opcode() == HloOpcode::kGetTupleElement ||
        IsCheapBoundaryOp(sub)) {
      continue;
    }
    return false;
  }
  return true;
}

absl::StatusOr<bool> InlineTrivialPureHelperCallsInComp(HloComputation* comp) {
  bool changed = false;
  bool iter_changed = true;
  while (iter_changed) {
    iter_changed = false;
    std::vector<HloInstruction*> to_inline;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (IsTrivialPureHelperCall(inst)) {
        to_inline.push_back(inst);
      }
    }
    for (HloInstruction* call : to_inline) {
      ABSL_RETURN_IF_ERROR(CallInliner::Inline(call).status());
      iter_changed = true;
      changed = true;
    }
    std::vector<HloInstruction*> gtes;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kGetTupleElement &&
          inst->operand(0)->opcode() == HloOpcode::kTuple) {
        gtes.push_back(inst);
      }
    }
    for (HloInstruction* gte : gtes) {
      HloInstruction* tup = gte->mutable_operand(0);
      HloInstruction* elem = tup->mutable_operand(gte->tuple_index());
      ABSL_RETURN_IF_ERROR(gte->ReplaceAllUsesWith(elem));
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(gte));
      if (tup->user_count() == 0 && tup != comp->root_instruction()) {
        ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(tup));
      }
      iter_changed = true;
      changed = true;
    }
  }
  return changed;
}

// Process-independent hash combiners. Signatures decide the order in which
// users are visited during block expansion, so they must not depend on the
// per-process salt of absl::Hash; otherwise the outlined blocks (and their
// parameter order) would differ from run to run.
uint64_t StableHash(uint64_t seed, uint64_t value) {
  return tsl::FingerprintCat64(seed, value);
}

uint64_t StableHash(uint64_t seed, absl::string_view value) {
  return tsl::FingerprintCat64(seed, tsl::Fingerprint64(value));
}

uint64_t StableHash(uint64_t seed, absl::Span<const int64_t> values) {
  for (int64_t value : values) {
    seed = StableHash(seed, static_cast<uint64_t>(value));
  }
  return seed;
}

uint64_t InstructionOpSignature(const HloInstruction* inst) {
  uint64_t h = StableHash(static_cast<uint64_t>(inst->opcode()),
                          inst->shape().ToString(false));
  h = StableHash(h, static_cast<uint64_t>(inst->operand_count()));
  switch (inst->opcode()) {
    case HloOpcode::kBroadcast:
    case HloOpcode::kTranspose:
    case HloOpcode::kConcatenate:
    case HloOpcode::kReverse:
      h = StableHash(h, inst->dimensions());
      break;
    case HloOpcode::kCustomCall: {
      const auto* cc = Cast<HloCustomCallInstruction>(inst);
      h = StableHash(h, cc->custom_call_target());
      h = StableHash(h, cc->raw_backend_config_string());
      h = StableHash(h, cc->opaque());
      h = StableHash(h, static_cast<uint64_t>(cc->api_version()));
      break;
    }
    case HloOpcode::kDot: {
      const DotDimensionNumbers& ddn = inst->dot_dimension_numbers();
      h = StableHash(h, ddn.lhs_contracting_dimensions());
      h = StableHash(h, ddn.rhs_contracting_dimensions());
      h = StableHash(h, ddn.lhs_batch_dimensions());
      h = StableHash(h, ddn.rhs_batch_dimensions());
      h = StableHash(h, inst->precision_config().SerializeAsString());
      break;
    }
    case HloOpcode::kConvolution:
      h = StableHash(
          h, inst->convolution_dimension_numbers().SerializeAsString());
      h = StableHash(h, inst->window().SerializeAsString());
      h = StableHash(h, static_cast<uint64_t>(inst->feature_group_count()));
      h = StableHash(h, static_cast<uint64_t>(inst->batch_group_count()));
      break;
    case HloOpcode::kReduce:
      h = StableHash(h, inst->dimensions());
      if (inst->to_apply() != nullptr &&
          inst->to_apply()->root_instruction() != nullptr) {
        h = StableHash(h, static_cast<uint64_t>(
                              inst->to_apply()->root_instruction()->opcode()));
      }
      break;
    case HloOpcode::kCompare:
      h = StableHash(h, static_cast<uint64_t>(inst->comparison_direction()));
      break;
    case HloOpcode::kIota:
      h = StableHash(h, static_cast<uint64_t>(
                            Cast<HloIotaInstruction>(inst)->iota_dimension()));
      break;
    case HloOpcode::kSlice:
      h = StableHash(h, inst->slice_starts());
      h = StableHash(h, inst->slice_limits());
      h = StableHash(h, inst->slice_strides());
      break;
    case HloOpcode::kPad:
      h = StableHash(h, inst->padding_config().SerializeAsString());
      break;
    case HloOpcode::kConstant:
      if (ShapeUtil::IsScalar(inst->shape())) {
        h = StableHash(h, inst->literal().ToStringWithoutShape());
      }
      break;
    case HloOpcode::kCall:
      h = StableHash(h, inst->to_apply()->name());
      h = StableHash(
          h, static_cast<uint64_t>(inst->to_apply()->instruction_count()));
      break;
    case HloOpcode::kGetTupleElement:
      h = StableHash(h, static_cast<uint64_t>(inst->tuple_index()));
      break;
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllGather:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kAllToAll:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kCollectiveBroadcast: {
      const auto* coll = Cast<HloCollectiveInstruction>(inst);
      h = StableHash(h, static_cast<uint64_t>(coll->constrain_layout()));
      h = StableHash(h, static_cast<uint64_t>(coll->channel_id().has_value()));
      for (const ReplicaGroup& rg : coll->replica_groups()) {
        h = StableHash(h, static_cast<uint64_t>(rg.replica_ids_size()));
        h = StableHash(h, rg.replica_ids());
      }
      if (const auto* ag = DynCast<HloAllGatherInstruction>(inst)) {
        h = StableHash(h, static_cast<uint64_t>(ag->all_gather_dimension()));
        h = StableHash(h, static_cast<uint64_t>(ag->use_global_device_ids()));
      } else if (const auto* rs = DynCast<HloReduceScatterInstruction>(inst)) {
        h = StableHash(h, static_cast<uint64_t>(rs->scatter_dimension()));
        h = StableHash(h, static_cast<uint64_t>(rs->use_global_device_ids()));
      } else if (const auto* ar = DynCast<HloAllReduceInstruction>(inst)) {
        h = StableHash(h, static_cast<uint64_t>(ar->use_global_device_ids()));
      } else if (const auto* a2a = DynCast<HloAllToAllInstruction>(inst)) {
        h = StableHash(h, static_cast<uint64_t>(
                              a2a->split_dimension().value_or(-1)));
      }
      if ((inst->opcode() == HloOpcode::kAllReduce ||
           inst->opcode() == HloOpcode::kReduceScatter) &&
          inst->to_apply() != nullptr &&
          inst->to_apply()->root_instruction() != nullptr) {
        h = StableHash(h, static_cast<uint64_t>(
                              inst->to_apply()->root_instruction()->opcode()));
      }
      break;
    }
    case HloOpcode::kCollectivePermute: {
      const auto* cp = Cast<HloCollectivePermuteInstruction>(inst);
      h = StableHash(h, static_cast<uint64_t>(cp->channel_id().has_value()));
      for (const auto& [src, dst] : cp->source_target_pairs()) {
        h = StableHash(h, static_cast<uint64_t>(src));
        h = StableHash(h, static_cast<uint64_t>(dst));
      }
      break;
    }
    default:
      break;
  }
  return h;
}

bool InstructionsStructurallyCompatible(const HloInstruction* a,
                                        const HloInstruction* b,
                                        bool outline_collectives) {
  if (a->opcode() != b->opcode()) {
    return false;
  }
  if (!ShapeUtil::Equal(a->shape(), b->shape())) {
    return false;
  }
  if (a->operand_count() != b->operand_count()) {
    return false;
  }
  const bool is_outlineable_collective = IsOutlineableCollective(a);
  if (is_outlineable_collective) {
    if (!outline_collectives) {
      return false;
    }
  } else if (a->HasSideEffect() || b->HasSideEffect()) {
    return false;
  }
  if (a->HasControlDependencies() || b->HasControlDependencies()) {
    return false;
  }
  if (a->has_sharding() || b->has_sharding()) {
    return false;
  }
  if (a->has_backend_config() != b->has_backend_config() ||
      (a->has_backend_config() &&
       a->raw_backend_config_string() != b->raw_backend_config_string())) {
    return false;
  }
  if (a->has_frontend_attributes() != b->has_frontend_attributes()) {
    return false;
  }
  if (a->has_frontend_attributes()) {
    const auto& am = a->frontend_attributes().map();
    const auto& bm = b->frontend_attributes().map();
    if (am.size() != bm.size()) {
      return false;
    }
    for (const auto& [k, v] : am) {
      auto it = bm.find(k);
      if (it == bm.end() || it->second != v) {
        return false;
      }
    }
  }
  if (is_outlineable_collective) {
    return Cast<HloChannelInstruction>(a)
        ->IdenticalSlowPathIgnoringChannelIdValues(
            *b, [](const HloComputation* ca, const HloComputation* cb) {
              return ca->Equal(*cb, /*is_layout_sensitive=*/false);
            });
  }
  switch (a->opcode()) {
    case HloOpcode::kParameter:
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kInfeed:
    case HloOpcode::kOutfeed:
    case HloOpcode::kSend:
    case HloOpcode::kRecv:
    case HloOpcode::kTuple:
    case HloOpcode::kFusion:
      return false;
    case HloOpcode::kCustomCall: {
      const auto* ca = Cast<HloCustomCallInstruction>(a);
      const auto* cb = Cast<HloCustomCallInstruction>(b);
      return ca->custom_call_target() == cb->custom_call_target() &&
             ca->raw_backend_config_string() == cb->raw_backend_config_string() &&
             ca->opaque() == cb->opaque() &&
             ca->api_version() == cb->api_version() &&
             ca->custom_call_has_side_effect() ==
                 cb->custom_call_has_side_effect() &&
             ca->output_to_operand_aliasing() ==
                 cb->output_to_operand_aliasing();
    }
    case HloOpcode::kGetTupleElement:
      if (a->tuple_index() != b->tuple_index()) {
        return false;
      }
      if (a->operand(0)->opcode() == HloOpcode::kParameter ||
          b->operand(0)->opcode() == HloOpcode::kParameter) {
        return false;
      }
      if (IsOutlinedOrCompilationUnitCall(a->operand(0)) ||
          IsOutlinedOrCompilationUnitCall(b->operand(0))) {
        return false;
      }
      return true;
    case HloOpcode::kCall:
      if (a->to_apply() != b->to_apply()) {
        return false;
      }
      if (IsOutlinedOrCompilationUnitCall(a) ||
          IsOutlinedOrCompilationUnitCall(b)) {
        return false;
      }
      return true;
    case HloOpcode::kDot:
      return a->dot_dimension_numbers().SerializeAsString() ==
                 b->dot_dimension_numbers().SerializeAsString() &&
             a->precision_config().SerializeAsString() ==
                 b->precision_config().SerializeAsString();
    case HloOpcode::kConvolution:
      return a->convolution_dimension_numbers().SerializeAsString() ==
                 b->convolution_dimension_numbers().SerializeAsString() &&
             a->window().SerializeAsString() ==
                 b->window().SerializeAsString() &&
             a->feature_group_count() == b->feature_group_count() &&
             a->batch_group_count() == b->batch_group_count();
    case HloOpcode::kBroadcast:
    case HloOpcode::kTranspose:
    case HloOpcode::kConcatenate:
    case HloOpcode::kReverse:
      return a->dimensions() == b->dimensions();
    case HloOpcode::kCompare:
      return a->comparison_direction() == b->comparison_direction();
    case HloOpcode::kIota:
      return Cast<HloIotaInstruction>(a)->iota_dimension() ==
             Cast<HloIotaInstruction>(b)->iota_dimension();
    case HloOpcode::kSlice:
      return a->slice_starts() == b->slice_starts() &&
             a->slice_limits() == b->slice_limits() &&
             a->slice_strides() == b->slice_strides();
    case HloOpcode::kPad:
      return a->padding_config().SerializeAsString() ==
             b->padding_config().SerializeAsString();
    case HloOpcode::kReduce:
      return a->dimensions() == b->dimensions() &&
             a->to_apply()->Equal(*b->to_apply(),
                                  /*is_layout_sensitive=*/false);
    case HloOpcode::kConstant:
      return a->literal() == b->literal();
    default:
      return a->Identical(*b, /*eq_operands=*/[](const HloInstruction*,
                                                 const HloInstruction*) {
               return true;
             },
             /*eq_computations=*/
             [](const HloComputation* ca, const HloComputation* cb) {
               return ca->Equal(*cb, /*is_layout_sensitive=*/false);
             },
             /*layout_sensitive=*/false);
  }
}

bool IsConvexSubgraph(
    const absl::flat_hash_set<const HloInstruction*>& s,
    const absl::flat_hash_map<const HloInstruction*, int>& topo_pos) {
  int max_pos = -1;
  for (const HloInstruction* u : s) {
    max_pos = std::max(max_pos, topo_pos.at(u));
  }
  absl::flat_hash_set<const HloInstruction*> visited;
  std::queue<const HloInstruction*> q;
  for (const HloInstruction* u : s) {
    for (const HloInstruction* usr : u->users()) {
      if (s.contains(usr)) {
        continue;
      }
      if (topo_pos.at(usr) <= max_pos && visited.insert(usr).second) {
        q.push(usr);
      }
    }
  }
  while (!q.empty()) {
    const HloInstruction* cur = q.front();
    q.pop();
    for (const HloInstruction* usr : cur->users()) {
      if (s.contains(usr)) {
        return false;
      }
      if (topo_pos.at(usr) <= max_pos && visited.insert(usr).second) {
        q.push(usr);
      }
    }
  }
  return true;
}

// Returns true if every external user of `members[k][mi]` across all instances
// is `entry->root_instruction()`. Such outputs are final module outputs that
// must be materialized regardless, so evicting/rematerializing them saves zero
// VRAM while duplicating work in the parent.
bool FeedsOnlyEntryRootExternally(
    const std::vector<std::vector<HloInstruction*>>& members,
    const std::vector<absl::flat_hash_set<const HloInstruction*>>& member_sets,
    int mi, const HloInstruction* entry_root) {
  bool found_ext = false;
  for (size_t k = 0; k < members.size(); ++k) {
    for (const HloInstruction* usr : members[k][mi]->users()) {
      if (member_sets[k].contains(usr)) {
        continue;
      }
      found_ext = true;
      if (usr != entry_root) {
        return false;
      }
    }
  }
  return found_ext;
}

bool HasInternalUsersInAnyInstance(
    const std::vector<std::vector<HloInstruction*>>& members,
    const std::vector<absl::flat_hash_set<const HloInstruction*>>& member_sets,
    int mi) {
  for (size_t k = 0; k < members.size(); ++k) {
    for (const HloInstruction* usr : members[k][mi]->users()) {
      if (member_sets[k].contains(usr)) {
        return true;
      }
    }
  }
  return false;
}

bool HasExternalUsersInAnyInstance(
    const std::vector<std::vector<HloInstruction*>>& members,
    const std::vector<absl::flat_hash_set<const HloInstruction*>>& member_sets,
    int mi) {
  for (size_t k = 0; k < members.size(); ++k) {
    for (const HloInstruction* usr : members[k][mi]->users()) {
      if (!member_sets[k].contains(usr)) {
        return true;
      }
    }
  }
  return false;
}

// Checks whether member `root_mi` of `members[0]` can be cheaply recomputed
// outside the outlined block using only external inputs/constants and members
// in `available_outputs` (excluding `root_mi` itself), within `max_ops` cheap
// instructions.
bool CanCheaplyDeriveFrom(
    int root_mi, const std::vector<HloInstruction*>& members0,
    const absl::flat_hash_map<const HloInstruction*, int>& inst_to_idx0,
    const absl::flat_hash_set<int>& available_outputs, int max_ops) {
  absl::flat_hash_set<int> visited;
  int ops_used = 0;
  bool ok = true;

  std::function<void(int)> dfs = [&](int mi) {
    if (!ok) {
      return;
    }
    if (mi != root_mi && available_outputs.contains(mi)) {
      return;
    }
    if (!visited.insert(mi).second) {
      return;
    }
    const HloInstruction* inst = members0[mi];
    if (!IsCheapBoundaryOp(inst)) {
      ok = false;
      return;
    }
    ops_used++;
    if (ops_used > max_ops) {
      ok = false;
      return;
    }
    for (const HloInstruction* op : inst->operands()) {
      auto it = inst_to_idx0.find(op);
      if (it == inst_to_idx0.end()) {
        // External operand: already available in the parent computation.
        continue;
      }
      dfs(it->second);
      if (!ok) {
        return;
      }
    }
  };

  dfs(root_mi);
  return ok;
}

struct CandidateBlock {
  std::vector<std::vector<HloInstruction*>> members;
  std::vector<absl::flat_hash_set<const HloInstruction*>> member_sets;
  std::vector<absl::flat_hash_map<const HloInstruction*, int>> inst_to_idx;
  std::vector<std::vector<HloInstruction*>> ext_inputs;
  std::vector<std::vector<int>> op_to_param;
  std::vector<int> kept_outputs;
  std::vector<int> remat_outputs;
  std::vector<int> topo_members;
  OutlinedBlockSummary summary;
};

// Recomputes internal wiring isomorphism and deduplicated external parameter
// slots for `members`. Returns false if internal wiring or external shapes
// diverge across instances.
bool BuildWiringAndInputs(
    const std::vector<std::vector<HloInstruction*>>& members,
    std::vector<absl::flat_hash_map<const HloInstruction*, int>>* inst_to_idx,
    std::vector<std::vector<HloInstruction*>>* ext_inputs,
    std::vector<std::vector<int>>* op_to_param) {
  const size_t k_count = members.size();
  const int m_count = static_cast<int>(members[0].size());
  inst_to_idx->assign(k_count, {});
  for (size_t k = 0; k < k_count; ++k) {
    (*inst_to_idx)[k].reserve(m_count);
    for (int mi = 0; mi < m_count; ++mi) {
      (*inst_to_idx)[k][members[k][mi]] = mi;
    }
  }

  ext_inputs->assign(k_count, {});
  op_to_param->assign(m_count, {});

  for (int mi = 0; mi < m_count; ++mi) {
    int n_ops = members[0][mi]->operand_count();
    (*op_to_param)[mi].assign(n_ops, -1);
    for (int oi = 0; oi < n_ops; ++oi) {
      const HloInstruction* op0 = members[0][mi]->operand(oi);
      auto it0 = (*inst_to_idx)[0].find(op0);
      if (it0 != (*inst_to_idx)[0].end()) {
        int target_mi = it0->second;
        for (size_t k = 1; k < k_count; ++k) {
          auto itk = (*inst_to_idx)[k].find(members[k][mi]->operand(oi));
          if (itk == (*inst_to_idx)[k].end() || itk->second != target_mi) {
            return false;
          }
        }
      } else {
        for (size_t k = 1; k < k_count; ++k) {
          const HloInstruction* opk = members[k][mi]->operand(oi);
          if ((*inst_to_idx)[k].contains(opk) ||
              !ShapeUtil::Equal(op0->shape(), opk->shape())) {
            return false;
          }
        }
        int existing_p = -1;
        for (int pi = 0; pi < static_cast<int>((*ext_inputs)[0].size()); ++pi) {
          bool match = true;
          for (size_t k = 0; k < k_count; ++k) {
            if ((*ext_inputs)[k][pi] != members[k][mi]->mutable_operand(oi)) {
              match = false;
              break;
            }
          }
          if (match) {
            existing_p = pi;
            break;
          }
        }
        if (existing_p >= 0) {
          (*op_to_param)[mi][oi] = existing_p;
        } else {
          int new_p = static_cast<int>((*ext_inputs)[0].size());
          for (size_t k = 0; k < k_count; ++k) {
            (*ext_inputs)[k].push_back(members[k][mi]->mutable_operand(oi));
          }
          (*op_to_param)[mi][oi] = new_p;
        }
      }
    }
  }
  return true;
}

void EvaluateProfitability(const UnrolledSubgraphOutlinerConfig& config,
                           OutlinedBlockSummary* summary) {
  summary->estimated_saved_ops =
      static_cast<int64_t>(summary->instance_count - 1) *
      summary->pruned_block_ops;
  if (summary->instance_count < config.min_occurrences) {
    summary->profitable = false;
    summary->profitability_reason =
        absl::StrFormat("instances (%d) < min_occurrences (%d)",
                        summary->instance_count, config.min_occurrences);
    return;
  }
  if (summary->pruned_block_ops < config.min_block_ops) {
    summary->profitable = false;
    summary->profitability_reason =
        absl::StrFormat("block ops (%d) < min_block_ops (%d)",
                        summary->pruned_block_ops, config.min_block_ops);
    return;
  }
  if (summary->estimated_saved_ops < config.min_total_saved_ops) {
    summary->profitable = false;
    summary->profitability_reason = absl::StrFormat(
        "saved ops (%d) < min_total_saved_ops (%d)",
        summary->estimated_saved_ops, config.min_total_saved_ops);
    return;
  }
  if (config.max_outputs_per_block > 0 &&
      summary->materialized_output_count > config.max_outputs_per_block) {
    summary->profitable = false;
    summary->profitability_reason = absl::StrFormat(
        "materialized outputs (%d) > max_outputs_per_block (%d)",
        summary->materialized_output_count, config.max_outputs_per_block);
    return;
  }
  if (config.max_output_bytes_per_block > 0 &&
      summary->materialized_output_bytes > config.max_output_bytes_per_block) {
    summary->profitable = false;
    summary->profitability_reason = absl::StrFormat(
        "materialized output bytes (%.2f MB) > max_output_bytes_per_block "
        "(%.2f MB)",
        summary->materialized_output_bytes / 1e6,
        config.max_output_bytes_per_block / 1e6);
    return;
  }
  summary->profitable = true;
  summary->profitability_reason = "profitable";
}

// Evaluates a single seed bucket of K isomorphic instructions in `comp` and
// builds a fully pruned CandidateBlock if valid.
std::optional<CandidateBlock> EvaluateSeedBucket(
    const HloComputation* comp, const std::vector<HloInstruction*>& seeds,
    const absl::flat_hash_map<const HloInstruction*, int>& topo_pos,
    const UnrolledSubgraphOutlinerConfig& config) {
  const size_t k_count = seeds.size();
  std::vector<std::vector<HloInstruction*>> members(k_count);
  std::vector<absl::flat_hash_set<const HloInstruction*>> member_sets(k_count);
  absl::flat_hash_set<const HloInstruction*> global_claimed;

  for (size_t k = 0; k < k_count; ++k) {
    if ((k > 0 && !InstructionsStructurallyCompatible(
                      seeds[0], seeds[k], config.outline_collectives)) ||
        !global_claimed.insert(seeds[k]).second) {
      return std::nullopt;
    }
    members[k].push_back(seeds[k]);
    member_sets[k].insert(seeds[k]);
  }

  auto try_add_tuple = [&](const std::vector<HloInstruction*>& cand) -> bool {
    if (cand.size() != k_count) {
      return false;
    }
    absl::flat_hash_set<const HloInstruction*> local_seen;
    for (size_t k = 0; k < k_count; ++k) {
      HloInstruction* u = cand[k];
      if (u == nullptr || u == comp->root_instruction()) {
        return false;
      }
      if (global_claimed.contains(u) || !local_seen.insert(u).second) {
        return false;
      }
      if (k > 0 && !InstructionsStructurallyCompatible(
                       cand[0], u, config.outline_collectives)) {
        return false;
      }
    }
    for (size_t k = 0; k < k_count; ++k) {
      members[k].push_back(cand[k]);
      member_sets[k].insert(cand[k]);
      global_claimed.insert(cand[k]);
    }
    return true;
  };

  // Lockstep BFS expansion backward through operands and forward through
  // structurally matching users.
  for (size_t frontier = 0; frontier < members[0].size(); ++frontier) {
    int n_ops = members[0][frontier]->operand_count();
    for (int oi = 0; oi < n_ops; ++oi) {
      std::vector<HloInstruction*> cand(k_count);
      for (size_t k = 0; k < k_count; ++k) {
        cand[k] = members[k][frontier]->mutable_operand(oi);
      }
      try_add_tuple(cand);
    }

    int n_users = members[0][frontier]->user_count();
    bool same_uc = (n_users >= 1 && n_users <= kMaxExpansionFanout);
    for (size_t k = 1; k < k_count && same_uc; ++k) {
      if (members[k][frontier]->user_count() != n_users) {
        same_uc = false;
      }
    }
    if (same_uc) {
      std::vector<std::vector<HloInstruction*>> sorted_users(k_count);
      for (size_t k = 0; k < k_count; ++k) {
        HloInstruction* cur = members[k][frontier];
        sorted_users[k].assign(cur->users().begin(), cur->users().end());
        absl::c_sort(sorted_users[k],
                     [&](const HloInstruction* a, const HloInstruction* b) {
                       uint64_t ha = InstructionOpSignature(a);
                       uint64_t hb = InstructionOpSignature(b);
                       if (ha != hb) {
                         return ha < hb;
                       }
                       int ia = a->operand_index(cur);
                       int ib = b->operand_index(cur);
                       if (ia != ib) {
                         return ia < ib;
                       }
                       return topo_pos.at(a) < topo_pos.at(b);
                     });
      }
      for (int ui = 0; ui < n_users; ++ui) {
        std::vector<HloInstruction*> cand(k_count);
        for (size_t k = 0; k < k_count; ++k) {
          cand[k] = sorted_users[k][ui];
        }
        try_add_tuple(cand);
      }
    }
  }

  if (static_cast<int>(members[0].size()) < config.min_block_ops) {
    return std::nullopt;
  }

  // Enforce convexity by pruning re-entrant downstream nodes in lockstep
  // (e.g., when a seed expands across FWD_k -> loss -> BWD_k, prune BWD_k so
  // FWD_k outlines cleanly now and BWD_k outlines cleanly in the next round).
  // Use dense arrays indexed by `topo_pos` (reused across all K instances and
  // iterations) to avoid per-instance hash-map/hash-set allocations.
  const int num_comp_insts = static_cast<int>(topo_pos.size());
  std::vector<int> visited_stamp(num_comp_insts, 0);
  std::vector<int> member_stamp(num_comp_insts, 0);
  std::vector<int> member_mi(num_comp_insts, -1);
  int cur_stamp = 0;
  std::vector<const HloInstruction*> bfs_queue;
  bfs_queue.reserve(1024);

  bool proven_convex = false;
  for (int prune_iter = 0; prune_iter < 4; ++prune_iter) {
    absl::flat_hash_set<int> reentrant_mis;
    for (size_t k = 0; k < k_count; ++k) {
      if (member_sets[k].empty()) {
        break;
      }
      ++cur_stamp;
      int max_pos = -1;
      for (int mi = 0; mi < static_cast<int>(members[k].size()); ++mi) {
        const int pos = topo_pos.at(members[k][mi]);
        member_stamp[pos] = cur_stamp;
        member_mi[pos] = mi;
        max_pos = std::max(max_pos, pos);
      }
      bfs_queue.clear();
      for (const HloInstruction* u : members[k]) {
        for (const HloInstruction* usr : u->users()) {
          const int usr_pos = topo_pos.at(usr);
          if (member_stamp[usr_pos] == cur_stamp) {
            continue;
          }
          if (usr_pos <= max_pos && visited_stamp[usr_pos] != cur_stamp) {
            visited_stamp[usr_pos] = cur_stamp;
            bfs_queue.push_back(usr);
          }
        }
      }
      for (size_t qi = 0; qi < bfs_queue.size(); ++qi) {
        const HloInstruction* cur = bfs_queue[qi];
        for (const HloInstruction* usr : cur->users()) {
          const int usr_pos = topo_pos.at(usr);
          if (member_stamp[usr_pos] == cur_stamp) {
            reentrant_mis.insert(member_mi[usr_pos]);
          }
          if (usr_pos <= max_pos && visited_stamp[usr_pos] != cur_stamp) {
            visited_stamp[usr_pos] = cur_stamp;
            bfs_queue.push_back(usr);
          }
        }
      }
    }
    if (reentrant_mis.empty()) {
      proven_convex = true;
      break;
    }

    absl::flat_hash_set<int> to_remove = reentrant_mis;
    std::queue<int> rq;
    for (int mi : reentrant_mis) {
      rq.push(mi);
    }
    absl::flat_hash_map<const HloInstruction*, int> idx0;
    for (int mi = 0; mi < static_cast<int>(members[0].size()); ++mi) {
      idx0[members[0][mi]] = mi;
    }
    while (!rq.empty()) {
      int cur_mi = rq.front();
      rq.pop();
      for (const HloInstruction* usr : members[0][cur_mi]->users()) {
        auto it = idx0.find(usr);
        if (it != idx0.end() && to_remove.insert(it->second).second) {
          rq.push(it->second);
        }
      }
    }

    std::vector<std::vector<HloInstruction*>> new_members(k_count);
    for (size_t k = 0; k < k_count; ++k) {
      member_sets[k].clear();
      for (int mi = 0; mi < static_cast<int>(members[k].size()); ++mi) {
        if (!to_remove.contains(mi)) {
          new_members[k].push_back(members[k][mi]);
          member_sets[k].insert(members[k][mi]);
        }
      }
    }
    members = std::move(new_members);
  }

  if (static_cast<int>(members[0].size()) < config.min_block_ops) {
    return std::nullopt;
  }

  bool has_compute = absl::c_any_of(members[0], [](const HloInstruction* m) {
    return IsHeavyComputeOpcode(m->opcode());
  });
  if (!has_compute) {
    return std::nullopt;
  }

  if (!proven_convex) {
    for (size_t k = 0; k < k_count; ++k) {
      if (!IsConvexSubgraph(member_sets[k], topo_pos)) {
        return std::nullopt;
      }
    }
  }

  // Verify initial wiring before measuring raw frontier.
  std::vector<absl::flat_hash_map<const HloInstruction*, int>> inst_to_idx;
  std::vector<std::vector<HloInstruction*>> ext_inputs;
  std::vector<std::vector<int>> op_to_param;
  if (!BuildWiringAndInputs(members, &inst_to_idx, &ext_inputs, &op_to_param)) {
    return std::nullopt;
  }

  // Measure raw block size and raw exported frontier before pruning.
  const int raw_block_ops = static_cast<int>(members[0].size());
  int raw_output_count = 0;
  int64_t raw_output_bytes = 0;
  for (int mi = 0; mi < raw_block_ops; ++mi) {
    if (HasExternalUsersInAnyInstance(members, member_sets, mi)) {
      raw_output_count++;
      raw_output_bytes += SafeShapeBytes(members[0][mi]->shape());
    }
  }
  if (raw_output_count == 0) {
    return std::nullopt;
  }

  // Frontier pruning Stage A: Evict cheap sink instructions from S_k (nodes
  // with zero internal users across all K instances whose values can be
  // cheaply computed in the parent from already-exported outputs and external
  // inputs). Removing them from S_k preserves convexity and avoids exporting
  // non-materialized boundary tensors.
  int evicted_sink_ops = 0;
  if (config.prune_cheap_output_frontier) {
    const HloInstruction* root = comp->root_instruction();
    const int cur_m = static_cast<int>(members[0].size());
    absl::flat_hash_map<const HloInstruction*, int> idx0;
    idx0.reserve(cur_m);
    absl::flat_hash_set<int> current_outputs;
    for (int mi = 0; mi < cur_m; ++mi) {
      idx0[members[0][mi]] = mi;
      if (HasExternalUsersInAnyInstance(members, member_sets, mi)) {
        current_outputs.insert(mi);
      }
    }

    // Map every member instruction across all K instances to its instance id
    // for O(1) cross-instance carry checks.
    absl::flat_hash_map<const HloInstruction*, size_t> owner_instance;
    owner_instance.reserve(k_count * cur_m);
    for (size_t k = 0; k < k_count; ++k) {
      for (int mi = 0; mi < cur_m; ++mi) {
        owner_instance[members[k][mi]] = k;
      }
    }

    // Inspect sinks in reverse topological order so chains of cheap sinks
    // peel off cleanly from downstream to upstream in O(M * K) total time.
    std::vector<int> rev_order(cur_m);
    for (int mi = 0; mi < cur_m; ++mi) {
      rev_order[mi] = mi;
    }
    absl::c_sort(rev_order, [&](int a, int b) {
      return topo_pos.at(members[0][a]) > topo_pos.at(members[0][b]);
    });

    std::vector<uint8_t> evicted(cur_m, 0);
    bool progress = true;
    while (progress) {
      progress = false;
      for (int mi : rev_order) {
        if (evicted[mi]) {
          continue;
        }
        if (current_outputs.size() <= 1 && current_outputs.contains(mi)) {
          continue;
        }
        if (!IsCheapBoundaryOp(members[0][mi])) {
          continue;
        }
        if (HasInternalUsersInAnyInstance(members, member_sets, mi)) {
          continue;
        }
        if (FeedsOnlyEntryRootExternally(members, member_sets, mi, root)) {
          continue;
        }
        // Never evict a layer-carry output that feeds another instance S_{k'}
        // of this same repeated block.
        bool feeds_other_instance = false;
        for (size_t k = 0; k < k_count && !feeds_other_instance; ++k) {
          for (const HloInstruction* usr : members[k][mi]->users()) {
            auto it = owner_instance.find(usr);
            if (it != owner_instance.end() && it->second != k) {
              feeds_other_instance = true;
              break;
            }
          }
        }
        if (feeds_other_instance) {
          continue;
        }
        // Evict a cheap non-carry sink `mi` (zero internal users) if:
        // (1) all operands are external or cheaply derivable from other
        //     already-exported outputs (0 new non-cheap exports), OR
        // (2) `mi` is a byte-expanding broadcast/convert whose single newly
        //     exposed internal operand is at least 2x smaller in bytes.
        bool can_evict = CanCheaplyDeriveFrom(mi, members[0], idx0,
                                              current_outputs,
                                              config.max_frontier_remat_ops);
        if (!can_evict && !current_outputs.empty() &&
            (members[0][mi]->opcode() == HloOpcode::kBroadcast ||
             members[0][mi]->opcode() == HloOpcode::kConvert)) {
          int64_t sink_bytes = SafeShapeBytes(members[0][mi]->shape());
          int64_t newly_exposed_bytes = 0;
          absl::flat_hash_set<int> newly_exposed_ops;
          for (const HloInstruction* op : members[0][mi]->operands()) {
            if (auto it = idx0.find(op);
                it != idx0.end() && !current_outputs.contains(it->second) &&
                newly_exposed_ops.insert(it->second).second) {
              newly_exposed_bytes += SafeShapeBytes(op->shape());
            }
          }
          if (!newly_exposed_ops.empty() && newly_exposed_ops.size() <= 1 &&
              newly_exposed_bytes * 2 <= sink_bytes) {
            can_evict = true;
          }
        }
        if (can_evict) {
          evicted[mi] = 1;
          ++evicted_sink_ops;
          progress = true;
          idx0.erase(members[0][mi]);
          current_outputs.erase(mi);
          for (size_t k = 0; k < k_count; ++k) {
            member_sets[k].erase(members[k][mi]);
            owner_instance.erase(members[k][mi]);
          }
          // Mark any remaining internal operands of evicted sink as now having
          // an external user (the evicted sink itself in the parent).
          for (const HloInstruction* op : members[0][mi]->operands()) {
            if (auto it = idx0.find(op); it != idx0.end()) {
              current_outputs.insert(it->second);
            }
          }
        }
      }
    }

    if (evicted_sink_ops > 0) {
      std::vector<std::vector<HloInstruction*>> new_members(k_count);
      for (size_t k = 0; k < k_count; ++k) {
        new_members[k].reserve(cur_m - evicted_sink_ops);
        for (int mi = 0; mi < cur_m; ++mi) {
          if (!evicted[mi]) {
            new_members[k].push_back(members[k][mi]);
          }
        }
      }
      members = std::move(new_members);
      if (members[0].empty()) {
        return std::nullopt;
      }
      if (!BuildWiringAndInputs(members, &inst_to_idx, &ext_inputs,
                                &op_to_param)) {
        return std::nullopt;
      }
    }
  }

  // Collect all outputs after Stage A sink eviction.
  std::vector<int> all_outputs;
  for (int mi = 0; mi < static_cast<int>(members[0].size()); ++mi) {
    if (HasExternalUsersInAnyInstance(members, member_sets, mi)) {
      all_outputs.push_back(mi);
    }
  }
  if (all_outputs.empty()) {
    return std::nullopt;
  }

  // Frontier pruning Stage B: For dual-use boundary outputs (used both
  // internally inside S_k and externally in parent), stop exporting cheap ops
  // that can be rematerialized in the parent from the remaining kept outputs
  // and external inputs. Keeping the op inside S_k preserves convexity and
  // internal fusion while freeing HBM across the compilation_unit boundary.
  absl::flat_hash_set<int> kept_set(all_outputs.begin(), all_outputs.end());
  std::vector<int> remat_outputs;
  if (config.prune_cheap_output_frontier) {
    const HloInstruction* root = comp->root_instruction();
    std::vector<int> rev_outputs = all_outputs;
    absl::c_sort(rev_outputs, [&](int a, int b) {
      int pa = topo_pos.at(members[0][a]);
      int pb = topo_pos.at(members[0][b]);
      if (pa != pb) {
        return pa > pb;  // Downstream outputs first.
      }
      return SafeShapeBytes(members[0][a]->shape()) >
             SafeShapeBytes(members[0][b]->shape());
    });

    for (int mi : rev_outputs) {
      if (kept_set.size() <= 1) {
        break;
      }
      if (!IsCheapBoundaryOp(members[0][mi])) {
        continue;
      }
      // Only rematerialize dual-use boundary outputs here (sinks with zero
      // internal users were already handled by Stage A; rematerializing a
      // non-evicted sink such as a layer's residual output would leave dead
      // code inside the outlined block and duplicate it in the parent).
      if (!HasInternalUsersInAnyInstance(members, member_sets, mi)) {
        continue;
      }
      if (FeedsOnlyEntryRootExternally(members, member_sets, mi, root)) {
        continue;
      }
      kept_set.erase(mi);
      bool ok = CanCheaplyDeriveFrom(mi, members[0], inst_to_idx[0], kept_set,
                                     config.max_frontier_remat_ops);
      if (ok) {
        for (int prev_remat : remat_outputs) {
          if (!CanCheaplyDeriveFrom(prev_remat, members[0], inst_to_idx[0],
                                    kept_set, config.max_frontier_remat_ops)) {
            ok = false;
            break;
          }
        }
      }
      if (ok) {
        remat_outputs.push_back(mi);
      } else {
        kept_set.insert(mi);
      }
    }
  }

  // Order kept_outputs, remat_outputs, and topo_members in deterministic
  // topological order.
  std::vector<int> kept_outputs(kept_set.begin(), kept_set.end());
  absl::c_sort(kept_outputs, [&](int a, int b) {
    return topo_pos.at(members[0][a]) < topo_pos.at(members[0][b]);
  });
  absl::c_sort(remat_outputs, [&](int a, int b) {
    return topo_pos.at(members[0][a]) < topo_pos.at(members[0][b]);
  });

  std::vector<int> topo_members(members[0].size());
  for (int mi = 0; mi < static_cast<int>(members[0].size()); ++mi) {
    topo_members[mi] = mi;
  }
  absl::c_sort(topo_members, [&](int a, int b) {
    return topo_pos.at(members[0][a]) < topo_pos.at(members[0][b]);
  });

  int64_t materialized_output_bytes = 0;
  for (int mi : kept_outputs) {
    materialized_output_bytes += SafeShapeBytes(members[0][mi]->shape());
  }

  CandidateBlock result;
  result.members = std::move(members);
  result.member_sets = std::move(member_sets);
  result.inst_to_idx = std::move(inst_to_idx);
  result.ext_inputs = std::move(ext_inputs);
  result.op_to_param = std::move(op_to_param);
  result.kept_outputs = std::move(kept_outputs);
  result.remat_outputs = std::move(remat_outputs);
  result.topo_members = std::move(topo_members);

  OutlinedBlockSummary& s = result.summary;
  s.computation_name = std::string(comp->name());
  s.seed_name = std::string(seeds[0]->name());
  s.instance_count = static_cast<int>(k_count);
  s.input_count = static_cast<int>(result.ext_inputs[0].size());
  s.raw_block_ops = raw_block_ops;
  s.pruned_block_ops = static_cast<int>(result.members[0].size());
  s.raw_output_count = raw_output_count;
  s.materialized_output_count = static_cast<int>(result.kept_outputs.size());
  s.non_materialized_output_count =
      std::max(0, raw_output_count - s.materialized_output_count);
  s.evicted_sink_ops = evicted_sink_ops;
  s.rematerialized_boundary_outputs =
      static_cast<int>(result.remat_outputs.size());
  s.raw_output_bytes = raw_output_bytes;
  s.materialized_output_bytes = materialized_output_bytes;
  EvaluateProfitability(config, &s);

  return result;
}

// Finds the best candidate block in `comp` for the current round. Prefers the
// highest-impact profitable candidate; if `allow_unprofitable_fallback` is true
// and no profitable candidate exists, returns the highest-saved-ops
// unprofitable candidate (for diagnostic reporting).
std::optional<CandidateBlock> FindBestCandidateInComp(
    const HloComputation* comp, const UnrolledSubgraphOutlinerConfig& config,
    bool allow_unprofitable_fallback) {
  std::vector<HloInstruction*> po = comp->MakeInstructionPostOrder();
  absl::flat_hash_map<const HloInstruction*, int> topo_pos;
  topo_pos.reserve(po.size());
  for (int i = 0; i < static_cast<int>(po.size()); ++i) {
    topo_pos[po[i]] = i;
  }

  absl::flat_hash_map<uint64_t, std::vector<HloInstruction*>> depth2_buckets;
  absl::flat_hash_map<uint64_t, std::vector<HloInstruction*>> depth1_buckets;
  for (HloInstruction* inst : po) {
    if (!IsHeavyComputeOpcode(inst->opcode())) {
      continue;
    }
    uint64_t h1 = InstructionOpSignature(inst);
    depth1_buckets[h1].push_back(inst);

    uint64_t h2 = h1;
    for (const HloInstruction* op : inst->operands()) {
      h2 = StableHash(h2, InstructionOpSignature(op));
    }
    depth2_buckets[h2].push_back(inst);
  }

  std::vector<std::vector<HloInstruction*>> buckets;
  absl::flat_hash_set<std::pair<size_t, const HloInstruction*>> seen_bucket_key;
  auto add_buckets =
      [&](absl::flat_hash_map<uint64_t, std::vector<HloInstruction*>>& map) {
        for (auto& [h, vec] : map) {
          if (static_cast<int>(vec.size()) < config.min_occurrences) {
            continue;
          }
          if (seen_bucket_key.insert({vec.size(), vec[0]}).second) {
            buckets.push_back(std::move(vec));
          }
        }
      };
  add_buckets(depth1_buckets);
  add_buckets(depth2_buckets);
  if (buckets.empty()) {
    return std::nullopt;
  }

  // Deterministic ordering: dot/conv before reduce, larger multiplicity first
  // (so K=12 full-layer seeds are evaluated before partial K=11 seeds), then
  // topological order.
  absl::c_sort(buckets, [&](const std::vector<HloInstruction*>& a,
                            const std::vector<HloInstruction*>& b) {
    bool a_matmul = a[0]->opcode() == HloOpcode::kDot ||
                    a[0]->opcode() == HloOpcode::kConvolution;
    bool b_matmul = b[0]->opcode() == HloOpcode::kDot ||
                    b[0]->opcode() == HloOpcode::kConvolution;
    if (a_matmul != b_matmul) {
      return a_matmul > b_matmul;
    }
    if (a.size() != b.size()) {
      return a.size() > b.size();
    }
    return topo_pos.at(a[0]) < topo_pos.at(b[0]);
  });

  // Track (K, instruction) pairs already covered by an evaluated candidate in
  // this round to skip redundant BFS expansions from sibling dots in the same
  // repeated layer.
  absl::flat_hash_set<std::pair<size_t, const HloInstruction*>> evaluated_seeds;

  std::optional<CandidateBlock> best_profitable;
  std::optional<CandidateBlock> best_unprofitable;

  auto is_better = [](const CandidateBlock& cand,
                      const std::optional<CandidateBlock>& cur_best) -> bool {
    if (!cur_best.has_value()) {
      return true;
    }
    const OutlinedBlockSummary& a = cand.summary;
    const OutlinedBlockSummary& b = cur_best->summary;
    if (a.estimated_saved_ops != b.estimated_saved_ops) {
      return a.estimated_saved_ops > b.estimated_saved_ops;
    }
    if (a.materialized_output_bytes != b.materialized_output_bytes) {
      return a.materialized_output_bytes < b.materialized_output_bytes;
    }
    if (a.instance_count != b.instance_count) {
      return a.instance_count > b.instance_count;
    }
    return a.seed_name < b.seed_name;
  };

  for (const std::vector<HloInstruction*>& seeds : buckets) {
    if (evaluated_seeds.contains({seeds.size(), seeds[0]})) {
      continue;
    }
    std::optional<CandidateBlock> cand =
        EvaluateSeedBucket(comp, seeds, topo_pos, config);
    if (!cand.has_value()) {
      continue;
    }
    for (const HloInstruction* m : cand->members[0]) {
      evaluated_seeds.insert({seeds.size(), m});
    }
    if (cand->summary.profitable) {
      if (is_better(*cand, best_profitable)) {
        best_profitable = std::move(*cand);
      }
    } else if (allow_unprofitable_fallback) {
      if (is_better(*cand, best_unprofitable)) {
        best_unprofitable = std::move(*cand);
      }
    }
  }

  if (best_profitable.has_value()) {
    return best_profitable;
  }
  if (allow_unprofitable_fallback) {
    return best_unprofitable;
  }
  return std::nullopt;
}

// Applies a single CandidateBlock transformation in `entry`, creating a shared
// `compilation_unit="true"` computation and rematerializing pruned cheap
// boundary outputs in `entry`.
absl::Status OutlineCandidateInComputation(HloModule* module,
                                           HloComputation* entry,
                                           CandidateBlock* cand,
                                           int outlined_group_id) {
  const size_t k_count = cand->members.size();
  std::string callee_name =
      absl::StrCat(kOutlinedBlockPrefix, outlined_group_id);
  cand->summary.outlined_callee_name = callee_name;

  HloComputation::Builder builder(callee_name);
  std::vector<HloInstruction*> callee_params;
  callee_params.reserve(cand->ext_inputs[0].size());
  for (size_t pi = 0; pi < cand->ext_inputs[0].size(); ++pi) {
    callee_params.push_back(builder.AddInstruction(
        HloInstruction::CreateParameter(pi, cand->ext_inputs[0][pi]->shape(),
                                        absl::StrCat("p", pi))));
  }

  std::vector<HloInstruction*> callee_insts(cand->members[0].size(), nullptr);
  for (int mi : cand->topo_members) {
    const HloInstruction* orig = cand->members[0][mi];
    std::vector<HloInstruction*> ops;
    ops.reserve(orig->operand_count());
    for (int oi = 0; oi < orig->operand_count(); ++oi) {
      if (cand->op_to_param[mi][oi] >= 0) {
        ops.push_back(callee_params[cand->op_to_param[mi][oi]]);
      } else {
        int dep_mi = cand->inst_to_idx[0].at(orig->operand(oi));
        ops.push_back(callee_insts[dep_mi]);
      }
    }
    callee_insts[mi] =
        builder.AddInstruction(orig->CloneWithNewOperands(orig->shape(), ops));
  }

  const bool single_output = (cand->kept_outputs.size() == 1);
  HloInstruction* callee_root = nullptr;
  Shape call_shape;
  if (single_output) {
    callee_root = callee_insts[cand->kept_outputs[0]];
    call_shape = callee_root->shape();
  } else {
    std::vector<HloInstruction*> root_elems;
    std::vector<Shape> root_shapes;
    root_elems.reserve(cand->kept_outputs.size());
    root_shapes.reserve(cand->kept_outputs.size());
    for (int mi : cand->kept_outputs) {
      root_elems.push_back(callee_insts[mi]);
      root_shapes.push_back(callee_insts[mi]->shape());
    }
    callee_root =
        builder.AddInstruction(HloInstruction::CreateTuple(root_elems));
    call_shape = ShapeUtil::MakeTupleShape(root_shapes);
  }

  HloComputation* outlined_comp =
      module->AddEmbeddedComputation(builder.Build(callee_root));

  // Replace all K instances in `entry` with kCall + GTEs + parent-side cheap
  // boundary rematerializations. Track replacements across instances so chained
  // instances (e.g., layer k feeding layer k+1) resolve to the newly created
  // call outputs rather than soon-to-be-removed instructions.
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> replaced_map;
  auto resolve_replaced = [&](HloInstruction* inst) -> HloInstruction* {
    for (auto it = replaced_map.find(inst); it != replaced_map.end();
         it = replaced_map.find(inst)) {
      inst = it->second;
    }
    return inst;
  };

  for (size_t k = 0; k < k_count; ++k) {
    std::vector<HloInstruction*> resolved_inputs;
    resolved_inputs.reserve(cand->ext_inputs[k].size());
    for (HloInstruction* in : cand->ext_inputs[k]) {
      resolved_inputs.push_back(resolve_replaced(in));
    }

    HloInstruction* call = entry->AddInstruction(HloInstruction::CreateCall(
        call_shape, resolved_inputs, outlined_comp));
    call->add_frontend_attribute("compilation_unit", "true");

    // Map internal member index -> parent HloInstruction* (for kept outputs
    // and any cloned cheap rematerialization intermediates).
    absl::flat_hash_map<int, HloInstruction*> remat_map;
    for (size_t out_i = 0; out_i < cand->kept_outputs.size(); ++out_i) {
      int mi = cand->kept_outputs[out_i];
      HloInstruction* out_val =
          single_output
              ? call
              : entry->AddInstruction(HloInstruction::CreateGetTupleElement(
                    cand->members[k][mi]->shape(), call,
                    static_cast<int64_t>(out_i)));
      remat_map[mi] = out_val;
    }

    // Clone pruned cheap boundary outputs in `entry`, sharing intermediates
    // via `remat_map`.
    std::function<HloInstruction*(const HloInstruction*)> materialize_in_entry =
        [&](const HloInstruction* orig) -> HloInstruction* {
      auto idx_it = cand->inst_to_idx[k].find(orig);
      if (idx_it == cand->inst_to_idx[k].end()) {
        return resolve_replaced(const_cast<HloInstruction*>(orig));
      }
      int mi = idx_it->second;
      if (auto rm_it = remat_map.find(mi); rm_it != remat_map.end()) {
        return rm_it->second;
      }
      std::vector<HloInstruction*> new_ops;
      new_ops.reserve(orig->operand_count());
      for (const HloInstruction* op : orig->operands()) {
        new_ops.push_back(materialize_in_entry(op));
      }
      HloInstruction* cloned = entry->AddInstruction(
          orig->CloneWithNewOperands(orig->shape(), new_ops));
      remat_map[mi] = cloned;
      return cloned;
    };

    for (int mi : cand->remat_outputs) {
      (void)materialize_in_entry(cand->members[k][mi]);
    }

    // Rewire all external users of both kept and rematerialized outputs.
    auto rewire_external_users = [&](int mi) -> absl::Status {
      HloInstruction* orig_out = cand->members[k][mi];
      HloInstruction* replacement = remat_map.at(mi);
      replaced_map[orig_out] = replacement;
      std::vector<HloInstruction*> ext_users;
      for (HloInstruction* usr : orig_out->users()) {
        if (!cand->member_sets[k].contains(usr)) {
          ext_users.push_back(usr);
        }
      }
      for (HloInstruction* usr : ext_users) {
        ABSL_RETURN_IF_ERROR(orig_out->ReplaceUseWith(usr, replacement));
      }
      return absl::OkStatus();
    };

    for (int mi : cand->kept_outputs) {
      ABSL_RETURN_IF_ERROR(rewire_external_users(mi));
    }
    for (int mi : cand->remat_outputs) {
      ABSL_RETURN_IF_ERROR(rewire_external_users(mi));
    }
  }

  // Remove dead internal instructions across all K instances only after every
  // instance has been emitted and rewired.
  for (size_t k = 0; k < k_count; ++k) {
    for (auto it = cand->topo_members.rbegin(); it != cand->topo_members.rend();
         ++it) {
      HloInstruction* dead = cand->members[k][*it];
      if (dead->user_count() == 0) {
        ABSL_RETURN_IF_ERROR(entry->RemoveInstruction(dead));
      }
    }
  }

  VLOG(1) << "UnrolledSubgraphOutliner: outlined " << k_count
          << " isomorphic blocks of " << cand->summary.pruned_block_ops
          << " ops (raw " << cand->summary.raw_block_ops << " ops, "
          << cand->summary.input_count << " inputs, outputs "
          << cand->summary.raw_output_count << " -> "
          << cand->summary.materialized_output_count << " materialized ["
          << absl::StrFormat("%.2f -> %.2f MB",
                             cand->summary.raw_output_bytes / 1e6,
                             cand->summary.materialized_output_bytes / 1e6)
          << "], evicted_sinks=" << cand->summary.evicted_sink_ops
          << ", remat_outputs="
          << cand->summary.rematerialized_boundary_outputs << ") into "
          << callee_name;
  return absl::OkStatus();
}

bool HasEnoughPotentialForOutlining(
    const HloComputation* entry, const UnrolledSubgraphOutlinerConfig& config) {
  if (entry == nullptr) {
    return false;
  }
  int heavy_ops = 0;
  for (const HloInstruction* inst : entry->instructions()) {
    if (IsHeavyComputeOpcode(inst->opcode())) {
      heavy_ops++;
    }
  }
  return heavy_ops >= config.min_occurrences;
}

}  // namespace

absl::StatusOr<std::vector<OutlinedBlockSummary>>
DiscoverRepeatedUnrolledBlocks(const HloModule& module,
                               const UnrolledSubgraphOutlinerConfig& config) {
  std::vector<OutlinedBlockSummary> summaries;
  const HloComputation* orig_entry = module.entry_computation();
  if (!HasEnoughPotentialForOutlining(orig_entry, config)) {
    return summaries;
  }

  // Run multi-round discovery on an isolated clone so we can discover both
  // FWD and BWD repeated blocks accurately without mutating `module`.
  std::unique_ptr<HloModule> clone = module.Clone("outliner_discovery_clone");
  HloComputation* entry = clone->entry_computation();
  if (config.inline_trivial_helper_calls) {
    ABSL_RETURN_IF_ERROR(InlineTrivialPureHelperCallsInComp(entry).status());
  }

  int group_id = 0;
  const std::string orig_comp_name(orig_entry->name());
  for (int round = 0; round < config.max_rounds; ++round) {
    std::optional<CandidateBlock> cand = FindBestCandidateInComp(
        entry, config, /*allow_unprofitable_fallback=*/true);
    if (!cand.has_value()) {
      break;
    }
    cand->summary.computation_name = orig_comp_name;
    if (!cand->summary.profitable) {
      summaries.push_back(cand->summary);
      break;
    }
    ABSL_RETURN_IF_ERROR(
        OutlineCandidateInComputation(clone.get(), entry, &*cand, group_id++));
    summaries.push_back(std::move(cand->summary));
  }

  return summaries;
}

absl::StatusOr<bool> UnrolledSubgraphOutliner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& /*execution_threads*/) {
  last_outlined_blocks_.clear();
  HloComputation* entry = module->entry_computation();
  if (!HasEnoughPotentialForOutlining(entry, config_)) {
    return false;
  }

  // If trivial helper inlining is enabled, verify that at least one profitable
  // block exists before mutating the module so unprofitable modules remain
  // completely untouched.
  if (config_.inline_trivial_helper_calls) {
    UnrolledSubgraphOutlinerConfig preview_config = config_;
    preview_config.max_rounds = 1;
    ABSL_ASSIGN_OR_RETURN(
        std::vector<OutlinedBlockSummary> preview,
        DiscoverRepeatedUnrolledBlocks(*module, preview_config));
    bool has_profitable = absl::c_any_of(
        preview, [](const OutlinedBlockSummary& s) { return s.profitable; });
    if (!has_profitable) {
      return false;
    }
    ABSL_RETURN_IF_ERROR(InlineTrivialPureHelperCallsInComp(entry).status());
  }

  bool any_changed = false;
  int outlined_group_id = 0;
  for (int round = 0; round < config_.max_rounds; ++round) {
    std::optional<CandidateBlock> cand = FindBestCandidateInComp(
        entry, config_, /*allow_unprofitable_fallback=*/false);
    if (!cand.has_value()) {
      break;
    }
    ABSL_RETURN_IF_ERROR(OutlineCandidateInComputation(
        module, entry, &*cand, outlined_group_id++));
    last_outlined_blocks_.push_back(std::move(cand->summary));
    any_changed = true;
  }

  return any_changed;
}

}  // namespace xla

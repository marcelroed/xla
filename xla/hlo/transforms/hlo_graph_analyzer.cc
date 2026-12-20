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
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/hlo/transforms/unrolled_subgraph_outliner.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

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

bool IsZeroScalarConstant(const HloInstruction* inst) {
  return inst->opcode() == HloOpcode::kConstant &&
         ShapeUtil::IsScalar(inst->shape()) && inst->literal().IsAll(0);
}

bool IsPureConstantBroadcast(const HloInstruction* inst) {
  if (inst->opcode() == HloOpcode::kBroadcast) {
    const HloInstruction* op = inst->operand(0);
    while (op->opcode() == HloOpcode::kBitcast ||
           op->opcode() == HloOpcode::kReshape ||
           op->opcode() == HloOpcode::kConvert) {
      op = op->operand(0);
    }
    return op->opcode() == HloOpcode::kConstant;
  }
  if (inst->opcode() == HloOpcode::kFusion && inst->operand_count() == 0 &&
      inst->fusion_kind() == HloInstruction::FusionKind::kLoop) {
    const HloComputation* body = inst->fused_instructions_computation();
    if (body->root_instruction()->shape().IsTuple()) {
      return false;
    }
    for (const HloInstruction* sub : body->instructions()) {
      switch (sub->opcode()) {
        case HloOpcode::kConstant:
        case HloOpcode::kBroadcast:
        case HloOpcode::kBitcast:
        case HloOpcode::kReshape:
        case HloOpcode::kConvert:
        case HloOpcode::kCopy:
          break;
        default:
          return false;
      }
    }
    return true;
  }
  return false;
}

bool IsWhilePassthroughSlot(const HloInstruction* while_op, int64_t slot) {
  const HloComputation* body = while_op->while_body();
  const HloInstruction* root = body->root_instruction();
  if (root->opcode() != HloOpcode::kTuple || slot < 0 ||
      slot >= root->operand_count()) {
    return false;
  }
  const HloInstruction* elem = root->operand(slot);
  return elem->opcode() == HloOpcode::kGetTupleElement &&
         elem->operand(0) == body->parameter_instruction(0) &&
         elem->tuple_index() == slot;
}

bool IsTupleSlotUnusedInComp(const HloComputation* comp, int64_t slot) {
  const HloInstruction* p = comp->parameter_instruction(0);
  for (const HloInstruction* u : p->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return false;
    }
    if (u->tuple_index() == slot && u->user_count() > 0) {
      return false;
    }
  }
  return true;
}

bool IsInPlaceMutatingUse(const HloInstruction* user, int64_t op_idx,
                          int depth = 0) {
  if (depth > 3) {
    return false;
  }
  switch (user->opcode()) {
    case HloOpcode::kScatter:
      return op_idx <
             Cast<HloScatterInstruction>(user)->scatter_operand_count();
    case HloOpcode::kDynamicUpdateSlice:
      return op_idx == 0;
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
    case HloOpcode::kCustomCall: {
      const auto* cc = Cast<HloCustomCallInstruction>(user);
      for (const auto& pair : cc->output_to_operand_aliasing()) {
        if (pair.second.first == op_idx) {
          return true;
        }
      }
      return false;
    }
    case HloOpcode::kTuple: {
      for (const HloInstruction* tu : user->users()) {
        if (tu->opcode() == HloOpcode::kWhile &&
            !IsWhilePassthroughSlot(tu, op_idx)) {
          return true;
        }
      }
      return false;
    }
    default:
      return false;
  }
}

bool IsCheapRematOpcode(HloOpcode op) {
  switch (op) {
    case HloOpcode::kAbs:
    case HloOpcode::kAdd:
    case HloOpcode::kAnd:
    case HloOpcode::kBitcast:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCbrt:
    case HloOpcode::kCeil:
    case HloOpcode::kClamp:
    case HloOpcode::kCompare:
    case HloOpcode::kConstant:
    case HloOpcode::kConvert:
    case HloOpcode::kCos:
    case HloOpcode::kDivide:
    case HloOpcode::kExp:
    case HloOpcode::kExpm1:
    case HloOpcode::kFloor:
    case HloOpcode::kIota:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLogistic:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kNegate:
    case HloOpcode::kNot:
    case HloOpcode::kOr:
    case HloOpcode::kPad:
    case HloOpcode::kPower:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kRsqrt:
    case HloOpcode::kSelect:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSlice:
    case HloOpcode::kSqrt:
    case HloOpcode::kSubtract:
    case HloOpcode::kTanh:
    case HloOpcode::kTranspose:
    case HloOpcode::kXor:
      return true;
    default:
      return false;
  }
}

bool IsTrivialInlineableHelperCall(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kCall) {
    return false;
  }
  if (inst->has_frontend_attributes()) {
    const auto& attrs = inst->frontend_attributes().map();
    auto it = attrs.find("inlineable");
    if (it != attrs.end() && it->second == "false") {
      return false;
    }
    if (attrs.contains("compilation_unit")) {
      return false;
    }
  }
  const HloComputation* callee = inst->to_apply();
  if (callee->instruction_count() > 48) {
    return false;
  }
  for (const HloInstruction* sub : callee->instructions()) {
    switch (sub->opcode()) {
      case HloOpcode::kWhile:
      case HloOpcode::kConditional:
      case HloOpcode::kCall:
      case HloOpcode::kDot:
      case HloOpcode::kConvolution:
      case HloOpcode::kCustomCall:
      case HloOpcode::kFusion:
      case HloOpcode::kScatter:
      case HloOpcode::kGather:
        return false;
      default:
        break;
    }
  }
  return true;
}

absl::Status InlineTrivialHelperCallsInComp(HloComputation* comp) {
  bool iter_changed = true;
  while (iter_changed) {
    iter_changed = false;
    std::vector<HloInstruction*> to_inline;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (IsTrivialInlineableHelperCall(inst)) {
        to_inline.push_back(inst);
      }
    }
    for (HloInstruction* call : to_inline) {
      ABSL_RETURN_IF_ERROR(CallInliner::Inline(call).status());
      iter_changed = true;
    }
    std::vector<HloInstruction*> gtes;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kGetTupleElement &&
          inst->operand(0)->opcode() == HloOpcode::kTuple) {
        gtes.push_back(inst);
      }
    }
    for (HloInstruction* gte : gtes) {
      HloInstruction* elem =
          gte->mutable_operand(0)->mutable_operand(gte->tuple_index());
      ABSL_RETURN_IF_ERROR(gte->ReplaceAllUsesWith(elem));
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(gte));
      iter_changed = true;
    }
  }
  return absl::OkStatus();
}

struct DusWriteInfo {
  int64_t slot = -1;
  HloInstruction* dus = nullptr;
  HloInstruction* raw_val = nullptr;
  HloInstruction* idx = nullptr;
};

std::optional<DusWriteInfo> MatchDim0DusWrite(HloInstruction* inst,
                                              const HloInstruction* param,
                                              int64_t expected_slot) {
  if (inst->opcode() != HloOpcode::kDynamicUpdateSlice ||
      inst->operand_count() < 3) {
    return std::nullopt;
  }
  HloInstruction* base = inst->mutable_operand(0);
  if (base->opcode() != HloOpcode::kGetTupleElement ||
      base->operand(0) != param || base->tuple_index() != expected_slot ||
      base->user_count() != 1) {
    return std::nullopt;
  }
  HloInstruction* update = inst->mutable_operand(1);
  if (update->shape().dimensions().empty() ||
      update->shape().dimensions(0) != 1 ||
      update->shape().dimensions().size() !=
          base->shape().dimensions().size()) {
    return std::nullopt;
  }
  for (int d = 1; d < static_cast<int>(base->shape().dimensions().size());
       ++d) {
    if (update->shape().dimensions(d) != base->shape().dimensions(d)) {
      return std::nullopt;
    }
  }
  for (int i = 3; i < inst->operand_count(); ++i) {
    if (!IsZeroScalarConstant(inst->operand(i))) {
      return std::nullopt;
    }
  }
  HloInstruction* raw = update;
  if ((raw->opcode() == HloOpcode::kReshape ||
       raw->opcode() == HloOpcode::kBitcast) &&
      raw->operand(0)->shape().dimensions().size() + 1 ==
          update->shape().dimensions().size()) {
    bool match = true;
    for (int d = 0;
         d < static_cast<int>(raw->operand(0)->shape().dimensions().size());
         ++d) {
      if (raw->operand(0)->shape().dimensions(d) !=
          update->shape().dimensions(d + 1)) {
        match = false;
        break;
      }
    }
    if (match) {
      raw = raw->mutable_operand(0);
    }
  }
  return DusWriteInfo{expected_slot, inst, raw, inst->mutable_operand(2)};
}

struct DsReadInfo {
  int64_t slot = -1;
  HloInstruction* ds = nullptr;
  HloInstruction* idx = nullptr;
};

std::optional<DsReadInfo> MatchDim0DsRead(HloInstruction* inst,
                                          const HloInstruction* param) {
  if (inst->opcode() != HloOpcode::kDynamicSlice || inst->operand_count() < 2) {
    return std::nullopt;
  }
  HloInstruction* base = inst->mutable_operand(0);
  if (base->opcode() != HloOpcode::kGetTupleElement ||
      base->operand(0) != param) {
    return std::nullopt;
  }
  const auto& slice_sizes = inst->dynamic_slice_sizes();
  if (slice_sizes.empty() || slice_sizes[0] != 1) {
    return std::nullopt;
  }
  for (int d = 1; d < static_cast<int>(slice_sizes.size()); ++d) {
    if (slice_sizes[d] != base->shape().dimensions(d)) {
      return std::nullopt;
    }
  }
  for (int i = 2; i < inst->operand_count(); ++i) {
    if (!IsZeroScalarConstant(inst->operand(i))) {
      return std::nullopt;
    }
  }
  return DsReadInfo{base->tuple_index(), inst, inst->mutable_operand(1)};
}

bool CanRematFromKept(
    const HloInstruction* root_val,
    const absl::flat_hash_map<const HloInstruction*, int>& kept_raw_vals,
    const absl::flat_hash_map<const HloInstruction*, HloInstruction*>&
        fwd_ds_to_parent,
    int max_ops, int* ops_out) {
  if (kept_raw_vals.contains(root_val)) {
    if (ops_out != nullptr) {
      *ops_out = 0;
    }
    return true;
  }
  absl::flat_hash_set<const HloInstruction*> visited;
  int ops = 0;
  bool ok = true;
  std::function<void(const HloInstruction*)> dfs =
      [&](const HloInstruction* u) {
        if (!ok || !visited.insert(u).second) {
          return;
        }
        if (u != root_val && kept_raw_vals.contains(u)) {
          return;
        }
        if (fwd_ds_to_parent.contains(u)) {
          return;
        }
        if ((u->opcode() == HloOpcode::kReshape ||
             u->opcode() == HloOpcode::kBitcast) &&
            fwd_ds_to_parent.contains(u->operand(0))) {
          ops++;
          return;
        }
        if (!IsCheapRematOpcode(u->opcode())) {
          ok = false;
          return;
        }
        for (const HloInstruction* op : u->operands()) {
          dfs(op);
          if (!ok) {
            return;
          }
        }
        ops++;
        if (ops > max_ops) {
          ok = false;
        }
      };
  dfs(root_val);
  if (ok && ops_out != nullptr) {
    *ops_out = ops;
  }
  return ok;
}

void AnalyzeScanPair(const HloComputation* comp, HloInstruction* w_fwd,
                     HloInstruction* w_bwd, const HloGraphAnalyzerConfig& cfg,
                     HloGraphAnalysisReport* rep) {
  if (w_fwd->operand(0)->opcode() != HloOpcode::kTuple ||
      w_bwd->operand(0)->opcode() != HloOpcode::kTuple) {
    return;
  }
  HloComputation* fwd_body = w_fwd->while_body();
  HloComputation* bwd_body = w_bwd->while_body();
  HloComputation* fwd_cond = w_fwd->while_condition();
  HloComputation* bwd_cond = w_bwd->while_condition();
  if (fwd_body->root_instruction()->opcode() != HloOpcode::kTuple ||
      bwd_body->root_instruction()->opcode() != HloOpcode::kTuple) {
    return;
  }
  for (const HloInstruction* u : w_fwd->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return;
    }
  }
  for (const HloInstruction* u : w_bwd->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return;
    }
  }

  HloInstruction* bwd_init = w_bwd->mutable_operand(0);
  absl::flat_hash_map<int64_t, int> fwd_slot_gte_count;
  for (const HloInstruction* u : w_fwd->users()) {
    fwd_slot_gte_count[u->tuple_index()]++;
  }
  absl::flat_hash_map<int64_t, int64_t> fwd_to_bwd_slot;
  for (HloInstruction* u : w_fwd->users()) {
    int64_t fslot = u->tuple_index();
    if (fwd_slot_gte_count[fslot] != 1 || u->user_count() != 1 ||
        u->users()[0] != bwd_init) {
      continue;
    }
    int64_t bslot = -1;
    int count_in_init = 0;
    for (int64_t j = 0; j < bwd_init->operand_count(); ++j) {
      if (bwd_init->operand(j) == u) {
        bslot = j;
        count_in_init++;
      }
    }
    if (count_in_init != 1 || bslot < 0) {
      continue;
    }
    if (!IsWhilePassthroughSlot(w_bwd, bslot) ||
        !IsTupleSlotUnusedInComp(fwd_cond, fslot) ||
        !IsTupleSlotUnusedInComp(bwd_cond, bslot)) {
      continue;
    }
    fwd_to_bwd_slot[fslot] = bslot;
  }
  if (fwd_to_bwd_slot.empty()) {
    return;
  }

  HloInstruction* fwd_param = fwd_body->parameter_instruction(0);
  HloInstruction* bwd_param = bwd_body->parameter_instruction(0);
  HloInstruction* fwd_root = fwd_body->root_instruction();
  HloInstruction* fwd_init = w_fwd->mutable_operand(0);

  absl::flat_hash_map<int64_t, std::vector<DsReadInfo>> bwd_reads_by_slot;
  absl::flat_hash_set<int64_t> bwd_slot_non_ds;
  for (HloInstruction* u : bwd_param->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return;
    }
    int64_t bslot = u->tuple_index();
    for (HloInstruction* gte_use : u->users()) {
      if (gte_use == bwd_body->root_instruction()) {
        continue;
      }
      auto ds = MatchDim0DsRead(gte_use, bwd_param);
      if (ds.has_value()) {
        bwd_reads_by_slot[bslot].push_back(*ds);
      } else {
        bwd_slot_non_ds.insert(bslot);
      }
    }
  }

  absl::flat_hash_set<int64_t> bwd_live_out;
  for (const HloInstruction* u : w_bwd->users()) {
    if (u->user_count() > 0) {
      bwd_live_out.insert(u->tuple_index());
    }
  }

  struct Channel {
    int64_t fwd_slot = -1;
    int64_t bwd_slot = -1;
    int64_t tape_bytes = 0;
    DusWriteInfo dus;
  };
  std::vector<Channel> channels;

  // Iterate deterministically over mapped slots.
  std::vector<std::pair<int64_t, int64_t>> mapped_slots(fwd_to_bwd_slot.begin(),
                                                        fwd_to_bwd_slot.end());
  absl::c_sort(mapped_slots);

  HloInstruction* common_fwd_idx = nullptr;
  HloInstruction* common_bwd_idx = nullptr;
  for (const auto& [fslot, bslot] : mapped_slots) {
    if (bwd_live_out.contains(bslot) || bwd_slot_non_ds.contains(bslot)) {
      continue;
    }
    auto it_reads = bwd_reads_by_slot.find(bslot);
    if (it_reads == bwd_reads_by_slot.end() || it_reads->second.empty()) {
      continue;
    }
    if (!IsPureConstantBroadcast(fwd_init->operand(fslot)) &&
        fwd_init->operand(fslot)->opcode() != HloOpcode::kConstant) {
      continue;
    }
    auto dus =
        MatchDim0DusWrite(fwd_root->mutable_operand(fslot), fwd_param, fslot);
    if (!dus.has_value()) {
      continue;
    }
    if (common_fwd_idx == nullptr) {
      common_fwd_idx = dus->idx;
    } else if (common_fwd_idx != dus->idx) {
      continue;
    }
    bool bwd_idx_ok = true;
    for (const DsReadInfo& r : it_reads->second) {
      if (common_bwd_idx == nullptr) {
        common_bwd_idx = r.idx;
      } else if (common_bwd_idx != r.idx) {
        bwd_idx_ok = false;
        break;
      }
    }
    if (!bwd_idx_ok) {
      continue;
    }
    channels.push_back(Channel{
        fslot, bslot, SafeShapeBytes(fwd_init->operand(fslot)->shape()), *dus});
  }
  if (channels.empty() || common_fwd_idx == nullptr ||
      common_bwd_idx == nullptr) {
    return;
  }

  absl::flat_hash_map<const HloInstruction*, HloInstruction*> fwd_ds_to_parent;
  for (HloInstruction* inst : fwd_body->instructions()) {
    auto ds = MatchDim0DsRead(inst, fwd_param);
    if (!ds.has_value() || ds->idx != common_fwd_idx) {
      continue;
    }
    if (!IsWhilePassthroughSlot(w_fwd, ds->slot)) {
      continue;
    }
    fwd_ds_to_parent[inst] = fwd_init->mutable_operand(ds->slot);
  }

  absl::flat_hash_map<const HloInstruction*, int> po_idx;
  int counter = 0;
  for (const HloInstruction* inst : fwd_body->MakeInstructionPostOrder()) {
    po_idx[inst] = counter++;
  }
  std::vector<int> cand_order(channels.size());
  for (int i = 0; i < static_cast<int>(channels.size()); ++i) {
    cand_order[i] = i;
  }
  absl::c_sort(cand_order, [&](int a, int b) {
    int pa = po_idx[channels[a].dus.raw_val];
    int pb = po_idx[channels[b].dus.raw_val];
    if (pa != pb) {
      return pa > pb;
    }
    return channels[a].tape_bytes > channels[b].tape_bytes;
  });

  std::vector<bool> is_kept(channels.size(), true);
  auto rebuild_kept_map = [&]() {
    absl::flat_hash_map<const HloInstruction*, int> m;
    for (int i = 0; i < static_cast<int>(channels.size()); ++i) {
      if (is_kept[i]) {
        m.try_emplace(channels[i].dus.raw_val, i);
      }
    }
    return m;
  };

  std::vector<std::pair<int, int>> dropped;  // (channel_idx, remat_ops)
  for (int c : cand_order) {
    is_kept[c] = false;
    auto kept_map = rebuild_kept_map();
    int remat_ops = 0;
    bool ok =
        CanRematFromKept(channels[c].dus.raw_val, kept_map, fwd_ds_to_parent,
                         cfg.max_scan_remat_ops, &remat_ops);
    if (ok && channels[c].tape_bytes < cfg.min_scan_tape_bytes &&
        remat_ops > 4) {
      ok = false;
    }
    if (ok) {
      for (const auto& [prev_c, /*ops*/ _] : dropped) {
        if (!CanRematFromKept(channels[prev_c].dus.raw_val, kept_map,
                              fwd_ds_to_parent, cfg.max_scan_remat_ops,
                              nullptr)) {
          ok = false;
          break;
        }
      }
    }
    if (ok) {
      dropped.emplace_back(c, remat_ops);
    } else {
      is_kept[c] = true;
    }
  }

  for (const auto& [ch_idx, remat_ops] : dropped) {
    const Channel& ch = channels[ch_idx];
    const int64_t hbm_bytes = 3 * ch.tape_bytes;
    rep->redundant_scan_tapes++;
    rep->redundant_scan_tape_bytes += ch.tape_bytes;
    rep->redundant_scan_hbm_bytes_per_step += hbm_bytes;
    if (static_cast<int>(rep->scan_tape_findings.size()) <
        cfg.max_details_per_category) {
      rep->scan_tape_findings.push_back(ScanTapeFinding{
          std::string(comp->name()), std::string(w_fwd->name()),
          std::string(w_bwd->name()), ch.fwd_slot, ch.bwd_slot,
          ch.dus.dus->shape().ToString(false),
          std::string(ch.dus.raw_val->name()), ch.tape_bytes, hbm_bytes,
          remat_ops});
    }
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

std::string JsonEscape(absl::string_view input) {
  std::string out;
  out.reserve(input.size() + 2);
  out.push_back('"');
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20) {
          absl::StrAppendFormat(&out, "\\u%04x", static_cast<unsigned int>(c));
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string JsonDouble(double v) {
  if (!std::isfinite(v)) {
    return "0.0";
  }
  return absl::StrFormat("%.4f", v);
}

std::string JsonBool(bool v) { return v ? "true" : "false"; }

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
  absl::StrAppend(&out, "{\n");
  absl::StrAppend(&out, "  \"module_name\": ", JsonEscape(module_name), ",\n");
  absl::StrAppendFormat(&out,
                        "  \"summary\": {\n"
                        "    \"total_computations\": %d,\n"
                        "    \"total_instructions\": %d,\n"
                        "    \"while_loops\": %d\n"
                        "  },\n",
                        total_computations, total_instructions, while_loops);

  // [1] Redundant scan tapes.
  absl::StrAppendFormat(&out,
                        "  \"redundant_scan_tapes\": {\n"
                        "    \"count\": %d,\n"
                        "    \"vram_bytes\": %d,\n"
                        "    \"vram_mb\": %s,\n"
                        "    \"hbm_bytes_per_step\": %d,\n"
                        "    \"hbm_mb_per_step\": %s,\n"
                        "    \"findings\": [",
                        redundant_scan_tapes, redundant_scan_tape_bytes,
                        JsonDouble(redundant_scan_tape_bytes / 1e6),
                        redundant_scan_hbm_bytes_per_step,
                        JsonDouble(redundant_scan_hbm_bytes_per_step / 1e6));
  for (size_t i = 0; i < scan_tape_findings.size(); ++i) {
    const ScanTapeFinding& f = scan_tape_findings[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n      {\"computation\": %s, \"fwd_while\": %s, \"bwd_while\": %s, "
        "\"fwd_slot\": %d, \"bwd_slot\": %d, \"shape\": %s, \"source\": %s, "
        "\"tape_bytes\": %d, \"estimated_hbm_bytes_per_step\": %d, "
        "\"remat_ops\": %d}",
        JsonEscape(f.computation_name), JsonEscape(f.fwd_while_name),
        JsonEscape(f.bwd_while_name), f.fwd_slot, f.bwd_slot,
        JsonEscape(f.shape_str), JsonEscape(f.source_name), f.tape_bytes,
        f.estimated_hbm_bytes_per_step, f.remat_ops);
  }
  absl::StrAppend(&out, scan_tape_findings.empty() ? "]\n  },\n"
                                                   : "\n    ]\n  },\n");

  // [2] Shared broadcast mutators.
  absl::StrAppendFormat(
      &out,
      "  \"shared_broadcast_mutators\": {\n"
      "    \"sites\": %d,\n"
      "    \"copy_bytes\": %d,\n"
      "    \"copy_mb\": %s,\n"
      "    \"pinned_vram_bytes\": %d,\n"
      "    \"pinned_vram_mb\": %s,\n"
      "    \"findings\": [",
      shared_broadcast_mutator_sites, shared_broadcast_copy_bytes,
      JsonDouble(shared_broadcast_copy_bytes / 1e6),
      shared_broadcast_pinned_vram_bytes,
      JsonDouble(shared_broadcast_pinned_vram_bytes / 1e6));
  for (size_t i = 0; i < broadcast_mutator_findings.size(); ++i) {
    const BroadcastMutatorFinding& f = broadcast_mutator_findings[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n      {\"computation\": %s, \"instruction\": %s, \"shape\": %s, "
        "\"tensor_bytes\": %d, \"total_uses\": %d, \"mutating_uses\": %d, "
        "\"extra_clones_needed\": %d, \"estimated_copy_bytes\": %d, "
        "\"estimated_pinned_vram_bytes\": %d}",
        JsonEscape(f.computation_name), JsonEscape(f.instruction_name),
        JsonEscape(f.shape_str), f.tensor_bytes, f.total_uses, f.mutating_uses,
        f.extra_clones_needed, f.estimated_copy_bytes,
        f.estimated_pinned_vram_bytes);
  }
  absl::StrAppend(&out, broadcast_mutator_findings.empty() ? "]\n  },\n"
                                                           : "\n    ]\n  },\n");

  // [3] Repeated isomorphic unrolled blocks.
  absl::StrAppendFormat(
      &out,
      "  \"repeated_unrolled_blocks\": {\n"
      "    \"groups\": %d,\n"
      "    \"profitable_groups\": %d,\n"
      "    \"total_instances\": %d,\n"
      "    \"estimated_saved_ops\": %d,\n"
      "    \"raw_frontier_outputs\": %d,\n"
      "    \"materialized_frontier_outputs\": %d,\n"
      "    \"non_materialized_frontier_outputs\": %d,\n"
      "    \"findings\": [",
      unrolled_block_groups, profitable_unrolled_block_groups,
      unrolled_total_instances, unrolled_estimated_saved_ops,
      unrolled_raw_frontier_outputs, unrolled_materialized_frontier_outputs,
      unrolled_non_materialized_frontier_outputs);
  for (size_t i = 0; i < unrolled_block_findings.size(); ++i) {
    const OutlinedBlockSummary& f = unrolled_block_findings[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n      {\"computation\": %s, \"seed\": %s, \"instance_count\": %d, "
        "\"input_count\": %d, \"raw_block_ops\": %d, \"pruned_block_ops\": %d, "
        "\"raw_output_count\": %d, \"materialized_output_count\": %d, "
        "\"non_materialized_output_count\": %d, \"evicted_sink_ops\": %d, "
        "\"rematerialized_boundary_outputs\": %d, \"raw_output_bytes\": %d, "
        "\"materialized_output_bytes\": %d, \"estimated_saved_ops\": %d, "
        "\"profitable\": %s, \"profitability_reason\": %s}",
        JsonEscape(f.computation_name), JsonEscape(f.seed_name),
        f.instance_count, f.input_count, f.raw_block_ops, f.pruned_block_ops,
        f.raw_output_count, f.materialized_output_count,
        f.non_materialized_output_count, f.evicted_sink_ops,
        f.rematerialized_boundary_outputs, f.raw_output_bytes,
        f.materialized_output_bytes, f.estimated_saved_ops,
        JsonBool(f.profitable), JsonEscape(f.profitability_reason));
  }
  absl::StrAppend(&out, unrolled_block_findings.empty() ? "]\n  },\n"
                                                        : "\n    ]\n  },\n");

  // [4] Live-operand beta=1 cuBLASLt copies.
  absl::StrAppendFormat(&out,
                        "  \"live_beta1_gemm_copies\": {\n"
                        "    \"count\": %d,\n"
                        "    \"copy_bytes\": %d,\n"
                        "    \"copy_mb\": %s,\n"
                        "    \"findings\": [",
                        live_beta1_gemm_copies, live_beta1_gemm_copy_bytes,
                        JsonDouble(live_beta1_gemm_copy_bytes / 1e6));
  for (size_t i = 0; i < beta1_alias_copy_findings.size(); ++i) {
    const Beta1AliasCopyFinding& f = beta1_alias_copy_findings[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n      {\"computation\": %s, \"gemm\": %s, \"copy\": %s, \"shape\": "
        "%s, \"aliased_operand_index\": %d, \"copy_bytes\": %d}",
        JsonEscape(f.computation_name), JsonEscape(f.gemm_name),
        JsonEscape(f.copy_name), JsonEscape(f.shape_str),
        f.aliased_operand_index, f.copy_bytes);
  }
  absl::StrAppend(&out, beta1_alias_copy_findings.empty() ? "]\n  },\n"
                                                          : "\n    ]\n  },\n");

  // [5] Loop-invariant ops inside while bodies.
  absl::StrAppendFormat(&out,
                        "  \"loop_invariant_while_ops\": {\n"
                        "    \"constant_broadcasts\": %d,\n"
                        "    \"iotas_or_trils\": %d,\n"
                        "    \"repeated_weight_casts\": %d,\n"
                        "    \"total_bytes\": %d,\n"
                        "    \"total_mb\": %s,\n"
                        "    \"findings\": [",
                        loop_invariant_constant_broadcasts,
                        loop_invariant_iotas_or_trils,
                        loop_invariant_weight_casts, loop_invariant_total_bytes,
                        JsonDouble(loop_invariant_total_bytes / 1e6));
  for (size_t i = 0; i < loop_invariant_while_findings.size(); ++i) {
    const LoopInvariantWhileOpFinding& f = loop_invariant_while_findings[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n      {\"while_op\": %s, \"body\": %s, \"instruction\": %s, "
        "\"category\": %s, \"shape\": %s, \"tensor_bytes\": %d}",
        JsonEscape(f.while_name), JsonEscape(f.body_name),
        JsonEscape(f.instruction_name), JsonEscape(f.category),
        JsonEscape(f.shape_str), f.tensor_bytes);
  }
  absl::StrAppend(&out, loop_invariant_while_findings.empty()
                            ? "]\n  },\n"
                            : "\n    ]\n  },\n");

  // [6] Hygiene.
  absl::StrAppendFormat(&out,
                        "  \"hygiene\": {\n"
                        "    \"lossless_chained_converts\": %d,\n"
                        "    \"lossless_chained_convert_bytes\": %d,\n"
                        "    \"while_unused_tuple_slots\": %d,\n"
                        "    \"while_unused_tuple_bytes\": %d,\n"
                        "    \"while_passthrough_tuple_slots\": %d,\n"
                        "    \"chained_convert_findings\": [",
                        lossless_chained_converts,
                        lossless_chained_convert_bytes,
                        while_unused_tuple_slots, while_unused_tuple_bytes,
                        while_passthrough_tuple_slots);
  for (size_t i = 0; i < chained_convert_findings.size(); ++i) {
    const LosslessChainedConvertFinding& f = chained_convert_findings[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n      {\"computation\": %s, \"instruction\": %s, \"shape\": %s, "
        "\"chain\": %s, \"intermediate_bytes\": %d}",
        JsonEscape(f.computation_name), JsonEscape(f.instruction_name),
        JsonEscape(f.shape_str), JsonEscape(f.chain_str), f.intermediate_bytes);
  }
  absl::StrAppend(&out, chained_convert_findings.empty()
                            ? "],\n    \"while_tuple_findings\": ["
                            : "\n    ],\n    \"while_tuple_findings\": [");
  for (size_t i = 0; i < while_tuple_hygiene_findings.size(); ++i) {
    const WhileTupleHygieneFinding& f = while_tuple_hygiene_findings[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n      {\"computation\": %s, \"while_op\": %s, \"tuple_size\": %d, "
        "\"unused_slots\": %d, \"passthrough_slots\": %d, "
        "\"unused_slot_bytes\": %d}",
        JsonEscape(f.computation_name), JsonEscape(f.while_name), f.tuple_size,
        f.unused_slots, f.passthrough_slots, f.unused_slot_bytes);
  }
  absl::StrAppend(&out, while_tuple_hygiene_findings.empty()
                            ? "]\n  },\n"
                            : "\n    ]\n  },\n");

  // Ordered pass recommendations.
  absl::StrAppend(&out, "  \"recommended_passes\": [");
  for (size_t i = 0; i < recommendations.size(); ++i) {
    const PassRecommendation& r = recommendations[i];
    if (i > 0) {
      absl::StrAppend(&out, ",");
    }
    absl::StrAppendFormat(
        &out,
        "\n    {\"pass_name\": %s, \"cli_flag\": %s, \"auto_applicable\": %s, "
        "\"confidence\": %s, \"impact_score\": %s, \"estimated_impact\": %s, "
        "\"rationale\": %s}",
        JsonEscape(r.pass_name), JsonEscape(r.cli_flag),
        JsonBool(r.auto_applicable),
        JsonEscape(ConfidenceToString(r.confidence)),
        JsonDouble(r.impact_score), JsonEscape(r.estimated_impact),
        JsonEscape(r.rationale));
  }
  absl::StrAppend(&out, recommendations.empty() ? "]\n}\n" : "\n  ]\n}\n");
  return out;
}

absl::StatusOr<HloGraphAnalysisReport> HloGraphAnalyzer::Analyze(
    const HloModule& module) const {
  HloGraphAnalysisReport rep;
  rep.module_name = std::string(module.name());
  rep.total_computations = module.computation_count();

  bool has_multi_while_comp = false;

  for (const HloComputation* comp : module.computations()) {
    rep.total_instructions += comp->instruction_count();
    int comp_whiles = 0;

    for (const HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      // Count while loops and analyze while body loop-invariants & tuple slots.
      if (inst->opcode() == HloOpcode::kWhile) {
        rep.while_loops++;
        comp_whiles++;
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

    if (!comp->IsFusionComputation() && comp_whiles >= 2) {
      has_multi_while_comp = true;
    }
  }

  // [1] Redundant scan tape discovery (clone only when a computation has >= 2
  // while loops so tiny helper calls can be safely inlined on the clone).
  if (has_multi_while_comp) {
    std::unique_ptr<HloModule> clone = module.Clone("analyzer_scan_clone");
    for (HloComputation* comp : clone->MakeNonfusionComputations()) {
      std::vector<HloInstruction*> whiles;
      for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
        if (inst->opcode() == HloOpcode::kWhile) {
          whiles.push_back(inst);
        }
      }
      if (whiles.size() < 2) {
        continue;
      }
      for (HloInstruction* w : whiles) {
        ABSL_RETURN_IF_ERROR(InlineTrivialHelperCallsInComp(w->while_body()));
      }
      for (size_t i = 0; i < whiles.size(); ++i) {
        for (size_t j = 0; j < whiles.size(); ++j) {
          if (i == j) {
            continue;
          }
          AnalyzeScanPair(comp, whiles[i], whiles[j], config_, &rep);
        }
      }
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

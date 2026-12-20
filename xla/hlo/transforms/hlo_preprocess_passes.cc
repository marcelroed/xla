#include "xla/hlo/transforms/hlo_preprocess_passes.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/hash/hash.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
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
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

int64_t SafeShapeBytes(const Shape& shape) {
  if (shape.IsTuple() || shape.IsToken() || shape.IsOpaque()) {
    return 0;
  }
  return ShapeUtil::ByteSizeOf(shape);
}

bool IsZeroConstant(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kConstant) return false;
  if (!ShapeUtil::IsScalar(instr->shape())) return false;
  return instr->literal().IsAll(0);
}

// Returns true if `instr` is a pure constant broadcast: either
// `broadcast(constant)` (optionally wrapped by bitcast/reshape/convert), or a
// zero-operand kLoop fusion whose body only contains constants, broadcasts,
// converts, bitcasts, reshapes, and copies.
bool IsPureConstantBroadcast(const HloInstruction* instr) {
  if (instr->opcode() == HloOpcode::kBroadcast) {
    const HloInstruction* op = instr->operand(0);
    while (op->opcode() == HloOpcode::kBitcast ||
           op->opcode() == HloOpcode::kReshape ||
           op->opcode() == HloOpcode::kConvert) {
      op = op->operand(0);
    }
    return op->opcode() == HloOpcode::kConstant;
  }
  if (instr->opcode() == HloOpcode::kFusion && instr->operand_count() == 0 &&
      instr->fusion_kind() == HloInstruction::FusionKind::kLoop) {
    const HloComputation* body = instr->fused_instructions_computation();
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

// Returns true if operand `op_idx` of `user` is mutated in-place (or enters a
// while loop tuple that mutates that slot, or is an aliased custom-call input).
bool IsInPlaceMutatingUse(const HloInstruction* user, int64_t op_idx) {
  switch (user->opcode()) {
    case HloOpcode::kScatter:
      return op_idx <
             Cast<HloScatterInstruction>(user)->scatter_operand_count();
    case HloOpcode::kDynamicUpdateSlice:
      return op_idx == 0;
    case HloOpcode::kFusion: {
      const HloComputation* body = user->fused_instructions_computation();
      if (op_idx >= body->num_parameters()) return false;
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
    case HloOpcode::kCustomCall: {
      const auto* cc = Cast<HloCustomCallInstruction>(user);
      for (const auto& pair : cc->output_to_operand_aliasing()) {
        if (pair.second.first == op_idx) return true;
      }
      return false;
    }
    case HloOpcode::kTuple: {
      // Check if this tuple feeds a kWhile whose body mutates slot `op_idx`.
      for (const HloInstruction* tu : user->users()) {
        if (tu->opcode() == HloOpcode::kWhile) {
          const HloComputation* body = tu->while_body();
          const HloInstruction* root = body->root_instruction();
          if (root->opcode() == HloOpcode::kTuple &&
              op_idx < root->operand_count()) {
            const HloInstruction* out_elem = root->operand(op_idx);
            const HloInstruction* param = body->parameter_instruction(0);
            if (!(out_elem->opcode() == HloOpcode::kGetTupleElement &&
                  out_elem->operand(0) == param &&
                  out_elem->tuple_index() == op_idx)) {
              return true;
            }
          } else {
            return true;
          }
        }
      }
      return false;
    }
    default:
      return false;
  }
}

// Clones a pure constant broadcast instruction (and its fused computation or
// scalar constant operand) into `comp`.
HloInstruction* ClonePureConstantBroadcast(HloInstruction* orig,
                                           HloComputation* comp) {
  if (orig->opcode() == HloOpcode::kBroadcast) {
    std::vector<HloInstruction*> chain;
    HloInstruction* cur = orig->mutable_operand(0);
    while (cur->opcode() == HloOpcode::kBitcast ||
           cur->opcode() == HloOpcode::kReshape ||
           cur->opcode() == HloOpcode::kConvert) {
      chain.push_back(cur);
      cur = cur->mutable_operand(0);
    }
    HloInstruction* leaf = comp->AddInstruction(cur->Clone());
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
      leaf = comp->AddInstruction(
          (*it)->CloneWithNewOperands((*it)->shape(), {leaf}));
    }
    return comp->AddInstruction(
        orig->CloneWithNewOperands(orig->shape(), {leaf}));
  }
  // Zero-operand kLoop fusion.
  HloModule* module = comp->parent();
  HloComputation* cloned_body = module->AddEmbeddedComputation(
      orig->fused_instructions_computation()->Clone());
  HloInstruction* cloned_fusion =
      comp->AddInstruction(HloInstruction::CreateFusion(
          orig->shape(), orig->fusion_kind(), /*operands=*/{}, cloned_body));
  cloned_fusion->set_metadata(orig->metadata());
  if (orig->has_backend_config()) {
    cloned_fusion->set_raw_backend_config_string(
        orig->raw_backend_config_string());
  }
  return cloned_fusion;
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

bool IsTrivialInlineableHelperCall(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kCall) return false;
  if (instr->has_frontend_attributes()) {
    const auto& attrs = instr->frontend_attributes().map();
    auto it = attrs.find("inlineable");
    if (it != attrs.end() && it->second == "false") return false;
  }
  const HloComputation* callee = instr->to_apply();
  if (callee->instruction_count() > 36) return false;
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

// Helper: checks if `instr` is a dynamic-update-slice along dim 0 with all
// other start indices equal to scalar constant 0, writing a slice of size 1
// along dim 0 into `gte(param, slot)`.
struct DusWriteInfo {
  int64_t slot = -1;
  HloInstruction* dus = nullptr;
  HloInstruction* update_val = nullptr;  // shape [1, ...]
  HloInstruction* raw_val = nullptr;     // unwrapped reshape if [1, ...] -> [...]
  HloInstruction* idx = nullptr;
};

std::optional<DusWriteInfo> MatchDim0DusWrite(HloInstruction* instr,
                                              const HloInstruction* param,
                                              int64_t expected_slot) {
  if (instr->opcode() != HloOpcode::kDynamicUpdateSlice) return std::nullopt;
  if (instr->operand_count() < 3) return std::nullopt;
  HloInstruction* base = instr->mutable_operand(0);
  if (base->opcode() != HloOpcode::kGetTupleElement ||
      base->operand(0) != param || base->tuple_index() != expected_slot) {
    return std::nullopt;
  }
  // Base must have only this DUS as user inside the loop body.
  if (base->user_count() != 1) return std::nullopt;
  HloInstruction* update = instr->mutable_operand(1);
  if (update->shape().dimensions().empty() ||
      update->shape().dimensions(0) != 1) {
    return std::nullopt;
  }
  // Check remaining dimensions match base[1..].
  if (update->shape().dimensions().size() !=
      base->shape().dimensions().size()) {
    return std::nullopt;
  }
  for (int d = 1; d < base->shape().dimensions().size(); ++d) {
    if (update->shape().dimensions(d) != base->shape().dimensions(d)) {
      return std::nullopt;
    }
  }
  // Start indices 1..rank-1 must be scalar constant 0.
  for (int i = 3; i < instr->operand_count(); ++i) {
    if (!IsZeroConstant(instr->operand(i))) return std::nullopt;
  }
  HloInstruction* raw = update;
  if ((raw->opcode() == HloOpcode::kReshape ||
       raw->opcode() == HloOpcode::kBitcast) &&
      raw->operand(0)->shape().dimensions().size() + 1 ==
          update->shape().dimensions().size()) {
    bool match = true;
    for (int d = 0; d < raw->operand(0)->shape().dimensions().size(); ++d) {
      if (raw->operand(0)->shape().dimensions(d) !=
          update->shape().dimensions(d + 1)) {
        match = false;
        break;
      }
    }
    if (match) raw = raw->mutable_operand(0);
  }
  return DusWriteInfo{expected_slot, instr, update, raw,
                      instr->mutable_operand(2)};
}

struct DsReadInfo {
  int64_t slot = -1;
  HloInstruction* ds = nullptr;
  HloInstruction* idx = nullptr;
};

std::optional<DsReadInfo> MatchDim0DsRead(HloInstruction* instr,
                                          const HloInstruction* param) {
  if (instr->opcode() != HloOpcode::kDynamicSlice) return std::nullopt;
  if (instr->operand_count() < 2) return std::nullopt;
  HloInstruction* base = instr->mutable_operand(0);
  if (base->opcode() != HloOpcode::kGetTupleElement ||
      base->operand(0) != param) {
    return std::nullopt;
  }
  const auto& slice_sizes = instr->dynamic_slice_sizes();
  if (slice_sizes.empty() || slice_sizes[0] != 1) return std::nullopt;
  for (int d = 1; d < static_cast<int>(slice_sizes.size()); ++d) {
    if (slice_sizes[d] != base->shape().dimensions(d)) return std::nullopt;
  }
  for (int i = 2; i < instr->operand_count(); ++i) {
    if (!IsZeroConstant(instr->operand(i))) return std::nullopt;
  }
  return DsReadInfo{base->tuple_index(), instr, instr->mutable_operand(1)};
}

// Rebuilds a while instruction with `drop_indices` removed from its tuple and
// `append_passthroughs` appended as loop-invariant passthroughs.
absl::Status RebuildWhileTuple(
    HloInstruction* while_op,
    const absl::flat_hash_set<int64_t>& drop_indices,
    const std::vector<HloInstruction*>& append_passthroughs) {
  if (drop_indices.empty() && append_passthroughs.empty()) {
    return absl::OkStatus();
  }
  HloComputation* parent = while_op->parent();
  HloInstruction* old_init = while_op->mutable_operand(0);
  HloComputation* body = while_op->while_body();
  HloComputation* cond = while_op->while_condition();
  HloInstruction* body_param = body->parameter_instruction(0);
  HloInstruction* cond_param = cond->parameter_instruction(0);
  HloInstruction* body_root = body->root_instruction();

  int64_t old_n = while_op->shape().tuple_shapes().size();
  std::vector<int64_t> old_to_new(old_n, -1);
  std::vector<Shape> new_shapes;
  std::vector<HloInstruction*> new_init_ops;
  std::vector<HloInstruction*> new_body_root_ops;

  for (int64_t i = 0; i < old_n; ++i) {
    if (drop_indices.contains(i)) continue;
    old_to_new[i] = static_cast<int64_t>(new_shapes.size());
    new_shapes.push_back(while_op->shape().tuple_shapes(i));
    new_init_ops.push_back(old_init->mutable_operand(i));
    new_body_root_ops.push_back(body_root->mutable_operand(i));
  }

  Shape new_tuple_shape = ShapeUtil::MakeTupleShape(new_shapes);
  for (HloInstruction* extra : append_passthroughs) {
    new_shapes.push_back(extra->shape());
    new_init_ops.push_back(extra);
  }
  new_tuple_shape = ShapeUtil::MakeTupleShape(new_shapes);

  // Update body_param and cond_param shapes and remap all GTE indices.
  auto remap_param_gtes = [&](HloComputation* comp, HloInstruction* p) {
    *p->mutable_shape() = new_tuple_shape;
    std::vector<HloInstruction*> dead_gtes;
    for (HloInstruction* u : p->users()) {
      if (u->opcode() == HloOpcode::kGetTupleElement) {
        int64_t idx = u->tuple_index();
        if (drop_indices.contains(idx)) {
          dead_gtes.push_back(u);
        } else {
          u->set_tuple_index(old_to_new[idx]);
        }
      }
    }
    return dead_gtes;
  };

  std::vector<HloInstruction*> dead_body_gtes =
      remap_param_gtes(body, body_param);
  std::vector<HloInstruction*> dead_cond_gtes =
      remap_param_gtes(cond, cond_param);

  // For appended passthroughs, add GTEs in body and feed them into body root.
  int64_t base_append_idx =
      static_cast<int64_t>(new_shapes.size() - append_passthroughs.size());
  for (size_t k = 0; k < append_passthroughs.size(); ++k) {
    int64_t slot = base_append_idx + static_cast<int64_t>(k);
    HloInstruction* gte =
        body->AddInstruction(HloInstruction::CreateGetTupleElement(
            append_passthroughs[k]->shape(), body_param, slot));
    new_body_root_ops.push_back(gte);
  }

  // Create new body root tuple.
  HloInstruction* new_body_root =
      body->AddInstruction(HloInstruction::CreateTuple(new_body_root_ops));
  body->set_root_instruction(new_body_root, /*accept_different_shape=*/true);
  if (body_root->user_count() == 0) {
    TF_RETURN_IF_ERROR(body->RemoveInstruction(body_root));
  }
  for (HloInstruction* g : dead_body_gtes) {
    if (g->user_count() == 0) {
      TF_RETURN_IF_ERROR(body->RemoveInstruction(g));
    }
  }
  for (HloInstruction* g : dead_cond_gtes) {
    if (g->user_count() == 0) {
      TF_RETURN_IF_ERROR(cond->RemoveInstruction(g));
    }
  }

  // Build new init tuple and replace while instruction in parent.
  HloInstruction* new_init =
      parent->AddInstruction(HloInstruction::CreateTuple(new_init_ops));
  HloInstruction* new_while = parent->AddInstruction(
      HloInstruction::CreateWhile(new_tuple_shape, cond, body, new_init));
  new_while->set_metadata(while_op->metadata());
  if (while_op->has_backend_config()) {
    new_while->set_raw_backend_config_string(
        while_op->raw_backend_config_string());
  }

  // Remap all GTEs on while_op in parent.
  std::vector<HloInstruction*> while_users(while_op->users().begin(),
                                           while_op->users().end());
  for (HloInstruction* u : while_users) {
    if (u->opcode() == HloOpcode::kGetTupleElement) {
      int64_t idx = u->tuple_index();
      if (drop_indices.contains(idx)) {
        // Must have no users remaining.
        if (u->user_count() == 0) {
          TF_RETURN_IF_ERROR(parent->RemoveInstruction(u));
        }
      } else {
        u->set_tuple_index(old_to_new[idx]);
        TF_RETURN_IF_ERROR(u->ReplaceOperandWithDifferentShape(0, new_while));
      }
    }
  }
  if (while_op->user_count() == 0) {
    TF_RETURN_IF_ERROR(parent->RemoveInstructionAndUnusedOperands(while_op));
  }
  return absl::OkStatus();
}

// Checks if `slot` is completely unused in `comp` (only GTEs with 0 users or no
// GTEs at all).
bool IsTupleSlotUnusedInComp(const HloComputation* comp, int64_t slot) {
  const HloInstruction* p = comp->parameter_instruction(0);
  for (const HloInstruction* u : p->users()) {
    if (u->opcode() == HloOpcode::kGetTupleElement &&
        u->tuple_index() == slot && u->user_count() > 0) {
      return false;
    }
    if (u->opcode() != HloOpcode::kGetTupleElement) return false;
  }
  return true;
}

// Checks if `slot` is loop-invariant passthrough in `while_op`'s body.
bool IsWhilePassthroughSlot(const HloInstruction* while_op, int64_t slot) {
  const HloComputation* body = while_op->while_body();
  const HloInstruction* root = body->root_instruction();
  if (root->opcode() != HloOpcode::kTuple || slot >= root->operand_count()) {
    return false;
  }
  const HloInstruction* elem = root->operand(slot);
  return elem->opcode() == HloOpcode::kGetTupleElement &&
         elem->operand(0) == body->parameter_instruction(0) &&
         elem->tuple_index() == slot;
}

// Discovers all redundant tape channels for a single (W_fwd, W_bwd) pair.
struct TapeChannel {
  int64_t fwd_slot = -1;
  int64_t bwd_slot = -1;
  int64_t tape_bytes = 0;
  DusWriteInfo dus;
  std::vector<DsReadInfo> bwd_ds_reads;
};

struct ScanPairAnalysis {
  HloInstruction* w_fwd = nullptr;
  HloInstruction* w_bwd = nullptr;
  HloInstruction* fwd_idx = nullptr;
  HloInstruction* bwd_idx = nullptr;
  std::vector<TapeChannel> channels;
  // Map from parent loop-invariant tensor X -> fwd_slot where X is sliced by
  // DS(gte(fwd_param, fwd_slot), fwd_idx, 0, ...)
  absl::flat_hash_map<const HloInstruction*, HloInstruction*>
      fwd_ds_to_parent_tensor;
  // Indices into `channels` that are redundant and can be recomputed.
  std::vector<int> redundant_channel_indices;
  // Map from raw_val (in w_fwd body) -> channel index in `channels` (for kept
  // channels).
  absl::flat_hash_map<const HloInstruction*, int> kept_raw_val_to_channel;
};

bool CanRematFromKept(
    const HloInstruction* root_val,
    const absl::flat_hash_map<const HloInstruction*, int>& kept_raw_vals,
    const absl::flat_hash_map<const HloInstruction*, HloInstruction*>&
        fwd_ds_to_parent,
    int max_ops, std::vector<const HloInstruction*>* topo_out) {
  absl::flat_hash_set<const HloInstruction*> visited;
  std::vector<const HloInstruction*> order;
  bool ok = true;

  std::function<void(const HloInstruction*)> dfs =
      [&](const HloInstruction* u) {
        if (!ok || visited.contains(u)) return;
        visited.insert(u);

        // Leaf case 1: another kept tape channel's raw value (not root_val
        // itself unless it's a duplicate channel mapped to a different index).
        if (u != root_val && kept_raw_vals.contains(u)) {
          return;
        }
        // Leaf case 2: DS of a loop-invariant stacked input tensor X.
        if (fwd_ds_to_parent.contains(u)) {
          return;
        }
        // Check if reshape/bitcast wrapping a DS of a loop-invariant stacked
        // input tensor X.
        if ((u->opcode() == HloOpcode::kReshape ||
             u->opcode() == HloOpcode::kBitcast) &&
            fwd_ds_to_parent.contains(u->operand(0))) {
          order.push_back(u);
          return;
        }

        if (!IsCheapRematOpcode(u->opcode())) {
          ok = false;
          return;
        }
        for (const HloInstruction* op : u->operands()) {
          dfs(op);
          if (!ok) return;
        }
        order.push_back(u);
        if (static_cast<int>(order.size()) > max_ops) {
          ok = false;
          return;
        }
      };

  // Special check: if root_val itself is an exact duplicate of a kept raw_val
  // (two tape slots saving the exact same HloInstruction), 0 ops needed!
  if (kept_raw_vals.contains(root_val)) {
    if (topo_out) topo_out->clear();
    return true;
  }

  dfs(root_val);
  if (ok && topo_out) {
    *topo_out = std::move(order);
  }
  return ok;
}

std::optional<ScanPairAnalysis> AnalyzeScanPair(HloInstruction* w_fwd,
                                                HloInstruction* w_bwd,
                                                int64_t min_tape_bytes,
                                                int max_remat_ops) {
  if (w_fwd->operand(0)->opcode() != HloOpcode::kTuple ||
      w_bwd->operand(0)->opcode() != HloOpcode::kTuple) {
    return std::nullopt;
  }
  HloComputation* fwd_body = w_fwd->while_body();
  HloComputation* bwd_body = w_bwd->while_body();
  HloComputation* fwd_cond = w_fwd->while_condition();
  HloComputation* bwd_cond = w_bwd->while_condition();
  if (fwd_body->root_instruction()->opcode() != HloOpcode::kTuple ||
      bwd_body->root_instruction()->opcode() != HloOpcode::kTuple) {
    return std::nullopt;
  }
  // Ensure w_fwd and w_bwd are only used via GTEs.
  for (const HloInstruction* u : w_fwd->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) return std::nullopt;
  }
  for (const HloInstruction* u : w_bwd->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) return std::nullopt;
  }

  // Map fwd_slot -> bwd_slot for slots whose sole output use is bwd init tuple.
  HloInstruction* bwd_init = w_bwd->mutable_operand(0);
  absl::flat_hash_map<int64_t, int64_t> fwd_to_bwd_slot;
  absl::flat_hash_map<int64_t, int> fwd_slot_gte_count;
  for (HloInstruction* u : w_fwd->users()) {
    fwd_slot_gte_count[u->tuple_index()]++;
  }
  for (HloInstruction* u : w_fwd->users()) {
    int64_t fslot = u->tuple_index();
    if (fwd_slot_gte_count[fslot] != 1) continue;
    if (u->user_count() != 1 || u->users()[0] != bwd_init) continue;
    // Find the unique index in bwd_init where u appears.
    int64_t bslot = -1;
    int count_in_init = 0;
    for (int64_t j = 0; j < bwd_init->operand_count(); ++j) {
      if (bwd_init->operand(j) == u) {
        bslot = j;
        count_in_init++;
      }
    }
    if (count_in_init != 1 || bslot < 0) continue;
    if (!IsWhilePassthroughSlot(w_bwd, bslot)) continue;
    if (!IsTupleSlotUnusedInComp(fwd_cond, fslot) ||
        !IsTupleSlotUnusedInComp(bwd_cond, bslot)) {
      continue;
    }
    fwd_to_bwd_slot[fslot] = bslot;
  }
  if (fwd_to_bwd_slot.empty()) return std::nullopt;

  // Verify w_fwd DUS writes and w_bwd DS reads for mapped slots.
  HloInstruction* fwd_param = fwd_body->parameter_instruction(0);
  HloInstruction* bwd_param = bwd_body->parameter_instruction(0);
  HloInstruction* fwd_root = fwd_body->root_instruction();
  HloInstruction* fwd_init = w_fwd->mutable_operand(0);

  // Collect all DS reads in bwd_body grouped by bwd_slot.
  absl::flat_hash_map<int64_t, std::vector<DsReadInfo>> bwd_reads_by_slot;
  absl::flat_hash_set<int64_t> bwd_slot_has_non_ds_use;
  for (HloInstruction* u : bwd_param->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) return std::nullopt;
    int64_t bslot = u->tuple_index();
    for (HloInstruction* gte_use : u->users()) {
      if (gte_use == bwd_body->root_instruction()) continue;
      auto ds = MatchDim0DsRead(gte_use, bwd_param);
      if (ds.has_value()) {
        bwd_reads_by_slot[bslot].push_back(*ds);
      } else {
        bwd_slot_has_non_ds_use.insert(bslot);
      }
    }
  }

  // Ensure bwd_slot isn't live-out of w_bwd either!
  absl::flat_hash_set<int64_t> bwd_live_out_slots;
  for (const HloInstruction* u : w_bwd->users()) {
    if (u->user_count() > 0) bwd_live_out_slots.insert(u->tuple_index());
  }

  ScanPairAnalysis res;
  res.w_fwd = w_fwd;
  res.w_bwd = w_bwd;

  HloInstruction* common_fwd_idx = nullptr;
  HloInstruction* common_bwd_idx = nullptr;

  for (const auto& [fslot, bslot] : fwd_to_bwd_slot) {
    if (bwd_live_out_slots.contains(bslot)) continue;
    if (bwd_slot_has_non_ds_use.contains(bslot)) continue;
    auto it_reads = bwd_reads_by_slot.find(bslot);
    if (it_reads == bwd_reads_by_slot.end() || it_reads->second.empty()) {
      continue;
    }
    // Check fwd_init[fslot] is a constant broadcast (or constant) so initial
    // contents are never meaningful pre-existing data.
    if (!IsPureConstantBroadcast(fwd_init->operand(fslot)) &&
        fwd_init->operand(fslot)->opcode() != HloOpcode::kConstant) {
      continue;
    }
    auto dus =
        MatchDim0DusWrite(fwd_root->mutable_operand(fslot), fwd_param, fslot);
    if (!dus.has_value()) continue;

    // All correlated tape channels must use the SAME fwd_idx and SAME bwd_idx!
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
    if (!bwd_idx_ok) continue;

    TapeChannel ch;
    ch.fwd_slot = fslot;
    ch.bwd_slot = bslot;
    ch.tape_bytes = SafeShapeBytes(fwd_init->operand(fslot)->shape());
    ch.dus = *dus;
    ch.bwd_ds_reads = it_reads->second;
    res.channels.push_back(std::move(ch));
  }

  if (res.channels.empty() || common_fwd_idx == nullptr ||
      common_bwd_idx == nullptr) {
    return std::nullopt;
  }
  res.fwd_idx = common_fwd_idx;
  res.bwd_idx = common_bwd_idx;

  // Sort channels by fwd_slot for deterministic behavior.
  std::sort(res.channels.begin(), res.channels.end(),
            [](const TapeChannel& a, const TapeChannel& b) {
              return a.fwd_slot < b.fwd_slot;
            });

  // Discover loop-invariant stacked inputs sliced by common_fwd_idx in
  // fwd_body (e.g., stacked layer weights like params[g1]).
  for (HloInstruction* inst : fwd_body->instructions()) {
    auto ds = MatchDim0DsRead(inst, fwd_param);
    if (!ds.has_value() || ds->idx != common_fwd_idx) continue;
    if (!IsWhilePassthroughSlot(w_fwd, ds->slot)) continue;
    HloInstruction* parent_tensor = fwd_init->mutable_operand(ds->slot);
    res.fwd_ds_to_parent_tensor[inst] = parent_tensor;
  }

  // Two-phase selection:
  // Start with ALL channels in `kept`, then iteratively try dropping channels
  // (largest first, or derived-most first) if they can be cheaply recomputed
  // from the REMAINING kept channels + loop-invariant stacked inputs +
  // constants!
  std::vector<bool> is_kept(res.channels.size(), true);
  // Build map from raw_val -> kept channel index (preferring smallest index if
  // duplicates exist).
  auto rebuild_kept_map = [&]() {
    absl::flat_hash_map<const HloInstruction*, int> m;
    for (int i = 0; i < static_cast<int>(res.channels.size()); ++i) {
      if (is_kept[i]) {
        m.try_emplace(res.channels[i].dus.raw_val, i);
      }
    }
    return m;
  };

  // Check each channel in reverse-topological / largest-first order.
  // First compute post-order index of each instruction in fwd_body so we try
  // dropping downstream (derived) channels before upstream (base) channels!
  absl::flat_hash_map<const HloInstruction*, int> po_idx;
  int idx_counter = 0;
  for (const HloInstruction* inst : fwd_body->MakeInstructionPostOrder()) {
    po_idx[inst] = idx_counter++;
  }
  std::vector<int> cand_order(res.channels.size());
  for (int i = 0; i < static_cast<int>(res.channels.size()); ++i) {
    cand_order[i] = i;
  }
  std::sort(cand_order.begin(), cand_order.end(), [&](int a, int b) {
    int pa = po_idx[res.channels[a].dus.raw_val];
    int pb = po_idx[res.channels[b].dus.raw_val];
    if (pa != pb) return pa > pb;  // downstream / derived first!
    return res.channels[a].tape_bytes > res.channels[b].tape_bytes;
  });

  // Greedily drop any channel `c` such that:
  // 1. `c` itself is cheaply recomputable from remaining kept channels, AND
  // 2. every ALREADY-DROPPED channel still remains cheaply recomputable from
  //    remaining kept channels!
  std::vector<int> dropped;
  for (int c : cand_order) {
    const TapeChannel& ch = res.channels[c];
    // Allow dropping even small constant/broadcast-of-param tapes, or any tape
    // >= min_tape_bytes.
    is_kept[c] = false;
    auto kept_map = rebuild_kept_map();

    std::vector<const HloInstruction*> topo;
    bool ok = CanRematFromKept(ch.dus.raw_val, kept_map,
                               res.fwd_ds_to_parent_tensor, max_remat_ops,
                               &topo);
    // Skip tiny non-trivial tapes (< min_tape_bytes) unless trivial (<= 4 ops)
    // or pure constant.
    if (ok && ch.tape_bytes < min_tape_bytes && topo.size() > 4) {
      ok = false;
    }
    if (ok) {
      // Also verify all previously dropped channels still remat cleanly!
      for (int prev_d : dropped) {
        if (!CanRematFromKept(res.channels[prev_d].dus.raw_val, kept_map,
                              res.fwd_ds_to_parent_tensor, max_remat_ops,
                              nullptr)) {
          ok = false;
          break;
        }
      }
    }
    if (ok) {
      dropped.push_back(c);
    } else {
      is_kept[c] = true;
    }
  }

  if (dropped.empty()) return std::nullopt;
  res.redundant_channel_indices = std::move(dropped);
  res.kept_raw_val_to_channel = rebuild_kept_map();
  return res;
}

// Helper to inline tiny non-remat helper kCalls in a computation (e.g.
// dynamic_update_index_in_dim, dynamic_index_in_dim, silu, _where, tril) and
// fold any trivial GTE(Tuple(...)) left behind by multi-output helper calls.
absl::StatusOr<bool> InlineTrivialHelperCallsInComp(HloComputation* comp) {
  bool changed = false;
  bool iter_changed = true;
  while (iter_changed) {
    iter_changed = false;
    std::vector<HloInstruction*> to_inline;
    for (HloInstruction* inst : comp->instructions()) {
      if (IsTrivialInlineableHelperCall(inst)) {
        to_inline.push_back(inst);
      }
    }
    for (HloInstruction* call : to_inline) {
      TF_RETURN_IF_ERROR(CallInliner::Inline(call).status());
      iter_changed = true;
      changed = true;
    }
    // Fold GTE(Tuple(...)) so multi-output helpers like silu/_where expose
    // their underlying elementwise ops cleanly.
    std::vector<HloInstruction*> gtes;
    for (HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() == HloOpcode::kGetTupleElement &&
          inst->operand(0)->opcode() == HloOpcode::kTuple) {
        gtes.push_back(inst);
      }
    }
    for (HloInstruction* gte : gtes) {
      HloInstruction* elem = gte->mutable_operand(0)->mutable_operand(
          gte->tuple_index());
      TF_RETURN_IF_ERROR(gte->ReplaceAllUsesWith(elem));
      TF_RETURN_IF_ERROR(comp->RemoveInstruction(gte));
      iter_changed = true;
      changed = true;
    }
  }
  return changed;
}

// Lightweight structural hash for UnrolledSubgraphOutlinerPass.
uint64_t InstructionOpSignature(const HloInstruction* inst) {
  uint64_t h = absl::HashOf(inst->opcode(), inst->shape().ToString(false),
                            inst->operand_count());
  switch (inst->opcode()) {
    case HloOpcode::kBroadcast:
      h = absl::HashOf(h, inst->dimensions());
      break;
    case HloOpcode::kTranspose:
      h = absl::HashOf(h, inst->dimensions());
      break;
    case HloOpcode::kDot: {
      const auto& ddn = inst->dot_dimension_numbers();
      for (int64_t d : ddn.lhs_contracting_dimensions()) h = absl::HashOf(h, d);
      for (int64_t d : ddn.rhs_contracting_dimensions()) h = absl::HashOf(h, d);
      for (int64_t d : ddn.lhs_batch_dimensions()) h = absl::HashOf(h, d);
      for (int64_t d : ddn.rhs_batch_dimensions()) h = absl::HashOf(h, d);
      break;
    }
    case HloOpcode::kReduce:
      h = absl::HashOf(h, inst->dimensions());
      if (inst->to_apply() != nullptr &&
          inst->to_apply()->root_instruction() != nullptr) {
        h = absl::HashOf(h, inst->to_apply()->root_instruction()->opcode());
      }
      break;
    case HloOpcode::kCompare:
      h = absl::HashOf(h, inst->comparison_direction());
      break;
    case HloOpcode::kIota:
      h = absl::HashOf(h, Cast<HloIotaInstruction>(inst)->iota_dimension());
      break;
    case HloOpcode::kSlice:
      h = absl::HashOf(h, inst->slice_starts(), inst->slice_limits(),
                       inst->slice_strides());
      break;
    case HloOpcode::kConstant:
      if (ShapeUtil::IsScalar(inst->shape())) {
        h = absl::HashOf(h, inst->literal().ToStringWithoutShape());
      }
      break;
    case HloOpcode::kCall:
      h = absl::HashOf(h, inst->to_apply()->instruction_count());
      break;
    default:
      break;
  }
  return h;
}

bool InstructionsStructurallyCompatible(const HloInstruction* a,
                                        const HloInstruction* b) {
  if (a->opcode() != b->opcode()) return false;
  if (!ShapeUtil::Equal(a->shape(), b->shape())) return false;
  if (a->operand_count() != b->operand_count()) return false;
  if (a->opcode() == HloOpcode::kParameter ||
      a->opcode() == HloOpcode::kWhile ||
      a->opcode() == HloOpcode::kConditional ||
      a->opcode() == HloOpcode::kInfeed ||
      a->opcode() == HloOpcode::kOutfeed ||
      a->opcode() == HloOpcode::kSend || a->opcode() == HloOpcode::kRecv ||
      a->opcode() == HloOpcode::kTuple ||
      a->opcode() == HloOpcode::kGetTupleElement) {
    // Allow kGetTupleElement only if same tuple_index and not from entry param.
    if (a->opcode() == HloOpcode::kGetTupleElement &&
        a->tuple_index() == b->tuple_index() &&
        a->operand(0)->opcode() != HloOpcode::kParameter &&
        b->operand(0)->opcode() != HloOpcode::kParameter) {
      return true;
    }
    return false;
  }
  if (a->HasSideEffect() || b->HasSideEffect()) return false;
  if (a->opcode() == HloOpcode::kCall) {
    // Only merge calls to the exact same callee (and never re-outline already
    // outlined blocks into trivial wrapper calls).
    if (a->to_apply() != b->to_apply()) return false;
    if (absl::StartsWith(a->to_apply()->name(), "outlined_block_")) {
      return false;
    }
  }
  if (a->opcode() == HloOpcode::kReduce) {
    if (a->dimensions() != b->dimensions()) return false;
    if (a->to_apply()->instruction_count() !=
        b->to_apply()->instruction_count()) {
      return false;
    }
    if (a->to_apply()->root_instruction()->opcode() !=
        b->to_apply()->root_instruction()->opcode()) {
      return false;
    }
  }
  if (a->opcode() == HloOpcode::kConstant) {
    return a->literal() == b->literal();
  }
  return InstructionOpSignature(a) == InstructionOpSignature(b);
}

// Checks if the set of instructions `S` is convex (no directed path leaves `S`
// and re-enters `S`).
bool IsConvexSubgraph(const absl::flat_hash_set<const HloInstruction*>& s,
                      const absl::flat_hash_map<const HloInstruction*, int>&
                          topo_pos) {
  int min_pos = INT32_MAX;
  int max_pos = -1;
  for (const HloInstruction* u : s) {
    int p = topo_pos.at(u);
    min_pos = std::min(min_pos, p);
    max_pos = std::max(max_pos, p);
  }
  // BFS forward from external users of `s` bounded by max_pos.
  absl::flat_hash_set<const HloInstruction*> visited;
  std::queue<const HloInstruction*> q;
  for (const HloInstruction* u : s) {
    for (const HloInstruction* usr : u->users()) {
      if (s.contains(usr)) continue;
      if (topo_pos.at(usr) <= max_pos && visited.insert(usr).second) {
        q.push(usr);
      }
    }
  }
  while (!q.empty()) {
    const HloInstruction* cur = q.front();
    q.pop();
    for (const HloInstruction* usr : cur->users()) {
      if (s.contains(usr)) return false;  // Re-entered S -> non-convex!
      if (topo_pos.at(usr) <= max_pos && visited.insert(usr).second) {
        q.push(usr);
      }
    }
  }
  return true;
}

}  // namespace

std::string HloDiagnosticReport::ToString() const {
  std::string s;
  absl::StrAppendFormat(
      &s,
      "=== HLO Diagnostic Report ===\n"
      "Computations: %d | Instructions: %d | While loops: %d\n",
      total_computations, total_instructions, while_loops);
  absl::StrAppendFormat(
      &s,
      "[1] Redundant Scan Tapes        : %d channels, %.2f MB VRAM (~%.2f MB HBM/step)\n",
      redundant_scan_tapes, redundant_scan_tape_bytes / 1e6,
      3.0 * redundant_scan_tape_bytes / 1e6);
  for (const auto& d : scan_tape_details) {
    absl::StrAppend(&s, "      - ", d, "\n");
  }
  absl::StrAppendFormat(
      &s,
      "[2] Shared Broadcast Mutators   : %d sites, %.2f MB redundant copy traffic\n",
      shared_broadcast_mutator_sites, shared_broadcast_copy_bytes / 1e6);
  for (const auto& d : broadcast_aliasing_details) {
    absl::StrAppend(&s, "      - ", d, "\n");
  }
  absl::StrAppendFormat(
      &s,
      "[3] Repeated Unrolled Blocks    : %d groups (%d instances, ~%d duplicate ops)\n",
      unrolled_block_groups, unrolled_total_instances,
      unrolled_saved_instructions);
  for (const auto& d : unrolled_block_details) {
    absl::StrAppend(&s, "      - ", d, "\n");
  }
  absl::StrAppendFormat(
      &s,
      "[4] Live-Operand beta=1 Copies  : %d copies, %.2f MB\n",
      live_beta1_gemm_copies, live_beta1_gemm_copy_bytes / 1e6);
  absl::StrAppendFormat(
      &s,
      "[5] Pre-Opt Hygiene             : %d lossless chained converts, %d loop-invariant broadcasts/iotas\n",
      lossless_chained_converts, loop_invariant_broadcasts_or_iotas);
  return s;
}

HloDiagnosticReport AnalyzeHloModule(const HloModule& module) {
  HloDiagnosticReport rep;
  rep.total_computations = module.computation_count();
  for (const HloComputation* comp : module.computations()) {
    rep.total_instructions += comp->instruction_count();
    for (const HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() == HloOpcode::kWhile) {
        rep.while_loops++;
      }
      // Check shared pure constant broadcasts feeding mutators.
      if (IsPureConstantBroadcast(inst)) {
        int64_t bytes = SafeShapeBytes(inst->shape());
        if (bytes >= 64 * 1024) {
          int total_uses = 0;
          int mut_uses = 0;
          for (const HloInstruction* u : inst->users()) {
            for (int64_t i = 0; i < u->operand_count(); ++i) {
              if (u->operand(i) == inst) {
                total_uses++;
                if (IsInPlaceMutatingUse(u, i)) mut_uses++;
              }
            }
          }
          if (total_uses >= 2 && mut_uses >= 1) {
            int extra = std::max(mut_uses - (total_uses == mut_uses ? 1 : 0), 1);
            rep.shared_broadcast_mutator_sites += extra;
            rep.shared_broadcast_copy_bytes += bytes * extra;
            if (rep.broadcast_aliasing_details.size() < 10) {
              rep.broadcast_aliasing_details.push_back(absl::StrFormat(
                  "%s (%s, %.2f MB) shared across %d uses (%d mutators) in %s",
                  inst->name(), inst->shape().ToString(false), bytes / 1e6,
                  total_uses, mut_uses, comp->name()));
            }
          }
        }
      }
      // Check live-operand beta=1 cuBLASLt copies (for post-opt HLO).
      if (inst->opcode() == HloOpcode::kCustomCall &&
          inst->custom_call_target() == "__cublas$lt$matmul") {
        const auto* cc = Cast<HloCustomCallInstruction>(inst);
        if (!cc->output_to_operand_aliasing().empty()) {
          for (const auto& pair : cc->output_to_operand_aliasing()) {
            int64_t op_i = pair.second.first;
            if (op_i < inst->operand_count() &&
                inst->operand(op_i)->opcode() == HloOpcode::kCopy) {
              rep.live_beta1_gemm_copies++;
              rep.live_beta1_gemm_copy_bytes +=
                  SafeShapeBytes(inst->operand(op_i)->shape());
            }
          }
        }
      }
      // Check lossless chained converts: bf16 -> f32 -> bf16, f16 -> f32 -> f16
      if (inst->opcode() == HloOpcode::kConvert &&
          inst->operand(0)->opcode() == HloOpcode::kConvert) {
        PrimitiveType dst = inst->shape().element_type();
        PrimitiveType mid = inst->operand(0)->shape().element_type();
        PrimitiveType src = inst->operand(0)->operand(0)->shape().element_type();
        if (src == dst &&
            ((src == BF16 && mid == F32) || (src == F16 && mid == F32))) {
          rep.lossless_chained_converts++;
        }
      }
    }
  }

  // Clone module lightly to run read-only scan-tape discovery (inlining tiny
  // helper calls on the clone only!).
  std::unique_ptr<HloModule> clone = module.Clone("analyze_clone");
  for (HloComputation* comp : clone->MakeNonfusionComputations()) {
    std::vector<HloInstruction*> whiles;
    for (HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() == HloOpcode::kWhile) whiles.push_back(inst);
    }
    if (whiles.size() < 2) continue;
    for (HloInstruction* w : whiles) {
      (void)InlineTrivialHelperCallsInComp(w->while_body());
    }
    for (size_t i = 0; i < whiles.size(); ++i) {
      for (size_t j = 0; j < whiles.size(); ++j) {
        if (i == j) continue;
        auto analysis = AnalyzeScanPair(whiles[i], whiles[j], 64 * 1024, 24);
        if (!analysis.has_value()) continue;
        for (int idx : analysis->redundant_channel_indices) {
          const TapeChannel& ch = analysis->channels[idx];
          rep.redundant_scan_tapes++;
          rep.redundant_scan_tape_bytes += ch.tape_bytes;
          if (rep.scan_tape_details.size() < 15) {
            rep.scan_tape_details.push_back(absl::StrFormat(
                "%s[%d] -> %s[%d]: %s (%.2f MB) from %s",
                whiles[i]->name(), ch.fwd_slot, whiles[j]->name(), ch.bwd_slot,
                ch.dus.dus->shape().ToString(false), ch.tape_bytes / 1e6,
                ch.dus.raw_val->name()));
          }
        }
      }
    }
  }

  // Detect repeated isomorphic compute anchors in ENTRY.
  const HloComputation* entry = module.entry_computation();
  if (entry != nullptr && entry->instruction_count() >= 200) {
    absl::flat_hash_map<uint64_t, std::vector<const HloInstruction*>> buckets;
    for (const HloInstruction* inst : entry->instructions()) {
      if (inst->opcode() == HloOpcode::kDot ||
          inst->opcode() == HloOpcode::kConvolution) {
        // Depth-2 signature.
        uint64_t h = InstructionOpSignature(inst);
        for (const HloInstruction* op : inst->operands()) {
          h = absl::HashOf(h, InstructionOpSignature(op));
        }
        buckets[h].push_back(inst);
      }
    }
    int max_mult = 0;
    int total_repeated_dots = 0;
    for (const auto& [h, vec] : buckets) {
      if (vec.size() >= 3) {
        max_mult = std::max<int>(max_mult, vec.size());
        total_repeated_dots += static_cast<int>(vec.size());
      }
    }
    if (max_mult >= 3 && total_repeated_dots >= 12) {
      rep.unrolled_block_groups = 1;
      rep.unrolled_total_instances = max_mult;
      rep.unrolled_saved_instructions =
          entry->instruction_count() * (max_mult - 1) / max_mult;
      rep.unrolled_block_details.push_back(absl::StrFormat(
          "ENTRY has %d repeated compute anchors across %d isomorphic layers",
          total_repeated_dots, max_mult));
    }
  }
  return rep;
}

// ============================================================================
// Pass 1: ScanTapeRematPass
// ============================================================================

absl::StatusOr<bool> ScanTapeRematPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  std::vector<HloComputation*> comps =
      module->MakeNonfusionComputations(execution_threads);
  for (HloComputation* comp : comps) {
    std::vector<HloInstruction*> whiles;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kWhile) {
        whiles.push_back(inst);
      }
    }
    if (whiles.size() < 2) continue;

    // Look for candidate (w_fwd, w_bwd) pairs where at least one GTE of w_fwd
    // flows into w_bwd's init tuple.
    for (size_t i = 0; i < whiles.size(); ++i) {
      HloInstruction* w_fwd = whiles[i];
      if (w_fwd == nullptr) continue;
      for (size_t j = i + 1; j < whiles.size(); ++j) {
        HloInstruction* w_bwd = whiles[j];
        if (w_bwd == nullptr) continue;
        if (w_bwd->operand(0)->opcode() != HloOpcode::kTuple) continue;

        bool connected = false;
        for (const HloInstruction* u : w_fwd->users()) {
          if (u->opcode() == HloOpcode::kGetTupleElement &&
              u->user_count() == 1 && u->users()[0] == w_bwd->operand(0)) {
            connected = true;
            break;
          }
        }
        if (!connected) continue;

        // Inline tiny helper calls in both bodies so DUS/DS/silu/tril/_where
        // are directly visible.
        TF_RETURN_IF_ERROR(
            InlineTrivialHelperCallsInComp(w_fwd->while_body()).status());
        TF_RETURN_IF_ERROR(
            InlineTrivialHelperCallsInComp(w_bwd->while_body()).status());

        auto analysis =
            AnalyzeScanPair(w_fwd, w_bwd, min_tape_bytes_, max_remat_ops_);
        if (!analysis.has_value()) continue;

        int64_t saved_bytes = 0;
        for (int idx : analysis->redundant_channel_indices) {
          saved_bytes += analysis->channels[idx].tape_bytes;
        }
        VLOG(1) << "ScanTapeRematPass: eliminating "
                << analysis->redundant_channel_indices.size()
                << " redundant scan tapes (" << (saved_bytes / 1e6)
                << " MB) between " << w_fwd->name() << " and " << w_bwd->name()
                << " in " << comp->name();

        HloComputation* bwd_body = w_bwd->while_body();
        HloInstruction* bwd_param = bwd_body->parameter_instruction(0);
        HloInstruction* bwd_init = w_bwd->mutable_operand(0);

        // Map parent_tensor -> existing passthrough slot in w_bwd (or schedule
        // to append).
        absl::flat_hash_map<const HloInstruction*, int64_t> parent_to_bwd_slot;
        for (int64_t s = 0; s < bwd_init->operand_count(); ++s) {
          if (IsWhilePassthroughSlot(w_bwd, s)) {
            parent_to_bwd_slot.try_emplace(bwd_init->operand(s), s);
          }
        }

        // First collect all required stacked parent tensors across all
        // eliminated channels so we can append any missing ones to w_bwd.
        std::vector<HloInstruction*> to_append_bwd;
        absl::flat_hash_map<const HloInstruction*, int64_t>
            missing_parent_to_future_slot;
        int64_t next_bwd_slot = bwd_init->operand_count();

        auto ensure_parent_in_bwd = [&](HloInstruction* parent_tensor) -> int64_t {
          if (auto it = parent_to_bwd_slot.find(parent_tensor);
              it != parent_to_bwd_slot.end()) {
            return it->second;
          }
          if (auto it = missing_parent_to_future_slot.find(parent_tensor);
              it != missing_parent_to_future_slot.end()) {
            return it->second;
          }
          int64_t slot = next_bwd_slot++;
          missing_parent_to_future_slot[parent_tensor] = slot;
          to_append_bwd.push_back(parent_tensor);
          return slot;
        };

        // Determine topo order for each eliminated channel and collect needed
        // parent tensors.
        std::vector<std::vector<const HloInstruction*>> remat_topos(
            analysis->redundant_channel_indices.size());
        for (size_t k = 0; k < analysis->redundant_channel_indices.size(); ++k) {
          int ch_idx = analysis->redundant_channel_indices[k];
          const TapeChannel& ch = analysis->channels[ch_idx];
          bool ok = CanRematFromKept(
              ch.dus.raw_val, analysis->kept_raw_val_to_channel,
              analysis->fwd_ds_to_parent_tensor, max_remat_ops_,
              &remat_topos[k]);
          if (!ok) continue;
          // Scan operands of topo instructions for fwd_ds_to_parent_tensor
          // leaves.
          auto check_leaf = [&](const HloInstruction* leaf) {
            if (auto it = analysis->fwd_ds_to_parent_tensor.find(leaf);
                it != analysis->fwd_ds_to_parent_tensor.end()) {
              ensure_parent_in_bwd(it->second);
            }
          };
          check_leaf(ch.dus.raw_val);
          for (const HloInstruction* u : remat_topos[k]) {
            for (const HloInstruction* op : u->operands()) {
              check_leaf(op);
            }
          }
        }

        // If we need extra passthroughs in w_bwd, append them NOW before
        // cloning into bwd_body (bwd_param stays the same pointer!).
        if (!to_append_bwd.empty()) {
          TF_RETURN_IF_ERROR(
              RebuildWhileTuple(w_bwd, /*drop_indices=*/{}, to_append_bwd));
          // Re-locate new w_bwd in parent? Note RebuildWhileTuple replaced
          // w_bwd! Find the new while pointing to bwd_body.
          for (HloInstruction* inst : comp->instructions()) {
            if (inst->opcode() == HloOpcode::kWhile &&
                inst->while_body() == bwd_body) {
              w_bwd = inst;
              whiles[j] = inst;
              break;
            }
          }
          for (const auto& [pt, slot] : missing_parent_to_future_slot) {
            parent_to_bwd_slot[pt] = slot;
          }
        }

        // Shared map from w_fwd body instruction -> equivalent instruction in
        // bwd_body (sharing CSE across all eliminated channels!).
        absl::flat_hash_map<const HloInstruction*, HloInstruction*> fwd_to_bwd;

        // Pre-populate kept tape channels' raw_val -> sliced value in bwd_body.
        for (const auto& [raw_val, ch_idx] : analysis->kept_raw_val_to_channel) {
          const TapeChannel& kept_ch = analysis->channels[ch_idx];
          // Reuse the first existing DS read in bwd_body (and reshape to match
          // raw_val shape if needed!).
          HloInstruction* ds = kept_ch.bwd_ds_reads[0].ds;
          HloInstruction* mapped = ds;
          if (!ShapeUtil::Equal(ds->shape(), raw_val->shape())) {
            // Check if ds already has a reshape user matching raw_val->shape().
            HloInstruction* existing_r = nullptr;
            for (HloInstruction* u : ds->users()) {
              if ((u->opcode() == HloOpcode::kReshape ||
                   u->opcode() == HloOpcode::kBitcast) &&
                  ShapeUtil::Equal(u->shape(), raw_val->shape())) {
                existing_r = u;
                break;
              }
            }
            if (existing_r != nullptr) {
              mapped = existing_r;
            } else {
              mapped = bwd_body->AddInstruction(
                  HloInstruction::CreateReshape(raw_val->shape(), ds));
            }
          }
          fwd_to_bwd[raw_val] = mapped;
        }

        // Helper to materialize a DS of a loop-invariant stacked input in
        // bwd_body.
        absl::flat_hash_map<int64_t, HloInstruction*> bwd_slot_to_ds;
        for (HloInstruction* inst : bwd_body->instructions()) {
          auto ds = MatchDim0DsRead(inst, bwd_param);
          if (ds.has_value() && ds->idx == analysis->bwd_idx) {
            bwd_slot_to_ds.try_emplace(ds->slot, ds->ds);
          }
        }

        auto get_or_create_bwd_ds = [&](const HloInstruction* fwd_ds_inst)
            -> HloInstruction* {
          if (auto it = fwd_to_bwd.find(fwd_ds_inst); it != fwd_to_bwd.end()) {
            return it->second;
          }
          HloInstruction* parent_tensor =
              analysis->fwd_ds_to_parent_tensor.at(fwd_ds_inst);
          int64_t bslot = parent_to_bwd_slot.at(parent_tensor);
          if (auto it = bwd_slot_to_ds.find(bslot);
              it != bwd_slot_to_ds.end() &&
              ShapeUtil::Equal(it->second->shape(), fwd_ds_inst->shape())) {
            fwd_to_bwd[fwd_ds_inst] = it->second;
            return it->second;
          }
          // Create GTE + DS in bwd_body.
          HloInstruction* gte =
              bwd_body->AddInstruction(HloInstruction::CreateGetTupleElement(
                  parent_tensor->shape(), bwd_param, bslot));
          int rank = parent_tensor->shape().dimensions().size();
          std::vector<HloInstruction*> starts(rank);
          starts[0] = analysis->bwd_idx;
          HloInstruction* zero = bwd_body->AddInstruction(
              HloInstruction::CreateConstant(LiteralUtil::Zero(S32)));
          for (int d = 1; d < rank; ++d) starts[d] = zero;
          std::vector<int64_t> slice_sizes(
              parent_tensor->shape().dimensions().begin(),
              parent_tensor->shape().dimensions().end());
          slice_sizes[0] = 1;
          HloInstruction* ds =
              bwd_body->AddInstruction(HloInstruction::CreateDynamicSlice(
                  fwd_ds_inst->shape(), gte, starts, slice_sizes));
          bwd_slot_to_ds[bslot] = ds;
          fwd_to_bwd[fwd_ds_inst] = ds;
          return ds;
        };

        // Recursive cloner from fwd_body into bwd_body.
        std::function<HloInstruction*(const HloInstruction*)> clone_into_bwd =
            [&](const HloInstruction* u) -> HloInstruction* {
          if (auto it = fwd_to_bwd.find(u); it != fwd_to_bwd.end()) {
            return it->second;
          }
          if (analysis->fwd_ds_to_parent_tensor.contains(u)) {
            return get_or_create_bwd_ds(u);
          }
          std::vector<HloInstruction*> new_ops;
          new_ops.reserve(u->operand_count());
          for (const HloInstruction* op : u->operands()) {
            new_ops.push_back(clone_into_bwd(op));
          }
          HloInstruction* cloned = bwd_body->AddInstruction(
              u->CloneWithNewOperands(u->shape(), new_ops));
          fwd_to_bwd[u] = cloned;
          return cloned;
        };

        // Replace every eliminated channel's DS reads in bwd_body!
        absl::flat_hash_set<int64_t> drop_fwd_slots;
        absl::flat_hash_set<int64_t> drop_bwd_slots;
        for (int ch_idx : analysis->redundant_channel_indices) {
          const TapeChannel& ch = analysis->channels[ch_idx];
          HloInstruction* remat_raw = clone_into_bwd(ch.dus.raw_val);
          for (const DsReadInfo& r : ch.bwd_ds_reads) {
            HloInstruction* replacement = remat_raw;
            if (!ShapeUtil::Equal(remat_raw->shape(), r.ds->shape())) {
              replacement = bwd_body->AddInstruction(
                  HloInstruction::CreateReshape(r.ds->shape(), remat_raw));
            }
            TF_RETURN_IF_ERROR(r.ds->ReplaceAllUsesWith(replacement));
            TF_RETURN_IF_ERROR(bwd_body->RemoveInstruction(r.ds));
          }
          drop_fwd_slots.insert(ch.fwd_slot);
          drop_bwd_slots.insert(ch.bwd_slot);
        }

        // Rebuild w_bwd first (so it stops referencing w_fwd's dropped GTEs),
        // then rebuild w_fwd!
        HloComputation* fwd_body_ptr = w_fwd->while_body();
        TF_RETURN_IF_ERROR(
            RebuildWhileTuple(w_bwd, drop_bwd_slots, /*append=*/{}));
        TF_RETURN_IF_ERROR(
            RebuildWhileTuple(w_fwd, drop_fwd_slots, /*append=*/{}));

        // Update whiles vector pointers after replacement.
        for (HloInstruction* inst : comp->instructions()) {
          if (inst->opcode() == HloOpcode::kWhile) {
            if (inst->while_body() == fwd_body_ptr) whiles[i] = inst;
            if (inst->while_body() == bwd_body) whiles[j] = inst;
          }
        }
        changed = true;
        break;  // Move to next w_fwd.
      }
    }
  }

  return changed;
}

// ============================================================================
// Pass 2: CloneBroadcastForMutatorsPass
// ============================================================================

absl::StatusOr<bool> CloneBroadcastForMutatorsPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  int64_t total_cloned = 0;
  int64_t total_bytes = 0;

  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    std::vector<HloInstruction*> candidates;
    for (HloInstruction* inst : comp->instructions()) {
      if (IsPureConstantBroadcast(inst) &&
          SafeShapeBytes(inst->shape()) >= min_bytes_) {
        candidates.push_back(inst);
      }
    }
    for (HloInstruction* bcast : candidates) {
      std::vector<std::pair<HloInstruction*, int64_t>> mut_uses;
      int total_use_slots = 0;
      for (HloInstruction* u : bcast->users()) {
        for (int64_t idx = 0; idx < u->operand_count(); ++idx) {
          if (u->operand(idx) == bcast) {
            total_use_slots++;
            if (IsInPlaceMutatingUse(u, idx)) {
              mut_uses.emplace_back(u, idx);
            }
          }
        }
      }
      if (total_use_slots < 2 || mut_uses.empty()) continue;

      // Keep the original broadcast for 1 use (either a non-mutating reader if
      // any exists, or the first mutating use), and clone a fresh broadcast for
      // every remaining mutating use!
      bool has_non_mut_use =
          total_use_slots > static_cast<int>(mut_uses.size());
      size_t start_k = has_non_mut_use ? 0 : 1;
      for (size_t k = start_k; k < mut_uses.size(); ++k) {
        HloInstruction* clone = ClonePureConstantBroadcast(bcast, comp);
        TF_RETURN_IF_ERROR(
            mut_uses[k].first->ReplaceOperandWith(mut_uses[k].second, clone));
        total_cloned++;
        total_bytes += SafeShapeBytes(bcast->shape());
        changed = true;
      }
    }
  }
  if (total_cloned > 0) {
    VLOG(1) << "CloneBroadcastForMutatorsPass: cloned " << total_cloned
            << " pure constant broadcasts (" << (total_bytes / 1e6)
            << " MB) to eliminate CopyInsertion aliasing copies.";
  }
  return changed;
}

// ============================================================================
// Pass 3: UnrolledSubgraphOutlinerPass
// ============================================================================

absl::StatusOr<bool> UnrolledSubgraphOutlinerPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HloComputation* entry = module->entry_computation();
  if (entry == nullptr || entry->instruction_count() < min_block_ops_ * 3) {
    return false;
  }

  // Inline tiny non-remat helper calls (< 36 ops) in ENTRY first so identical
  // layers have uniform structure (e.g., tril, _where, silu).
  // Wait: preserve kCalls to identical callees so we don't even have to inline
  // them—InstructionsStructurallyCompatible already handles kCall with same
  // callee!

  bool any_changed = false;
  int outlined_group_id = 0;

  // Iteratively discover maximal isomorphic repeated blocks in ENTRY.
  for (int round = 0; round < 8; ++round) {
    std::vector<HloInstruction*> po = entry->MakeInstructionPostOrder();
    absl::flat_hash_map<const HloInstruction*, int> topo_pos;
    for (int i = 0; i < static_cast<int>(po.size()); ++i) {
      topo_pos[po[i]] = i;
    }

    // Group heavy compute anchors (kDot, kConvolution, kReduce) by depth-2
    // structural signature.
    absl::flat_hash_map<uint64_t, std::vector<HloInstruction*>> seed_buckets;
    for (HloInstruction* inst : po) {
      if (inst->opcode() != HloOpcode::kDot &&
          inst->opcode() != HloOpcode::kConvolution &&
          inst->opcode() != HloOpcode::kReduce) {
        continue;
      }
      uint64_t h = InstructionOpSignature(inst);
      for (const HloInstruction* op : inst->operands()) {
        h = absl::HashOf(h, InstructionOpSignature(op));
      }
      seed_buckets[h].push_back(inst);
    }

    // Pick candidate seed buckets with >= min_occurrences_, ordered by
    // multiplicity * op_priority (kDot/kConv first).
    std::vector<std::vector<HloInstruction*>> candidates;
    for (auto& [h, vec] : seed_buckets) {
      if (static_cast<int>(vec.size()) >= min_occurrences_) {
        candidates.push_back(std::move(vec));
      }
    }
    if (candidates.empty()) break;

    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) {
                bool a_heavy = a[0]->opcode() == HloOpcode::kDot ||
                               a[0]->opcode() == HloOpcode::kConvolution;
                bool b_heavy = b[0]->opcode() == HloOpcode::kDot ||
                               b[0]->opcode() == HloOpcode::kConvolution;
                if (a_heavy != b_heavy) return a_heavy > b_heavy;
                // Prefer unique-per-layer anchors (smaller multiplicity K >= 3)
                // before multi-per-layer buckets like Q/K/V (3*K).
                if (a.size() != b.size()) return a.size() < b.size();
                return a[0]->unique_id() < b[0]->unique_id();
              });

    bool outlined_this_round = false;
    for (const auto& seeds : candidates) {
      const size_t K = seeds.size();
      // Grow K parallel isomorphic sets in lockstep.
      std::vector<std::vector<HloInstruction*>> members(K);
      std::vector<absl::flat_hash_set<const HloInstruction*>> member_sets(K);
      absl::flat_hash_set<const HloInstruction*> global_claimed;

      bool seeds_ok = true;
      for (size_t k = 0; k < K; ++k) {
        if (!InstructionsStructurallyCompatible(seeds[0], seeds[k]) ||
            !global_claimed.insert(seeds[k]).second) {
          seeds_ok = false;
          break;
        }
        members[k].push_back(seeds[k]);
        member_sets[k].insert(seeds[k]);
      }
      if (!seeds_ok) continue;

      auto try_add_tuple = [&](const std::vector<HloInstruction*>& cand) -> bool {
        if (cand.size() != K) return false;
        // All distinct, unclaimed, not root, structurally compatible.
        absl::flat_hash_set<const HloInstruction*> local_seen;
        for (size_t k = 0; k < K; ++k) {
          HloInstruction* u = cand[k];
          if (u == nullptr || u == entry->root_instruction()) return false;
          if (global_claimed.contains(u) || !local_seen.insert(u).second) {
            return false;
          }
          if (k > 0 && !InstructionsStructurallyCompatible(cand[0], u)) {
            return false;
          }
        }
        for (size_t k = 0; k < K; ++k) {
          members[k].push_back(cand[k]);
          member_sets[k].insert(cand[k]);
          global_claimed.insert(cand[k]);
        }
        return true;
      };

      // BFS lockstep expansion (both backward through operands and forward
      // through matching users).
      for (size_t frontier = 0; frontier < members[0].size(); ++frontier) {
        int n_ops = members[0][frontier]->operand_count();
        for (int oi = 0; oi < n_ops; ++oi) {
          std::vector<HloInstruction*> cand(K);
          for (size_t k = 0; k < K; ++k) {
            cand[k] = members[k][frontier]->mutable_operand(oi);
          }
          try_add_tuple(cand);
        }
        int n_users = members[0][frontier]->user_count();
        bool same_uc = (n_users >= 1 && n_users <= 8);
        for (size_t k = 1; k < K && same_uc; ++k) {
          if (members[k][frontier]->user_count() != n_users) same_uc = false;
        }
        if (same_uc) {
          std::vector<std::vector<HloInstruction*>> sorted_users(K);
          for (size_t k = 0; k < K; ++k) {
            HloInstruction* cur = members[k][frontier];
            sorted_users[k].assign(cur->users().begin(), cur->users().end());
            std::sort(sorted_users[k].begin(), sorted_users[k].end(),
                      [&](HloInstruction* a, HloInstruction* b) {
                        uint64_t ha = InstructionOpSignature(a);
                        uint64_t hb = InstructionOpSignature(b);
                        if (ha != hb) return ha < hb;
                        return a->operand_index(cur) < b->operand_index(cur);
                      });
          }
          for (int ui = 0; ui < n_users; ++ui) {
            std::vector<HloInstruction*> cand(K);
            for (size_t k = 0; k < K; ++k) cand[k] = sorted_users[k][ui];
            try_add_tuple(cand);
          }
        }
      }

      if (static_cast<int>(members[0].size()) < min_block_ops_) {
        VLOG(2) << "Outliner skip seed " << seeds[0]->name() << " K=" << K
                << " size=" << members[0].size() << " < " << min_block_ops_;
        continue;
      }

      // Enforce convexity cleanly: if an external path leaves S_k and re-enters
      // S_k (e.g., FWD_k -> FWD_{k+1} -> loss -> BWD_{k+1} -> BWD_k), prune
      // all re-entrant member indices (BWD_k) in lockstep across all K
      // instances so FWD_k is outlined cleanly in this round and BWD_k is
      // outlined cleanly in the next round!
      for (int prune_iter = 0; prune_iter < 4; ++prune_iter) {
        absl::flat_hash_set<int> reentrant_mis;
        for (size_t k = 0; k < K; ++k) {
          if (member_sets[k].empty()) break;
          int max_pos = -1;
          absl::flat_hash_map<const HloInstruction*, int> local_idx;
          for (int mi = 0; mi < static_cast<int>(members[k].size()); ++mi) {
            local_idx[members[k][mi]] = mi;
            max_pos = std::max(max_pos, topo_pos.at(members[k][mi]));
          }
          absl::flat_hash_set<const HloInstruction*> visited;
          std::queue<const HloInstruction*> q;
          for (const HloInstruction* u : members[k]) {
            for (const HloInstruction* usr : u->users()) {
              if (member_sets[k].contains(usr)) continue;
              if (topo_pos.at(usr) <= max_pos && visited.insert(usr).second) {
                q.push(usr);
              }
            }
          }
          while (!q.empty()) {
            const HloInstruction* cur = q.front();
            q.pop();
            for (const HloInstruction* usr : cur->users()) {
              if (auto it = local_idx.find(usr); it != local_idx.end()) {
                reentrant_mis.insert(it->second);
              }
              if (topo_pos.at(usr) <= max_pos && visited.insert(usr).second) {
                q.push(usr);
              }
            }
          }
        }
        if (reentrant_mis.empty()) break;
        // Also transitively remove any member index downstream of a re-entrant
        // member index inside the subgraph, unless removing them leaves too few
        // nodes (in which case we'd prune the upstream side instead).
        // First collect all downstream member indices of reentrant_mis.
        absl::flat_hash_set<int> to_remove = reentrant_mis;
        std::queue<int> rq;
        for (int mi : reentrant_mis) rq.push(mi);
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
        std::vector<std::vector<HloInstruction*>> new_members(K);
        for (size_t k = 0; k < K; ++k) {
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

      if (static_cast<int>(members[0].size()) < min_block_ops_) {
        VLOG(2) << "Outliner after convexity prune seed " << seeds[0]->name()
                << " K=" << K << " size=" << members[0].size() << " < "
                << min_block_ops_;
        continue;
      }

      // Require at least one compute-heavy op (dot/conv/reduce) inside the
      // outlined block so we never outline trivial call/GTE plumbing.
      bool has_compute = false;
      for (const HloInstruction* m : members[0]) {
        if (m->opcode() == HloOpcode::kDot ||
            m->opcode() == HloOpcode::kConvolution ||
            m->opcode() == HloOpcode::kReduce) {
          has_compute = true;
          break;
        }
      }
      if (!has_compute) continue;

      bool all_valid = true;
      for (size_t k = 0; k < K; ++k) {
        if (!IsConvexSubgraph(member_sets[k], topo_pos)) {
          VLOG(2) << "Outliner still non-convex seed " << seeds[0]->name()
                  << " K=" << K << " size=" << members[0].size() << " at k=" << k;
          all_valid = false;
          break;
        }
      }
      if (!all_valid) continue;

      // Build canonical member index map for each instance k.
      std::vector<absl::flat_hash_map<const HloInstruction*, int>> inst_to_idx(K);
      for (size_t k = 0; k < K; ++k) {
        for (int idx = 0; idx < static_cast<int>(members[k].size()); ++idx) {
          inst_to_idx[k][members[k][idx]] = idx;
        }
      }

      // Check internal wiring isomorphism and collect ordered external inputs.
      // Two external input slots that refer to the SAME external instruction
      // in instance 0 must either always match or be passed as separate params.
      // Using per-use-edge param deduplication only when ALL K instances share
      // the same external instruction!
      std::vector<std::vector<HloInstruction*>> ext_inputs(K);
      // Map (member_idx, operand_idx) -> param_idx (if external) or -1 (internal).
      std::vector<std::vector<int>> op_to_param(members[0].size());
      for (int mi = 0; mi < static_cast<int>(members[0].size()) && all_valid;
           ++mi) {
        int n_ops = members[0][mi]->operand_count();
        op_to_param[mi].resize(n_ops, -1);
        for (int oi = 0; oi < n_ops; ++oi) {
          const HloInstruction* op0 = members[0][mi]->operand(oi);
          auto it0 = inst_to_idx[0].find(op0);
          bool is_internal = (it0 != inst_to_idx[0].end());
          if (is_internal) {
            int target_mi = it0->second;
            for (size_t k = 1; k < K; ++k) {
              auto itk = inst_to_idx[k].find(members[k][mi]->operand(oi));
              if (itk == inst_to_idx[k].end() || itk->second != target_mi) {
                all_valid = false;
                break;
              }
            }
          } else {
            // Must be external in ALL K instances with identical shape!
            for (size_t k = 1; k < K; ++k) {
              const HloInstruction* opk = members[k][mi]->operand(oi);
              if (inst_to_idx[k].contains(opk) ||
                  !ShapeUtil::Equal(op0->shape(), opk->shape())) {
                all_valid = false;
                break;
              }
            }
            if (!all_valid) break;
            // Check if this exact K-tuple of external inputs already has a
            // parameter slot.
            int existing_p = -1;
            for (int pi = 0; pi < static_cast<int>(ext_inputs[0].size());
                 ++pi) {
              bool match = true;
              for (size_t k = 0; k < K; ++k) {
                if (ext_inputs[k][pi] != members[k][mi]->mutable_operand(oi)) {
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
              op_to_param[mi][oi] = existing_p;
            } else {
              int new_p = static_cast<int>(ext_inputs[0].size());
              for (size_t k = 0; k < K; ++k) {
                ext_inputs[k].push_back(members[k][mi]->mutable_operand(oi));
              }
              op_to_param[mi][oi] = new_p;
            }
          }
        }
      }
      if (!all_valid) continue;

      // Identify member indices that have any external user in ANY instance k.
      std::vector<int> output_member_indices;
      for (int mi = 0; mi < static_cast<int>(members[0].size()); ++mi) {
        bool has_ext_user = false;
        for (size_t k = 0; k < K && !has_ext_user; ++k) {
          for (const HloInstruction* usr : members[k][mi]->users()) {
            if (!member_sets[k].contains(usr)) {
              has_ext_user = true;
              break;
            }
          }
        }
        if (has_ext_user) output_member_indices.push_back(mi);
      }
      if (output_member_indices.empty()) continue;

      // Build the shared outlined HloComputation in topological order of
      // members[0].
      std::vector<int> topo_members(members[0].size());
      for (int mi = 0; mi < static_cast<int>(members[0].size()); ++mi) {
        topo_members[mi] = mi;
      }
      std::sort(topo_members.begin(), topo_members.end(), [&](int a, int b) {
        return topo_pos.at(members[0][a]) < topo_pos.at(members[0][b]);
      });

      HloComputation::Builder builder(
          absl::StrCat("outlined_block_", outlined_group_id++));
      std::vector<HloInstruction*> callee_params;
      callee_params.reserve(ext_inputs[0].size());
      for (size_t pi = 0; pi < ext_inputs[0].size(); ++pi) {
        callee_params.push_back(
            builder.AddInstruction(HloInstruction::CreateParameter(
                pi, ext_inputs[0][pi]->shape(), absl::StrCat("p", pi))));
      }
      std::vector<HloInstruction*> callee_insts(members[0].size(), nullptr);
      for (int mi : topo_members) {
        const HloInstruction* orig = members[0][mi];
        std::vector<HloInstruction*> ops;
        ops.reserve(orig->operand_count());
        for (int oi = 0; oi < orig->operand_count(); ++oi) {
          if (op_to_param[mi][oi] >= 0) {
            ops.push_back(callee_params[op_to_param[mi][oi]]);
          } else {
            int dep_mi = inst_to_idx[0].at(orig->operand(oi));
            ops.push_back(callee_insts[dep_mi]);
          }
        }
        callee_insts[mi] =
            builder.AddInstruction(orig->CloneWithNewOperands(orig->shape(), ops));
      }
      std::vector<HloInstruction*> root_elems;
      std::vector<Shape> root_shapes;
      root_elems.reserve(output_member_indices.size());
      root_shapes.reserve(output_member_indices.size());
      for (int mi : output_member_indices) {
        root_elems.push_back(callee_insts[mi]);
        root_shapes.push_back(callee_insts[mi]->shape());
      }
      HloInstruction* root_tuple =
          builder.AddInstruction(HloInstruction::CreateTuple(root_elems));
      HloComputation* outlined_comp =
          module->AddEmbeddedComputation(builder.Build(root_tuple));
      Shape call_shape = ShapeUtil::MakeTupleShape(root_shapes);

      // Replace all K instances in ENTRY with kCall + GTEs!
      for (size_t k = 0; k < K; ++k) {
        HloInstruction* call = entry->AddInstruction(
            HloInstruction::CreateCall(call_shape, ext_inputs[k], outlined_comp));
        call->add_frontend_attribute("compilation_unit", "true");
        for (size_t out_i = 0; out_i < output_member_indices.size(); ++out_i) {
          int mi = output_member_indices[out_i];
          HloInstruction* orig_out = members[k][mi];
          HloInstruction* gte = entry->AddInstruction(
              HloInstruction::CreateGetTupleElement(
                  orig_out->shape(), call, static_cast<int64_t>(out_i)));
          std::vector<HloInstruction*> ext_users;
          for (HloInstruction* usr : orig_out->users()) {
            if (!member_sets[k].contains(usr)) ext_users.push_back(usr);
          }
          for (HloInstruction* usr : ext_users) {
            TF_RETURN_IF_ERROR(orig_out->ReplaceUseWith(usr, gte));
          }
        }
        // Remove internal instructions in reverse topological order.
        for (auto it = topo_members.rbegin(); it != topo_members.rend(); ++it) {
          HloInstruction* dead = members[k][*it];
          if (dead->user_count() == 0) {
            TF_RETURN_IF_ERROR(entry->RemoveInstruction(dead));
          }
        }
      }

      VLOG(1) << "UnrolledSubgraphOutlinerPass: outlined " << K
              << " isomorphic blocks of " << members[0].size()
              << " ops (" << ext_inputs[0].size() << " inputs, "
              << output_member_indices.size() << " outputs) into "
              << outlined_comp->name();
      any_changed = true;
      outlined_this_round = true;
      break;  // Recompute post-order & buckets for next round!
    }
    if (!outlined_this_round) break;
  }

  return any_changed;
}

}  // namespace xla

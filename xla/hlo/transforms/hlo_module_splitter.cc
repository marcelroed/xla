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

#include "xla/hlo/transforms/hlo_module_splitter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parallel/hlo_parallel_utils.h"
#include "xla/hlo/transforms/hlo_module_stitcher.h"
#include "xla/layout_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/name_uniquer.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"

namespace xla {

namespace {

absl::StatusOr<HloInstruction*> CreateBoundaryCopy(HloComputation* comp,
                                                   HloInstruction* inst) {
  if (inst->shape().IsToken()) {
    return inst;
  }
  if (!inst->shape().IsTuple()) {
    return comp->AddInstruction(
        HloInstruction::CreateUnary(inst->shape(), HloOpcode::kCopy, inst));
  }
  ShapeTree<bool> indices_to_copy(inst->shape(), true);
  ShapeUtil::ForEachSubshape(
      inst->shape(), [&](const Shape& subshape, const ShapeIndex& index) {
        if (subshape.IsToken()) {
          *indices_to_copy.mutable_element(index) = false;
        }
      });
  return comp->DeepCopyInstruction(inst, &indices_to_copy);
}

// Ops that are never safe to split into isolated GPU MultiModule submodules
// (host transfers, P2P send/recv, already-async collectives, or pre-SPMD
// sharding/Shardy annotations).
bool IsAlwaysUnsupportedOpForSplit(const HloInstruction* inst) {
  switch (inst->opcode()) {
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kInfeed:
    case HloOpcode::kOutfeed:
    case HloOpcode::kAsyncStart:
    case HloOpcode::kAsyncUpdate:
    case HloOpcode::kAsyncDone:
      return true;
    case HloOpcode::kCustomCall: {
      absl::string_view target = inst->custom_call_target();
      return target == "Sharding" || target == "SPMDFullToShardShape" ||
             target == "SPMDShardToFullShape" || target == "MoveToHost" ||
             target == "MoveToDevice" || target == "AnnotateHostCompute" ||
             target == "_collectives_group" ||
             absl::StartsWith(target, "sdy.") ||
             absl::StartsWith(target, "xla.sdy.") ||
             absl::StartsWith(target, "sharding");
    }
    default:
      return false;
  }
}

// Synchronous post-SPMD collective / device-ID ops that are safe to split when
// `skip_collectives_` is false (because HloModuleStitcher assigns fresh unique
// channel_ids to every stitched clone).
bool IsCollectiveOpForSplit(const HloInstruction* inst) {
  switch (inst->opcode()) {
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllGather:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kAllToAll:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kReplicaId:
    case HloOpcode::kPartitionId:
      return true;
    default:
      return false;
  }
}

bool IsUnsupportedOpForSplit(const HloInstruction* inst) {
  return IsAlwaysUnsupportedOpForSplit(inst) || IsCollectiveOpForSplit(inst);
}

template <typename Predicate>
bool ContainsMatchingOp(
    const HloComputation* comp, Predicate matches,
    absl::flat_hash_map<const HloComputation*, bool>& cache) {
  if (auto it = cache.find(comp); it != cache.end()) {
    return it->second;
  }
  cache[comp] = false;
  for (const HloInstruction* inst : comp->instructions()) {
    if (matches(inst)) {
      cache[comp] = true;
      return true;
    }
    for (const HloComputation* sub : inst->called_computations()) {
      if (ContainsMatchingOp(sub, matches, cache)) {
        cache[comp] = true;
        return true;
      }
    }
  }
  return false;
}

bool ContainsUnsupportedOpsForSplit(
    const HloComputation* comp,
    absl::flat_hash_map<const HloComputation*, bool>& cache) {
  return ContainsMatchingOp(comp, IsUnsupportedOpForSplit, cache);
}

bool ContainsAlwaysUnsupportedOpsForSplit(
    const HloComputation* comp,
    absl::flat_hash_map<const HloComputation*, bool>& cache) {
  return ContainsMatchingOp(comp, IsAlwaysUnsupportedOpForSplit, cache);
}

bool ContainsCollectiveOpsForSplit(
    const HloComputation* comp,
    absl::flat_hash_map<const HloComputation*, bool>& cache) {
  return ContainsMatchingOp(comp, IsCollectiveOpForSplit, cache);
}

int CountEffectiveInstructions(
    const HloComputation* comp, int limit,
    absl::flat_hash_set<const HloComputation*>& visited) {
  if (!visited.insert(comp).second) {
    return 0;
  }
  int count = static_cast<int>(comp->instruction_count());
  if (count >= limit) {
    return count;
  }
  for (const HloInstruction* inst : comp->instructions()) {
    if (inst->opcode() == HloOpcode::kCall &&
        HloModuleSplitter::ShouldSplitCall(inst)) {
      continue;
    }
    for (const HloComputation* sub : inst->called_computations()) {
      count += CountEffectiveInstructions(sub, limit - count, visited);
      if (count >= limit) {
        return count;
      }
    }
  }
  return count;
}

bool IsManualShardyCall(const HloInstruction* inst) {
  if (!inst->GetModule() ||
      !inst->GetModule()->config().use_shardy_partitioner() ||
      !inst->to_apply()) {
    return false;
  }
  absl::string_view name = inst->to_apply()->name();
  return absl::StrContains(name, "shmap_body") ||
         absl::StrContains(name, sdy::kManualComputationFuncName.data());
}

bool IsAdditionalGpuSplittableCall(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kCall || inst->is_composite() ||
      inst->has_backend_config()) {
    return false;
  }
  if (inst->parent() != nullptr && inst->parent()->IsAsyncComputation()) {
    return false;
  }
  if (inst->get_frontend_attribute("inlineable") == "false" ||
      inst->has_frontend_attribute("_xla_stream_annotation") ||
      inst->has_frontend_attribute("_collectives_group") ||
      inst->has_frontend_attribute("MUST_FUSE") ||
      inst->has_frontend_attribute("MAXIMAL_FUSE") ||
      inst->has_frontend_attribute("mosaic_fusion_group")) {
    return false;
  }
  return !IsManualShardyCall(inst);
}

struct PrunedTupleOutputs {
  std::vector<int64_t> kept_old_indices;
  absl::flat_hash_map<int64_t, int64_t> old_to_new_index;
};

absl::StatusOr<bool> CleanupDeadInstructions(HloComputation* comp) {
  bool removed_any = false;
  std::vector<HloInstruction*> post_order = comp->MakeInstructionPostOrder();
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    HloInstruction* inst = *it;
    if (inst == comp->root_instruction() ||
        inst->opcode() == HloOpcode::kParameter || !inst->IsDead() ||
        inst->HasSideEffect() || inst->IsAsynchronous() ||
        DynCast<HloChannelInstruction>(inst) != nullptr ||
        !inst->control_successors().empty()) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(inst->DropAllControlDeps());
    ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(inst));
    removed_any = true;
  }
  return removed_any;
}

bool IsNonTrivialSharedOperand(const HloInstruction* op) {
  if (op->opcode() == HloOpcode::kConstant) {
    return false;
  }
  if (op->shape().IsArray()) {
    return ShapeUtil::ElementsIn(op->shape()) > 1;
  }
  if (op->shape().IsTuple()) {
    bool has_non_scalar = false;
    ShapeUtil::ForEachSubshape(
        op->shape(), [&](const Shape& subshape, const ShapeIndex&) {
          if (subshape.IsArray() && ShapeUtil::ElementsIn(subshape) > 1) {
            has_non_scalar = true;
          }
        });
    return has_non_scalar;
  }
  return false;
}

// Index distinct, nontrivial operands so a repeated operand contributes
// exactly once to a pair's overlap. Preserve the postorder of the calls.
class SharedOperandIndex {
 public:
  explicit SharedOperandIndex(const std::vector<HloInstruction*>& calls) {
    for (HloInstruction* call : calls) {
      for (const HloInstruction* op : call->operands()) {
        if (!IsNonTrivialSharedOperand(op)) continue;
        auto& users = users_[op];
        if (users.empty() || users.back() != call) users.push_back(call);
      }
    }
  }

  template <typename Visit>
  void ForEachSharedOperand(const HloInstruction* call, Visit visit) const {
    absl::flat_hash_set<const HloInstruction*> seen;
    for (const HloInstruction* op : call->operands()) {
      auto it = users_.find(op);
      if (it == users_.end() || !seen.insert(op).second) continue;
      for (HloInstruction* other : it->second) visit(other);
    }
  }

 private:
  absl::flat_hash_map<const HloInstruction*, std::vector<HloInstruction*>>
      users_;
};

bool IsHoistableCandidateCall(const HloInstruction* inst) {
  if (!IsAdditionalGpuSplittableCall(inst) || inst->has_sharding() ||
      inst->parent() == nullptr || inst->parent()->IsFusionComputation()) {
    return false;
  }
  const HloComputation* callee = inst->to_apply();
  return callee != nullptr && !callee->IsEntryComputation() &&
         !callee->IsFusionComputation() && !callee->IsAsyncComputation();
}

bool IsIgnoredFrontendAttrForMatch(absl::string_view key) {
  return key == "inlineable" || key == "remat" || key == "_xla_remat";
}

bool FrontendAttributesEqual(const HloInstruction* a, const HloInstruction* b) {
  if (!a->has_frontend_attributes() && !b->has_frontend_attributes()) {
    return true;
  }
  auto count_semantic = [](const HloInstruction* inst) -> size_t {
    if (!inst->has_frontend_attributes()) {
      return 0;
    }
    size_t count = 0;
    for (const auto& [k, v] : inst->frontend_attributes().map()) {
      if (!IsIgnoredFrontendAttrForMatch(k)) {
        ++count;
      }
    }
    return count;
  };
  const size_t count_a = count_semantic(a);
  const size_t count_b = count_semantic(b);
  if (count_a != count_b) {
    return false;
  }
  if (count_a == 0) {
    return true;
  }
  const auto& map_b = b->frontend_attributes().map();
  for (const auto& [k, v] : a->frontend_attributes().map()) {
    if (IsIgnoredFrontendAttrForMatch(k)) {
      continue;
    }
    auto it = map_b.find(k);
    if (it == map_b.end() || it->second != v) {
      return false;
    }
  }
  return true;
}

HloInstruction* FindOrCreateGte(HloComputation* comp,
                                HloInstruction* tuple_inst,
                                int64_t tuple_index) {
  for (HloInstruction* user : tuple_inst->users()) {
    if (user->opcode() == HloOpcode::kGetTupleElement &&
        user->tuple_index() == tuple_index && !user->HasControlDependencies() &&
        !user->has_sharding()) {
      return user;
    }
  }
  return comp->AddInstruction(
      HloInstruction::CreateGetTupleElement(tuple_inst, tuple_index));
}

bool DependsOn(const HloInstruction* src, const HloInstruction* target) {
  if (src == target) {
    return true;
  }
  absl::flat_hash_set<const HloInstruction*> visited;
  std::vector<const HloInstruction*> stack;
  stack.push_back(src);
  visited.insert(src);
  while (!stack.empty()) {
    const HloInstruction* cur = stack.back();
    stack.pop_back();
    for (const HloInstruction* op : cur->operands()) {
      if (op == target) {
        return true;
      }
      if (visited.insert(op).second) {
        stack.push_back(op);
      }
    }
    for (const HloInstruction* pred : cur->control_predecessors()) {
      if (pred == target) {
        return true;
      }
      if (visited.insert(pred).second) {
        stack.push_back(pred);
      }
    }
  }
  return false;
}

bool AllParametersReachRoot(const HloComputation* comp) {
  if (comp->num_parameters() == 0) {
    return true;
  }
  absl::flat_hash_set<const HloInstruction*> visited;
  std::vector<const HloInstruction*> stack;
  stack.push_back(comp->root_instruction());
  visited.insert(comp->root_instruction());
  int64_t reached_params = 0;
  while (!stack.empty()) {
    const HloInstruction* cur = stack.back();
    stack.pop_back();
    if (cur->opcode() == HloOpcode::kParameter) {
      ++reached_params;
      continue;
    }
    for (const HloInstruction* op : cur->operands()) {
      if (visited.insert(op).second) {
        stack.push_back(op);
      }
    }
  }
  return reached_params == comp->num_parameters();
}

bool IsMatchableInternalOp(const HloInstruction* inst) {
  switch (inst->opcode()) {
    case HloOpcode::kParameter:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kAfterAll:
    case HloOpcode::kAddDependency:
      return false;
    default:
      break;
  }
  if (inst->HasSideEffect() || inst->HasControlDependencies() ||
      inst->IsAsynchronous() ||
      DynCast<HloChannelInstruction>(inst) != nullptr) {
    return false;
  }
  if (!inst->called_computations().empty()) {
    switch (inst->opcode()) {
      case HloOpcode::kReduce:
      case HloOpcode::kMap:
      case HloOpcode::kScatter:
      case HloOpcode::kSort:
      case HloOpcode::kReduceWindow:
      case HloOpcode::kSelectAndScatter:
        break;
      default:
        return false;
    }
  }
  return true;
}

bool IsTrivialViewOrConstantOp(HloOpcode op) {
  switch (op) {
    case HloOpcode::kParameter:
    case HloOpcode::kConstant:
    case HloOpcode::kIota:
    case HloOpcode::kBroadcast:
    case HloOpcode::kReshape:
    case HloOpcode::kBitcast:
    case HloOpcode::kTranspose:
    case HloOpcode::kSlice:
    case HloOpcode::kCopy:
    case HloOpcode::kConvert:
    case HloOpcode::kTuple:
    case HloOpcode::kGetTupleElement:
      return true;
    default:
      return false;
  }
}

bool IsDotOrConvOp(HloOpcode op) {
  return op == HloOpcode::kDot || op == HloOpcode::kScaledDot ||
         op == HloOpcode::kRaggedDot || op == HloOpcode::kConvolution;
}

bool IsHeavyComputeOp(HloOpcode op) {
  if (IsDotOrConvOp(op)) {
    return true;
  }
  switch (op) {
    case HloOpcode::kReduce:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kCustomCall:
    case HloOpcode::kSort:
    case HloOpcode::kFft:
    case HloOpcode::kCholesky:
    case HloOpcode::kTriangularSolve:
      return true;
    default:
      return false;
  }
}

size_t HashShapeIgnoringLayout(const Shape& shape) {
  if (shape.IsArray()) {
    return absl::HashOf(shape.element_type(), shape.dimensions());
  }
  if (shape.IsTuple()) {
    size_t h = absl::HashOf(shape.element_type(), shape.tuple_shapes().size());
    for (const Shape& elem : shape.tuple_shapes()) {
      h = absl::HashOf(h, HashShapeIgnoringLayout(elem));
    }
    return h;
  }
  return absl::HashOf(shape.element_type());
}

bool AreEquivalentZeroOperandOps(const HloInstruction* a,
                                 const HloInstruction* b) {
  if (a == b) {
    return true;
  }
  if (a->opcode() != b->opcode()) {
    return false;
  }
  if (a->opcode() != HloOpcode::kIota && a->opcode() != HloOpcode::kConstant) {
    return false;
  }
  if (!FrontendAttributesEqual(a, b)) {
    return false;
  }
  return a->Identical(
      *b, [](const HloInstruction* x, const HloInstruction* y) { return x == y; },
      [](const HloComputation* x, const HloComputation* y) { return x == y; },
      /*layout_sensitive=*/false, /*sharding_sensitive=*/true);
}

struct OperandKey {
  const HloInstruction* ptr = nullptr;
  size_t value_hash = 0;

  bool operator==(const OperandKey& other) const {
    return ptr == other.ptr && value_hash == other.value_hash;
  }

  bool operator<(const OperandKey& other) const {
    if (ptr != other.ptr) {
      return ptr < other.ptr;
    }
    return value_hash < other.value_hash;
  }

  template <typename H>
  friend H AbslHashValue(H h, const OperandKey& k) {
    return H::combine(std::move(h), k.ptr, k.value_hash);
  }
};

OperandKey MakeOperandKey(const HloInstruction* op) {
  // HloCSE intentionally leaves equivalent kIota instructions distinct; hash
  // kIota (and any un-CSE'd kConstant) operands by value rather than pointer so
  // structural matching succeeds across distinct identical iotas/constants.
  if (op->opcode() == HloOpcode::kIota) {
    return OperandKey{
        nullptr, absl::HashOf(HloOpcode::kIota,
                              HashShapeIgnoringLayout(op->shape()),
                              op->dimensions(0))};
  }
  if (op->opcode() == HloOpcode::kConstant) {
    size_t h = absl::HashOf(HloOpcode::kConstant,
                            HashShapeIgnoringLayout(op->shape()));
    if (op->shape().IsArray() && ShapeUtil::ElementsIn(op->shape()) <= 64) {
      h = absl::HashOf(h, LiteralBase::AbslHashable<false>(op->literal()));
    }
    return OperandKey{nullptr, h};
  }
  return OperandKey{op, 0};
}

struct MatchKey {
  HloOpcode opcode;
  size_t shape_hash;
  std::vector<OperandKey> mapped_operands;
  size_t extra_hash = 0;

  bool operator==(const MatchKey& other) const {
    return opcode == other.opcode && shape_hash == other.shape_hash &&
           extra_hash == other.extra_hash &&
           mapped_operands == other.mapped_operands;
  }

  template <typename H>
  friend H AbslHashValue(H h, const MatchKey& k) {
    return H::combine(std::move(h), k.opcode, k.shape_hash, k.extra_hash,
                      k.mapped_operands);
  }
};

MatchKey ComputeMatchKey(const HloInstruction* inst,
                         const std::vector<const HloInstruction*>& operands) {
  MatchKey key;
  key.opcode = inst->opcode();
  key.shape_hash = HashShapeIgnoringLayout(inst->shape());
  key.mapped_operands.reserve(operands.size());
  for (const HloInstruction* op : operands) {
    key.mapped_operands.push_back(MakeOperandKey(op));
  }
  if (HloOpcodeIsBinaryCommutative(inst->opcode()) &&
      key.mapped_operands.size() == 2 &&
      key.mapped_operands[1] < key.mapped_operands[0]) {
    std::swap(key.mapped_operands[0], key.mapped_operands[1]);
  }
  if (inst->opcode() == HloOpcode::kConstant && inst->shape().IsArray() &&
      ShapeUtil::ElementsIn(inst->shape()) <= 64) {
    key.extra_hash =
        absl::HashOf(LiteralBase::AbslHashable<false>(inst->literal()));
  } else if (inst->opcode() == HloOpcode::kIota) {
    key.extra_hash = absl::HashOf(inst->dimensions(0));
  }
  return key;
}

absl::Status TransferControlDeps(HloInstruction* from, HloInstruction* to) {
  std::vector<HloInstruction*> preds(from->control_predecessors().begin(),
                                     from->control_predecessors().end());
  std::vector<HloInstruction*> succs(from->control_successors().begin(),
                                     from->control_successors().end());
  ABSL_RETURN_IF_ERROR(from->DropAllControlDeps());
  for (HloInstruction* pred : preds) {
    ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(to));
  }
  for (HloInstruction* succ : succs) {
    ABSL_RETURN_IF_ERROR(to->AddControlDependencyTo(succ));
  }
  return absl::OkStatus();
}

struct CallPair {
  HloComputation* parent;
  HloInstruction* call_a;
  HloInstruction* call_b;
};

using ParamMap = std::vector<std::pair<int64_t, int64_t>>;

struct PairedGroup {
  HloComputation* callee_a;
  HloComputation* callee_b;
  ParamMap param_map;
  std::vector<CallPair> pairs;
};

struct FrontierItem {
  HloInstruction* inst_a;
  std::vector<HloInstruction*> insts_b;
  int64_t out_idx = -1;
};

struct HoistAnalysis {
  std::vector<FrontierItem> frontier_items;
  int64_t hoisted_dots = 0;
  int64_t hoisted_heavy_ops = 0;
  int64_t hoisted_compute_ops = 0;
  int64_t score = 0;
};

bool IsParamMapSubset(const ParamMap& subset, const ParamMap& superset) {
  size_t j = 0;
  for (const auto& entry : subset) {
    while (j < superset.size() && superset[j] < entry) {
      ++j;
    }
    if (j == superset.size() || superset[j] != entry) {
      return false;
    }
    ++j;
  }
  return true;
}

using InstMatchMap =
    absl::flat_hash_map<MatchKey, std::vector<HloInstruction*>>;

InstMatchMap IndexInstructions(const std::vector<HloInstruction*>& post_order) {
  InstMatchMap inst_map;
  inst_map.reserve(post_order.size());
  for (HloInstruction* inst : post_order) {
    if (!IsMatchableInternalOp(inst)) {
      continue;
    }
    std::vector<const HloInstruction*> ops(inst->operands().begin(),
                                           inst->operands().end());
    inst_map[ComputeMatchKey(inst, std::move(ops))].push_back(inst);
  }
  return inst_map;
}

struct Dependencies {
  bool from_parameter;
  bool has_compute;
};
using DependencyMap = absl::flat_hash_map<const HloInstruction*, Dependencies>;
using InstructionMatches =
    absl::flat_hash_map<const HloInstruction*, HloInstruction*>;

// Match the second callee bottom-up in the first. Hoisting also needs to
// distinguish real parameter-dependent work from constants and views.
InstructionMatches MatchInstructions(
    HloComputation* callee_a, HloComputation* callee_b,
    const ParamMap& param_map, const InstMatchMap& inst_a_map,
    const std::vector<HloInstruction*>& b_post_order,
    DependencyMap* dependencies = nullptr) {
  InstructionMatches matched_b_to_a;
  matched_b_to_a.reserve(b_post_order.size());
  for (const auto& [p_b, p_a] : param_map) {
    HloInstruction* param_b = callee_b->parameter_instruction(p_b);
    matched_b_to_a.emplace(param_b, callee_a->parameter_instruction(p_a));
    if (dependencies) {
      dependencies->emplace(param_b, Dependencies{true, false});
    }
  }

  const auto eq_operands = [&](const HloInstruction* op_b,
                               const HloInstruction* op_a) {
    auto it = matched_b_to_a.find(op_b);
    return it != matched_b_to_a.end() &&
           (it->second == op_a ||
            AreEquivalentZeroOperandOps(it->second, op_a));
  };
  const auto eq_computations = [](const HloComputation* lhs,
                                  const HloComputation* rhs) {
    return *lhs == *rhs;
  };

  for (HloInstruction* inst_b : b_post_order) {
    if (!IsMatchableInternalOp(inst_b)) {
      continue;
    }
    std::vector<const HloInstruction*> mapped_ops;
    mapped_ops.reserve(inst_b->operand_count());
    bool all_ops_matched = true;
    bool dep_param = false;
    bool compute_anc = !IsTrivialViewOrConstantOp(inst_b->opcode());
    for (const HloInstruction* op_b : inst_b->operands()) {
      auto it = matched_b_to_a.find(op_b);
      if (it == matched_b_to_a.end()) {
        all_ops_matched = false;
        break;
      }
      mapped_ops.push_back(it->second);
      if (dependencies) {
        const auto& dep = dependencies->at(op_b);
        dep_param |= dep.from_parameter;
        compute_anc |= dep.has_compute;
      }
    }
    if (!all_ops_matched) {
      continue;
    }
    auto bucket_it =
        inst_a_map.find(ComputeMatchKey(inst_b, std::move(mapped_ops)));
    if (bucket_it == inst_a_map.end()) {
      continue;
    }
    for (HloInstruction* inst_a : bucket_it->second) {
      if (!FrontendAttributesEqual(inst_a, inst_b)) {
        continue;
      }
      if (inst_b->opcode() == HloOpcode::kBitcast &&
          !ShapeUtil::Equal(inst_a->shape(), inst_b->shape())) {
        continue;
      }
      if (inst_b->IdenticalIgnoringCommutativeOperandOrder(
              *inst_a, eq_operands, eq_computations,
              /*layout_sensitive=*/false, /*sharding_sensitive=*/true)) {
        matched_b_to_a.emplace(inst_b, inst_a);
        if (dependencies) {
          dependencies->emplace(inst_b, Dependencies{dep_param, compute_anc});
        }
        break;
      }
    }
  }

  return matched_b_to_a;
}

std::optional<HoistAnalysis> AnalyzePairedGroup(const PairedGroup& group) {
  constexpr size_t kMaxFrontierSize = 128;
  HloComputation* callee_a = group.callee_a;
  HloComputation* callee_b = group.callee_b;

  const auto a_post_order = callee_a->MakeInstructionPostOrder();
  const auto b_post_order = callee_b->MakeInstructionPostOrder();
  DependencyMap dependencies;
  const auto matched_b_to_a = MatchInstructions(
      callee_a, callee_b, group.param_map, IndexInstructions(a_post_order),
      b_post_order, &dependencies);

  // Determine which instructions in callee_a are ALREADY materialized in HBM
  // (outputs or operands of heavy dot/conv ops, or already exported by
  // callee_a's root tuple). Hoisting ONLY already-materialized tensors avoids
  // ripping apart PriorityFusion's elementwise/reduction fusions inside
  // callee_a and prevents HBM bloat across submodule boundaries.
  auto is_transparent_view = [](HloOpcode op) {
    return op == HloOpcode::kBitcast || op == HloOpcode::kReshape;
  };
  absl::flat_hash_set<const HloInstruction*> materialized_in_a;
  auto mark_materialized_with_views = [&](const HloInstruction* inst) {
    // Mark inst and any transparent view chain (up to 4 hops) feeding it.
    const HloInstruction* cur = inst;
    for (int hop = 0; hop < 4 && cur != nullptr; ++hop) {
      materialized_in_a.insert(cur);
      if (!is_transparent_view(cur->opcode()) || cur->operand_count() != 1) {
        break;
      }
      cur = cur->operand(0);
    }
  };
  for (const HloInstruction* inst_a : a_post_order) {
    if (IsDotOrConvOp(inst_a->opcode())) {
      materialized_in_a.insert(inst_a);
      for (const HloInstruction* op : inst_a->operands()) {
        mark_materialized_with_views(op);
      }
    }
  }
  const HloInstruction* root_a = callee_a->root_instruction();
  if (root_a->opcode() == HloOpcode::kTuple) {
    for (const HloInstruction* elem : root_a->operands()) {
      mark_materialized_with_views(elem);
    }
  } else {
    mark_materialized_with_views(root_a);
  }
  // Propagate forward through transparent views of already-materialized ops
  // (hoisting a bitcast/reshape of a materialized tensor adds 0 GPU kernels).
  for (const HloInstruction* inst_a : a_post_order) {
    if (is_transparent_view(inst_a->opcode()) && inst_a->operand_count() == 1 &&
        materialized_in_a.contains(inst_a->operand(0))) {
      materialized_in_a.insert(inst_a);
    }
  }

  // Eligible ops to hoist: matched, non-parameter, parameter-dependent, with
  // real compute in their ancestor chain, non-tuple/non-token, exact shape
  // match with callee_a, AND already materialized in callee_a (so hoisting
  // never fractures fusions inside callee_a).
  absl::flat_hash_set<const HloInstruction*> eligible;
  for (const HloInstruction* inst_b : b_post_order) {
    if (inst_b->opcode() == HloOpcode::kParameter) {
      continue;
    }
    auto it = matched_b_to_a.find(inst_b);
    if (it == matched_b_to_a.end()) {
      continue;
    }
    const auto& dep = dependencies.at(inst_b);
    if (!dep.from_parameter || !dep.has_compute) {
      continue;
    }
    if (inst_b->shape().IsTuple() || inst_b->shape().IsToken()) {
      continue;
    }
    if (!ShapeUtil::Equal(it->second->shape(), inst_b->shape())) {
      continue;
    }
    if (!materialized_in_a.contains(it->second)) {
      continue;
    }
    eligible.insert(inst_b);
  }
  if (eligible.empty()) {
    return std::nullopt;
  }

  // Compute instructions in callee_b that will become dead or replaced: all
  // eligible ops plus any pure internal instruction whose users are all
  // eliminated (so intermediate ops feeding only hoisted dots become dead and
  // do not bloat the cut frontier).
  absl::flat_hash_set<const HloInstruction*> eliminated;
  eliminated.reserve(b_post_order.size());
  for (auto it = b_post_order.rbegin(); it != b_post_order.rend(); ++it) {
    const HloInstruction* inst_b = *it;
    if (eligible.contains(inst_b)) {
      eliminated.insert(inst_b);
    } else if (inst_b->opcode() != HloOpcode::kParameter &&
               inst_b != callee_b->root_instruction() &&
               !inst_b->users().empty() && !inst_b->HasSideEffect()) {
      bool all_users_eliminated = true;
      for (const HloInstruction* user : inst_b->users()) {
        if (!eliminated.contains(user)) {
          all_users_eliminated = false;
          break;
        }
      }
      if (all_users_eliminated) {
        eliminated.insert(inst_b);
      }
    }
  }

  // Build deduplicated cut frontier in deterministic post-order.
  HoistAnalysis result;
  absl::flat_hash_map<HloInstruction*, size_t> inst_a_to_frontier_idx;
  for (HloInstruction* inst_b : b_post_order) {
    if (!eligible.contains(inst_b)) {
      continue;
    }
    bool on_frontier = (inst_b == callee_b->root_instruction());
    if (!on_frontier) {
      for (const HloInstruction* user : inst_b->users()) {
        if (!eliminated.contains(user)) {
          on_frontier = true;
          break;
        }
      }
    }
    if (!on_frontier) {
      continue;
    }
    HloInstruction* inst_a = matched_b_to_a.at(inst_b);
    auto [it, inserted] = inst_a_to_frontier_idx.try_emplace(
        inst_a, result.frontier_items.size());
    if (inserted) {
      result.frontier_items.push_back(FrontierItem{inst_a, {inst_b}, -1});
    } else {
      result.frontier_items[it->second].insts_b.push_back(inst_b);
    }
  }

  if (result.frontier_items.empty() ||
      result.frontier_items.size() > kMaxFrontierSize) {
    return std::nullopt;
  }

  for (const HloInstruction* inst_b : eliminated) {
    if (IsDotOrConvOp(inst_b->opcode())) {
      ++result.hoisted_dots;
    }
    if (IsHeavyComputeOp(inst_b->opcode())) {
      ++result.hoisted_heavy_ops;
    }
  }
  result.hoisted_compute_ops = static_cast<int64_t>(eligible.size());
  if (result.hoisted_heavy_ops < 1 && result.hoisted_compute_ops < 10) {
    return std::nullopt;
  }

  const int64_t num_pairs = static_cast<int64_t>(group.pairs.size());
  result.score = result.hoisted_dots * 1000000LL * num_pairs +
                 result.hoisted_heavy_ops * 1000LL * num_pairs +
                 result.hoisted_compute_ops * num_pairs;
  return result;
}

struct SubsumptionCacheKey {
  const HloComputation* callee_a;
  const HloComputation* callee_b;
  ParamMap param_map;

  bool operator==(const SubsumptionCacheKey&) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const SubsumptionCacheKey& k) {
    return H::combine(std::move(h), k.callee_a, k.callee_b, k.param_map);
  }
};

struct SubsumptionResult {
  bool subsumed = false;
  bool is_direct_root = false;
  int64_t direct_tuple_idx = -1;
  std::vector<int64_t> tuple_elem_indices;
};

SubsumptionResult AnalyzeCallSubsumption(
    HloComputation* callee_a, HloComputation* callee_b,
    const ParamMap& param_map,
    absl::flat_hash_map<const HloComputation*, InstMatchMap>& inst_map_cache) {
  SubsumptionResult result;
  auto [it, inserted] = inst_map_cache.try_emplace(callee_a);
  if (inserted) {
    it->second = IndexInstructions(callee_a->MakeInstructionPostOrder());
  }
  const auto matched_b_to_a =
      MatchInstructions(callee_a, callee_b, param_map, it->second,
                        callee_b->MakeInstructionPostOrder());

  HloInstruction* root_a = callee_a->root_instruction();
  HloInstruction* root_b = callee_b->root_instruction();
  if (root_b->opcode() != HloOpcode::kTuple) {
    auto it = matched_b_to_a.find(root_b);
    if (it == matched_b_to_a.end()) {
      return result;
    }
    HloInstruction* inst_a = it->second;
    if (!ShapeUtil::Equal(inst_a->shape(), root_b->shape())) {
      return result;
    }
    if (inst_a == root_a) {
      result.subsumed = true;
      result.is_direct_root = true;
      return result;
    }
    if (root_a->opcode() == HloOpcode::kTuple) {
      for (int64_t k = 0; k < root_a->operand_count(); ++k) {
        if (root_a->operand(k) == inst_a) {
          result.subsumed = true;
          result.direct_tuple_idx = k;
          return result;
        }
      }
    }
    return result;
  }

  if (root_a->opcode() != HloOpcode::kTuple) {
    return result;
  }
  absl::flat_hash_map<const HloInstruction*, int64_t> root_a_elem_idx;
  root_a_elem_idx.reserve(root_a->operand_count());
  for (int64_t k = 0; k < root_a->operand_count(); ++k) {
    root_a_elem_idx.try_emplace(root_a->operand(k), k);
  }
  std::vector<int64_t> indices;
  indices.reserve(root_b->operand_count());
  for (int64_t e = 0; e < root_b->operand_count(); ++e) {
    const HloInstruction* elem_b = root_b->operand(e);
    auto match_it = matched_b_to_a.find(elem_b);
    if (match_it == matched_b_to_a.end()) {
      return result;
    }
    HloInstruction* inst_a = match_it->second;
    if (!ShapeUtil::Equal(inst_a->shape(), elem_b->shape())) {
      return result;
    }
    auto idx_it = root_a_elem_idx.find(inst_a);
    if (idx_it == root_a_elem_idx.end()) {
      return result;
    }
    indices.push_back(idx_it->second);
  }
  result.subsumed = true;
  result.tuple_elem_indices = std::move(indices);
  return result;
}

}  // namespace

absl::StatusOr<bool> DeduplicateInlineCallBodies(HloModule* module) {
  // Count hoistable repeated calls per callee across the module.
  absl::flat_hash_map<HloComputation*, int> candidate_call_counts;
  for (HloComputation* comp : module->computations()) {
    for (HloInstruction* inst : comp->instructions()) {
      if (IsHoistableCandidateCall(inst)) {
        ++candidate_call_counts[inst->to_apply()];
      }
    }
  }

  // Filter callees eligible for inline-body deduplication: repeated pure
  // single-output computations containing at least one dot/conv where every
  // non-parameter instruction is matchable.
  struct EligibleCalleeInfo {
    std::vector<HloInstruction*> post_order;
    bool all_params_reach_root = false;
  };
  absl::flat_hash_map<const HloComputation*, EligibleCalleeInfo>
      eligible_callees;
  absl::flat_hash_map<const HloComputation*, bool> unsupported_cache;
  int64_t min_callee_dots = -1;

  for (const auto& [callee, count] : candidate_call_counts) {
    if (count < 2 || callee->HasSideEffect()) {
      continue;
    }
    const Shape& root_shape = callee->root_instruction()->shape();
    if (root_shape.IsTuple() || root_shape.IsToken()) {
      continue;
    }
    if (ContainsUnsupportedOpsForSplit(callee, unsupported_cache)) {
      continue;
    }
    std::vector<HloInstruction*> callee_po = callee->MakeInstructionPostOrder();
    int64_t dots = 0;
    bool all_matchable = true;
    for (const HloInstruction* inst : callee_po) {
      if (inst->opcode() == HloOpcode::kParameter) {
        continue;
      }
      if (!IsMatchableInternalOp(inst)) {
        all_matchable = false;
        break;
      }
      if (IsDotOrConvOp(inst->opcode())) {
        ++dots;
      }
    }
    if (!all_matchable || dots < 1) {
      continue;
    }
    if (min_callee_dots < 0 || dots < min_callee_dots) {
      min_callee_dots = dots;
    }
    eligible_callees.emplace(
        callee, EligibleCalleeInfo{std::move(callee_po),
                                   AllParametersReachRoot(callee)});
  }
  if (eligible_callees.empty()) {
    return false;
  }

  bool changed = false;

  const auto eq_computations = [](const HloComputation* lhs,
                                  const HloComputation* rhs) {
    return *lhs == *rhs;
  };

  for (HloComputation* parent : module->computations()) {
    if (parent->IsFusionComputation() || parent->IsAsyncComputation()) {
      continue;
    }
    std::vector<HloInstruction*> post_order =
        parent->MakeInstructionPostOrder();
    std::vector<HloInstruction*> calls;
    int64_t inline_dots = 0;
    for (HloInstruction* inst : post_order) {
      if (IsDotOrConvOp(inst->opcode())) {
        ++inline_dots;
      }
      if (IsHoistableCandidateCall(inst) && !inst->HasControlDependencies() &&
          eligible_callees.contains(inst->to_apply())) {
        calls.push_back(inst);
      }
    }
    if (calls.empty() || inline_dots < min_callee_dots) {
      continue;
    }

    // Index all matchable non-call instructions in parent by structural key.
    InstMatchMap parent_inst_map;
    parent_inst_map.reserve(post_order.size());
    for (HloInstruction* inst_p : post_order) {
      if (inst_p->opcode() == HloOpcode::kCall ||
          !IsMatchableInternalOp(inst_p)) {
        continue;
      }
      std::vector<const HloInstruction*> ops_p(inst_p->operands().begin(),
                                               inst_p->operands().end());
      parent_inst_map[ComputeMatchKey(inst_p, std::move(ops_p))].push_back(
          inst_p);
    }

    // Visit calls in parent post-order so chained layer replacements (layer 0
    // -> layer 1 -> ... -> layer N-1) cascade in a single linear pass.
    absl::flat_hash_map<const HloInstruction*, HloInstruction*> callee_to_parent;
    const auto eq_operands = [&](const HloInstruction* op_c,
                                 const HloInstruction* op_p) {
      auto it = callee_to_parent.find(op_c);
      return it != callee_to_parent.end() &&
             (it->second == op_p ||
              AreEquivalentZeroOperandOps(it->second, op_p));
    };

    for (HloInstruction* call : calls) {
      HloComputation* callee = call->to_apply();
      const EligibleCalleeInfo& info = eligible_callees.at(callee);
      callee_to_parent.clear();
      callee_to_parent.reserve(info.post_order.size());
      for (int64_t p = 0; p < call->operand_count(); ++p) {
        callee_to_parent.emplace(callee->parameter_instruction(p),
                                 call->mutable_operand(p));
      }

      bool matched_all = true;
      for (HloInstruction* inst_c : info.post_order) {
        if (inst_c->opcode() == HloOpcode::kParameter) {
          continue;
        }
        std::vector<const HloInstruction*> mapped_ops;
        mapped_ops.reserve(inst_c->operand_count());
        for (const HloInstruction* op_c : inst_c->operands()) {
          auto it = callee_to_parent.find(op_c);
          if (it == callee_to_parent.end()) {
            matched_all = false;
            break;
          }
          mapped_ops.push_back(it->second);
        }
        if (!matched_all) {
          break;
        }
        auto bucket_it =
            parent_inst_map.find(ComputeMatchKey(inst_c, std::move(mapped_ops)));
        if (bucket_it == parent_inst_map.end()) {
          matched_all = false;
          break;
        }
        HloInstruction* matched_p = nullptr;
        for (HloInstruction* inst_p : bucket_it->second) {
          if (inst_p == call || !FrontendAttributesEqual(inst_p, inst_c)) {
            continue;
          }
          if (inst_c->opcode() == HloOpcode::kBitcast &&
              !ShapeUtil::Equal(inst_p->shape(), inst_c->shape())) {
            continue;
          }
          if (inst_c->IdenticalIgnoringCommutativeOperandOrder(
                  *inst_p, eq_operands, eq_computations,
                  /*layout_sensitive=*/false, /*sharding_sensitive=*/true)) {
            matched_p = inst_p;
            break;
          }
        }
        if (matched_p == nullptr) {
          matched_all = false;
          break;
        }
        callee_to_parent.emplace(inst_c, matched_p);
      }

      if (!matched_all) {
        continue;
      }
      auto root_it = callee_to_parent.find(callee->root_instruction());
      if (root_it == callee_to_parent.end()) {
        continue;
      }
      HloInstruction* root_p = root_it->second;
      if (root_p == call ||
          (root_p->IsDead() && root_p != parent->root_instruction()) ||
          root_p->HasControlDependencies() || root_p->has_sharding() ||
          !ShapeUtil::Equal(call->shape(), root_p->shape())) {
        continue;
      }
      if (!info.all_params_reach_root && DependsOn(call, root_p)) {
        continue;
      }

      std::vector<HloInstruction*> root_p_users(root_p->users().begin(),
                                                root_p->users().end());
      ABSL_RETURN_IF_ERROR(root_p->ReplaceAllUsesWith(call));
      // Re-index direct users of root_p under their updated operands so the
      // next layer in a sequential chain immediately matches.
      for (HloInstruction* user : root_p_users) {
        if (user->opcode() == HloOpcode::kCall ||
            !IsMatchableInternalOp(user)) {
          continue;
        }
        std::vector<const HloInstruction*> ops_u(user->operands().begin(),
                                                 user->operands().end());
        parent_inst_map[ComputeMatchKey(user, std::move(ops_u))].push_back(
            user);
      }
      changed = true;
    }
  }

  return changed;
}

absl::StatusOr<bool> EliminateSubsumedCalls(HloModule* module) {
  absl::flat_hash_map<const HloComputation*, bool> unsupported_cache;
  absl::flat_hash_map<const HloComputation*, InstMatchMap> inst_map_cache;
  absl::flat_hash_map<SubsumptionCacheKey, SubsumptionResult> subsumption_cache;

  bool changed = false;

  for (HloComputation* parent : module->computations()) {
    if (parent->IsFusionComputation() || parent->IsAsyncComputation()) {
      continue;
    }
    std::vector<HloInstruction*> post_order =
        parent->MakeInstructionPostOrder();
    std::vector<HloInstruction*> candidate_calls;
    for (HloInstruction* inst : post_order) {
      if (IsHoistableCandidateCall(inst) && !inst->HasControlDependencies() &&
          !inst->to_apply()->HasSideEffect() &&
          !ContainsUnsupportedOpsForSplit(inst->to_apply(),
                                          unsupported_cache)) {
        candidate_calls.push_back(inst);
      }
    }
    if (candidate_calls.size() < 2) {
      continue;
    }

    SharedOperandIndex shared_operands(candidate_calls);
    absl::flat_hash_set<const HloInstruction*> removed_calls;
    for (HloInstruction* call_b : candidate_calls) {
      if (removed_calls.contains(call_b) || call_b->operand_count() == 0) {
        continue;
      }
      HloComputation* callee_b = call_b->to_apply();

      // Find candidate call_a sharing >= 2 non-trivial operands with call_b.
      absl::flat_hash_map<HloInstruction*, int> shared_counts;
      std::vector<HloInstruction*> seen_call_as;
      shared_operands.ForEachSharedOperand(call_b, [&](HloInstruction* call_a) {
        if (call_a == call_b || removed_calls.contains(call_a) ||
            call_a->to_apply() == callee_b) {
          return;
        }
        auto [it, inserted] = shared_counts.try_emplace(call_a, 0);
        if (inserted) seen_call_as.push_back(call_a);
        ++it->second;
      });

      for (HloInstruction* call_a : seen_call_as) {
        if (shared_counts.at(call_a) < 2) {
          continue;
        }
        // Build full parameter mapping; every used parameter of callee_b must
        // map to a matching operand of call_a.
        absl::flat_hash_map<const HloInstruction*, int64_t> first_idx_a;
        first_idx_a.reserve(call_a->operand_count());
        for (int64_t p_a = 0; p_a < call_a->operand_count(); ++p_a) {
          first_idx_a.try_emplace(call_a->operand(p_a), p_a);
        }
        ParamMap param_map;
        param_map.reserve(call_b->operand_count());
        bool all_used_params_mapped = true;
        for (int64_t p_b = 0; p_b < call_b->operand_count(); ++p_b) {
          auto it = first_idx_a.find(call_b->operand(p_b));
          if (it != first_idx_a.end()) {
            param_map.emplace_back(p_b, it->second);
          } else if (callee_b->parameter_instruction(p_b)->user_count() > 0) {
            all_used_params_mapped = false;
            break;
          }
        }
        if (!all_used_params_mapped || param_map.empty()) {
          continue;
        }

        HloComputation* callee_a = call_a->to_apply();
        SubsumptionCacheKey key{callee_a, callee_b, param_map};
        auto [cache_it, inserted] = subsumption_cache.try_emplace(key);
        if (inserted) {
          cache_it->second = AnalyzeCallSubsumption(callee_a, callee_b,
                                                    param_map, inst_map_cache);
        }
        const SubsumptionResult& res = cache_it->second;
        if (!res.subsumed) {
          continue;
        }

        // Cycle safety: verify call_a does not transitively depend on call_b.
        // Fast path: if every operand of call_a is also an operand of call_b
        // (and call_a has no control deps), a cycle is impossible in a DAG.
        bool all_a_ops_in_b = !call_a->HasControlDependencies();
        if (all_a_ops_in_b) {
          absl::flat_hash_set<const HloInstruction*> b_ops(
              call_b->operands().begin(), call_b->operands().end());
          for (const HloInstruction* op_a : call_a->operands()) {
            if (!b_ops.contains(op_a)) {
              all_a_ops_in_b = false;
              break;
            }
          }
        }
        if (!all_a_ops_in_b && DependsOn(call_a, call_b)) {
          continue;
        }

        HloInstruction* replacement = nullptr;
        if (res.is_direct_root) {
          replacement = call_a;
        } else if (res.direct_tuple_idx >= 0) {
          replacement = FindOrCreateGte(parent, call_a, res.direct_tuple_idx);
        } else {
          std::vector<HloInstruction*> elems;
          elems.reserve(res.tuple_elem_indices.size());
          for (int64_t idx : res.tuple_elem_indices) {
            elems.push_back(FindOrCreateGte(parent, call_a, idx));
          }
          replacement = parent->AddInstruction(
              HloInstruction::CreateTuple(elems));
        }

        ABSL_RETURN_IF_ERROR(call_b->ReplaceAllUsesWith(replacement));
        removed_calls.insert(call_b);
        ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(call_b));
        changed = true;
        break;
      }
    }
  }

  if (changed) {
    ABSL_RETURN_IF_ERROR(module->RemoveUnusedComputations());
  }
  return changed;
}

absl::StatusOr<bool> HoistSharedCallSubgraphs(HloModule* module) {
  constexpr int kMaxHoistIterations = 16;
  bool changed = false;

  for (int iter = 0; iter < kMaxHoistIterations; ++iter) {
    // Gather caller counts and verify which callees can safely expand outputs.
    absl::flat_hash_map<const HloComputation*, int> all_caller_counts;
    absl::flat_hash_map<const HloComputation*, int> candidate_call_counts;
    absl::flat_hash_map<const HloComputation*, bool> callee_a_eligible;
    for (const HloComputation* comp : module->computations()) {
      for (const HloInstruction* inst : comp->instructions()) {
        for (const HloComputation* sub : inst->called_computations()) {
          ++all_caller_counts[sub];
          auto [it, inserted] = callee_a_eligible.try_emplace(sub, true);
          if (inst->opcode() != HloOpcode::kCall || inst->has_sharding()) {
            it->second = false;
          }
        }
        if (IsHoistableCandidateCall(inst)) {
          ++candidate_call_counts[inst->to_apply()];
        }
      }
    }

    absl::flat_hash_map<const HloComputation*, bool> unsupported_cache;
    auto is_splittable_repeated_call = [&](const HloInstruction* inst) {
      if (!IsHoistableCandidateCall(inst)) {
        return false;
      }
      const HloComputation* callee = inst->to_apply();
      auto cnt_it = candidate_call_counts.find(callee);
      if (cnt_it == candidate_call_counts.end() || cnt_it->second < 2) {
        return false;
      }
      return !ContainsUnsupportedOpsForSplit(callee, unsupported_cache);
    };

    // Discover paired calls (call_A, call_B) across all non-fusion/non-async
    // computations, grouped by (callee_a, callee_b).
    struct RawPair {
      CallPair pair;
      ParamMap param_map;
    };
    absl::flat_hash_map<std::pair<HloComputation*, HloComputation*>,
                        std::vector<RawPair>>
        pairs_by_callees;
    std::vector<std::pair<HloComputation*, HloComputation*>> callee_pair_order;

    for (HloComputation* parent : module->computations()) {
      if (parent->IsFusionComputation() || parent->IsAsyncComputation()) {
        continue;
      }
      std::vector<HloInstruction*> post_order =
          parent->MakeInstructionPostOrder();
      absl::flat_hash_map<const HloInstruction*, int64_t> post_order_idx;
      post_order_idx.reserve(post_order.size());
      std::vector<HloInstruction*> candidate_calls;
      for (int64_t idx = 0; idx < static_cast<int64_t>(post_order.size());
           ++idx) {
        HloInstruction* inst = post_order[idx];
        post_order_idx.emplace(inst, idx);
        if (is_splittable_repeated_call(inst)) {
          candidate_calls.push_back(inst);
        }
      }
      if (candidate_calls.size() < 2) {
        continue;
      }

      SharedOperandIndex shared_operands(candidate_calls);

      // Match each call_B to the preceding call_A sharing the most non-trivial
      // operands per distinct callee_a (requiring >= 2 shared non-trivial
      // operands and tie-breaking by earliest post-order index). Grouping per
      // callee_a ensures that after (FWD, BWD2) is hoisted, a subsequent
      // iteration can still discover and hoist (BWD1, BWD2).
      for (HloInstruction* call_b : candidate_calls) {
        const int64_t idx_b = post_order_idx.at(call_b);
        absl::flat_hash_map<HloInstruction*, int> shared_counts;
        shared_operands.ForEachSharedOperand(
            call_b, [&](HloInstruction* call_a) {
              if (post_order_idx.at(call_a) < idx_b &&
                  callee_a_eligible[call_a->to_apply()]) {
                ++shared_counts[call_a];
              }
            });

        struct BestForCallee {
          HloInstruction* call_a = nullptr;
          int shared = 0;
          int64_t idx_a = 0;
        };
        absl::flat_hash_map<HloComputation*, BestForCallee> best_per_callee;
        std::vector<HloComputation*> seen_callees;
        for (const auto& [call_a, count] : shared_counts) {
          if (count < 2) {
            continue;
          }
          HloComputation* ca = call_a->to_apply();
          const int64_t idx_a = post_order_idx.at(call_a);
          auto [it, inserted] = best_per_callee.try_emplace(ca);
          if (inserted) {
            seen_callees.push_back(ca);
            it->second = BestForCallee{call_a, count, idx_a};
          } else if (count > it->second.shared ||
                     (count == it->second.shared && idx_a < it->second.idx_a)) {
            it->second = BestForCallee{call_a, count, idx_a};
          }
        }

        // `shared_counts` is pointer-keyed; order callees by their best call
        // site so the discovered pairs do not depend on hash iteration order.
        absl::c_sort(seen_callees, [&](HloComputation* x, HloComputation* y) {
          return best_per_callee.at(x).idx_a < best_per_callee.at(y).idx_a;
        });
        for (HloComputation* ca : seen_callees) {
          HloInstruction* best_call_a = best_per_callee.at(ca).call_a;

          // Compute full shared parameter mapping (including scalars).
          absl::flat_hash_map<const HloInstruction*, int64_t> first_idx_a;
          first_idx_a.reserve(best_call_a->operand_count());
          for (int64_t p_a = 0; p_a < best_call_a->operand_count(); ++p_a) {
            first_idx_a.try_emplace(best_call_a->operand(p_a), p_a);
          }
          ParamMap param_map;
          for (int64_t p_b = 0; p_b < call_b->operand_count(); ++p_b) {
            auto it = first_idx_a.find(call_b->operand(p_b));
            if (it != first_idx_a.end()) {
              param_map.emplace_back(p_b, it->second);
            }
          }
          if (param_map.empty()) {
            continue;
          }

          auto key = std::make_pair(ca, call_b->to_apply());
          auto [bucket_it, inserted] = pairs_by_callees.try_emplace(key);
          if (inserted) {
            callee_pair_order.push_back(key);
          }
          bucket_it->second.push_back(
              RawPair{CallPair{parent, best_call_a, call_b},
                      std::move(param_map)});
        }
      }
    }

    // Build PairedGroups (grouping by exact ParamMap and merging supersets into
    // dominant groups) and pick the highest-scoring hoistable group.
    std::optional<PairedGroup> best_group;
    std::optional<HoistAnalysis> best_analysis;

    for (const auto& callee_pair : callee_pair_order) {
      const auto& raw_pairs = pairs_by_callees.at(callee_pair);
      if (raw_pairs.size() < 2) {
        continue;
      }

      // Sub-group by exact ParamMap.
      std::vector<PairedGroup> subgroups;
      absl::flat_hash_map<ParamMap, size_t> sig_to_idx;
      for (const RawPair& rp : raw_pairs) {
        auto [it, inserted] =
            sig_to_idx.try_emplace(rp.param_map, subgroups.size());
        if (inserted) {
          subgroups.push_back(PairedGroup{callee_pair.first, callee_pair.second,
                                          rp.param_map, {rp.pair}});
        } else {
          subgroups[it->second].pairs.push_back(rp.pair);
        }
      }

      // Sort larger subgroups first, then merge any smaller subgroup whose
      // ParamMap is a superset of a larger subgroup's ParamMap.
      std::stable_sort(subgroups.begin(), subgroups.end(),
                       [](const PairedGroup& a, const PairedGroup& b) {
                         if (a.pairs.size() != b.pairs.size()) {
                           return a.pairs.size() > b.pairs.size();
                         }
                         return a.param_map.size() > b.param_map.size();
                       });
      std::vector<bool> merged(subgroups.size(), false);
      for (size_t i = 1; i < subgroups.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
          if (!merged[j] && subgroups[j].pairs.size() >= 2 &&
              IsParamMapSubset(subgroups[j].param_map,
                               subgroups[i].param_map)) {
            subgroups[j].pairs.insert(subgroups[j].pairs.end(),
                                      subgroups[i].pairs.begin(),
                                      subgroups[i].pairs.end());
            merged[i] = true;
            break;
          }
        }
      }

      for (size_t i = 0; i < subgroups.size(); ++i) {
        if (merged[i]) {
          continue;
        }
        PairedGroup& group = subgroups[i];
        if (group.callee_a == group.callee_b) {
          absl::flat_hash_set<const HloInstruction*> call_a_set;
          for (const CallPair& cp : group.pairs) {
            call_a_set.insert(cp.call_a);
          }
          std::vector<CallPair> disjoint;
          disjoint.reserve(group.pairs.size());
          for (const CallPair& cp : group.pairs) {
            if (!call_a_set.contains(cp.call_b)) {
              disjoint.push_back(cp);
            }
          }
          group.pairs = std::move(disjoint);
        }
        if (group.pairs.size() < 2) {
          continue;
        }
        std::optional<HoistAnalysis> analysis = AnalyzePairedGroup(group);
        if (!analysis.has_value()) {
          continue;
        }
        if (!best_analysis.has_value() ||
            analysis->score > best_analysis->score) {
          best_group = std::move(group);
          best_analysis = std::move(analysis);
        }
      }
    }

    if (!best_group.has_value() || !best_analysis.has_value()) {
      break;
    }

    // Apply the winning hoist rewrite.
    PairedGroup& group = *best_group;
    HoistAnalysis& analysis = *best_analysis;
    HloComputation* callee_a = group.callee_a;
    HloComputation* callee_b = group.callee_b;

    absl::flat_hash_set<const HloInstruction*> call_b_set;
    call_b_set.reserve(group.pairs.size());
    for (const CallPair& cp : group.pairs) {
      call_b_set.insert(cp.call_b);
    }

    // Step 1: Clone callee_b if it has unpaired callers or aliases callee_a.
    // Cloning before modifying callee_a keeps target_b's original root shape.
    const bool need_clone_b =
        (callee_b == callee_a) ||
        (all_caller_counts[callee_b] > static_cast<int>(group.pairs.size()));
    HloComputation* target_b = callee_b;
    if (need_clone_b) {
      HloCloneContext clone_ctx(module, "hoisted");
      target_b = module->DeepCloneComputation(callee_b, &clone_ctx);
      for (FrontierItem& item : analysis.frontier_items) {
        for (HloInstruction*& inst_b : item.insts_b) {
          inst_b = clone_ctx.GetInstruction(inst_b);
        }
      }
    }

    // Step 2: Append missing frontier outputs to callee_a's root tuple and
    // update all callers of callee_a (except call_b_set if callee_a==callee_b).
    HloInstruction* old_root_a = callee_a->root_instruction();
    const bool was_tuple_root = (old_root_a->opcode() == HloOpcode::kTuple);
    const int64_t orig_tuple_size =
        was_tuple_root ? old_root_a->operand_count() : 1;

    std::vector<HloInstruction*> new_root_elements;
    absl::flat_hash_map<const HloInstruction*, int64_t> elem_to_idx;
    if (was_tuple_root) {
      new_root_elements.reserve(orig_tuple_size +
                                analysis.frontier_items.size());
      for (int64_t i = 0; i < orig_tuple_size; ++i) {
        HloInstruction* elem = old_root_a->mutable_operand(i);
        new_root_elements.push_back(elem);
        elem_to_idx.try_emplace(elem, i);
      }
    } else {
      new_root_elements.reserve(1 + analysis.frontier_items.size());
      new_root_elements.push_back(old_root_a);
      elem_to_idx.try_emplace(old_root_a, 0);
    }

    for (FrontierItem& item : analysis.frontier_items) {
      auto [it, inserted] = elem_to_idx.try_emplace(
          item.inst_a, static_cast<int64_t>(new_root_elements.size()));
      if (inserted) {
        new_root_elements.push_back(item.inst_a);
      }
      item.out_idx = it->second;
    }

    const bool callee_a_root_changed =
        !was_tuple_root ||
        static_cast<int64_t>(new_root_elements.size()) > orig_tuple_size;
    if (callee_a_root_changed) {
      HloInstruction* new_root_a = callee_a->AddInstruction(
          HloInstruction::CreateTuple(new_root_elements));
      callee_a->set_root_instruction(new_root_a,
                                     /*accept_different_shape=*/true);
      const Shape& new_root_shape = new_root_a->shape();

      absl::flat_hash_map<HloInstruction*, HloInstruction*> old_call_a_to_new;
      for (HloComputation* comp : module->computations()) {
        std::vector<HloInstruction*> callers_in_comp;
        for (HloInstruction* inst : comp->instructions()) {
          if (inst->opcode() == HloOpcode::kCall &&
              inst->to_apply() == callee_a) {
            if (callee_b == callee_a && call_b_set.contains(inst)) {
              continue;
            }
            callers_in_comp.push_back(inst);
          }
        }
        for (HloInstruction* call_a : callers_in_comp) {
          HloInstruction* new_call_a = comp->AddInstruction(
              HloInstruction::CreateCall(new_root_shape, call_a->operands(),
                                         callee_a));
          new_call_a->set_frontend_attributes(call_a->frontend_attributes());
          new_call_a->set_metadata(call_a->metadata());
          ABSL_RETURN_IF_ERROR(TransferControlDeps(call_a, new_call_a));

          if (!was_tuple_root) {
            HloInstruction* orig_val = comp->AddInstruction(
                HloInstruction::CreateGetTupleElement(new_call_a, 0));
            ABSL_RETURN_IF_ERROR(call_a->ReplaceAllUsesWith(orig_val));
            ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(call_a));
          } else {
            bool all_gte_users = (call_a != comp->root_instruction());
            if (all_gte_users) {
              for (const HloInstruction* user : call_a->users()) {
                if (user->opcode() != HloOpcode::kGetTupleElement) {
                  all_gte_users = false;
                  break;
                }
              }
            }
            if (all_gte_users) {
              ABSL_RETURN_IF_ERROR(
                  call_a->ReplaceAllUsesWithDifferentShape(new_call_a));
              ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(call_a));
            } else {
              std::vector<HloInstruction*> orig_elems;
              orig_elems.reserve(orig_tuple_size);
              for (int64_t i = 0; i < orig_tuple_size; ++i) {
                orig_elems.push_back(comp->AddInstruction(
                    HloInstruction::CreateGetTupleElement(new_call_a, i)));
              }
              HloInstruction* orig_tuple =
                  comp->AddInstruction(HloInstruction::CreateTuple(orig_elems));
              ABSL_RETURN_IF_ERROR(call_a->ReplaceAllUsesWith(orig_tuple));
              ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(call_a));
            }
          }
          old_call_a_to_new.emplace(call_a, new_call_a);
        }
      }

      for (CallPair& cp : group.pairs) {
        cp.call_a = old_call_a_to_new.at(cp.call_a);
      }
      ABSL_RETURN_IF_ERROR(CleanupDeadInstructions(callee_a).status());
    }

    // Step 3: Add hoisted parameters to target_b, replace frontier ops, clean
    // up dead recomputed ops, and wire GTE(call_a, out_idx) -> call_b.
    for (const FrontierItem& item : analysis.frontier_items) {
      int64_t new_param_num = target_b->num_parameters();
      HloInstruction* p_new =
          target_b->AddParameter(HloInstruction::CreateParameter(
              new_param_num, item.inst_a->shape(),
              absl::StrCat("hoisted.", new_param_num)));
      for (HloInstruction* inst_b : item.insts_b) {
        ABSL_RETURN_IF_ERROR(inst_b->ReplaceAllUsesWith(p_new));
      }
    }
    ABSL_RETURN_IF_ERROR(CleanupDeadInstructions(target_b).status());

    const Shape& target_b_root_shape = target_b->root_instruction()->shape();
    for (CallPair& cp : group.pairs) {
      HloComputation* comp = cp.parent;
      std::vector<HloInstruction*> new_operands(cp.call_b->operands().begin(),
                                                cp.call_b->operands().end());
      new_operands.reserve(new_operands.size() +
                           analysis.frontier_items.size());
      for (const FrontierItem& item : analysis.frontier_items) {
        HloInstruction* gte = FindOrCreateGte(comp, cp.call_a, item.out_idx);
        new_operands.push_back(gte);
      }
      HloInstruction* new_call_b =
          comp->AddInstruction(HloInstruction::CreateCall(
              target_b_root_shape, new_operands, target_b));
      new_call_b->set_frontend_attributes(cp.call_b->frontend_attributes());
      new_call_b->set_metadata(cp.call_b->metadata());
      ABSL_RETURN_IF_ERROR(TransferControlDeps(cp.call_b, new_call_b));
      ABSL_RETURN_IF_ERROR(cp.call_b->ReplaceAllUsesWith(new_call_b));
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(cp.call_b));
    }

    changed = true;
  }

  if (changed) {
    ABSL_RETURN_IF_ERROR(module->RemoveUnusedComputations());
  }
  return changed;
}

bool HloModuleSplitter::ShouldSplitCall(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kCall || IsManualShardyCall(inst)) {
    return false;
  }
  return parallel::HasXlaLateInlineableAttr(inst) ||
         inst->has_frontend_attribute("compilation_unit");
}

absl::StatusOr<bool> HloModuleSplitter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  submodules_.clear();
  bool changed = false;
  absl::flat_hash_map<HloComputation*, HloModule*> extracted_modules;
  NameUniquer name_uniquer(".");

  // We use post-order to process callees before callers.
  std::vector<HloComputation*> computations =
      module->MakeComputationPostOrder(execution_threads);

  auto is_candidate_call = [this](const HloInstruction* inst) {
    if (ShouldSplitCall(inst)) {
      return true;
    }
    return constrain_layouts_ && IsAdditionalGpuSplittableCall(inst);
  };

  // Count how many splittable calls target each callee computation, and track
  // whether any call site carries explicit late-inline / compilation_unit
  // attributes.
  absl::flat_hash_map<const HloComputation*, int> call_counts;
  absl::flat_hash_set<const HloComputation*> has_explicit_late_call;
  absl::flat_hash_map<const HloComputation*, std::vector<const HloInstruction*>>
      all_callers;
  for (const HloComputation* comp : module->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      for (const HloComputation* sub : inst->called_computations()) {
        all_callers[sub].push_back(inst);
      }
    }
  }
  for (HloComputation* comp : computations) {
    for (HloInstruction* inst : comp->instructions()) {
      if (is_candidate_call(inst)) {
        const HloComputation* callee = inst->to_apply();
        ++call_counts[callee];
        if (ShouldSplitCall(inst)) {
          has_explicit_late_call.insert(callee);
        }
      }
    }
  }

  // Filter callees before mutating the module.
  absl::flat_hash_set<const HloComputation*> splittable_callees;
  absl::flat_hash_map<const HloComputation*, bool> always_unsupported_cache;
  absl::flat_hash_map<const HloComputation*, bool> unsupported_cache;
  absl::flat_hash_map<const HloComputation*, bool> collective_cache;
  absl::flat_hash_map<const HloComputation*, bool> dot_or_conv_cache;
  const int additional_min_insts = std::max(min_instruction_count_, 64);
  for (const auto& [callee, count] : call_counts) {
    if (count < min_call_count_) {
      VLOG(2) << "HloModuleSplitter: skip " << callee->name() << " (count="
              << count << " < " << min_call_count_ << ")";
      continue;
    }
    const bool explicit_late = has_explicit_late_call.contains(callee);
    const int required_insts =
        explicit_late ? min_instruction_count_ : additional_min_insts;
    if (required_insts > 0) {
      absl::flat_hash_set<const HloComputation*> visited;
      int eff_insts = CountEffectiveInstructions(callee, required_insts, visited);
      if (eff_insts < required_insts) {
        VLOG(1) << "HloModuleSplitter: skip " << callee->name() << " (count="
                << count << ", explicit_late=" << explicit_late
                << ", eff_insts=" << eff_insts << " < " << required_insts
                << ")";
        continue;
      }
    }
    if (!explicit_late && !ContainsMatchingOp(
                              callee,
                              [](const HloInstruction* op) {
                                return IsDotOrConvOp(op->opcode());
                              },
                              dot_or_conv_cache)) {
      VLOG(1) << "HloModuleSplitter: skip " << callee->name() << " (count="
              << count << ", no dot/conv)";
      continue;
    }
    if (constrain_layouts_ &&
        ContainsAlwaysUnsupportedOpsForSplit(callee,
                                             always_unsupported_cache)) {
      VLOG(1) << "HloModuleSplitter: skip " << callee->name() << " (count="
              << count << ", always-unsupported op inside callee)";
      continue;
    }
    if (skip_collectives_ &&
        ContainsUnsupportedOpsForSplit(callee, unsupported_cache)) {
      VLOG(1) << "HloModuleSplitter: skip " << callee->name() << " (count="
              << count << ", unsupported op inside callee)";
      continue;
    }
    VLOG(1) << "HloModuleSplitter: split callee " << callee->name()
            << " (count=" << count << ", explicit_late=" << explicit_late
            << ", insts=" << callee->instruction_count() << ")";
    splittable_callees.insert(callee);
  }
  if (splittable_callees.empty()) {
    VLOG(1) << "HloModuleSplitter: no splittable callees in " << module->name()
            << " (candidates=" << call_counts.size() << ")";
    return false;
  }

  // In GPU MultiModule mode (`constrain_layouts_`), identify tuple outputs of
  // each splittable callee that ZERO callers ever access, so submodules don't
  // waste time compiling globally dead outputs.
  absl::flat_hash_map<const HloComputation*, PrunedTupleOutputs>
      pruned_outputs_map;
  if (constrain_layouts_) {
    for (const HloComputation* callee : splittable_callees) {
      if (ContainsCollectiveOpsForSplit(callee, collective_cache)) {
        continue;
      }
      const HloInstruction* root = callee->root_instruction();
      if (root->opcode() != HloOpcode::kTuple || root->operand_count() <= 1) {
        continue;
      }
      auto callers_it = all_callers.find(callee);
      if (callers_it == all_callers.end() || callers_it->second.empty()) {
        continue;
      }
      bool all_gte_only = true;
      absl::flat_hash_set<int64_t> used_indices;
      for (const HloInstruction* caller : callers_it->second) {
        if (!is_candidate_call(caller) ||
            caller == caller->parent()->root_instruction()) {
          all_gte_only = false;
          break;
        }
        for (const HloInstruction* user : caller->users()) {
          if (user->opcode() != HloOpcode::kGetTupleElement) {
            all_gte_only = false;
            break;
          }
          used_indices.insert(user->tuple_index());
        }
        if (!all_gte_only) {
          break;
        }
      }
      if (!all_gte_only || used_indices.empty() ||
          static_cast<int64_t>(used_indices.size()) >= root->operand_count()) {
        continue;
      }
      PrunedTupleOutputs pruned;
      pruned.kept_old_indices.assign(used_indices.begin(), used_indices.end());
      std::sort(pruned.kept_old_indices.begin(), pruned.kept_old_indices.end());
      for (int64_t new_idx = 0;
           new_idx < static_cast<int64_t>(pruned.kept_old_indices.size());
           ++new_idx) {
        pruned.old_to_new_index[pruned.kept_old_indices[new_idx]] = new_idx;
      }
      pruned_outputs_map.emplace(callee, std::move(pruned));
    }
  }

  for (HloComputation* comp : computations) {
    std::vector<HloInstruction*> instructions =
        comp->MakeInstructionPostOrder();
    for (HloInstruction* inst : instructions) {
      if (is_candidate_call(inst) &&
          splittable_callees.contains(inst->to_apply())) {
        HloComputation* callee = inst->to_apply();
        auto pruned_it = pruned_outputs_map.find(callee);
        const PrunedTupleOutputs* pruned_outputs =
            pruned_it != pruned_outputs_map.end() ? &pruned_it->second
                                                  : nullptr;

        auto [map_it, inserted] =
            extracted_modules.try_emplace(callee, nullptr);
        if (inserted) {
          std::optional<std::string> compilation_unit =
              inst->get_frontend_attribute("compilation_unit");
          std::string base_name =
              (compilation_unit.has_value() && !compilation_unit->empty())
                  ? *std::move(compilation_unit)
                  : std::string(callee->name());
          std::string name = name_uniquer.GetUniqueName(base_name);

          auto sub_module = std::make_unique<HloModule>(name, module->config());
          sub_module->set_frontend_attributes(module->frontend_attributes());
          HloCloneContext context(sub_module.get());
          HloComputation* cloned_callee =
              sub_module->DeepCloneComputation(callee, &context);
          if (pruned_outputs != nullptr) {
            HloInstruction* old_root = cloned_callee->root_instruction();
            std::vector<HloInstruction*> new_elements;
            new_elements.reserve(pruned_outputs->kept_old_indices.size());
            for (int64_t old_idx : pruned_outputs->kept_old_indices) {
              new_elements.push_back(old_root->mutable_operand(old_idx));
            }
            HloInstruction* new_root = cloned_callee->AddInstruction(
                HloInstruction::CreateTuple(new_elements));
            cloned_callee->set_root_instruction(
                new_root, /*accept_different_shape=*/true);
            ABSL_RETURN_IF_ERROR(
                CleanupDeadInstructions(cloned_callee).status());
          }
          sub_module->ReplaceEntryComputation(cloned_callee);
          cloned_callee->root_instruction()->add_frontend_attribute(
              "xla_split_submodule", "true");
          if (pruned_outputs != nullptr) {
            ABSL_RETURN_IF_ERROR(sub_module->RemoveUnusedComputations());
          }
          if (constrain_layouts_) {
            sub_module->mutable_entry_computation_layout()
                ->SetToDefaultLayout();
          }
          // Populate the submodule's stack frames for any instructions cloned
          // with non-zero stack_frame_id metadata.
          sub_module->CanonicalizeStackFrameIds(module->stack_frames().proto());
          map_it->second = sub_module.get();
          submodules_.push_back(std::move(sub_module));
        }

        // Replace call with custom-call.
        std::vector<HloInstruction*> operands;
        operands.reserve(inst->operand_count());
        if (constrain_layouts_) {
          // Layout constraints on the custom-call already pin operand shapes to
          // default layouts, and RunPreSchedulingCopyInsertion runs after
          // HloModuleStitcher, so boundary copies are unnecessary and would
          // otherwise fuse into extra D2D copies on GPU.
          for (HloInstruction* operand : inst->operands()) {
            operands.push_back(operand);
          }
        } else {
          for (HloInstruction* operand : inst->operands()) {
            ABSL_ASSIGN_OR_RETURN(HloInstruction * copy,
                                  CreateBoundaryCopy(comp, operand));
            operands.push_back(copy);
          }
        }

        HloCustomCallInstruction* custom_call = nullptr;
        if (constrain_layouts_) {
          const Shape& raw_result_shape =
              pruned_outputs != nullptr
                  ? map_it->second->entry_computation()
                        ->root_instruction()
                        ->shape()
                  : inst->shape();
          Shape constrained_result_shape =
              LayoutUtil::GetWithDefaultLayout(raw_result_shape);
          std::vector<Shape> operand_shapes_with_layout;
          operand_shapes_with_layout.reserve(operands.size());
          for (const HloInstruction* operand : operands) {
            operand_shapes_with_layout.push_back(
                LayoutUtil::GetWithDefaultLayout(operand->shape()));
          }
          custom_call = Cast<HloCustomCallInstruction>(
              comp->AddInstruction(HloInstruction::CreateCustomCall(
                  constrained_result_shape, operands,
                  kMultiModuleCustomCallTarget, operand_shapes_with_layout,
                  /*opaque=*/"",
                  CustomCallApiVersion::API_VERSION_STATUS_RETURNING_UNIFIED)));
        } else {
          custom_call = Cast<HloCustomCallInstruction>(
              comp->AddInstruction(HloInstruction::CreateCustomCall(
                  inst->shape(), operands, kMultiModuleCustomCallTarget,
                  /*opaque=*/"",
                  CustomCallApiVersion::API_VERSION_STATUS_RETURNING_UNIFIED)));
        }
        custom_call->set_raw_backend_config_string(map_it->second->name());

        if (map_it->second->entry_computation()->HasSideEffect() ||
            ContainsCollectiveOpsForSplit(callee, collective_cache)) {
          custom_call->set_custom_call_has_side_effect(true);
        }
        custom_call->set_frontend_attributes(inst->frontend_attributes());
        if (constrain_layouts_) {
          custom_call->set_frontend_attribute(kMultiModuleInlineAttr, "true");
        }
        custom_call->set_metadata(inst->metadata());

        if (pruned_outputs != nullptr) {
          for (HloInstruction* user : inst->users()) {
            user->set_tuple_index(
                pruned_outputs->old_to_new_index.at(user->tuple_index()));
          }
          ABSL_RETURN_IF_ERROR(
              comp->ReplaceInstructionWithDifferentShape(
                      inst, custom_call, /*preserve_sharding=*/false,
                      /*relay_control_dependency=*/true,
                      /*remove_unused_operands=*/true,
                      /*preserve_frontend_attributes=*/false)
                  .status());
        } else {
          ABSL_RETURN_IF_ERROR(
              comp->ReplaceInstruction(inst, custom_call,
                                       /*preserve_sharding=*/false,
                                       /*relay_control_dependency=*/true,
                                       /*remove_unused_operands=*/true,
                                       /*preserve_frontend_attributes=*/false)
                  .status());
        }
        changed = true;
      }
    }
  }

  return changed;
}

}  // namespace xla

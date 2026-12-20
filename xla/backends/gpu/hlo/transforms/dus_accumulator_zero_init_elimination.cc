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

#include "xla/backends/gpu/hlo/transforms/dus_accumulator_zero_init_elimination.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/fast_autotune.h"
#include "xla/hlo/analysis/while_loop_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// Matches broadcast(scalar_constant) through layout-only wrappers
// (bitcast/copy/reshape) above the broadcast and convert-like casts below it.
// Strictly wider than hlo_query::IsBroadcastOfScalarConstant.
bool IsBroadcastOfScalarConstantThroughLayoutWrappers(const HloInstruction* h) {
  while (h->opcode() == HloOpcode::kBitcast ||
         h->opcode() == HloOpcode::kCopy ||
         h->opcode() == HloOpcode::kReshape) {
    h = h->operand(0);
  }
  return h->opcode() == HloOpcode::kBroadcast &&
         hlo_query::IsScalarConstant(hlo_query::StripCastLike(h->operand(0)));
}

// Init value is irrelevant; soundness comes from the dead-input check.
bool IsInitReplaceable(const HloInstruction* init) {
  if (IsBroadcastOfScalarConstantThroughLayoutWrappers(init)) {
    return true;
  }
  if (init->opcode() == HloOpcode::kFusion && init->operand_count() == 0) {
    return IsBroadcastOfScalarConstantThroughLayoutWrappers(
        init->fused_expression_root());
  }
  if (init->opcode() == HloOpcode::kGetTupleElement) {
    const HloInstruction* fusion = init->operand(0);
    if (fusion->opcode() == HloOpcode::kFusion &&
        fusion->operand_count() == 0) {
      const HloInstruction* root = fusion->fused_expression_root();
      if (root->opcode() == HloOpcode::kTuple) {
        return IsBroadcastOfScalarConstantThroughLayoutWrappers(
            root->operand(init->tuple_index()));
      }
    }
  }
  return false;
}

// Holds the subset of while-loop facts this pass needs. We don't reuse
// while_loop_unroller's WhileLoopConfig because we want a mutable while_instr
// and don't need the `init` field.
struct CandidateLoop {
  HloInstruction* while_instr;
  int64_t trip_count;
  int64_t induction_var_idx;
};

// A range covering both endpoints is insufficient: intermediate iterations
// can repeat or skip slots, e.g. select(i == 0, 0, n - 1). Prove a bijection
// between the iterations and tiles for forward, reverse and tiled scans.
bool CoversTape(const HloInstruction* dus, const HloInstruction* fusion,
                const CandidateLoop& cfg) {
  auto unwrap = [&](const HloInstruction* v) {
    if (fusion != nullptr && v->opcode() == HloOpcode::kParameter &&
        v->parent() == fusion->fused_instructions_computation()) {
      return fusion->operand(v->parameter_number());
    }
    return v;
  };
  auto is_iv = [&](const HloInstruction* v) {
    v = unwrap(v);
    return v->opcode() == HloOpcode::kGetTupleElement &&
           v->operand(0) ==
               cfg.while_instr->while_body()->parameter_instruction(0) &&
           v->tuple_index() == cfg.induction_var_idx;
  };
  auto constant = [&](const HloInstruction* v, int64_t expected) {
    v = unwrap(v);
    return v->opcode() == HloOpcode::kConstant &&
           LiteralUtil::LiteralAsScalarInt64(v->literal()) == expected;
  };
  const Shape& input = dus->shape();
  const Shape& update = dus->operand(1)->shape();
  if (input.is_dynamic() || update.is_dynamic()) {
    return false;
  }
  bool found = false;
  for (int64_t d = 0; d < input.dimensions().size(); ++d) {
    int64_t extent = input.dimensions(d);
    int64_t tile = update.dimensions(d);
    // Full dimensions have clamped offset zero regardless of the index.
    if (tile == extent) {
      continue;
    }
    if (found || tile <= 0 || extent % tile != 0 ||
        extent / tile != cfg.trip_count) {
      return false;
    }
    found = true;
    const HloInstruction* index = unwrap(dus->operand(2 + d));
    PrimitiveType type = index->shape().element_type();
    if (type != S64 && (type != S32 || extent > INT32_MAX)) {
      return false;
    }
    if (tile != 1) {
      if (index->opcode() != HloOpcode::kMultiply ||
          !constant(index->operand(1), tile)) {
        return false;
      }
      index = unwrap(index->operand(0));
    }
    if (!is_iv(index) && !(index->opcode() == HloOpcode::kSubtract &&
                           constant(index->operand(0), cfg.trip_count - 1) &&
                           is_iv(index->operand(1)))) {
      return false;
    }
  }
  return found;
}

// Follow a single dataflow path. An extra use of the old tape *or* of a
// partially updated tape can expose an unwritten element.
const HloInstruction* SkipBitcasts(const HloInstruction* value) {
  while (value->opcode() == HloOpcode::kBitcast && value->user_count() == 1) {
    value = value->operand(0);
  }
  return value;
}

bool SlotIsDeadInput(int64_t slot, const CandidateLoop& cfg) {
  const HloComputation* body = cfg.while_instr->while_body();
  const HloInstruction* root = body->root_instruction();
  if (root->opcode() != HloOpcode::kTuple) {
    return false;
  }
  for (const HloInstruction* u :
       cfg.while_instr->while_condition()->parameter_instruction(0)->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement ||
        u->tuple_index() == slot) {
      return false;
    }
  }
  const HloInstruction* old = nullptr;
  for (const HloInstruction* u : body->parameter_instruction(0)->users()) {
    if (u->opcode() != HloOpcode::kGetTupleElement) {
      return false;
    }
    if (u->tuple_index() == slot) {
      if (old != nullptr || u->user_count() != 1) {
        return false;
      }
      old = u;
    }
  }
  const HloInstruction* result = root->operand(slot);
  if (!old || result->user_count() != 1 ||
      root->OperandIndices(result).size() != 1) {
    return false;
  }

  const HloInstruction* dus = SkipBitcasts(result);
  const HloInstruction* fusion = nullptr;
  if (dus->opcode() == HloOpcode::kFusion) {
    if (dus->user_count() != 1) {
      return false;
    }
    fusion = dus;
    dus = SkipBitcasts(fusion->fused_expression_root());
  } else if (dus->opcode() == HloOpcode::kGetTupleElement &&
             dus->operand(0)->opcode() == HloOpcode::kFusion) {
    fusion = dus->operand(0);
    const HloInstruction* outputs = fusion->fused_expression_root();
    if (outputs->opcode() != HloOpcode::kTuple || dus->user_count() != 1 ||
        fusion->user_count() != 1) {
      return false;
    }
    const HloInstruction* output = outputs->operand(dus->tuple_index());
    if (output->user_count() != 1 ||
        outputs->OperandIndices(output).size() != 1) {
      return false;
    }
    dus = SkipBitcasts(output);
  }
  if (dus->opcode() != HloOpcode::kDynamicUpdateSlice ||
      dus->user_count() > 1 ||
      dus->OperandIndices(dus->operand(0)).size() != 1) {
    return false;
  }

  const HloInstruction* source = SkipBitcasts(dus->operand(0));
  if (fusion != nullptr) {
    if (source->opcode() != HloOpcode::kParameter ||
        source->user_count() != 1) {
      return false;
    }
    const HloInstruction* arg = fusion->operand(source->parameter_number());
    if (fusion->OperandIndices(arg).size() != 1) {
      return false;
    }
    source = SkipBitcasts(arg);
  }
  return source == old && CoversTape(dus, fusion, cfg);
}

// Filters a single while op against the pass's loop-shape preconditions and
// returns a CandidateLoop if it's a candidate, nullopt otherwise.
std::optional<CandidateLoop> ClassifyCandidateWhile(HloInstruction* while_op) {
  if (while_op->has_sharding()) {
    return std::nullopt;
  }
  auto loop_cfg = while_op->backend_config<WhileLoopBackendConfig>();
  if (!loop_cfg.ok() || !loop_cfg->has_known_trip_count()) {
    return std::nullopt;
  }
  int64_t trip_count = loop_cfg->known_trip_count().n();
  if (trip_count <= 0) {
    return std::nullopt;
  }
  if (!loop_cfg->has_known_init_step() ||
      loop_cfg->known_init_step().init() != 0 ||
      loop_cfg->known_init_step().step() != 1) {
    return std::nullopt;
  }
  if (while_op->operand(0)->opcode() != HloOpcode::kTuple ||
      while_op->operand(0)->user_count() != 1) {
    return std::nullopt;
  }
  int64_t iv_tuple_idx;
  if (loop_cfg->has_known_induction_variable()) {
    iv_tuple_idx = loop_cfg->known_induction_variable().tuple_index();
  } else {
    std::optional<int64_t> iv_idx_opt = GetLoopInductionVarTupleIdx(while_op);
    if (!iv_idx_opt.has_value()) {
      return std::nullopt;
    }
    iv_tuple_idx = *iv_idx_opt;
  }
  return CandidateLoop{/*while_instr=*/while_op,
                       /*trip_count=*/trip_count,
                       /*induction_var_idx=*/iv_tuple_idx};
}

}  // namespace

absl::StatusOr<bool> DusAccumulatorZeroInitElimination::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const DebugOptions& opts = module->config().debug_options();
  const bool enabled =
      opts.has_xla_gpu_enable_dus_accumulator_zero_init_elimination()
          ? opts.xla_gpu_enable_dus_accumulator_zero_init_elimination()
          : ReadFastAutotuneEnabled();
  if (!enabled) {
    return false;
  }

  std::vector<CandidateLoop> candidates;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* ins : comp->instructions()) {
      if (ins->opcode() != HloOpcode::kWhile) {
        continue;
      }
      if (std::optional<CandidateLoop> cfg = ClassifyCandidateWhile(ins)) {
        candidates.push_back(*cfg);
      }
    }
  }

  bool changed = false;
  for (const CandidateLoop& cfg : candidates) {
    HloInstruction* while_op = cfg.while_instr;
    HloInstruction* init_tuple = while_op->mutable_operand(0);
    int64_t n_slots = init_tuple->operand_count();
    for (int64_t slot = 0; slot < n_slots; ++slot) {
      if (slot == cfg.induction_var_idx) {
        continue;
      }

      HloInstruction* init = init_tuple->mutable_operand(slot);
      if (!IsInitReplaceable(init)) {
        continue;
      }
      // Only the private init tuple is modified. The same broadcast may
      // also initialize other tapes or feed non-loop users.
      if (init->has_sharding() || init->HasControlDependencies()) {
        continue;
      }
      const Shape& alloc_shape = init->shape();
      if (!alloc_shape.IsArray() || alloc_shape.is_dynamic() ||
          ShapeUtil::IsZeroElementArray(alloc_shape) ||
          alloc_shape.dimensions().empty() ||
          alloc_shape.dimensions(0) != cfg.trip_count) {
        continue;
      }

      if (!SlotIsDeadInput(slot, cfg)) {
        continue;
      }

      HloInstruction* alloc =
          while_op->parent()->AddInstruction(HloInstruction::CreateCustomCall(
              alloc_shape, /*operands=*/{}, "AllocateBuffer"));
      alloc->set_original_value(init->original_value());
      alloc->set_metadata(init->metadata());
      alloc->set_frontend_attributes(init->frontend_attributes());
      alloc->set_statistics_viz(init->statistics_viz());
      ABSL_RETURN_IF_ERROR(init_tuple->ReplaceOperandWith(slot, alloc));
      changed = true;
    }
  }

  // TODO: extend to multi-iter coverage analysis (a buffer may be killed
  // across iters 0..k-1 jointly even if iter 0 alone reads stale slots).
  return changed;
}

}  // namespace xla::gpu

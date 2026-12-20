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

#include "xla/backends/gpu/hlo/transforms/while_recurrence_fusion.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/triton/while_recurrence_emitter.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using Op = HloOpcode;
using Inst = HloInstruction;
constexpr int64_t kTile = TritonRecurrence::kColumns;
// A carry tile and either operand of an MMA fit in 8 KiB each in f32.
// Keep one stage to avoid buffering independent steps in shared memory.
constexpr int64_t kMaxTileElements = 2048;

bool IsSlot(const Inst* x, int64_t slot) {
  return x->opcode() == Op::kGetTupleElement &&
         x->operand(0)->opcode() == Op::kParameter && x->tuple_index() == slot;
}

std::optional<int32_t> Scalar(const Inst* x) {
  if (x->opcode() != Op::kConstant || !ShapeUtil::IsScalar(x->shape()) ||
      x->shape().element_type() != S32) {
    return std::nullopt;
  }
  return x->literal().GetFirstElement<int32_t>();
}

bool IsTileDimension(int64_t dim) {
  return dim >= kTile && dim <= 128 && (dim & (dim - 1)) == 0;
}

// All matrix operations use the same leading batch dimensions. Only the
// right noncontracting dimension can be split between CTAs.
bool IsMatrixDot(const Inst* x) {
  const auto& d = x->dot_dimension_numbers();
  const auto& pc = x->precision_config();
  return x->operand_count() == 2 && x->shape().dimensions().size() == 4 &&
         x->operand(0)->shape().dimensions().size() == 4 &&
         x->operand(1)->shape().dimensions().size() == 4 &&
         d.lhs_batch_dimensions_size() == 2 && d.lhs_batch_dimensions(0) == 0 &&
         d.lhs_batch_dimensions(1) == 1 && d.rhs_batch_dimensions_size() == 2 &&
         d.rhs_batch_dimensions(0) == 0 && d.rhs_batch_dimensions(1) == 1 &&
         d.lhs_contracting_dimensions_size() == 1 &&
         d.rhs_contracting_dimensions_size() == 1 &&
         pc.algorithm() == PrecisionConfig::ALG_UNSET &&
         absl::c_all_of(pc.operand_precision(),
                        [](int p) { return p == PrecisionConfig::DEFAULT; }) &&
         x->operand(0)->shape().element_type() ==
             x->operand(1)->shape().element_type() &&
         x->shape().element_type() == x->operand(0)->shape().element_type();
}

Shape Stack(const Shape& shape, int64_t steps) {
  std::vector<int64_t> dims = {steps};
  dims.insert(dims.end(), shape.dimensions().begin(), shape.dimensions().end());
  return ShapeUtil::MakeShape(shape.element_type(), dims);
}

// A plan references the original scalar-step DAG. Inputs are passthrough
// tuple slots. Tapes are complete stacks of writes, ordered by slice index
// even for a reverse loop. No initial tape contents are consumed.
struct Recurrence {
  Inst* init;
  Inst* root;
  int32_t steps;
  bool reverse;
  std::vector<int64_t> inputs = {1};
  absl::flat_hash_map<const Inst*, int64_t> input_index;
  std::vector<const Inst*> tapes;
  std::vector<std::pair<int64_t, const Inst*>> writes;
  absl::flat_hash_set<const Inst*> tiled;
  absl::flat_hash_set<const Inst*> batched;

  const Shape& state() const { return root->operand(1)->shape(); }

  bool Index(const Inst* idx) const {
    return reverse ? idx->opcode() == Op::kSubtract &&
                         Scalar(idx->operand(0)) == steps - 1 &&
                         IsSlot(idx->operand(1), 0)
                   : IsSlot(idx, 0);
  }

  // Match squeeze(dynamic-slice(input, i, ...)), allowing a conversion
  // inside the squeeze. All other start indices clamp to zero.
  const Inst* Slice(const Inst* x) const {
    if (x->opcode() != Op::kReshape) {
      return nullptr;
    }
    const Inst* ds = x->operand(0);
    if (ds->opcode() == Op::kConvert) {
      ds = ds->operand(0);
    }
    if (ds->opcode() != Op::kDynamicSlice ||
        ds->operand(0)->opcode() != Op::kGetTupleElement ||
        ds->shape().dimensions().empty() || !Index(ds->operand(1))) {
      return nullptr;
    }
    const Inst* src = ds->operand(0);
    int64_t slot = src->tuple_index();
    if (!IsSlot(src, slot) || !IsSlot(root->operand(slot), slot) ||
        src->shape().dimensions(0) != steps || ds->shape().dimensions(0) != 1 ||
        src->shape().dimensions().subspan(1) != x->shape().dimensions() ||
        ds->shape().dimensions().subspan(1) != x->shape().dimensions()) {
      return nullptr;
    }
    return src;
  }

  bool Input(const Inst* x) {
    const Inst* src = Slice(x);
    if (!src) {
      return false;
    }
    auto it = absl::c_find(inputs, src->tuple_index());
    input_index[x] = it - inputs.begin();
    if (it == inputs.end()) {
      inputs.push_back(src->tuple_index());
    }
    return true;
  }

  bool Tile(const Inst* x) {
    if (tiled.contains(x)) {
      return true;
    }
    const auto dims = x->shape().dimensions();
    if (dims.size() != 4 || dims.first(2) != state().dimensions().first(2) ||
        !IsTileDimension(dims[2]) || dims[3] != state().dimensions(3)) {
      return false;
    }
    switch (x->opcode()) {
      case Op::kGetTupleElement:
        if (!IsSlot(x, 1)) {
          return false;
        }
        break;
      case Op::kReshape:
        if (!Input(x)) {
          return false;
        }
        break;
      case Op::kBroadcast: {
        const Inst* row = x->operand(0);
        if (row->opcode() == Op::kExp && row->shape().element_type() == F32) {
          row = row->operand(0);
        }
        if (x->dimensions() != absl::Span<const int64_t>({0, 1, 2}) ||
            !Input(row)) {
          return false;
        }
        break;
      }
      case Op::kExp:
        if (x->shape().element_type() != F32) {
          return false;
        }
        [[fallthrough]];
      case Op::kConvert:
      case Op::kNegate:
        if (!Tile(x->operand(0))) {
          return false;
        }
        break;
      case Op::kAdd:
      case Op::kSubtract:
      case Op::kMultiply:
        if (!Tile(x->operand(0)) || !Tile(x->operand(1))) {
          return false;
        }
        break;
      case Op::kDot: {
        const Inst* lhs = x->operand(0);
        if (!IsMatrixDot(x) ||
            x->dot_dimension_numbers().rhs_contracting_dimensions(0) != 2 ||
            lhs->shape().dimensions(2) * lhs->shape().dimensions(3) >
                kMaxTileElements ||
            !Input(lhs) || !Tile(x->operand(1))) {
          return false;
        }
        break;
      }
      default:
        return false;
    }
    tiled.insert(x);
    return true;
  }

  // Gradients contracting the column dimension cannot be computed by one
  // tile. Lift just those expressions across time, reusing complete tapes.
  bool Batch(const Inst* x) {
    if (batched.contains(x) || absl::c_linear_search(tapes, x)) {
      return true;
    }
    if (IsSlot(x, 1)) {
      // Fission trades a temporary state history for batched operations.
      // Bound the extra live allocation independently of the trip count.
      constexpr int64_t kMaxHistoryBytes = 64 << 20;
      if (ShapeUtil::ByteSizeOfElements(state()) * steps > kMaxHistoryBytes) {
        return false;
      }
      tapes.push_back(x);
      return true;
    }
    switch (x->opcode()) {
      case Op::kReshape:
        return Slice(x) != nullptr;
      case Op::kConvert:
      case Op::kNegate:
        if (!Batch(x->operand(0))) {
          return false;
        }
        break;
      case Op::kDot:
        if (!IsMatrixDot(x)) {
          return false;
        }
        [[fallthrough]];
      case Op::kMultiply:
        if (!Batch(x->operand(0)) || !Batch(x->operand(1))) {
          return false;
        }
        break;
      case Op::kReduce:
        if (x->operand_count() != 2 ||
            x->operand(1)->opcode() != Op::kConstant ||
            x->dimensions() != absl::Span<const int64_t>({3}) ||
            !Batch(x->operand(0))) {
          return false;
        }
        break;
      default:
        return false;
    }
    batched.insert(x);
    return true;
  }
};

std::optional<Recurrence> MatchLoop(Inst* loop) {
  Inst* init = loop->mutable_operand(0);
  Inst* root = loop->while_body()->root_instruction();
  const Inst* cond = loop->while_condition()->root_instruction();
  // Canonical (counter, carry, tapes..., loop invariants...) convention.
  // Requiring initial zero, stride one and an exclusive limit proves that
  // every tape element is overwritten exactly once, without index clamping.
  if (init->opcode() != Op::kTuple || root->opcode() != Op::kTuple ||
      init->HasControlDependencies() || root->operand_count() < 3 ||
      root->operand_count() > 20 || cond->opcode() != Op::kCompare ||
      cond->comparison_direction() != ComparisonDirection::kLt ||
      !IsSlot(cond->operand(0), 0) || Scalar(init->operand(0)) != 0 ||
      loop->shape().is_dynamic() || loop->HasControlDependencies() ||
      loop->has_sharding() || loop->HasSideEffect()) {
    return std::nullopt;
  }
  int32_t steps = Scalar(cond->operand(1)).value_or(0);
  const Inst* next = root->operand(0);
  const Shape& state = root->operand(1)->shape();
  if (steps < 2 || steps > 64 || next->opcode() != Op::kAdd ||
      !IsSlot(next->operand(0), 0) || Scalar(next->operand(1)) != 1 ||
      !state.IsArray() || state.element_type() != F32 ||
      state.dimensions().size() != 4 || !IsTileDimension(state.dimensions(2)) ||
      !IsTileDimension(state.dimensions(3)) || state.dimensions(0) <= 0 ||
      state.dimensions(1) <= 0 ||
      loop->while_body()->instruction_count() > 100) {
    return std::nullopt;
  }
  for (const Inst* x : loop->while_condition()->instructions()) {
    if (x->HasControlDependencies()) {
      return std::nullopt;
    }
  }
  int dots = 0;
  for (const Inst* x : loop->while_body()->instructions()) {
    if (x->HasControlDependencies() || x->has_sharding() ||
        x->has_backend_config()) {
      return std::nullopt;
    }
    if (x->opcode() == Op::kDot) {
      ++dots;
    }
    if (x->shape().IsArray()) {
      if (x->shape().has_layout() && x->shape().layout().memory_space() != 0) {
        return std::nullopt;
      }
      auto type = x->shape().element_type();
      if ((type != F32 && type != BF16 &&
           !(type == S32 && ShapeUtil::IsScalar(x->shape()))) ||
          ShapeUtil::ElementsIn(x->shape()) >
              std::numeric_limits<int32_t>::max()) {
        return std::nullopt;
      }
    }
  }
  if (dots < 2 || dots > 8 ||
      ShapeUtil::ElementsIn(state) >
          std::numeric_limits<int32_t>::max() / steps) {
    return std::nullopt;
  }
  Recurrence plan{init, root, steps, false};
  for (int64_t i = 2; i < root->operand_count(); ++i) {
    const Inst* out = root->operand(i);
    if (IsSlot(out, i)) {
      continue;
    }
    if (out->opcode() != Op::kDynamicUpdateSlice ||
        !IsSlot(out->operand(0), i) ||
        out->operand(1)->opcode() != Op::kReshape ||
        out->shape().dimensions().empty() ||
        out->shape().dimensions(0) != steps ||
        out->operand(1)->shape().dimensions(0) != 1 ||
        out->operand(1)->shape().dimensions().subspan(1) !=
            out->shape().dimensions().subspan(1) ||
        out->operand(1)->operand(0)->shape().dimensions() !=
            out->shape().dimensions().subspan(1)) {
      return std::nullopt;
    }
    if (plan.writes.empty()) {
      plan.reverse = !IsSlot(out->operand(2), 0);
    }
    if (!plan.Index(out->operand(2))) {
      return std::nullopt;
    }
    plan.writes.emplace_back(i, out->operand(1)->operand(0));
  }
  if (plan.writes.empty() || !plan.Tile(root->operand(1))) {
    return std::nullopt;
  }
  for (const auto& [slot, x] : plan.writes) {
    if (plan.Tile(x) && !absl::c_linear_search(plan.tapes, x)) {
      plan.tapes.push_back(x);
    }
  }
  for (const auto& [slot, x] : plan.writes) {
    if (!plan.Batch(x)) {
      return std::nullopt;
    }
  }
  if (plan.tapes.empty()) {
    return std::nullopt;
  }
  return plan;
}

// Vectorize the residual DAG by adding time as the leading batch dimension.
// A read of the old carry becomes a read of its tape at the same index.
class BatchBuilder {
 public:
  BatchBuilder(const Recurrence& plan, Inst* call)
      : plan_(plan), parent_(call->parent()) {
    int64_t i = 1;
    for (const Inst* tape : plan.tapes) {
      values_[tape] =
          parent_->AddInstruction(Inst::CreateGetTupleElement(call, i++));
    }
  }

  Inst* Get(const Inst* x) {
    auto it = values_.find(x);
    if (it != values_.end()) {
      return it->second;
    }
    Inst* lifted = Lift(x);
    values_.emplace(x, lifted);
    return lifted;
  }

 private:
  Inst* Lift(const Inst* x) {
    Shape shape = Stack(x->shape(), plan_.steps);
    if (const Inst* src = plan_.Slice(x)) {
      Inst* in = plan_.init->mutable_operand(src->tuple_index());
      if (in->shape().element_type() == shape.element_type()) {
        return in;
      }
      return parent_->AddInstruction(Inst::CreateConvert(shape, in));
    }
    Inst* lhs = Get(x->operand(0));
    if (x->opcode() == Op::kDot) {
      const auto& d = x->dot_dimension_numbers();
      DotDimensionNumbers dims;
      for (int i = 0; i < 3; ++i) {
        dims.add_lhs_batch_dimensions(i);
        dims.add_rhs_batch_dimensions(i);
      }
      dims.add_lhs_contracting_dimensions(d.lhs_contracting_dimensions(0) + 1);
      dims.add_rhs_contracting_dimensions(d.rhs_contracting_dimensions(0) + 1);
      return parent_->AddInstruction(Inst::CreateDot(
          shape, lhs, Get(x->operand(1)), dims, x->precision_config()));
    }
    if (x->opcode() == Op::kReduce) {
      Inst* init = parent_->AddInstruction(x->operand(1)->Clone());
      return parent_->AddInstruction(
          Inst::CreateReduce(shape, lhs, init, {4}, x->to_apply()));
    }
    std::vector<Inst*> operands = {lhs};
    if (x->operand_count() == 2) {
      operands.push_back(Get(x->operand(1)));
    }
    return parent_->AddInstruction(x->CloneWithNewOperands(shape, operands));
  }

  const Recurrence& plan_;
  HloComputation* parent_;
  absl::flat_hash_map<const Inst*, Inst*> values_;
};

absl::Status Rewrite(Inst* loop, const Recurrence& plan) {
  HloComputation* parent = loop->parent();
  std::vector<Inst*> args;
  std::vector<Shape> layouts;
  for (int64_t slot : plan.inputs) {
    args.push_back(plan.init->mutable_operand(slot));
    layouts.push_back(LayoutUtil::GetWithDefaultLayout(args.back()->shape()));
  }
  std::vector<Shape> results = {LayoutUtil::GetWithDefaultLayout(plan.state())};
  for (const Inst* tape : plan.tapes) {
    results.push_back(Stack(tape->shape(), plan.steps));
  }
  ABSL_ASSIGN_OR_RETURN(
      std::string config,
      EmitWhileRecurrence({*plan.root->operand(1), plan.steps, plan.reverse,
                           layouts, plan.input_index, plan.tapes}));
  auto kernel = Inst::CreateCustomCall(ShapeUtil::MakeTupleShape(results), args,
                                       "__gpu$xla.gpu.triton", layouts,
                                       std::move(config));
  kernel->SetAndSanitizeName("while_recurrence");
  loop->SetupDerivedInstruction(kernel.get());
  Inst* call = parent->AddInstruction(std::move(kernel));
  BatchBuilder batch(plan, call);
  std::vector<Inst*> out(plan.init->operands().begin(),
                         plan.init->operands().end());
  out[0] = parent->AddInstruction(
      Inst::CreateConstant(LiteralUtil::CreateR0<int32_t>(plan.steps)));
  out[1] = parent->AddInstruction(Inst::CreateGetTupleElement(call, 0));
  for (const auto& [i, x] : plan.writes) {
    out[i] = batch.Get(x);
  }
  return parent->ReplaceWithNewInstruction(loop, Inst::CreateTuple(out));
}
}  // namespace

absl::StatusOr<bool> WhileRecurrenceFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    if (absl::c_none_of(comp->instructions(), [](const HloInstruction* x) {
          return x->opcode() == HloOpcode::kWhile;
        })) {
      continue;
    }
    for (HloInstruction* loop : comp->MakeInstructionPostOrder()) {
      if (loop->opcode() != HloOpcode::kWhile) {
        continue;
      }
      if (auto plan = MatchLoop(loop)) {
        ABSL_RETURN_IF_ERROR(Rewrite(loop, *plan));
        changed = true;
      }
    }
  }
  return changed;
}
}  // namespace xla::gpu

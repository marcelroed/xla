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

#include "xla/backends/gpu/codegen/triton/while_recurrence_emitter.h"

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "tsl/platform/tensor_float_32_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape.h"
#include "xla/status_macros.h"
#include "xla/xla_data.pb.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

namespace xla::gpu {
namespace {

using Op = HloOpcode;
using Inst = HloInstruction;
constexpr int64_t kTile = TritonRecurrence::kColumns;
constexpr int64_t kWarps = 4;

namespace tt = mlir::triton;
namespace arith = mlir::arith;
using mlir::RankedTensorType;
using mlir::Value;

// One program owns K x 16 elements of the carry for a single (batch, head).
// Physical layouts are constrained to descending order on the custom call.
class Emitter {
 public:
  Emitter(const TritonRecurrence& plan, mlir::MLIRContext* context)
      : plan_(plan), b_(mlir::UnknownLoc::get(context), context) {}

  absl::StatusOr<std::string> Emit() {
    auto module = llvm_ir::CreateMlirModuleOp(b_.getLoc());
    b_.setInsertionPointToStart(module->getBody());
    std::vector<mlir::Type> args;
    auto pointer = [&](const Shape& shape) {
      args.push_back(tt::PointerType::get(Type(shape)));
    };
    for (const Shape& input : plan_.inputs) {
      pointer(input);
    }
    pointer(plan_.update.shape());
    for (const Inst* x : plan_.tapes) {
      pointer(x->shape());
    }

    constexpr char name[] = "while_recurrence";
    auto fn = tt::FuncOp::create(b_, name, b_.getFunctionType(args, {}));
    fn.setPublic();
    auto* block = fn.addEntryBlock();
    b_.setInsertionPointToStart(block);
    for (int64_t i = 0; i < fn.getNumArguments(); ++i) {
      fn.setArgAttr(i, "tt.divisibility", b_.getI32IntegerAttr(16));
    }
    int arg = plan_.inputs.size();
    inputs_ = block->getArguments();
    Value pid = tt::GetProgramIdOp::create(b_, 0);
    const Shape& state = plan_.update.shape();
    const int64_t heads = state.dimensions(0) * state.dimensions(1);
    Value num_tiles = I32(state.dimensions(3) / kTile);
    Value head = arith::DivUIOp::create(b_, pid, num_tiles);
    col_ = arith::MulIOp::create(b_, arith::RemUIOp::create(b_, pid, num_tiles),
                                 I32(kTile));
    Value init =
        tt::LoadOp::create(b_, Pointers(inputs_[0], head, state, true));
    auto loop = mlir::scf::ForOp::create(
        b_, I32(0), I32(plan_.steps), I32(1), mlir::ValueRange{init},
        [](mlir::OpBuilder&, mlir::Location, Value, mlir::ValueRange) {});
    b_.setInsertionPointToStart(loop.getBody());
    carry_ = loop.getRegionIterArgs().front();
    Value i = loop.getInductionVar();
    if (plan_.reverse) {
      i = arith::SubIOp::create(b_, I32(plan_.steps - 1), i);
    }
    step_head_ = arith::AddIOp::create(
        b_, arith::MulIOp::create(b_, i, I32(heads)), head);
    Value final_ptr = fn.getArgument(arg++);
    for (const Inst* x : plan_.tapes) {
      Value result = Eval(x);
      tt::StoreOp::create(
          b_, Pointers(fn.getArgument(arg++), step_head_, x->shape(), true),
          result);
    }
    mlir::scf::YieldOp::create(b_, mlir::ValueRange{Eval(&plan_.update)});
    b_.setInsertionPointAfter(loop);
    tt::StoreOp::create(b_, Pointers(final_ptr, head, state, true),
                        loop.getResult(0));
    tt::ReturnOp::create(b_);
    TF_RET_CHECK(mlir::succeeded(mlir::verify(*module)));

    // Use the existing Triton call ABI. The standard compiler lowers this
    // IR to a KernelThunk; the runtime needs no recurrence-specific support.
    std::string ir;
    llvm::raw_string_ostream(ir) << *module;
    auto attr = [&](llvm::StringRef key, int32_t n) {
      return b_.getNamedAttr(key, b_.getI32IntegerAttr(n));
    };
    std::string config;
    llvm::raw_string_ostream(config) << b_.getDictionaryAttr(
        {b_.getNamedAttr("name", b_.getStringAttr(name)),
         b_.getNamedAttr("ir", b_.getStringAttr(ir)), attr("num_stages", 1),
         attr("num_warps", kWarps),
         attr("grid_x", heads * (state.dimensions(3) / kTile)),
         attr("grid_y", 1), attr("grid_z", 1)});
    return config;
  }

 private:
  mlir::Type Type(const Shape& shape) {
    return shape.element_type() == BF16 ? b_.getBF16Type() : b_.getF32Type();
  }

  Value I32(int32_t n) {
    return arith::ConstantOp::create(b_, b_.getI32IntegerAttr(n));
  }

  Value Range(int64_t n) {
    return tt::MakeRangeOp::create(
        b_, RankedTensorType::get({n}, b_.getI32Type()), 0, n);
  }

  Value Pointers(Value base, Value head, const Shape& shape, bool split) {
    const int64_t rows = shape.dimensions(2);
    const int64_t stride =
        shape.dimensions().size() == 3 ? 1 : shape.dimensions(3);
    Value start = arith::MulIOp::create(b_, head, I32(rows * stride));
    if (split) {
      start = arith::AddIOp::create(b_, start, col_);
    }
    base = tt::AddPtrOp::create(b_, base.getType(), base, start);
    Value offsets = Range(rows);
    if (stride != 1) {
      const int64_t width = split ? kTile : stride;
      auto type = RankedTensorType::get({rows, width}, b_.getI32Type());
      offsets = arith::MulIOp::create(
          b_, offsets, tt::SplatOp::create(b_, offsets.getType(), I32(stride)));
      offsets = arith::AddIOp::create(
          b_,
          tt::BroadcastOp::create(b_, type,
                                  tt::ExpandDimsOp::create(b_, offsets, 1)),
          tt::BroadcastOp::create(
              b_, type, tt::ExpandDimsOp::create(b_, Range(width), 0)));
    }
    auto pointers =
        mlir::cast<RankedTensorType>(offsets.getType()).clone(base.getType());
    return tt::AddPtrOp::create(
        b_, pointers, tt::SplatOp::create(b_, pointers, base), offsets);
  }

  Value Convert(Value value, const Shape& shape) {
    auto type = mlir::cast<RankedTensorType>(value.getType());
    if (type.getElementType() == Type(shape)) {
      return value;
    }
    if (shape.element_type() == F32) {
      return arith::ExtFOp::create(b_, type.clone(Type(shape)), value);
    }
    return arith::TruncFOp::create(b_, type.clone(Type(shape)), value);
  }

  Value Load(const Inst* x, bool split) {
    Value base = inputs_[plan_.input_index.at(x)];
    Value ptr = Pointers(base, step_head_, x->shape(), split);
    return Convert(tt::LoadOp::create(b_, ptr), x->shape());
  }

  Value Eval(const Inst* x) {
    auto it = values_.find(x);
    if (it != values_.end()) {
      return it->second;
    }
    Value v = EmitNode(x);
    values_.emplace(x, v);
    return v;
  }

  // A 16x16 result has too few independent MMA tiles for four warps.
  // Use a batch of independent partial products so each warp handles a
  // quarter of K, then combine in f32 within the CTA. This changes the
  // reduction order, so only apply it to default-precision projections.
  Value SplitK(Value lhs, Value rhs, int64_t rows, int64_t depth) {
    int64_t chunk = depth / kWarps;
    Value a = tt::ReshapeOp::create(
        b_, llvm::ArrayRef<int64_t>{rows, kWarps, chunk}, lhs);
    a = tt::TransOp::create(b_, a, llvm::ArrayRef<int32_t>{1, 0, 2});
    Value b = tt::ReshapeOp::create(
        b_, llvm::ArrayRef<int64_t>{kWarps, chunk, kTile}, rhs);
    auto type = RankedTensorType::get({kWarps, rows, kTile}, b_.getF32Type());
    Value zero = arith::ConstantOp::create(b_, b_.getZeroAttr(type));
    Value partial =
        tt::DotOp::create(b_, a, b, zero, tt::InputPrecision::TF32, 0);
    auto reduce = tt::ReduceOp::create(b_, mlir::ValueRange{partial}, 0);
    mlir::OpBuilder::InsertionGuard guard(b_);
    auto f32 = b_.getF32Type();
    auto loc = b_.getLoc();
    auto* block =
        b_.createBlock(&reduce.getCombineOp(), reduce.getCombineOp().begin(),
                       {f32, f32}, {loc, loc});
    Value sum =
        arith::AddFOp::create(b_, block->getArgument(0), block->getArgument(1));
    tt::ReduceReturnOp::create(b_, sum);
    return reduce.getResult().front();
  }

  Value EmitNode(const Inst* x) {
    const Shape& shape = x->shape();
    switch (x->opcode()) {
      case Op::kGetTupleElement:
        return carry_;
      case Op::kReshape:
        return Load(x, true);
      case Op::kBroadcast: {
        const Inst* input = x->operand(0);
        Value row;
        if (input->opcode() == Op::kExp) {
          row = mlir::math::ExpOp::create(b_, Load(input->operand(0), false));
        } else {
          row = Load(input, false);
        }
        return tt::BroadcastOp::create(
            b_,
            RankedTensorType::get({shape.dimensions(2), kTile}, Type(shape)),
            tt::ExpandDimsOp::create(b_, row, 1));
      }
      case Op::kConvert:
        return Convert(Eval(x->operand(0)), shape);
      case Op::kNegate:
        return arith::NegFOp::create(b_, Eval(x->operand(0)));
      case Op::kExp:
        return mlir::math::ExpOp::create(b_, Eval(x->operand(0)));
      case Op::kDot: {
        Value rhs = Eval(x->operand(1));
        Value lhs = Load(x->operand(0), false);
        if (x->dot_dimension_numbers().lhs_contracting_dimensions(0) == 2) {
          lhs = tt::TransOp::create(b_, lhs, llvm::ArrayRef<int32_t>{1, 0});
        }
        auto precision = shape.element_type() == F32 &&
                                 tsl::tensor_float_32_execution_enabled()
                             ? tt::InputPrecision::TF32
                             : tt::InputPrecision::IEEE;
        const int64_t rows = shape.dimensions(2);
        const int64_t depth = x->operand(1)->shape().dimensions(2);
        if (precision == tt::InputPrecision::TF32 && rows == 16 &&
            depth == 128) {
          return SplitK(lhs, rhs, rows, depth);
        }
        auto type = RankedTensorType::get({rows, kTile}, b_.getF32Type());
        Value zero = arith::ConstantOp::create(b_, b_.getZeroAttr(type));
        return Convert(tt::DotOp::create(b_, lhs, rhs, zero, precision, 0),
                       shape);
      }
      default:
        break;
    }
    Value lhs = Eval(x->operand(0));
    Value rhs = Eval(x->operand(1));
    switch (x->opcode()) {
      case Op::kAdd:
        return arith::AddFOp::create(b_, lhs, rhs);
      case Op::kSubtract:
        return arith::SubFOp::create(b_, lhs, rhs);
      case Op::kMultiply:
        return arith::MulFOp::create(b_, lhs, rhs);
      default:
        llvm_unreachable("Only validated recurrence nodes reach the emitter");
    }
  }

  const TritonRecurrence& plan_;
  mlir::ImplicitLocOpBuilder b_;
  llvm::ArrayRef<mlir::BlockArgument> inputs_;
  absl::flat_hash_map<const Inst*, Value> values_;
  Value step_head_;
  Value col_;
  Value carry_;
};

}  // namespace

absl::StatusOr<std::string> EmitWhileRecurrence(const TritonRecurrence& plan) {
  mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
  context.loadDialect<tt::TritonDialect, arith::ArithDialect,
                      mlir::scf::SCFDialect, mlir::math::MathDialect>();
  return Emitter(plan, &context).Emit();
}

}  // namespace xla::gpu

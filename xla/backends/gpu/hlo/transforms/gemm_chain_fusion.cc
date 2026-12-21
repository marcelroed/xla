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

#include "xla/backends/gpu/hlo/transforms/gemm_chain_fusion.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "tsl/platform/tensor_float_32_utils.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/primitive_util.h"
#include "xla/service/decision.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using InstructionSet = absl::flat_hash_set<const HloInstruction*>;
using ::xla::xtile::BlockLevelParameters;

// A transient has to be larger than the L2 cache, and at least this large on a
// device that does not report the size of its cache. The kernels that write a
// smaller transient and read it back do not wait for memory: the chunked
// attention of ttt-v0 d512 is 17% to 28% faster fused with transients of 1.6
// times the size of the cache of an RTX 4090, and up to 11% slower with
// transients of 0.8 times its size.
constexpr int64_t kMinCacheBytes = int64_t{32} << 20;
// A dot only produces a transient if its result is this much larger than its
// operands together. Otherwise the result is not worth computing again: the
// operands that a consumer has to read instead are as large.
constexpr double kMinExpansion = 1.5;
// The tensor cores need at least 16 elements along each dimension of a matrix.
constexpr int64_t kMinMatrixDimension = 16;
// The dimensions that the other operand of a consuming dot adds to the result
// are covered by a single tile.
constexpr int64_t kMaxAddedElements = 256;
// Instructions that only rearrange their operand are computed in the fusions
// that use them. Elementwise instructions on other operands are computed in
// the fusions as well if their result is at least 1 / kInliningRatio of the
// size of the transient, e.g. the mask of an attention layer.
constexpr int64_t kInliningRatio = 8;
// Bounds the size of a fusion.
constexpr int64_t kMaxInlinedInstructions = 64;
constexpr int64_t kMaxConeSize = 128;

// The cost model compares the time for the flops of the dots with the time for
// the memory traffic that the fusion of a chain avoids.
//
// A block computes dots of half precision operands at about this rate on each
// core. For an RTX 4090 with 128 cores this is the 130 TFLOP/s that the fused
// attention kernels of ttt-v0 d512 reach. The tensor cores take half as many
// f32 elements per instruction. The library is faster by kLibrarySpeedup for
// the GEMMs of a chain, which have a short contracting dimension or a small
// result. Each kernel takes some time on top of that, a fused one more than
// the others: its blocks set up the tiles of several dots.
constexpr double kDotFlopsPerCorePerSecond = 1e12;
constexpr double kSinglePrecisionSlowdown = 2;
constexpr double kLibrarySpeedup = 1.5;
constexpr double kKernelSeconds = 10e-6;
constexpr double kFusedKernelSeconds = 40e-6;

bool IsScalarConstant(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kConstant &&
         ShapeUtil::IsEffectiveScalar(instr->shape());
}

bool IsStaticArray(const Shape& shape) {
  return shape.IsArray() && !shape.is_unbounded_dynamic();
}

// The sizes of a dot with a single contracting dimension as a batch of matrix
// products: `batch` products of a `lhs_free` x `contracting` matrix and a
// `contracting` x `rhs_free` matrix.
struct DotSizes {
  int64_t batch = 1;
  int64_t lhs_free = 1;
  int64_t rhs_free = 1;
  int64_t contracting = 1;
};

DotSizes GetDotSizes(const HloInstruction* instr) {
  const HloDotInstruction* dot = Cast<HloDotInstruction>(instr);
  const DotDimensionNumbers& dnums = dot->dot_dimension_numbers();
  DotSizes sizes;
  for (int64_t dimension : dnums.lhs_batch_dimensions()) {
    sizes.batch *= dot->operand(0)->shape().dimensions(dimension);
  }
  sizes.contracting =
      dot->operand(0)->shape().dimensions(dnums.lhs_contracting_dimensions(0));
  sizes.lhs_free = ShapeUtil::ElementsIn(dot->operand(0)->shape()) /
                   (sizes.batch * sizes.contracting);
  sizes.rhs_free = ShapeUtil::ElementsIn(dot->operand(1)->shape()) /
                   (sizes.batch * sizes.contracting);
  return sizes;
}

// Instructions that only rearrange the elements of their operand.
bool IsDataMovement(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kBroadcast:
    case HloOpcode::kReshape:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return true;
    case HloOpcode::kBitcast:
      return instr->shape().element_type() ==
             instr->operand(0)->shape().element_type();
    default:
      return false;
  }
}

// Returns the convert that widens bf16 values to the f32 values that `instr`
// holds, possibly rearranged. Every f32 value of `instr` is a bf16 value then.
const HloInstruction* GetWideningOfBf16(const HloInstruction* instr) {
  while (IsDataMovement(instr)) {
    instr = instr->operand(0);
  }
  return instr->opcode() == HloOpcode::kConvert &&
                 instr->shape().element_type() == F32 &&
                 instr->operand(0)->shape().element_type() == BF16
             ? instr
             : nullptr;
}

// A dot of f32 values that are bf16 values has the same result if the tensor
// cores multiply the bf16 values: the products are accumulated in f32 either
// way, and bf16 values are not rounded when they are multiplied as TF32.
bool CanMultiplyAsBf16(const HloInstruction* dot) {
  if (!tsl::tensor_float_32_execution_enabled()) {
    return false;
  }
  const PrecisionConfig& pc = Cast<HloDotInstruction>(dot)->precision_config();
  const bool precision_ok = absl::c_all_of(
      pc.operand_precision(), [](int p) { return p <= PrecisionConfig::HIGH; });
  return precision_ok && dot->shape().element_type() == F32 &&
         dot->operand(0)->shape().element_type() == F32 &&
         dot->operand(1)->shape().element_type() == F32 &&
         pc.algorithm() == PrecisionConfig::ALG_UNSET &&
         GetWideningOfBf16(dot->operand(0)) != nullptr &&
         GetWideningOfBf16(dot->operand(1)) != nullptr;
}

// The time that the tensor cores of one core need for `dot`, in units of
// 1 / kDotFlopsPerCorePerSecond.
double DotFlops(const HloInstruction* dot) {
  const DotSizes sizes = GetDotSizes(dot);
  const double flops =
      2.0 * sizes.batch * sizes.lhs_free * sizes.rhs_free * sizes.contracting;
  const bool is_half_precision =
      primitive_util::BitWidth(dot->operand(0)->shape().element_type()) <= 16 ||
      CanMultiplyAsBf16(dot);
  return is_half_precision ? flops : kSinglePrecisionSlowdown * flops;
}

// One consumer of a chain and the instructions that its fusion computes.
struct Consumer {
  HloInstruction* instruction = nullptr;
  // The transient that the consumer contracts.
  const HloInstruction* transient = nullptr;
  // The transients that the consumer depends on.
  std::vector<const HloInstruction*> cone;
};

// Transients that are connected by their operands, and their consumers.
struct Chain {
  std::vector<const HloInstruction*> transients;
  std::vector<Consumer> consumers;
};

class ChainFinder {
 public:
  ChainFinder(HloComputation* computation,
              const se::DeviceDescription& device_info,
              const GemmChainFusionOptions& options)
      : computation_(computation),
        gpu_version_(device_info.gpu_compute_capability()),
        options_(options),
        min_transient_bytes_(options.min_transient_bytes.value_or(
            std::max(device_info.l2_cache_size(), kMinCacheBytes))) {}

  // Returns the chains of the computation, in post order of their first
  // transient. Fills `transients` with the transients of all chains.
  std::vector<Chain> Find(InstructionSet& transients) const;

 private:
  bool IsSupported(const HloInstruction* instr) const {
    return !instr->HasSideEffect() && !instr->HasControlDependencies() &&
           IsTritonSupportedInstructionForFusion(*instr, gpu_version_)
               .IsAllowed();
  }

  // Whether the result of `instr` is a transient because of what it computes.
  bool IsProducer(const HloInstruction* instr) const;

  // Whether `instr` computes a transient from one of `transients`.
  bool ExtendsTransient(const HloInstruction* instr,
                        const InstructionSet& transients) const;

  // Returns the transient that `user` contracts if it is a consumer.
  const HloInstruction* ConsumedTransient(
      const HloInstruction* user, const InstructionSet& transients) const;

  HloComputation* computation_;
  const se::GpuComputeCapability& gpu_version_;
  const GemmChainFusionOptions& options_;
  const int64_t min_transient_bytes_;
};

bool ChainFinder::IsProducer(const HloInstruction* instr) const {
  const HloDotInstruction* dot = DynCast<HloDotInstruction>(instr);
  if (dot == nullptr || !IsStaticArray(dot->shape()) ||
      dot->dot_dimension_numbers().lhs_contracting_dimensions_size() != 1) {
    return false;
  }
  const DotSizes sizes = GetDotSizes(dot);
  return sizes.contracting <= options_.max_contracting_size &&
         sizes.lhs_free >= kMinMatrixDimension &&
         sizes.rhs_free >= kMinMatrixDimension &&
         ShapeUtil::ByteSizeOf(dot->shape()) > min_transient_bytes_ &&
         sizes.lhs_free * sizes.rhs_free >=
             kMinExpansion * sizes.contracting *
                 (sizes.lhs_free + sizes.rhs_free) &&
         IsSupported(dot);
}

bool ChainFinder::ExtendsTransient(const HloInstruction* instr,
                                   const InstructionSet& transients) const {
  if (!IsStaticArray(instr->shape()) || instr->operand_count() == 0) {
    return false;
  }
  switch (instr->opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kPad:
    case HloOpcode::kReshape:
    case HloOpcode::kTranspose:
      return transients.contains(instr->operand(0)) && IsSupported(instr);
    default:
      return instr->IsElementwise() &&
             absl::c_any_of(instr->operands(),
                            [&](const HloInstruction* operand) {
                              return transients.contains(operand);
                            }) &&
             IsSupported(instr);
  }
}

const HloInstruction* ChainFinder::ConsumedTransient(
    const HloInstruction* user, const InstructionSet& transients) const {
  if (!IsStaticArray(user->shape())) {
    return nullptr;
  }
  if (const HloReduceInstruction* reduce =
          DynCast<HloReduceInstruction>(user)) {
    if (reduce->input_count() != 1 || reduce->dimensions().size() != 1) {
      return nullptr;
    }
    const HloInstruction* transient = reduce->inputs()[0];
    if (!transients.contains(transient) ||
        transients.contains(reduce->init_values()[0]) ||
        transient->shape().dimensions(reduce->dimensions()[0]) <
            kMinMatrixDimension ||
        !IsSupported(reduce)) {
      return nullptr;
    }
    return transient;
  }
  if (const HloDotInstruction* dot = DynCast<HloDotInstruction>(user)) {
    if (dot->dot_dimension_numbers().lhs_contracting_dimensions_size() != 1 ||
        transients.contains(dot->operand(0)) ==
            transients.contains(dot->operand(1))) {
      return nullptr;
    }
    const bool lhs_is_transient = transients.contains(dot->operand(0));
    const HloInstruction* transient = dot->operand(lhs_is_transient ? 0 : 1);
    const DotSizes sizes = GetDotSizes(dot);
    // The elements that the other operand adds to each element of the
    // transient that the consumer keeps.
    const int64_t added_elements =
        lhs_is_transient ? sizes.rhs_free : sizes.lhs_free;
    // The result of a consumer is written to memory. It must not be larger
    // than the transient that the consumer keeps out of it.
    if (sizes.contracting < kMinMatrixDimension ||
        added_elements > kMaxAddedElements ||
        ShapeUtil::ElementsIn(dot->shape()) >
            ShapeUtil::ElementsIn(transient->shape()) ||
        !IsSupported(dot)) {
      return nullptr;
    }
    return transient;
  }
  return nullptr;
}

std::vector<Chain> ChainFinder::Find(InstructionSet& transients) const {
  std::vector<HloInstruction*> post_order =
      computation_->MakeInstructionPostOrder();
  if (absl::c_none_of(post_order, HloPredicateIsOp<HloOpcode::kDot>)) {
    return {};
  }
  std::vector<HloInstruction*> candidates;
  for (HloInstruction* instr : post_order) {
    if (IsProducer(instr) || ExtendsTransient(instr, transients)) {
      transients.insert(instr);
      candidates.push_back(instr);
    }
  }

  // A candidate with a user that is neither a transient nor a consumer is
  // written to memory, and so are the candidates that it is computed from. A
  // candidate that is only computed from such candidates is not a transient
  // either: it is an ordinary instruction on tensors in memory.
  bool changed = !candidates.empty();
  while (changed) {
    changed = false;
    for (const HloInstruction* instr : candidates) {
      if (!transients.contains(instr)) {
        continue;
      }
      const bool is_computed_from_small_operands =
          IsProducer(instr) ||
          absl::c_any_of(instr->operands(), [&](const HloInstruction* operand) {
            return transients.contains(operand);
          });
      const bool is_only_contracted =
          instr != computation_->root_instruction() &&
          absl::c_all_of(instr->users(), [&](const HloInstruction* user) {
            // A dot that computes a transient from a transient would have
            // to compute a tile of its operand for each of its own tiles.
            return (transients.contains(user) &&
                    user->opcode() != HloOpcode::kDot) ||
                   ConsumedTransient(user, transients) == instr;
          });
      if (!is_computed_from_small_operands || !is_only_contracted) {
        transients.erase(instr);
        changed = true;
      }
    }
  }
  if (transients.empty()) {
    return {};
  }

  // Group the transients that are connected by their operands.
  absl::flat_hash_map<const HloInstruction*, int> chain_of;
  std::vector<Chain> chains;
  for (const HloInstruction* instr : candidates) {
    if (!transients.contains(instr) || chain_of.contains(instr)) {
      continue;
    }
    const int chain_id = chains.size();
    chains.emplace_back();
    std::vector<const HloInstruction*> worklist = {instr};
    chain_of[instr] = chain_id;
    while (!worklist.empty()) {
      const HloInstruction* current = worklist.back();
      worklist.pop_back();
      auto visit = [&](const HloInstruction* neighbor) {
        if (transients.contains(neighbor) &&
            chain_of.emplace(neighbor, chain_id).second) {
          worklist.push_back(neighbor);
        }
      };
      absl::c_for_each(current->operands(), visit);
      absl::c_for_each(current->users(), visit);
    }
  }
  for (const HloInstruction* instr : candidates) {
    if (transients.contains(instr)) {
      chains[chain_of.at(instr)].transients.push_back(instr);
    }
  }
  for (HloInstruction* instr : post_order) {
    const HloInstruction* transient =
        transients.contains(instr) ? nullptr
                                   : ConsumedTransient(instr, transients);
    if (transient == nullptr) {
      continue;
    }
    Consumer consumer;
    consumer.instruction = instr;
    consumer.transient = transient;
    InstructionSet visited = {transient};
    std::vector<const HloInstruction*> worklist = {transient};
    while (!worklist.empty()) {
      const HloInstruction* current = worklist.back();
      worklist.pop_back();
      consumer.cone.push_back(current);
      for (const HloInstruction* operand : current->operands()) {
        if (transients.contains(operand) && visited.insert(operand).second) {
          worklist.push_back(operand);
        }
      }
    }
    chains[chain_of.at(transient)].consumers.push_back(std::move(consumer));
  }
  return chains;
}

// Returns whether the fusions of `chain` are expected to take less time than
// the kernels that compute the chain if its transients are written to memory.
bool IsProfitable(const Chain& chain, const se::DeviceDescription& device_info,
                  const GemmChainFusionOptions& options) {
  // A dot result is written by a GEMM, and the operand of a GEMM is read from
  // memory. The elementwise instructions in between are fused, so that each
  // kernel reads the closest transients that are in memory.
  InstructionSet in_memory;
  double library_flops = 0;
  for (const HloInstruction* transient : chain.transients) {
    if (transient->opcode() == HloOpcode::kDot) {
      in_memory.insert(transient);
      library_flops += DotFlops(transient);
    }
  }
  for (const Consumer& consumer : chain.consumers) {
    if (consumer.instruction->opcode() == HloOpcode::kDot) {
      in_memory.insert(consumer.transient);
      library_flops += DotFlops(consumer.instruction);
    }
  }
  const InstructionSet transients(chain.transients.begin(),
                                  chain.transients.end());
  auto bytes_read_from = [&](std::vector<const HloInstruction*> worklist) {
    double bytes = 0;
    InstructionSet visited(worklist.begin(), worklist.end());
    while (!worklist.empty()) {
      const HloInstruction* current = worklist.back();
      worklist.pop_back();
      if (in_memory.contains(current)) {
        bytes += ShapeUtil::ByteSizeOf(current->shape());
        continue;
      }
      for (const HloInstruction* operand : current->operands()) {
        if (transients.contains(operand) && visited.insert(operand).second) {
          worklist.push_back(operand);
        }
      }
    }
    return bytes;
  };
  double bytes = 0;
  for (const HloInstruction* transient : chain.transients) {
    if (!in_memory.contains(transient)) {
      continue;
    }
    bytes += ShapeUtil::ByteSizeOf(transient->shape());
    std::vector<const HloInstruction*> operands;
    for (const HloInstruction* operand : transient->operands()) {
      if (transients.contains(operand)) {
        operands.push_back(operand);
      }
    }
    bytes += bytes_read_from(std::move(operands));
  }
  double fused_flops = 0;
  for (const Consumer& consumer : chain.consumers) {
    bytes += bytes_read_from({consumer.transient});
    if (consumer.instruction->opcode() == HloOpcode::kDot) {
      fused_flops += DotFlops(consumer.instruction);
    }
    for (const HloInstruction* transient : consumer.cone) {
      if (transient->opcode() == HloOpcode::kDot) {
        fused_flops += DotFlops(transient);
      }
    }
  }

  // Without a description of the device there is nothing to compare.
  if (device_info.core_count() <= 0 || device_info.memory_bandwidth() <= 0) {
    return false;
  }
  const auto* cuda_cc =
      device_info.gpu_compute_capability().cuda_compute_capability();
  double flops_per_core = kDotFlopsPerCorePerSecond;
  if (cuda_cc != nullptr) {
    if (cuda_cc->HasTcgen05()) {
      // Blackwell datacenter (B200/GB200: ~2250 TFLOP/s BF16 / 148 SMs).
      flops_per_core = 15.0e12;
    } else if (cuda_cc->IsAtLeastHopper()) {
      // Hopper (H100/H200: ~989 TFLOP/s BF16 / 132 SMs).
      flops_per_core = 7.5e12;
    } else if (cuda_cc->IsAmpere() && !cuda_cc->IsAda()) {
      // Ampere datacenter (A100: ~312 TFLOP/s BF16 / 108 SMs).
      flops_per_core = 2.9e12;
    }
  }
  const double flops_per_second = flops_per_core * device_info.core_count();
  const double unfused_seconds =
      library_flops / (kLibrarySpeedup * flops_per_second) +
      bytes / device_info.memory_bandwidth() +
      kKernelSeconds * (in_memory.size() + chain.consumers.size());
  const double fused_seconds = fused_flops / flops_per_second +
                               kFusedKernelSeconds * chain.consumers.size();
  VLOG(2) << "Chain of " << chain.transients.front()->name() << " with "
          << chain.transients.size() << " transients and "
          << chain.consumers.size() << " consumers: " << fused_seconds * 1e3
          << " ms fused, " << unfused_seconds * 1e3 << " ms unfused";
  return fused_seconds <= options.max_slowdown * unfused_seconds;
}

// Builds the fusion of a consumer: the consumer, the transients it depends on,
// and the operands of these that are not worth a kernel and a buffer of their
// own.
class FusionBuilder {
 public:
  FusionBuilder(const Consumer& consumer, const InstructionSet& transients,
                const se::GpuComputeCapability& gpu_version,
                bool inline_operands)
      : root_(consumer.instruction),
        transients_(transients),
        gpu_version_(gpu_version),
        inline_operands_(inline_operands),
        transient_elements_(ShapeUtil::ElementsIn(consumer.transient->shape())),
        builder_("gemm_chain_computation") {}

  // The fusion is added to the computation of the consumer but does not
  // replace the consumer yet.
  HloFusionInstruction* Build() {
    Clone(root_);
    HloComputation* computation =
        root_->GetModule()->AddComputationAndUnifyNamesAndIds(
            builder_.Build(), /*is_entry=*/false);
    HloInstruction* fusion =
        root_->parent()->AddInstruction(HloInstruction::CreateFusion(
            root_->shape(), HloInstruction::FusionKind::kCustom, operands_,
            computation));
    fusion->set_metadata(root_->metadata());
    fusion->GetModule()->SetAndUniquifyInstrName(fusion, "gemm_chain_fusion");
    return Cast<HloFusionInstruction>(fusion);
  }

 private:
  bool IsPartOfChain(const HloInstruction* instr) const {
    return instr == root_ || transients_.contains(instr);
  }

  // Whether the fusion computes `instr`, which is not part of the chain,
  // instead of reading its result.
  bool IsInlinable(const HloInstruction* instr) const {
    if (IsScalarConstant(instr)) {
      return true;
    }
    if (!inline_operands_ || !IsStaticArray(instr->shape()) ||
        instr->HasSideEffect() || instr->HasControlDependencies() ||
        !IsTritonSupportedInstructionForFusion(*instr, gpu_version_)
             .IsAllowed()) {
      return false;
    }
    if (IsDataMovement(instr) || instr->opcode() == HloOpcode::kIota) {
      return true;
    }
    return instr->IsElementwise() && instr->operand_count() > 0 &&
           (ShapeUtil::ElementsIn(instr->shape()) * kInliningRatio >=
                transient_elements_ ||
            ReadsLessThanItWrites(instr));
  }

  // Whether `instr` computes its result from operands that are smaller than
  // the result, e.g. a causal mask that compares two iotas, or a mask that
  // compares the broadcast segment ids of the queries and the keys. Reading
  // such a result from memory is slower than computing it.
  bool ReadsLessThanItWrites(const HloInstruction* instr) const {
    if (auto it = reads_less_than_it_writes_.find(instr);
        it != reads_less_than_it_writes_.end()) {
      return it->second;
    }
    bool result;
    switch (instr->opcode()) {
      case HloOpcode::kBroadcast:
      case HloOpcode::kIota:
        result = true;
        break;
      case HloOpcode::kConstant:
        result = IsScalarConstant(instr);
        break;
      default:
        result = instr->IsElementwise() && instr->operand_count() > 0 &&
                 absl::c_all_of(instr->operands(),
                                [&](const HloInstruction* operand) {
                                  return ReadsLessThanItWrites(operand);
                                });
    }
    reads_less_than_it_writes_[instr] = result;
    return result;
  }

  // Whether the fusion can compute the bf16 values that `instr` widens to f32
  // without reading the f32 values.
  bool CanNarrow(const HloInstruction* instr) const {
    while (IsDataMovement(instr) &&
           (IsPartOfChain(instr) || IsInlinable(instr))) {
      instr = instr->operand(0);
    }
    return GetWideningOfBf16(instr) == instr;
  }

  // Clones the bf16 values that `instr` widens to f32.
  HloInstruction* CloneNarrowed(HloInstruction* instr) {
    if (instr->opcode() == HloOpcode::kConvert) {
      return Clone(instr->mutable_operand(0));
    }
    if (auto it = narrowed_.find(instr); it != narrowed_.end()) {
      return it->second;
    }
    Shape shape = instr->shape();
    shape.set_element_type(BF16);
    HloInstruction* result =
        builder_.AddInstruction(instr->CloneWithNewOperands(
            shape, {CloneNarrowed(instr->mutable_operand(0))}));
    result->clear_backend_config();
    narrowed_[instr] = result;
    return result;
  }

  // Adds `dot`, a consumer whose rhs is the transient, as the transpose of the
  // dot with the operands swapped. A block then multiplies the tile of the
  // transient from the left like the dots that produce it, which keeps what
  // it holds in registers smaller: the kernels of ttt-v0 d512 are a third
  // faster this way. The transpose only relabels the tile of the result.
  HloInstruction* AddDotWithTransientOnTheLeft(
      const HloInstruction* dot, absl::Span<HloInstruction* const> operands) {
    const DotDimensionNumbers& dnums =
        Cast<HloDotInstruction>(dot)->dot_dimension_numbers();
    DotDimensionNumbers swapped_dnums;
    *swapped_dnums.mutable_lhs_batch_dimensions() =
        dnums.rhs_batch_dimensions();
    *swapped_dnums.mutable_rhs_batch_dimensions() =
        dnums.lhs_batch_dimensions();
    *swapped_dnums.mutable_lhs_contracting_dimensions() =
        dnums.rhs_contracting_dimensions();
    *swapped_dnums.mutable_rhs_contracting_dimensions() =
        dnums.lhs_contracting_dimensions();
    PrecisionConfig precision_config =
        Cast<HloDotInstruction>(dot)->precision_config();
    if (precision_config.operand_precision_size() == 2) {
      precision_config.mutable_operand_precision()->SwapElements(0, 1);
    }
    // The result of a dot has the batch dimensions first, then the other
    // dimensions of the lhs, then the other dimensions of the rhs.
    const int64_t rank = dot->shape().dimensions().size();
    const int64_t num_batch = dnums.lhs_batch_dimensions_size();
    const int64_t num_lhs_free =
        dot->operand(0)->shape().dimensions().size() - num_batch - 1;
    const int64_t num_rhs_free = rank - num_batch - num_lhs_free;
    std::vector<int64_t> permutation(rank);
    std::vector<int64_t> swapped_dimensions(rank);
    for (int64_t i = 0; i < rank; ++i) {
      permutation[i] = i < num_batch                  ? i
                       : i < num_batch + num_lhs_free ? i + num_rhs_free
                                                      : i - num_lhs_free;
      swapped_dimensions[permutation[i]] = dot->shape().dimensions(i);
    }
    HloInstruction* swapped = builder_.AddInstruction(HloInstruction::CreateDot(
        ShapeUtil::MakeShape(dot->shape().element_type(), swapped_dimensions),
        operands[1], operands[0], swapped_dnums, precision_config));
    return builder_.AddInstruction(
        HloInstruction::CreateTranspose(dot->shape(), swapped, permutation));
  }

  HloInstruction* Clone(HloInstruction* instr) {
    if (auto it = old_to_new_.find(instr); it != old_to_new_.end()) {
      return it->second;
    }
    HloInstruction* result;
    const bool is_part_of_chain = IsPartOfChain(instr);
    if (is_part_of_chain ||
        (num_inlined_ < kMaxInlinedInstructions && IsInlinable(instr))) {
      if (!is_part_of_chain) {
        ++num_inlined_;
      }
      std::vector<HloInstruction*> new_operands;
      new_operands.reserve(instr->operand_count());
      if (instr->opcode() == HloOpcode::kDot && CanMultiplyAsBf16(instr) &&
          CanNarrow(instr->operand(0)) && CanNarrow(instr->operand(1))) {
        new_operands = {CloneNarrowed(instr->mutable_operand(0)),
                        CloneNarrowed(instr->mutable_operand(1))};
      } else {
        for (HloInstruction* operand : instr->mutable_operands()) {
          new_operands.push_back(Clone(operand));
        }
      }
      if (instr == root_ && instr->opcode() == HloOpcode::kDot &&
          transients_.contains(instr->operand(1))) {
        result = AddDotWithTransientOnTheLeft(instr, new_operands);
      } else {
        result = builder_.AddInstruction(
            instr->CloneWithNewOperands(instr->shape(), new_operands));
      }
      // The tile sizes of the fusion are part of its own backend config.
      result->clear_backend_config();
    } else {
      result = builder_.AddInstruction(HloInstruction::CreateParameter(
          operands_.size(), instr->shape(),
          absl::StrCat("parameter_", operands_.size())));
      operands_.push_back(instr);
    }
    old_to_new_[instr] = result;
    return result;
  }

  HloInstruction* root_;
  const InstructionSet& transients_;
  const se::GpuComputeCapability& gpu_version_;
  const bool inline_operands_;
  const int64_t transient_elements_;
  HloComputation::Builder builder_;
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> old_to_new_;
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> narrowed_;
  mutable absl::flat_hash_map<const HloInstruction*, bool>
      reads_less_than_it_writes_;
  std::vector<HloInstruction*> operands_;
  int64_t num_inlined_ = 0;
};

absl::Status RemoveFusion(HloFusionInstruction* fusion) {
  HloComputation* fused_computation = fusion->called_computation();
  HloComputation* parent = fusion->parent();
  HloModule* module = fusion->GetModule();
  fusion->DetachFromOperandsAndUsers();
  ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(fusion));
  return module->RemoveEmbeddedComputation(fused_computation);
}

// The tile of the transients that a block of a fusion holds in registers, and
// how the block computes it.
//
// A consumer walks over the dimension of the transient that it contracts in
// steps of `contracted`, and keeps `kept` elements of the other dimension of
// the dots that produced the transient. These dots contract `producer`
// elements at a time. All sizes are at least kMinMatrixDimension where the
// dimensions are, so that the tensor cores can be used.
struct TileSizes {
  int64_t kept = 64;
  int64_t contracted = 32;
  int64_t producer = 128;
  int64_t num_warps = 4;
};

// Chooses the tile sizes for a fusion.
//  - `num_kept_elements` is the size of the result of the fusion without the
//    dimensions that the other operand of a consuming dot adds: the number of
//    blocks is this size divided by `kept`.
//  - `num_producers` is the number of dots that produce the transients.
//  - `shared_memory_bytes(tile_sizes)` estimates what the operands of the dots
//    of the fusion need in shared memory.
//
// A block keeps the tiles of the values that are live at the same time in
// registers, and the tiles of the operands of its dots in shared memory. A
// kernel that needs more registers than there are spills them to memory and
// is several times slower. How many registers a kernel needs is not known
// here, so the sizes below are the ones that were the fastest for the
// attention layers of ttt-v0 d512 on an RTX 4090, whose fusions hold between
// one and five producers:
//  - Tiles of 64 x 32 elements, and of 32 x 64 elements where 64 kept elements
//    would leave cores without a block.
//  - With four and more producers, half of that, and the operands of the
//    producers in two halves if there are enough blocks for all cores anyway.
template <typename SharedMemoryFn>
std::optional<TileSizes> ChooseTileSizes(
    int64_t num_kept_elements, int64_t num_producers,
    SharedMemoryFn shared_memory_bytes,
    const se::DeviceDescription& device_info) {
  constexpr int64_t kMinProducersOfLargeFusion = 4;
  const bool has_few_blocks = num_kept_elements / 64 < device_info.core_count();
  const auto* cuda_cc =
      device_info.gpu_compute_capability().cuda_compute_capability();
  const bool is_hopper_plus = cuda_cc != nullptr && cuda_cc->IsAtLeastHopper();
  TileSizes tile_sizes;
  if (is_hopper_plus && !has_few_blocks) {
    // Hopper WGMMA requires M >= 64; keep kept=64 whenever shared memory fits.
    tile_sizes.kept = 64;
    tile_sizes.contracted = 32;
    if (num_producers >= kMinProducersOfLargeFusion) {
      tile_sizes.producer = 64;
    }
  } else if (num_producers < kMinProducersOfLargeFusion) {
    tile_sizes.kept = has_few_blocks ? 32 : 64;
    tile_sizes.contracted = has_few_blocks ? 64 : 32;
  } else if (has_few_blocks) {
    tile_sizes.kept = 16;
    tile_sizes.contracted = 64;
  } else {
    tile_sizes.kept = 32;
    tile_sizes.contracted = 32;
    tile_sizes.producer = 64;
  }
  // Shrink the tiles until the estimate fits, the ones that cost the least
  // first. A kernel that fills the shared memory of a core on its own also
  // needs most of its registers: the kernels of ttt-v0 d512 with an estimate
  // above 60% spill registers with the tile sizes above and are up to twice
  // as fast with smaller ones. The estimate is not exact, and a kernel that
  // does not fit after all is generated again with smaller tiles for its
  // loops, see TritonKernelSource::set_smaller_tiles_provider.
  constexpr double kMaxSharedMemoryFraction = 0.6;
  const int64_t available =
      kMaxSharedMemoryFraction * device_info.shared_memory_per_block_optin();
  while (shared_memory_bytes(tile_sizes) > available) {
    if (tile_sizes.contracted > 32) {
      tile_sizes.contracted /= 2;
    } else if (tile_sizes.kept > 32) {
      tile_sizes.kept /= 2;
    } else if (tile_sizes.producer > 64) {
      tile_sizes.producer /= 2;
    } else if (tile_sizes.contracted > kMinMatrixDimension) {
      tile_sizes.contracted /= 2;
    } else if (tile_sizes.kept > kMinMatrixDimension) {
      tile_sizes.kept /= 2;
    } else if (tile_sizes.producer > kMinMatrixDimension) {
      tile_sizes.producer /= 2;
    } else {
      return std::nullopt;
    }
  }
  return tile_sizes;
}

// Returns the tile sizes of the result of `root`, the consumer of a fusion:
// the dimension of the transient that the root keeps is covered by tiles of
// `kept_tile_size`, the dimensions that the other operand of a dot adds by a
// single tile. The remaining dimensions are batch dimensions.
std::vector<int64_t> GetOutputTileSizes(const HloInstruction* root,
                                        bool lhs_is_transient,
                                        int64_t kept_tile_size) {
  const int64_t rank = root->shape().dimensions().size();
  std::vector<int64_t> tile_sizes(rank, 1);
  // The dimensions of the result that are dimensions of the transient.
  std::vector<int64_t> kept;
  if (root->opcode() == HloOpcode::kReduce) {
    kept.resize(rank);
    absl::c_iota(kept, 0);
  } else {
    const int64_t num_batch = Cast<HloDotInstruction>(root)
                                  ->dot_dimension_numbers()
                                  .lhs_batch_dimensions_size();
    const int64_t num_lhs_free =
        root->operand(0)->shape().dimensions().size() - num_batch - 1;
    for (int64_t i = 0; i < rank; ++i) {
      const bool is_lhs_free = i >= num_batch && i < num_batch + num_lhs_free;
      const bool is_rhs_free = i >= num_batch + num_lhs_free;
      if (lhs_is_transient ? is_rhs_free : is_lhs_free) {
        tile_sizes[i] = root->shape().dimensions(i);
      } else {
        kept.push_back(i);
      }
    }
  }
  // Of the dimensions of the transient, the largest one is not a batch
  // dimension of the dot that produced it.
  if (!kept.empty()) {
    const int64_t largest =
        *absl::c_max_element(kept, [&](int64_t a, int64_t b) {
          return root->shape().dimensions(a) < root->shape().dimensions(b);
        });
    tile_sizes[largest] =
        std::min(root->shape().dimensions(largest), kept_tile_size);
  }
  return tile_sizes;
}

// Sets the backend config of `fusion` and returns whether the Triton emitter
// can tile the fusion with it.
absl::StatusOr<bool> ConfigureFusion(HloFusionInstruction* fusion,
                                     const Consumer& consumer,
                                     const InstructionSet& transients,
                                     const se::DeviceDescription& device_info,
                                     mlir::MLIRContext* mlir_context) {
  // The root of the fusion is the consumer, or its transpose if the fusion
  // has the transient on the left of a dot that had it on the right.
  const HloInstruction* root = fusion->fused_expression_root();
  if (root->opcode() == HloOpcode::kTranspose) {
    root = root->operand(0);
  }
  const bool root_is_dot = root->opcode() == HloOpcode::kDot;

  std::vector<const HloInstruction*> producers;
  for (const HloInstruction* instr : fusion->fused_instructions()) {
    if (instr->opcode() == HloOpcode::kDot && instr != root) {
      producers.push_back(instr);
    }
  }
  // What the operands of the dots occupy in shared memory at the same time.
  // A block computes a tile of the transients for each step along the
  // contracted dimension. The operand tiles along the kept dimension do not
  // change from step to step and are all in shared memory, unless a producer
  // takes its operands in several parts. The other tiles replace each other.
  auto shared_memory_bytes = [&](const TileSizes& tile_sizes) {
    int64_t kept_bytes = 0;
    int64_t largest_contracted_bytes = 0;
    for (const HloInstruction* producer : producers) {
      const int64_t contracting = GetDotSizes(producer).contracting;
      const int64_t element_bytes = ShapeUtil::ByteSizeOfPrimitiveType(
          producer->operand(0)->shape().element_type());
      const int64_t tile_bytes =
          std::min(contracting, tile_sizes.producer) * element_bytes;
      if (contracting <= tile_sizes.producer) {
        kept_bytes += tile_sizes.kept * tile_bytes;
        largest_contracted_bytes = std::max(largest_contracted_bytes,
                                            tile_sizes.contracted * tile_bytes);
      } else {
        largest_contracted_bytes =
            std::max(largest_contracted_bytes,
                     (tile_sizes.kept + tile_sizes.contracted) * tile_bytes);
      }
    }
    if (root_is_dot) {
      const int64_t element_bytes = ShapeUtil::ByteSizeOfPrimitiveType(
          root->operand(0)->shape().element_type());
      largest_contracted_bytes = std::max(
          largest_contracted_bytes,
          tile_sizes.contracted *
              (tile_sizes.kept + GetDotSizes(root).rhs_free) * element_bytes);
    }
    return kept_bytes + largest_contracted_bytes;
  };
  const int64_t num_kept_elements =
      ShapeUtil::ElementsIn(root->shape()) /
      (root_is_dot ? GetDotSizes(root).rhs_free : 1);
  const std::optional<TileSizes> tile_sizes = ChooseTileSizes(
      num_kept_elements, producers.size(), shared_memory_bytes, device_info);
  if (!tile_sizes.has_value()) {
    VLOG(2) << "The operands of the dots of the fusion of " << root->name()
            << " do not fit in shared memory";
    return false;
  }

  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);
  absl::StatusOr<std::unique_ptr<TilingSpace>> tiling_space =
      TilingSpace::Create(*fusion_adaptor, mlir_context);
  if (!tiling_space.ok()) {
    VLOG(2) << "No tiling space for the fusion of " << root->name() << ": "
            << tiling_space.status();
    return false;
  }

  BlockLevelParameters parameters;
  parameters.output_tile_sizes = {GetOutputTileSizes(
      consumer.instruction,
      transients.contains(consumer.instruction->operand(0)), tile_sizes->kept)};
  parameters.num_warps = tile_sizes->num_warps;
  for (const TilingSpace::DimensionInfo& dimension :
       (*tiling_space)->dimensions()) {
    if (dimension.type != TilingSpace::DimensionSemantics::kSequential) {
      continue;
    }
    parameters.sequential_tile_sizes.push_back(std::min(
        dimension.dimension_size,
        dimension.hlo == root ? tile_sizes->contracted : tile_sizes->producer));
  }

  absl::StatusOr<llvm::SmallVector<int64_t>> concrete_tile_sizes =
      xtile::GetTilingSpaceConcreteSizes(
          **tiling_space, parameters,
          /*enable_same_shape_multi_output_fusion=*/false);
  if (!concrete_tile_sizes.ok()) {
    VLOG(2) << "No tile sizes for the fusion of " << root->name() << ": "
            << concrete_tile_sizes.status();
    return false;
  }
  if (absl::Status status =
          (*tiling_space)
              ->AssignTileSizes(GetPaddedTileSizes(*concrete_tile_sizes));
      !status.ok()) {
    VLOG(2) << "Cannot tile the fusion of " << root->name() << ": " << status;
    return false;
  }
  absl::StatusOr<TiledHloComputation> tiled_computation =
      TiledHloComputation::Tile(*fusion_adaptor, std::move(*tiling_space));
  if (!tiled_computation.ok()) {
    VLOG(2) << "Cannot tile the fusion of " << root->name() << ": "
            << tiled_computation.status();
    return false;
  }
  if (Decision decision =
          VerifyTritonConstraints(*tiled_computation, device_info);
      !decision.IsAllowed()) {
    VLOG(2) << "Triton cannot generate the fusion of " << root->name() << ": "
            << decision.Explain();
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                        fusion->backend_config<GpuBackendConfig>());
  FusionBackendConfig& fusion_config =
      *gpu_config.mutable_fusion_backend_config();
  // Other fusion passes must not add instructions to the fusion: its tile
  // sizes are chosen for the chain.
  fusion_config.set_kind(kTritonNestedGemmFusionKind);
  *fusion_config.mutable_block_level_fusion_config() =
      parameters.ToBlockLevelFusionConfig();
  ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_config));
  return true;
}

// Fuses the consumers of `chain` if Triton can generate all of them. Returns
// whether it did.
absl::StatusOr<bool> FuseChain(const Chain& chain,
                               const InstructionSet& transients,
                               const se::DeviceDescription& device_info,
                               mlir::MLIRContext* mlir_context) {
  std::vector<HloFusionInstruction*> fusions;
  auto remove_fusions = [&]() -> absl::Status {
    for (HloFusionInstruction* fusion : fusions) {
      ABSL_RETURN_IF_ERROR(RemoveFusion(fusion));
    }
    return absl::OkStatus();
  };
  for (const Consumer& consumer : chain.consumers) {
    if (consumer.cone.size() > kMaxConeSize) {
      ABSL_RETURN_IF_ERROR(remove_fusions());
      return false;
    }
    bool is_configured = false;
    for (bool inline_operands : {true, false}) {
      HloFusionInstruction* fusion =
          FusionBuilder(consumer, transients,
                        device_info.gpu_compute_capability(), inline_operands)
              .Build();
      ABSL_ASSIGN_OR_RETURN(is_configured,
                            ConfigureFusion(fusion, consumer, transients,
                                            device_info, mlir_context));
      if (is_configured) {
        fusions.push_back(fusion);
        break;
      }
      ABSL_RETURN_IF_ERROR(RemoveFusion(fusion));
    }
    if (!is_configured) {
      // The transients of the chain are written to memory for this consumer.
      // The other consumers then read them from there.
      ABSL_RETURN_IF_ERROR(remove_fusions());
      return false;
    }
  }
  for (int64_t i = 0; i < fusions.size(); ++i) {
    HloInstruction* consumer = chain.consumers[i].instruction;
    VLOG(2) << "Fusing " << consumer->name() << " with "
            << chain.consumers[i].cone.size() << " transients";
    ABSL_RETURN_IF_ERROR(
        consumer->parent()->ReplaceInstruction(consumer, fusions[i]));
  }
  return true;
}

}  // namespace

absl::StatusOr<bool> GemmChainFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (!EnsureTritonSupportsComputeCapability(
           device_info_.gpu_compute_capability())
           .ok()) {
    return false;
  }
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (!computation->caller_instructions(HloOpcode::kCustomCall).empty()) {
      continue;
    }
    InstructionSet transients;
    const std::vector<Chain> chains =
        ChainFinder(computation, device_info_, options_).Find(transients);
    for (const Chain& chain : chains) {
      if (chain.consumers.empty() ||
          !IsProfitable(chain, device_info_, options_)) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(bool fused, FuseChain(chain, transients,
                                                  device_info_, mlir_context_));
      changed |= fused;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla

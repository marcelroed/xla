/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/MLIRContext.h"
#include "tsl/platform/path.h"
#include "xla/backends/gpu/codegen/triton/fusion.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/coalescing_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_dot_fusion_cost_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/constraint_expression.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

using ::xla::xtile::BlockLevelParameters;
using ::xla::xtile::GetTilingSpaceConcreteSizes;

namespace {

namespace dot_model = ::xla::gpu::gpu_dot_fusion_cost_model;

inline bool FastAutotuneEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("XLA_DISABLE_FAST_AUTOTUNE");
    return v == nullptr || std::string_view(v) != "1";
  }();
  return enabled;
}

// Information about an operand read.
struct OperandReadInfo {
  // Total number of bytes read from the operand.
  int64_t total_bytes_read = 0;

  // Factor, between 0 and 1, determining how much of the chip's HBM bandwidth
  // is actually attained when reading this operand.
  double read_bandwidth_utilization_rate = 1.0;
};

using OperandReadMap =
    absl::flat_hash_map<const HloInstruction*, OperandReadInfo>;

// Accumulates `tile_bytes_read` and tracks the minimum
// `bandwidth_utilization_rate` for `hlo` in `read_map`.
void RecordOperandRead(const HloInstruction* hlo, int64_t tile_bytes_read,
                       double bandwidth_utilization_rate,
                       OperandReadMap& read_map) {
  OperandReadInfo& operand_read_info = read_map[hlo];
  operand_read_info.total_bytes_read += tile_bytes_read;
  // TODO(b/332714755): using std::min is more pessimistic than it needs
  // to be since it'll end up assuming that if one read is done with lower
  // bandwidth, all other reads of the same operand will also be done with
  // lower bandwidth. But it's a start. We should refactor this function
  // to properly track each read independently later.
  operand_read_info.read_bandwidth_utilization_rate =
      std::min(operand_read_info.read_bandwidth_utilization_rate,
               bandwidth_utilization_rate);
}

// Returns the unique bytes read from DRAM for an operand, capped at the
// operand's total size since re-reads across tiles are assumed to hit cache.
int64_t GetDramBytesRead(const HloInstruction* hlo, const OperandReadInfo& info,
                         const HloCostAnalysis::ShapeSizeFunction& shape_size) {
  return std::min(shape_size(hlo->shape()), info.total_bytes_read);
}

// Computes total net HBM bytes read across all unique operands.
int64_t GetNetBytesRead(const OperandReadMap& read_map,
                        const HloCostAnalysis::ShapeSizeFunction& shape_size) {
  int64_t net_bytes = 0;
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [hlo, info] : read_map) {
    net_bytes += GetDramBytesRead(hlo, info, shape_size);
  }
  return net_bytes;
}

// Computes the memory read time across all operands.
absl::Duration ComputeReadTime(
    const OperandReadMap& read_map, const se::DeviceDescription& device_info,
    int64_t num_blocks, const HloCostAnalysis::ShapeSizeFunction& shape_size,
    bool include_cache_rereads = true, double max_bandwidth_utilization = 1.0) {
  absl::Duration read_time = absl::ZeroDuration();
  // `absl::Duration` addition uses exact fixed-point integer arithmetic, so
  // map iteration order does not affect the accumulated result.
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [hlo, operand_read_info] : read_map) {
    int64_t dram_bytes = GetDramBytesRead(hlo, operand_read_info, shape_size);
    int64_t total_bytes =
        include_cache_rereads ? operand_read_info.total_bytes_read : dram_bytes;

    read_time += GpuPerformanceModelBase::ReadTimeWithDRAMHeuristic(
        device_info, num_blocks, /*n_bytes_net=*/dram_bytes,
        /*n_bytes_total=*/total_bytes,
        /*element_type=*/hlo->shape().element_type(),
        /*hbm_bandwidth_utilization_rate=*/
        std::min(operand_read_info.read_bandwidth_utilization_rate,
                 max_bandwidth_utilization));
  }
  return read_time;
}

// Returns the number of elements in the tile after each dimension is padded to
// the next power of 2.
// TODO(b/353484968): Delete this function once we have constraints to only
// propagate tile sizes that are a power of 2.
int64_t GetPaddedTileSize(absl::Span<int64_t const> tile_sizes) {
  int64_t result = 1;
  for (int64_t tile_size : tile_sizes) {
    result *= llvm::PowerOf2Ceil(tile_size);
  }
  return result;
}

int64_t GetStaticPaddedTileSize(const OpTile& tile) {
  int64_t result = 1;
  for (const DimTile& dim_tile : tile.dim_tiles()) {
    if (dim_tile.size &&
        dim_tile.size.GetType() == SymbolicExprType::kConstant) {
      result *= llvm::PowerOf2Ceil(dim_tile.size.GetValue());
    } else {
      absl::StatusOr<llvm::SmallVector<int64_t>> tile_sizes =
          tile.GetStaticTileSizes();
      CHECK_OK(tile_sizes);
      return GetPaddedTileSize(*tile_sizes);
    }
  }
  return result;
}

// Evaluates the symbolic sizes of `tile` for `variable_values`, the values of
// all tiling space variables.
llvm::SmallVector<int64_t> EvaluateTileSizes(
    const OpTile& tile, absl::Span<const int64_t> variable_values) {
  return llvm::map_to_vector(tile.dim_tiles(), [&](const DimTile& dim_tile) {
    return dim_tile.size.Evaluate(variable_values);
  });
}

// Constructs the values of all tiling space variables for `tiling_space` and
// concrete `tile_sizes`.
llvm::SmallVector<int64_t> GetTilingSpaceVariableValues(
    const TilingSpace& tiling_space, absl::Span<const int64_t> tile_sizes) {
  // The tiling space variables are tile IDs and tile sizes of all dimensions,
  // followed by runtime variables. The tile sizes of a concrete tiling are
  // constants, so any valid tile ID and runtime variable value gives the same
  // result. 0 is valid for both.
  const int64_t num_dimensions = tiling_space.num_dimensions();
  llvm::SmallVector<int64_t> variable_values(
      2 * num_dimensions + tiling_space.num_rt_vars(), 0);
  absl::c_copy(tiling_space.ExpandTileSizes(tile_sizes),
               variable_values.begin() + num_dimensions);
  return variable_values;
}

// This is a conservative estimate to make sure that we don't get a tile that
// is too big and results in register spills for boundary instructions (roots
// and fusion operands) and iotas.
//
// We had the following reasoning for the value of this constant:
//  * Whenever a block needs to use a tile more than once, it needs to
//    either (1) load the tile from HBM several times, or (2) store the tile
//    in registers at the same time as some of the results. That is the case
//    for normalization diamonds for instance, where the input tile is used
//    twice.
//  * We expect kernels without reuse to benefit from smaller tile sizes
//    anyway.
//  * We use around 20% of the registers as working memory for indexing
//    computations and expensive instructions like exponential or cosine.
//
// This value was empirically determined in September 2024 and may change in
// the future.
constexpr double kFractionOfRegistersEstimatedForBoundaryAndIotaTiles = 0.4;

// Number of 32-bit registers needed to store all tiles of `tiled_hlo`, using
// `get_padded_tile_size` to compute the padded size of each tile. 64-bit types
// use two registers per element. Sub-32-bit types are unpacked to one value per
// register.
int64_t NumRegisters(
    const TiledHloInstruction& tiled_hlo,
    absl::FunctionRef<int64_t(const OpTile&)> get_padded_tile_size) {
  int64_t num_registers = 0;
  for (int64_t k = 0; k < tiled_hlo.tiles().size(); ++k) {
    num_registers +=
        CeilOfRatio(primitive_util::BitWidth(
                        GetFirstShape(tiled_hlo.hlo(), k).element_type()),
                    32) *
        get_padded_tile_size(tiled_hlo.tile(k));
  }
  return num_registers;
}

// Checks if the tile is too large to fit in registers and would result in
// spilling.
//
// Spilling almost always causes significant performance regressions, so this
// heuristic tries to be safe and increase recall at the cost of precision.
bool DoesTileFitInRegisters(int64_t num_registers,
                            const TiledHloInstruction& tiled_hlo,
                            const HloFusionAdaptor& fusion_adaptor,
                            absl::Span<const TiledHloInstruction* const> roots,
                            const se::DeviceDescription& device_info) {
  bool is_root = absl::c_linear_search(roots, &tiled_hlo);
  bool is_operand = !fusion_adaptor.ContainsInstruction(tiled_hlo.hlo());
  // Iota is not an operand, but usually needs to be materialized in
  // registers.
  bool is_iota = tiled_hlo.hlo()->opcode() == HloOpcode::kIota;
  // Roots, fusion operands, and iotas are likely to fully materialize in
  // registers. We use a more relaxed check on intermediate instructions
  // (e.g. needed for broadcasts that expand tensor sizes).
  double fraction_of_registers_available =
      (is_root || is_operand || is_iota)
          ? kFractionOfRegistersEstimatedForBoundaryAndIotaTiles
          : 1.0;

  // Register allocation happens at PTX->SASS level, so we can't know the exact
  // number of registers used by a kernel. We make a few assumptions about the
  // kernel we will generate (this may not hold in the future):
  //
  //  * We'll need at least 1 register to store 1 element of the tile.
  //  * All values of the tile are live at the same time.
  //  * If all values don't need to be live at the same time (for example to
  //    compute a reduction), it will be modeled by an explicit loop with
  //    smaller tiles inside during tiling propagation.
  //
  // TODO(b/363194951): Check how many registers we need for scratch memory
  // for indexing computation and expensive instructions like exponential or
  // cosine.
  return num_registers <= fraction_of_registers_available *
                              device_info.registers_per_block_limit();
}

struct ConcreteTileAccess {
  llvm::SmallVector<int64_t> GetTileSizes(const OpTile& tile) const {
    const auto dim_tiles = tile.dim_tiles();
    llvm::SmallVector<int64_t> sizes;
    sizes.reserve(dim_tiles.size());
    for (const DimTile& dim_tile : dim_tiles) {
      if (dim_tile.size &&
          dim_tile.size.GetType() == SymbolicExprType::kConstant) {
        sizes.push_back(dim_tile.size.GetValue());
      } else {
        absl::StatusOr<llvm::SmallVector<int64_t>> slow_sizes =
            tile.GetStaticTileSizes();
        CHECK_OK(slow_sizes);
        return std::move(*slow_sizes);
      }
    }
    return sizes;
  }

  llvm::SmallVector<int64_t> GetTileStrides(const OpTile& tile) const {
    const auto dim_tiles = tile.dim_tiles();
    llvm::SmallVector<int64_t> strides;
    strides.reserve(dim_tiles.size());
    for (const DimTile& dim_tile : dim_tiles) {
      if (dim_tile.stride &&
          dim_tile.stride.GetType() == SymbolicExprType::kConstant) {
        strides.push_back(dim_tile.stride.GetValue());
      } else {
        absl::StatusOr<llvm::SmallVector<int64_t>> slow_strides =
            tile.GetStaticTileStrides();
        CHECK_OK(slow_strides);
        return std::move(*slow_strides);
      }
    }
    return strides;
  }

  int64_t GetPaddedSize(const OpTile& tile) const {
    return GetStaticPaddedTileSize(tile);
  }

  int64_t GetDimTileSize(const TilingSpace::DimensionInfo& dim) const {
    CHECK(dim.tile_size.has_value()) << dim.ToString();
    return *dim.tile_size;
  }

  int64_t GetNumOutputTiles(const TiledHloComputation& comp) const {
    return comp.num_output_tiles();
  }

  double BandwidthUtilization(const TiledHloInstruction& hbm_access_instr,
                              const se::DeviceDescription& device_info,
                              int64_t output_index = 0) const {
    const OpTile& tile = hbm_access_instr.tile(output_index);
    const Shape& shape = GetFirstShape(hbm_access_instr.hlo(), output_index);
    const auto dim_tiles = tile.dim_tiles();
    int64_t contiguous_elements = 1;
    for (const auto dim_idx : shape.layout().minor_to_major()) {
      CHECK_LT(dim_idx, dim_tiles.size());
      const DimTile& dim_tile = dim_tiles[dim_idx];
      if (!dim_tile.stride ||
          dim_tile.stride.GetType() != SymbolicExprType::kConstant ||
          !dim_tile.size ||
          dim_tile.size.GetType() != SymbolicExprType::kConstant) {
        return BandwidthUtilizationRateHeuristicForTiledMemoryAccess(
            hbm_access_instr, device_info, output_index);
      }
      if (dim_tile.stride.GetValue() != 1) {
        break;
      }
      int64_t tile_size = dim_tile.size.GetValue();
      int64_t dim_size = shape.dimensions(dim_idx);
      contiguous_elements *= std::min(tile_size, dim_size);
      if (tile_size < dim_size) {
        break;
      }
    }
    int64_t contiguous_bytes_accessed =
        contiguous_elements *
        ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
    int64_t transaction_size_bytes =
        device_info.dram_to_l2_transaction_size_bytes();
    int64_t effective_bytes_accessed =
        transaction_size_bytes *
        CeilOfRatio(contiguous_bytes_accessed, transaction_size_bytes);
    return 1.0 * contiguous_bytes_accessed / effective_bytes_accessed;
  }

  bool HasInvalidEval() const { return false; }
};

struct SymbolicTileAccess {
  absl::Span<const int64_t> variable_values;
  absl::Span<const int64_t> expanded_tile_sizes;
  mutable bool has_invalid_eval = false;

  llvm::SmallVector<int64_t> GetTileSizes(const OpTile& tile) const {
    llvm::SmallVector<int64_t> sizes;
    sizes.reserve(tile.dim_tiles().size());
    for (const DimTile& dim_tile : tile.dim_tiles()) {
      std::optional<int64_t> val =
          dim_tile.size.SafeEvaluate(variable_values);
      if (!val.has_value() || *val <= 0) {
        has_invalid_eval = true;
        sizes.push_back(1);
      } else {
        sizes.push_back(*val);
      }
    }
    return sizes;
  }

  llvm::SmallVector<int64_t> GetTileStrides(const OpTile& tile) const {
    llvm::SmallVector<int64_t> strides;
    strides.reserve(tile.dim_tiles().size());
    for (const DimTile& dim_tile : tile.dim_tiles()) {
      std::optional<int64_t> sz = dim_tile.size.SafeEvaluate(variable_values);
      if (!sz.has_value() || *sz <= 0) {
        has_invalid_eval = true;
        strides.push_back(1);
        continue;
      }
      if (*sz <= 1) {
        strides.push_back(1);
        continue;
      }
      std::optional<int64_t> st = dim_tile.stride.SafeEvaluate(variable_values);
      if (!st.has_value() || *st <= 0) {
        has_invalid_eval = true;
        strides.push_back(1);
      } else {
        strides.push_back(*st);
      }
    }
    return strides;
  }

  int64_t GetPaddedSize(const OpTile& tile) const {
    int64_t result = 1;
    for (const DimTile& dim_tile : tile.dim_tiles()) {
      std::optional<int64_t> val =
          dim_tile.size.SafeEvaluate(variable_values);
      if (!val.has_value() || *val <= 0) {
        has_invalid_eval = true;
      } else {
        result *= llvm::PowerOf2Ceil(*val);
      }
    }
    return result;
  }

  int64_t GetDimTileSize(const TilingSpace::DimensionInfo& dim) const {
    return expanded_tile_sizes[dim.id.value()];
  }

  int64_t GetNumOutputTiles(const TiledHloComputation& comp) const {
    int64_t res = 1;
    for (const auto& dim : comp.tiling_space().dimensions()) {
      if (dim.type != TilingSpace::DimensionSemantics::kParallel) {
        continue;
      }
      res *= CeilOfRatio(dim.dimension_size,
                         expanded_tile_sizes[dim.id.value()]);
    }
    return res;
  }

  double BandwidthUtilization(const TiledHloInstruction& hbm_access_instr,
                              const se::DeviceDescription& device_info,
                              int64_t output_index = 0) const {
    const OpTile& tile = hbm_access_instr.tile(output_index);
    const Shape& shape = GetFirstShape(hbm_access_instr.hlo(), output_index);
    const auto& dim_tiles = tile.dim_tiles();
    const int64_t num_dim_tiles = static_cast<int64_t>(dim_tiles.size());

    int64_t contiguous_elements = 1;
    for (const auto dim_idx : shape.layout().minor_to_major()) {
      if (dim_idx >= num_dim_tiles) {
        break;
      }
      const DimTile& dim_tile = dim_tiles[dim_idx];
      std::optional<int64_t> sz = dim_tile.size.SafeEvaluate(variable_values);
      if (!sz.has_value() || *sz <= 0) {
        has_invalid_eval = true;
        break;
      }
      int64_t tile_size = *sz;
      if (tile_size > 1) {
        std::optional<int64_t> st =
            dim_tile.stride.SafeEvaluate(variable_values);
        if (!st.has_value() || *st <= 0) {
          has_invalid_eval = true;
          break;
        }
        if (*st != 1) {
          break;
        }
      }
      int64_t dim_size = shape.dimensions(dim_idx);
      contiguous_elements *= std::min(tile_size, dim_size);
      if (tile_size < dim_size) {
        break;
      }
    }

    int64_t contiguous_bytes_accessed =
        contiguous_elements *
        ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
    int64_t transaction_size_bytes =
        device_info.dram_to_l2_transaction_size_bytes();
    int64_t effective_bytes_accessed =
        transaction_size_bytes *
        CeilOfRatio(contiguous_bytes_accessed, transaction_size_bytes);
    return 1.0 * contiguous_bytes_accessed / effective_bytes_accessed;
  }

  bool HasInvalidEval() const { return has_invalid_eval; }
};

// How the instructions of a region are executed relative to the root of the
// computation.
struct RegionExecutionInfo {
  // Number of blocks, times the trip count of the enclosing sequential loops.
  int64_t num_blocks = 1;
  // Fraction of the read elements that are within the dimension bounds of the
  // enclosing sequential loops. Out-of-bound elements on the tail iteration are
  // masked off and not read from memory.
  double in_bound_read_fraction = 1.0;
};

// Calculates how the instructions of a region are executed, given how the
// tiled HLO that owns the region is executed.
//
// For Dot and Reduce, the block count is scaled UP by the trip count of the
// contracting / reduction loop.
// For Concat, the block count is scaled DOWN to the occupancy fraction of the
// operand.
template <typename TileAccess>
RegionExecutionInfo GetRegionExecutionInfo(
    const TiledHloInstruction* tiled_hlo,
    const RegionExecutionInfo& info_cur_hlo, int64_t region_id,
    const TileAccess& tile_access) {
  // Avoids reading tile sizes, which symbolic tilings do not have.
  if (info_cur_hlo.num_blocks == 0) {
    return info_cur_hlo;
  }
  RegionExecutionInfo info_cur_region = info_cur_hlo;
  const HloInstruction* hlo = tiled_hlo->hlo();
  if (HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot,
                       HloOpcode::kReduce>(hlo) &&
      !tiled_hlo->operands().empty()) {
    absl::Span<const int64_t> sequential_dims =
        hlo->opcode() == HloOpcode::kReduce
            ? hlo->dimensions()
            : hlo->dot_dimension_numbers().lhs_contracting_dimensions();
    llvm::SmallVector<int64_t> operand_tile_sizes =
        tile_access.GetTileSizes(tiled_hlo->operand(0)->tile(0));
    for (int64_t dim : sequential_dims) {
      int64_t dim_size = hlo->operand(0)->shape().dimensions(dim);
      int64_t tile_size = operand_tile_sizes[dim];
      int64_t trip_count = CeilOfRatio(dim_size, tile_size);
      info_cur_region.num_blocks *= trip_count;
      // Read element counts already clamp each tile dimension to `dim_size`, so
      // across `trip_count` iterations the loop counts
      // `trip_count * min(tile_size, dim_size)` elements instead of `dim_size`.
      // Scale down by their ratio to exclude out-of-bound elements masked off
      // on the tail iteration.
      info_cur_region.in_bound_read_fraction *=
          static_cast<double>(dim_size) /
          (trip_count * std::min(tile_size, dim_size));
    }
  } else if (HloPredicateIsOp<HloOpcode::kConcatenate>(hlo)) {
    CHECK_LT(region_id, hlo->operand_count());
    int64_t concat_dim = hlo->concatenate_dimension();
    info_cur_region.num_blocks =
        info_cur_region.num_blocks *
        hlo->operand(region_id)->shape().dimensions(concat_dim) /
        hlo->shape().dimensions(concat_dim);
  }
  return info_cur_region;
}

// Returns how often the root tile is computed: once per output tile, and
// for a root with a sequential dimension (the scan dimension of a tiled
// scan) once per iteration of the loop over that dimension.
template <typename TileAccess = ConcreteTileAccess>
int64_t GetNumRootTileExecutions(
    const TiledHloComputation& tiled_hlo_computation,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  const TiledHloInstruction* root = tiled_hlo_computation.roots().front();
  const Shape& shape = root->hlo()->shape();
  if (shape.IsTuple()) {
    return tile_access.GetNumOutputTiles(tiled_hlo_computation);
  }
  llvm::SmallVector<int64_t> tile_sizes =
      tile_access.GetTileSizes(root->tile(0));
  int64_t num_executions = 1;
  for (auto [dim_size, tile_size] : llvm::zip(shape.dimensions(), tile_sizes)) {
    num_executions *= CeilOfRatio(dim_size, tile_size);
  }
  return num_executions;
}

// Visits all tiled HLOs in the computation (including those within regions)
// using a visitor that receives the tiled HLO, how it is executed relative to
// the root, and whether the instruction is within a dot region.
template <typename TileAccess = ConcreteTileAccess>
void ForEachInstructionInTiledHloComputation(
    const TiledHloComputation& tiled_hlo_computation,
    int64_t num_blocks_at_root,
    absl::FunctionRef<void(const TiledHloInstruction*,
                           const RegionExecutionInfo&, bool)>
        visitor,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  struct WorkItem {
    const TiledHloInstruction* instruction;
    RegionExecutionInfo info_cur_hlo;
    bool in_dot_region;
  };
  absl::InlinedVector<WorkItem, 32> worklist;
  for (const auto* instruction : tiled_hlo_computation.instructions()) {
    worklist.push_back({instruction,
                        RegionExecutionInfo{/*num_blocks=*/num_blocks_at_root},
                        /*in_dot_region=*/false});
  }

  while (!worklist.empty()) {
    auto [instruction, info_cur_hlo, in_dot_region] = worklist.back();
    worklist.pop_back();

    visitor(instruction, info_cur_hlo, in_dot_region);

    bool child_in_dot_region =
        in_dot_region ||
        HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot>(
            instruction->hlo());
    for (const auto& [i, region] :
         llvm::enumerate(instruction->hlo_regions())) {
      RegionExecutionInfo info_cur_region =
          GetRegionExecutionInfo(instruction, info_cur_hlo, i, tile_access);
      for (const auto& tiled_hlo : region.instructions()) {
        worklist.push_back({&*tiled_hlo, info_cur_region, child_in_dot_region});
      }
    }
  }
}

// Checks if all instructions in `tiled_hlo_computation` fit in registers,
// using `get_padded_tile_size` to compute the padded size of each tile.
bool AllInstructionsFitInRegisters(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation,
    const se::DeviceDescription& device_info,
    absl::FunctionRef<int64_t(const OpTile&)> get_padded_tile_size) {
  const auto roots = tiled_hlo_computation.roots();
  bool all_fit = true;
  // We set num_blocks_at_root to zero because symbolic tilings have no static
  // tile sizes to count blocks with. Zero makes GetRegionExecutionInfo skip the
  // block count calculation.
  ForEachInstructionInTiledHloComputation(
      tiled_hlo_computation, /*num_blocks_at_root=*/0,
      [&](const TiledHloInstruction* tiled_hlo,
          const RegionExecutionInfo& /*info_cur_hlo*/, bool /*in_dot_region*/) {
        if (!all_fit) {
          return;
        }
        all_fit &= DoesTileFitInRegisters(
            NumRegisters(*tiled_hlo, get_padded_tile_size), *tiled_hlo,
            fusion_adaptor, roots, device_info);
      });
  return all_fit;
}

// Returns the number of warps to use based on the largest tile size in the
// computation.
//
// This is a simple heuristic and we try to make minimal assumptions about the
// kernel that will be generated by a block-level emitter, but there are a few
// things we take into consideration.
//
// For smaller tile sizes, we pick less warps to make sure there is enough
// elements per thread to have vectorized loads and stores.
//
// For larger tiles, we don't know how many registers will be live at the same
// time and how much shared memory will be used, but there is a good chance that
// only one block will be able to reside on an SM at any given moment.
//
// Choosing 4 or less warps for a large tile will have the following problems:
//
//  * Not all register will be utilized. On H100, for example, there are 64K
//    registers available per SM in total, but there is also a limit of 255
//    registers per thread. To be able to use all available registers we
//    need at least 64K / 255 = 256 threads = 8 warps.
//  * Not enough parallelism to overlap compute and memory access.
//
// Choosing more than 8 warps can also cause performance regressions:
//   * If layout optimizations in a block-level emitter will decide to use
//     shared memory and insert barrier syncs to perform reduction or reduce
//     amount of HBM traffic.
//
// These values and thresholds were empirically determined in November 2024 and
// may change in the future.
// TODO(b/332714755): Make it smarter.
int64_t GetNumWarps(int64_t largest_live_tile_size) {
  if (largest_live_tile_size <= 256) {
    return 1;
  }
  if (largest_live_tile_size <= 1024) {
    return 2;
  }
  if (largest_live_tile_size <= 4096) {
    return 4;
  }
  return 8;
}

// Returns the size of the `tiled_hlo` tile that is used to pick the number of
// warps.
//
// Fusion operand and root tiles count in full. Non-root broadcasts and
// constants are skipped because they materialize as part of their users'
// tiles. A non-root iota counts only its extent along `iota_dimension`, from
// which it is broadcast. Other intermediates are scaled by
// `min(element_bytes, 4) / 4`, a discount for narrow types such as `pred`.
template <typename TileAccess = ConcreteTileAccess>
int64_t GetLiveTileSizeForNumWarps(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloInstruction* tiled_hlo, bool is_root,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  const HloInstruction* hlo = tiled_hlo->hlo();
  llvm::SmallVector<int64_t> tile_sizes =
      tile_access.GetTileSizes(tiled_hlo->tile(0));
  if (is_root || !fusion_adaptor.ContainsInstruction(hlo)) {
    return GetPaddedTileSize(tile_sizes);
  }
  if (HloPredicateIsOp<HloOpcode::kBroadcast, HloOpcode::kConstant>(hlo)) {
    return 1;
  }
  int64_t padded_tile_size =
      hlo->opcode() == HloOpcode::kIota
          ? llvm::PowerOf2Ceil(
                tile_sizes[Cast<HloIotaInstruction>(hlo)->iota_dimension()])
          : GetPaddedTileSize(tile_sizes);
  // Tuple-shaped instructions (e.g. variadic reduce) are not scaled.
  if (!hlo->shape().IsArray()) {
    return padded_tile_size;
  }
  constexpr int64_t kBytesPerRegister = 4;
  int64_t element_bytes = std::min<int64_t>(
      ShapeUtil::ByteSizeOfPrimitiveType(hlo->shape().element_type()),
      kBytesPerRegister);
  return CeilOfRatio(padded_tile_size * element_bytes, kBytesPerRegister);
}

template <typename TileAccess = ConcreteTileAccess>
int64_t EstimateNumWarpsImpl(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  int64_t largest_live_tile_size = 1;
  const auto roots = tiled_hlo_computation.roots();
  ForEachInstructionInTiledHloComputation(
      tiled_hlo_computation, /*num_blocks_at_root=*/1,
      [&](const TiledHloInstruction* tiled_hlo,
          const RegionExecutionInfo& /*info_cur_hlo*/, bool /*in_dot_region*/) {
        bool is_root = absl::c_linear_search(roots, tiled_hlo);
        largest_live_tile_size = std::max(
            largest_live_tile_size,
            GetLiveTileSizeForNumWarps(fusion_adaptor, tiled_hlo, is_root,
                                       tile_access));
      },
      tile_access);
  return GetNumWarps(largest_live_tile_size);
}

int64_t EstimateSharedMemoryUsagePerBlockImpl(
    const TiledHloComputation& tiled_hlo_computation,
    const se::DeviceDescription& device_info,
    absl::FunctionRef<int64_t(const OpTile&)> get_padded_tile_size) {
  // For transposes, we consider the largest tile size that needs to be
  // materialized in shared memory.
  int64_t transpose_shmem_per_block = 0;

  // For reductions, we assume each warp will store its partial output tile in
  // shared memory.
  //
  // If the reduced tile size is no larger than the warp size, we assume the
  // reduction is performed entirely in registers and does not need shared
  // memory.
  const int64_t warp_size = WarpSize(device_info);
  int64_t largest_live_tile_size = 1;
  int64_t reduce_shmem_bytes_per_warp = 0;

  ForEachInstructionInTiledHloComputation(
      tiled_hlo_computation, /*num_blocks_at_root=*/0,
      [&](const TiledHloInstruction* instruction,
          const RegionExecutionInfo& /*info_cur_hlo*/, bool /*in_dot_region*/) {
        const int64_t padded_tile_size =
            get_padded_tile_size(instruction->tile());
        largest_live_tile_size =
            std::max(largest_live_tile_size, padded_tile_size);

        if (instruction->operands().empty()) {
          return;
        }

        const HloInstruction* hlo = instruction->hlo();
        switch (hlo->opcode()) {
          case HloOpcode::kTranspose: {
            transpose_shmem_per_block =
                std::max(transpose_shmem_per_block,
                         padded_tile_size * ShapeUtil::ByteSizeOfPrimitiveType(
                                                hlo->shape().element_type()));
            break;
          }
          case HloOpcode::kReduce: {
            const int64_t operand_tile_size =
                get_padded_tile_size(instruction->operand(0)->tile());
            const int64_t reduced_tile_size =
                operand_tile_size / std::max<int64_t>(1, padded_tile_size);
            if (reduced_tile_size <= warp_size) {
              break;
            }
            int64_t tile_bytes = 0;
            for (int64_t k = 0; k < instruction->tiles().size(); ++k) {
              tile_bytes += get_padded_tile_size(instruction->tile(k)) *
                            ShapeUtil::ByteSizeOfPrimitiveType(
                                GetFirstShape(hlo, k).element_type());
            }
            reduce_shmem_bytes_per_warp =
                std::max(reduce_shmem_bytes_per_warp, tile_bytes);
            break;
          }
          default:
            return;
        }
      });

  const int64_t reduce_shmem_per_block =
      reduce_shmem_bytes_per_warp * GetNumWarps(largest_live_tile_size);

  return std::max(transpose_shmem_per_block, reduce_shmem_per_block);
}

// Returns the number of dimensions that the reductions of the fusion reduce.
int64_t NumReductionDimensions(const TilingSpace& tiling_space) {
  return absl::c_count_if(
      tiling_space.dimensions(), [](const TilingSpace::DimensionInfo& dim) {
        return dim.type == TilingSpace::DimensionSemantics::kSequential &&
               dim.hlo->opcode() == HloOpcode::kReduce;
      });
}

}  // namespace

namespace internal {

bool DoesComputationFitInRegisters(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation,
    const se::DeviceDescription& device_info) {
  return AllInstructionsFitInRegisters(fusion_adaptor, tiled_hlo_computation,
                                       device_info, GetStaticPaddedTileSize);
}

bool DoesTilingFitInRegisters(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& symbolic_tiled_computation,
    absl::Span<const int64_t> tile_sizes,
    const se::DeviceDescription& device_info) {
  llvm::SmallVector<int64_t> variable_values = GetTilingSpaceVariableValues(
      symbolic_tiled_computation.tiling_space(), tile_sizes);
  return AllInstructionsFitInRegisters(
      fusion_adaptor, symbolic_tiled_computation, device_info,
      [&](const OpTile& tile) {
        return GetPaddedTileSize(EvaluateTileSizes(tile, variable_values));
      });
}

int64_t EstimateSharedMemoryUsagePerBlock(
    const TiledHloComputation& tiled_hlo_computation,
    const se::DeviceDescription& device_info) {
  return EstimateSharedMemoryUsagePerBlockImpl(
      tiled_hlo_computation, device_info, GetStaticPaddedTileSize);
}

bool DoesTilingFitInSharedMemory(
    const TiledHloComputation& symbolic_tiled_computation,
    absl::Span<const int64_t> tile_sizes,
    const se::DeviceDescription& device_info) {
  llvm::SmallVector<int64_t> variable_values = GetTilingSpaceVariableValues(
      symbolic_tiled_computation.tiling_space(), tile_sizes);
  const int64_t shared_memory_usage = EstimateSharedMemoryUsagePerBlockImpl(
      symbolic_tiled_computation, device_info, [&](const OpTile& tile) {
        return GetPaddedTileSize(EvaluateTileSizes(tile, variable_values));
      });

  // Having at least 2 blocks per SM allows for hiding latency of block-level
  // synchronization barriers.
  constexpr double kFractionOfSharedMemoryAvailable = 0.5;

  return shared_memory_usage <= kFractionOfSharedMemoryAvailable *
                                    device_info.shared_memory_per_core();
}
}  // namespace internal

namespace {

// Returns the LHS + RHS tile bytes one block consumes over the K loop, at the
// dot's operand types. Clamps tiles larger than the problem.
int64_t CalculateOperandBytesPerBlockAtDotType(
    const HloDotInstruction& dot_instr,
    const dot_model::DotProblemInfo& dot_info,
    const dot_model::DotTileSize& dot_tile,
    absl::Span<const int64_t> batch_tile_sizes) {
  // Dot output dims are [batch..., m, n]; clamp each batch tile to its dim.
  int64_t clamped_b = 1;
  for (auto [tile_size, dim_size] : llvm::zip(
           batch_tile_sizes,
           dot_instr.shape().dimensions().first(batch_tile_sizes.size()))) {
    clamped_b *= std::min(tile_size, dim_size);
  }
  int64_t clamped_m = std::min(dot_tile.m, dot_info.m);
  int64_t clamped_n = std::min(dot_tile.n, dot_info.n);
  // The K loop masks its tail tile, so K is counted exactly once.
  int64_t lhs_bytes = CeilOfRatio<int64_t>(
      clamped_b * clamped_m * dot_info.k *
          primitive_util::BitWidth(dot_info.lhs_element_type),
      8);
  int64_t rhs_bytes = CeilOfRatio<int64_t>(
      clamped_b * dot_info.k * clamped_n *
          primitive_util::BitWidth(dot_info.rhs_element_type),
      8);
  return lhs_bytes + rhs_bytes;
}

// Holds dot resource footprints and mainloop work estimates.
struct DotEstimates {
  PrimitiveType output_element_type = PrimitiveType::PRIMITIVE_TYPE_INVALID;
  int64_t flops_with_wave_quant = 0;
  absl::Duration compute_time = absl::ZeroDuration();
  int64_t k_loop_iterations = 0;
  int64_t shared_memory_per_block_bytes = 0;
  int registers_per_thread = 0;
  // L2 operand bytes over all blocks, counted at the dot's operand types.
  int64_t l2_bytes_at_dot_type = 0;
};

// Combines two dot estimates within the same fusion by summing sequential
// mainloop work and taking the maximum of per-block resource footprints.
DotEstimates MergeDotEstimates(DotEstimates dst, const DotEstimates& src) {
  // TODO(b/495346904): Weight compute utilization by per-dot peak rate when
  // fusing dots with different output element types.
  dst.output_element_type = src.output_element_type;
  dst.flops_with_wave_quant += src.flops_with_wave_quant;
  dst.compute_time += src.compute_time;
  dst.k_loop_iterations += src.k_loop_iterations;
  dst.shared_memory_per_block_bytes = std::max(
      dst.shared_memory_per_block_bytes, src.shared_memory_per_block_bytes);
  dst.registers_per_thread =
      std::max(dst.registers_per_thread, src.registers_per_thread);
  dst.l2_bytes_at_dot_type += src.l2_bytes_at_dot_type;
  return dst;
}

// Returns the number of unswitched K-loop copies produced by `kConcatenate`
// instructions in `region`. Triton unswitches the K-loop across the
// mutually-exclusive branches of each `kConcatenate` in the loop body, and
// the resulting loop copies don't alias their shared-memory buffers.
int64_t GetConcatLoopCopies(const TiledHloRegion& region) {
  int64_t copies = 1;
  for (const TiledHloInstruction* instr : region.instructions()) {
    if (instr->hlo()->opcode() == HloOpcode::kConcatenate &&
        !instr->hlo_regions().empty()) {
      int64_t branch_copies = 0;
      for (const TiledHloRegion& branch : instr->hlo_regions()) {
        branch_copies += GetConcatLoopCopies(branch);
      }
      copies *= branch_copies;
    }
  }
  return copies;
}

// Estimates the shared-memory bank-conflict serialization factor for one tile
// of a pipelined dot operand.
int64_t GetSmemBankConflictMultiplier(const Shape& shape,
                                      absl::Span<const int64_t> tile_sizes,
                                      absl::Span<const int64_t> tile_strides,
                                      int64_t padded_elements,
                                      int64_t num_threads) {
  const int64_t bit_width = primitive_util::BitWidth(shape.element_type());
  // Shared-memory transpose bank conflicts only affect 2D+ tiles loaded via
  // `cp.async` (which requires >= 4-byte elements).
  if (shape.dimensions().size() < 2 || bit_width < 32) {
    return 1;
  }
  const int64_t minor_dim = shape.layout().minor_to_major().front();
  const int64_t padded_minor = llvm::PowerOf2Ceil(tile_sizes[minor_dim]);
  // Vector loads require contiguous elements and an even minor dimension so
  // every minor-dimension slice starts at a 2-element-aligned address.
  const bool can_vectorize =
      tile_strides[minor_dim] == 1 && shape.dimensions(minor_dim) % 2 == 0;
  // Holding multiple minor-dimension elements per thread keeps the minor
  // dimension contiguous in shared memory, avoiding bank conflicts:
  // https://github.com/triton-lang/triton/blob/f8cddb947b471d6902a39f62d0894d1e552e5e75/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td#L886-L887
  if (can_vectorize || padded_minor > num_threads) {
    return 1;
  }
  // In the transposed shared-memory tile, consecutive threads along the minor
  // dimension write one major row apart, colliding on the same bank.
  const int64_t padded_major = padded_elements / padded_minor;
  const int64_t stride_banks = (padded_major * bit_width) / kBankBitwidth;
  return std::min({kNumShmemBanks, padded_minor, stride_banks});
}

// Estimates shared-memory traffic (1 write + 1 read) for one tile of a
// pipelined dot operand.
int64_t GetPipelinedLeafSmemBytesPerTile(const Shape& shape,
                                         absl::Span<const int64_t> tile_sizes,
                                         absl::Span<const int64_t> tile_strides,
                                         int64_t num_threads) {
  const int64_t bit_width = primitive_util::BitWidth(shape.element_type());
  const int64_t padded_elements = GetPaddedTileSize(tile_sizes);
  const int64_t tile_bytes =
      CeilOfRatio<int64_t>(padded_elements * bit_width, 8);
  const int64_t bank_conflict_multiplier = GetSmemBankConflictMultiplier(
      shape, tile_sizes, tile_strides, padded_elements, num_threads);
  return 2 * bank_conflict_multiplier * tile_bytes;
}

// Estimates shared-memory transfer time at peak bank bandwidth across all SMs.
absl::Duration EstimateSmemTime(int64_t smem_bytes,
                                const se::DeviceDescription& device_info) {
  constexpr int64_t kBytesPerClockPerSm = kNumShmemBanks * (kBankBitwidth / 8);
  double clock_hz = device_info.clock_rate_ghz() * 1e9;
  double smem_bytes_per_sec =
      device_info.core_count() * kBytesPerClockPerSm * clock_hz;
  return absl::Seconds(smem_bytes / smem_bytes_per_sec);
}

// Computes block launch resource footprints and dot runtime estimates.
template <typename TileAccess = ConcreteTileAccess>
absl::StatusOr<DotEstimates> BuildDotEstimates(
    const TiledHloInstruction* tiled_hlo, int64_t num_launched_blocks,
    bool in_dot_region, const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_params,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  const HloDotInstruction* dot_instr =
      Cast<HloDotInstruction>(tiled_hlo->hlo());
  ABSL_RETURN_IF_ERROR(gpu_dot_fusion_cost_model::IsSupported(dot_instr));

  int64_t lhs_contracting_dim =
      dot_instr->dot_dimension_numbers().lhs_contracting_dimensions(0);
  llvm::SmallVector<int64_t> lhs_tile_sizes =
      tile_access.GetTileSizes(tiled_hlo->operand(0)->tile(0));
  CHECK_LT(lhs_contracting_dim, lhs_tile_sizes.size());
  int64_t block_k = lhs_tile_sizes[lhs_contracting_dim];

  llvm::SmallVector<int64_t> tile_sizes =
      tile_access.GetTileSizes(tiled_hlo->tile(0));
  absl::Span<const int64_t> batch_tile_sizes =
      absl::MakeConstSpan(tile_sizes).first(tile_sizes.size() - 2);
  dot_model::DotTileSize dot_tile{
      /*m=*/tile_sizes[tile_sizes.size() - 2],
      /*n=*/tile_sizes.back(),
      /*k=*/block_k,
      /*b=*/Product(batch_tile_sizes),
  };

  dot_model::DotProblemInfo dot_info(*dot_instr);

  ABSL_ASSIGN_OR_RETURN(
      dot_model::ComputeAndFlops compute_and_flops,
      dot_model::CalculateComputeTimeWithTileAndWaveQuantization(
          dot_info, dot_tile, device_info));
  // The dot model counts CTAs from the dot's own shape, but the fusion kernel
  // launches `num_launched_blocks` CTAs from the root shape (which can be
  // larger when an epilogue reshape splits and pads a dot dimension).
  if (!in_dot_region) {
    double block_scale = std::max(
        1.0, static_cast<double>(num_launched_blocks) /
                 dot_model::CalculateNumThreadblocks(dot_info, dot_tile));
    compute_and_flops.flops_with_wave_quant = static_cast<int64_t>(
        compute_and_flops.flops_with_wave_quant * block_scale);
    compute_and_flops.compute_time *= block_scale;
  }

  const int64_t concat_loop_copies =
      block_params.num_stages > 1
          ? GetConcatLoopCopies(tiled_hlo->hlo_regions().front())
          : 1;
  const int64_t shared_memory_per_block_bytes =
      concat_loop_copies * dot_model::CalculateSharedMemoryPerBlockBytes(
                               dot_info, dot_tile, block_params.num_stages);

  return DotEstimates{
      /*output_element_type=*/dot_info.output_element_type,
      /*flops_with_wave_quant=*/compute_and_flops.flops_with_wave_quant,
      /*compute_time=*/compute_and_flops.compute_time,
      /*k_loop_iterations=*/CeilOfRatio<int64_t>(dot_info.k, block_k),
      /*shared_memory_per_block_bytes=*/shared_memory_per_block_bytes,
      /*registers_per_thread=*/
      dot_model::CalculateRegistersPerThread(dot_info, dot_tile, block_params,
                                             device_info),
      /*l2_bytes_at_dot_type=*/num_launched_blocks *
          CalculateOperandBytesPerBlockAtDotType(*dot_instr, dot_info, dot_tile,
                                                 batch_tile_sizes),
  };
}

int64_t GetShapeSizeRecursive(
    const Shape& shape, HloCostAnalysis::ShapeSizeFunction shape_size_fn) {
  CHECK(shape.IsArray() || shape.IsTuple());
  if (shape.IsArray()) {
    return shape_size_fn(shape);
  }

  int64_t total_size = 0;
  for (const auto& element_shape : shape.tuple_shapes()) {
    total_size += GetShapeSizeRecursive(element_shape, shape_size_fn);
  }
  return total_size;
}

// Returns the time to write every fusion output to HBM exactly once. Unlike
// `ComputeReadTime`, there is no cache or occupancy adjustment.
template <typename TileAccess = ConcreteTileAccess>
absl::Duration ComputeOutputWriteTime(
    absl::Span<const TiledHloInstruction* const> roots,
    const se::DeviceDescription& device_info,
    const HloCostAnalysis::ShapeSizeFunction& shape_size,
    double max_bandwidth_utilization = 1.0,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  absl::Duration write_time = absl::ZeroDuration();
  for (const TiledHloInstruction* root : roots) {
    // An output with its own tile is written at its own rate. Output 0 also
    // accounts for the outputs without a tile, e.g. the carries of a scan.
    int64_t remaining_bytes =
        GetShapeSizeRecursive(root->hlo()->shape(), shape_size);
    for (int64_t k = static_cast<int64_t>(root->tiles().size()) - 1; k >= 0;
         --k) {
      const int64_t output_bytes =
          k == 0 ? remaining_bytes : shape_size(GetFirstShape(root->hlo(), k));
      remaining_bytes -= output_bytes;
      // Take the min, not the product, so a transfer-size cap and poor
      // coalescing don't penalize the same bytes twice.
      double utilization =
          std::min(tile_access.BandwidthUtilization(*root, device_info, k),
                   max_bandwidth_utilization);
      double bytes_per_second = utilization * device_info.memory_bandwidth();
      write_time += absl::Seconds(output_bytes / bytes_per_second);
    }
  }
  return write_time;
}

// Uncoalesced reads still fetch full 32B L2 sectors, so L2 transfers more
// bytes than the logical elements used (`logical_bytes_read`).
int64_t EstimateL2BytesRead(int64_t logical_bytes_read, double dram_utilization,
                            const se::DeviceDescription& device_info) {
  constexpr double kL2SectorBytes = 32.0;
  double l2_sector_utilization = std::min(
      1.0, dram_utilization * (device_info.dram_to_l2_transaction_size_bytes() /
                               kL2SectorBytes));
  return l2_sector_utilization > 0.0
             ? static_cast<int64_t>(logical_bytes_read / l2_sector_utilization)
             : logical_bytes_read;
}

// Returns the number of blocks that are resident on a core at the same time,
// limited by the threads, registers and shared memory of the core. A block is
// assumed to need `largest_tile_registers` registers (its largest tile).
double ResidentBlocksPerCoreFromMaxRegisters(
    int64_t largest_tile_registers,
    const BlockLevelParameters& block_level_parameters,
    int64_t shared_memory_per_block, int64_t num_blocks,
    const se::DeviceDescription& device_info) {
  // Reuse the occupancy calculation of the dot cost model. It only depends on
  // the threads, registers and shared memory of a block and on the limits of
  // the core, not on what the block computes.
  dot_model::LaunchConfig launch_config;
  launch_config.num_warps = block_level_parameters.num_warps;
  launch_config.shared_memory_per_block_bytes = shared_memory_per_block;
  launch_config.registers_per_thread =
      CeilOfRatio(largest_tile_registers,
                  block_level_parameters.num_warps * WarpSize(device_info));
  const int64_t max_resident_blocks =
      dot_model::CalculateSmOccupancy(launch_config, device_info)
          .active_blocks_per_sm;
  // The blocks are spread over all the cores, so a kernel with few blocks
  // leaves a core with fewer blocks than it can hold. A busy core has at least
  // one.
  return std::clamp<double>(
      static_cast<double>(num_blocks) / device_info.core_count(), 1.0,
      max_resident_blocks);
}

template <typename TileAccess = ConcreteTileAccess>
absl::StatusOr<EstimateRunTimeData> EstimateRunTimeForTiledHloComputationImpl(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation,
    const BlockLevelParameters& block_level_parameters,
    const se::DeviceDescription& device_info,
    HloCostAnalysis::ShapeSizeFunction shape_size,
    absl::FunctionRef<int64_t(const HloInstruction*)> flops_per_element_fn,
    const TileAccess& tile_access = ConcreteTileAccess{},
    bool check_registers = true) {
  OperandReadMap n_bytes_total_map;
  OperandReadMap dot_region_operand_read_map;
  OperandReadMap epilogue_operand_read_map;

  // Compute time for dot flops is counted separately.
  int64_t dot_flops = 0;
  int64_t prologue_flops = 0;
  int64_t flops = 0;
  int64_t bytes_read = 0;
  int64_t dot_l2_bytes_read = 0;
  int64_t dot_smem_bytes = 0;
  int64_t num_blocks = tile_access.GetNumOutputTiles(tiled_hlo_computation);
  const int64_t num_threads =
      block_level_parameters.num_warps * WarpSize(device_info);

  DotEstimates dot_estimates;

  const auto roots = tiled_hlo_computation.roots();
  const bool has_reduction_dims =
      NumReductionDimensions(tiled_hlo_computation.tiling_space()) > 0;
  const int64_t warp_size = WarpSize(device_info);
  bool exceeds_registers = false;
  int64_t largest_tile_registers = 1;
  int64_t largest_live_tile_size = 1;
  int64_t transpose_shmem_per_block = 0;
  int64_t reduce_shmem_bytes_per_warp = 0;

  ForEachInstructionInTiledHloComputation(
      tiled_hlo_computation,
      GetNumRootTileExecutions(tiled_hlo_computation, tile_access),
      [&](const TiledHloInstruction* tiled_hlo,
          const RegionExecutionInfo& info_cur_hlo, bool in_dot_region) {
        if (exceeds_registers) {
          return;
        }
        const HloInstruction* hlo = tiled_hlo->hlo();
        int64_t num_blocks_cur_hlo = info_cur_hlo.num_blocks;
        llvm::SmallVector<int64_t> tile_sizes =
            tile_access.GetTileSizes(tiled_hlo->tile(0));
        int64_t padded_tile_size = GetPaddedTileSize(tile_sizes);

        if (check_registers || has_reduction_dims) {
          int64_t num_registers = 0;
          if (tiled_hlo->tiles().size() == 1) {
            num_registers =
                CeilOfRatio(primitive_util::BitWidth(
                                GetFirstShape(hlo, 0).element_type()),
                            32) *
                padded_tile_size;
          } else {
            num_registers = NumRegisters(*tiled_hlo, [&](const OpTile& tile) {
              return tile_access.GetPaddedSize(tile);
            });
          }
          if (check_registers &&
              !DoesTileFitInRegisters(num_registers, *tiled_hlo, fusion_adaptor,
                                      roots, device_info)) {
            exceeds_registers = true;
            return;
          }
          largest_tile_registers =
              std::max(largest_tile_registers, num_registers);
        }

        // Accumulate non-dot shared memory usage in the same traversal.
        largest_live_tile_size =
            std::max(largest_live_tile_size, padded_tile_size);
        if (!tiled_hlo->operands().empty()) {
          if (hlo->opcode() == HloOpcode::kTranspose) {
            transpose_shmem_per_block =
                std::max(transpose_shmem_per_block,
                         padded_tile_size * ShapeUtil::ByteSizeOfPrimitiveType(
                                                hlo->shape().element_type()));
          } else if (hlo->opcode() == HloOpcode::kReduce) {
            const int64_t operand_tile_size =
                tile_access.GetPaddedSize(tiled_hlo->operand(0)->tile());
            const int64_t reduced_tile_size =
                operand_tile_size / std::max<int64_t>(1, padded_tile_size);
            if (reduced_tile_size > warp_size) {
              int64_t tile_bytes =
                  padded_tile_size * ShapeUtil::ByteSizeOfPrimitiveType(
                                         GetFirstShape(hlo, 0).element_type());
              for (int64_t k = 1; k < tiled_hlo->tiles().size(); ++k) {
                tile_bytes += tile_access.GetPaddedSize(tiled_hlo->tile(k)) *
                              ShapeUtil::ByteSizeOfPrimitiveType(
                                  GetFirstShape(hlo, k).element_type());
              }
              reduce_shmem_bytes_per_warp =
                  std::max(reduce_shmem_bytes_per_warp, tile_bytes);
            }
          }
        }

        if (fusion_adaptor.ContainsInstruction(hlo)) {
          // Total number of elements computed for this tile across all blocks.
          //
          // Even if real `tile_size` is smaller than `padded_tile_size`, SM
          // will still perform calculations on masked values, so they should
          // count towards FLOPs.
          int64_t num_elements = num_blocks_cur_hlo * padded_tile_size;

          if (hlo->opcode() == HloOpcode::kDot) {
            if (absl::StatusOr<DotEstimates> cur_dot_estimates =
                    BuildDotEstimates(tiled_hlo, num_blocks_cur_hlo,
                                      in_dot_region, device_info,
                                      block_level_parameters, tile_access);
                cur_dot_estimates.ok()) {
              dot_estimates =
                  MergeDotEstimates(dot_estimates, *cur_dot_estimates);

              // The dot cost model operates on the tile- and wave- quantized
              // FLOPS which is more accurate for performance estimates but
              // the flops reported by the indexing model are naive algorithm
              // flops.
              // Since the compute time for these flops is already accounted
              // for in dot_estimates.compute_time, we're accumulating it
              // separately from `flops`.
              dot_flops += flops_per_element_fn(hlo) * num_elements;
              return;
            }
          }

          // Tiles inside the computation contribute to the total FLOPs count.
          int64_t inst_flops = flops_per_element_fn(hlo) * num_elements;
          flops += inst_flops;
          if (in_dot_region) {
            prologue_flops += inst_flops;
          }
          return;
        }
        // Calculate the total number of elements that are read from memory
        // across all blocks.
        //
        // Triton requires that all tiles have dimensions that are padded to the
        // next power of 2. However, the load masks the padded elements, so they
        // are not read from memory, but set directly in registers. Generally
        // it's hard to know the amount of masked elements from the tile, but in
        // some cases we can get an estimate. If the tile size is larger than
        // the dimension size, we know that the padded elements are masked. This
        // helps us pick better tile size for cases where we need to get a tile
        // of the full row, for example, when we tile a softmax computation.
        int64_t num_elements = num_blocks_cur_hlo;
        for (auto [tile_size, dimension_size] :
             llvm::zip(tile_sizes, tiled_hlo->hlo()->shape().dimensions())) {
          num_elements *= std::min(tile_size, dimension_size);
        }

        // Tiles of the operands of the fusion contribute to the total memory
        // read time.
        int64_t element_type_size =
            ShapeUtil::ByteSizeOfPrimitiveType(hlo->shape().element_type());
        int64_t tile_bytes_read =
            std::llround(element_type_size * num_elements *
                         info_cur_hlo.in_bound_read_fraction);

        bytes_read += tile_bytes_read;

        double dram_utilization =
            tile_access.BandwidthUtilization(*tiled_hlo, device_info);

        if (in_dot_region) {
          dot_l2_bytes_read += EstimateL2BytesRead(
              tile_bytes_read, dram_utilization, device_info);
          llvm::SmallVector<int64_t> tile_strides =
              tile_access.GetTileStrides(tiled_hlo->tile(0));
          dot_smem_bytes +=
              num_blocks_cur_hlo *
              GetPipelinedLeafSmemBytesPerTile(hlo->shape(), tile_sizes,
                                               tile_strides, num_threads);
        }
        RecordOperandRead(hlo, tile_bytes_read, dram_utilization,
                          n_bytes_total_map);
        RecordOperandRead(hlo, tile_bytes_read, dram_utilization,
                          in_dot_region ? dot_region_operand_read_map
                                        : epilogue_operand_read_map);
      },
      tile_access);

  if (exceeds_registers) {
    // TODO(b/363194951): Estimate performance regression due to spilling in
    // terms of memory bandwidth instead of returning infinite run time.
    return EstimateRunTimeData::Infinite();
  }

  // Output tiles partition each root, so each output byte is written once.
  int64_t bytes_written = 0;
  for (auto* root : roots) {
    bytes_written += GetShapeSizeRecursive(root->hlo()->shape(), shape_size);
  }

  absl::Duration compute_time =
      GpuPerformanceModelBase::ComputeTime(device_info, flops, num_blocks,
                                           num_threads) +
      dot_estimates.compute_time;

  absl::Duration read_time;
  absl::Duration write_time;
  absl::Duration exec_time;
  double compute_utilization = 0.0;
  double memory_utilization = 0.0;
  const bool has_dot = dot_estimates.k_loop_iterations > 0;
  const int64_t estimated_shared_memory_per_block =
      has_dot ? dot_estimates.shared_memory_per_block_bytes
              : std::max(transpose_shmem_per_block,
                         reduce_shmem_bytes_per_warp *
                             GetNumWarps(largest_live_tile_size));
  if (has_dot) {
    // Triton fails to compile kernels whose shared memory exceeds the per-block
    // opt-in limit.
    if (dot_estimates.shared_memory_per_block_bytes >
        device_info.shared_memory_per_block_optin()) {
      return EstimateRunTimeData::Infinite();
    }
    int64_t net_bytes_read = GetNetBytesRead(n_bytes_total_map, shape_size);
    int64_t total_net_hbm_bytes = net_bytes_read + bytes_written;
    float effective_hbm_bandwidth =
        dot_model::GetEffectiveHbmBandwidth(total_net_hbm_bytes, device_info);
    // TODO(b/510667327): This fraction folds the table's fixed latency into
    // bandwidth, so reads and writes combine it with coalescing via min. Keep
    // the latency separate and apply coalescing to bandwidth only.
    double hbm_bandwidth_utilization =
        static_cast<double>(effective_hbm_bandwidth) /
        device_info.memory_bandwidth();
    // Exclude K-loop cache re-reads because `CalculateL2Time` models L2
    // traffic separately.
    absl::Duration dot_dram_read_time = ComputeReadTime(
        dot_region_operand_read_map, device_info, num_blocks, shape_size,
        /*include_cache_rereads=*/false, hbm_bandwidth_utilization);
    absl::Duration epilogue_read_time = ComputeReadTime(
        epilogue_operand_read_map, device_info, num_blocks, shape_size,
        /*include_cache_rereads=*/true, hbm_bandwidth_utilization);
    read_time = dot_dram_read_time + epilogue_read_time;
    write_time = ComputeOutputWriteTime(roots, device_info, shape_size,
                                        hbm_bandwidth_utilization, tile_access);

    dot_model::LaunchConfig launch_config{
        /*num_stages=*/block_level_parameters.num_stages,
        /*num_warps=*/block_level_parameters.num_warps,
        /*k_loop_iterations=*/dot_estimates.k_loop_iterations,
        /*threadblock_count=*/num_blocks,
        /*shared_memory_per_block_bytes=*/
        dot_estimates.shared_memory_per_block_bytes,
        /*registers_per_thread=*/dot_estimates.registers_per_thread,
    };
    absl::Duration post_mainloop_time = epilogue_read_time + write_time;
    const dot_model::SmOccupancy occupancy =
        dot_model::CalculateSmOccupancy(launch_config, device_info);
    const int64_t blocks_per_sm =
        std::min(occupancy.active_blocks_per_sm,
                 CeilOfRatio<int64_t>(num_blocks, device_info.core_count()));
    const int64_t active_threads_per_sm = blocks_per_sm * num_threads;
    // TODO(b/581767811): Replace with a throughput-based SIMT compute model.
    constexpr int64_t kEmpiricalSimtComputeDivisor = 8;
    absl::Duration prologue_compute_time =
        GpuPerformanceModelBase::ComputeTime(
            device_info, prologue_flops, num_blocks, active_threads_per_sm) /
        kEmpiricalSimtComputeDivisor;
    const bool has_async_mma =
        device_info.cuda_compute_capability().IsAtLeastHopper();
    // Asynchronous MMA (wgmma/tcgen05) overlaps with SIMT prologue operations,
    // whereas mma.sync issues from the same warps and serializes with them.
    absl::Duration mainloop_compute_time =
        has_async_mma
            ? GpuPerformanceModelBase::CombineComputeAndMemoryAccessTime(
                  dot_estimates.compute_time, prologue_compute_time)
            : dot_estimates.compute_time + prologue_compute_time;
    absl::Duration mainloop_time =
        dot_model::CalculatePipelinedLoopTimeWithLaunchWaves(
            launch_config, mainloop_compute_time,
            dot_model::HbmEstimates{dot_dram_read_time, absl::ZeroDuration()},
            device_info);
    // Only multi-stage, multi-iteration K-loops are software-pipelined through
    // shared memory (single-iteration loops are unrolled).
    if (block_level_parameters.num_stages > 1 &&
        dot_estimates.k_loop_iterations > 1) {
      mainloop_time = std::max(mainloop_time,
                               EstimateSmemTime(dot_smem_bytes, device_info));
    }
    // The epilogue (operand reads and output writes) runs after the K loop and
    // doesn't overlap with it.
    absl::Duration pipelined_loop_time = mainloop_time + post_mainloop_time;
    // Widening prologues (e.g. s8 -> bf16) also pay for an in-register convert
    // in the K loop, which we don't model yet. As a proxy, floor L2 traffic at
    // the dot's operand types, even though Triton loads the narrow type. The
    // floor also applies to other prologues (broadcasts, chained-dot operands).
    // TODO(b/581269931): Model the convert cost and drop this floor.
    absl::Duration l2_time = dot_model::CalculateL2Time(
        dot_estimates.k_loop_iterations, device_info,
        std::max(dot_l2_bytes_read, dot_estimates.l2_bytes_at_dot_type),
        block_level_parameters.is_tma_allowed);
    exec_time = std::max(pipelined_loop_time, l2_time);

    // Roofline utilization uses wave-quantized FLOPs and net DRAM traffic.
    EstimateRunTimeData roofline_estimates = EstimateRunTimeData::Zero();
    roofline_estimates.flops = dot_estimates.flops_with_wave_quant + flops;
    roofline_estimates.bytes_read = net_bytes_read;
    roofline_estimates.bytes_written = bytes_written;
    roofline_estimates.exec_time = exec_time;
    compute_utilization = dot_model::CalculateComputeUtilization(
        roofline_estimates, device_info, dot_estimates.output_element_type);
    memory_utilization =
        dot_model::CalculateMemoryUtilization(roofline_estimates, device_info);
  } else {
    read_time =
        ComputeReadTime(n_bytes_total_map, device_info, num_blocks, shape_size);
    write_time =
        ComputeOutputWriteTime(roots, device_info, shape_size, 1.0, tile_access);
    exec_time = GpuPerformanceModelBase::CombineComputeAndMemoryAccessTime(
        compute_time, read_time + write_time);
    // Occupancy is only estimated for fusions with reductions. We should
    // consider expanding this to other fusions.
    if (has_reduction_dims) {
      // Blocks are not pipelined, so the compute of a block only overlaps with
      // the memory accesses of the other blocks resident on the same core.
      const absl::Duration overlap =
          compute_time + read_time + write_time - exec_time;
      exec_time += overlap / ResidentBlocksPerCoreFromMaxRegisters(
                                 largest_tile_registers, block_level_parameters,
                                 estimated_shared_memory_per_block, num_blocks,
                                 device_info);
    }
  }

  return EstimateRunTimeData{
      /*flops=*/flops + dot_flops,
      /*bytes_read=*/bytes_read,
      /*bytes_written=*/bytes_written,
      /*read_time=*/read_time,
      /*write_time=*/write_time,
      /*compute_time=*/compute_time,
      /*exec_time=*/exec_time,
      /*l2_bytes_read=*/dot_l2_bytes_read,
      /*shared_memory_per_block_bytes=*/estimated_shared_memory_per_block,
      /*registers_per_thread=*/dot_estimates.registers_per_thread,
      /*compute_utilization=*/compute_utilization,
      /*memory_utilization=*/memory_utilization};
}

template <typename TileAccess = ConcreteTileAccess>
std::vector<int64_t> GetSequentialTileSizes(
    const TiledHloComputation& tiled_hlo_computation,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  const TilingSpace& tiling_space = tiled_hlo_computation.tiling_space();
  std::vector<int64_t> sequential_tile_sizes;
  bool all_dimensions_untiled = true;
  for (const auto& dim : tiling_space.dimensions()) {
    if (dim.type == TilingSpace::DimensionSemantics::kSequential &&
        dim.hlo->opcode() == HloOpcode::kReduce) {
      int64_t tile_size = tile_access.GetDimTileSize(dim);
      sequential_tile_sizes.push_back(tile_size);
      all_dimensions_untiled &= tile_size >= dim.dimension_size;
    }
  }
  // An empty result means that the sequential dimensions are not tiled. Keep it
  // empty when every sequential dimension is covered by a single tile, so that
  // the config of such tilings is the same as before reduction tiling.
  if (all_dimensions_untiled) {
    return {};
  }
  return sequential_tile_sizes;
}

// Returns block-level parameters with the tile sizes that reproduce the tiling
// of `tiled_hlo_computation`.
template <typename TileAccess = ConcreteTileAccess>
BlockLevelParameters BlockLevelParametersForTiling(
    const TiledHloComputation& tiled_hlo_computation,
    const TileAccess& tile_access = ConcreteTileAccess{}) {
  BlockLevelParameters block_level_parameters;
  // The scan dimension is part of the root shape but not a parallel
  // dimension, so its tile size goes to `sequential_tile_sizes`.
  const auto& dimensions = tiled_hlo_computation.tiling_space().dimensions();
  const bool contains_scan =
      absl::c_any_of(dimensions, [](const TilingSpace::DimensionInfo& dim) {
        return dim.type == TilingSpace::DimensionSemantics::kSequential &&
               dim.hlo != nullptr && dim.hlo->opcode() == HloOpcode::kScan;
      });
  if (contains_scan) {
    std::vector<int64_t> parallel_tile_sizes;
    std::vector<int64_t> sequential_tile_sizes;
    for (const TilingSpace::DimensionInfo& dim : dimensions) {
      if (dim.type == TilingSpace::DimensionSemantics::kParallel) {
        parallel_tile_sizes.push_back(tile_access.GetDimTileSize(dim));
      } else if (dim.type == TilingSpace::DimensionSemantics::kSequential) {
        sequential_tile_sizes.push_back(tile_access.GetDimTileSize(dim));
      }
    }
    block_level_parameters.output_tile_sizes.resize(
        tiled_hlo_computation.roots().size(), parallel_tile_sizes);
    block_level_parameters.sequential_tile_sizes =
        std::move(sequential_tile_sizes);
    return block_level_parameters;
  }

  block_level_parameters.output_tile_sizes.reserve(
      tiled_hlo_computation.roots().size());
  for (const TiledHloInstruction* tiled_root : tiled_hlo_computation.roots()) {
    llvm::SmallVector<int64_t> tile_sizes =
        tile_access.GetTileSizes(tiled_root->tile(0));
    block_level_parameters.output_tile_sizes.emplace_back(tile_sizes.begin(),
                                                          tile_sizes.end());
  }
  block_level_parameters.sequential_tile_sizes =
      GetSequentialTileSizes(tiled_hlo_computation, tile_access);
  return block_level_parameters;
}

absl::StatusOr<std::optional<TiledRunTimeData>> EstimateTiledRunTimeDataImpl(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation,
    const se::DeviceDescription& device_info,
    HloCostAnalysis::ShapeSizeFunction shape_size,
    absl::FunctionRef<int64_t(const HloInstruction*)> flops_per_element_fn) {
  BlockLevelParameters block_level_parameters =
      BlockLevelParametersForTiling(tiled_hlo_computation);
  block_level_parameters.num_warps =
      GpuPerformanceModelWithIndexingAnalysis::EstimateNumWarps(
          fusion_adaptor, tiled_hlo_computation);

  ABSL_ASSIGN_OR_RETURN(
      EstimateRunTimeData estimate_run_time_data,
      EstimateRunTimeForTiledHloComputationImpl(
          fusion_adaptor, tiled_hlo_computation, block_level_parameters,
          device_info, shape_size, flops_per_element_fn));

  // Skip tilings with infinite runtime (e.g., due to register spilling).
  if (estimate_run_time_data.exec_time == absl::InfiniteDuration()) {
    return std::nullopt;
  }

  return TiledRunTimeData{estimate_run_time_data, block_level_parameters};
}

bool SatisfiesConstraints(
    int64_t tile_size, absl::Span<const ConstraintExpression> dim_constraints) {
  return absl::c_all_of(dim_constraints,
                        [tile_size](const ConstraintExpression& c) {
                          return c.IsSatisfiedBy({tile_size});
                        });
}

// Returns the largest power-of-two tile size in
// [`min_power_of_two_tile_size`, `max_power_of_two_tile_size`] that satisfies
// all `dim_constraints`, or std::nullopt if none does.
std::optional<int64_t> FindLargestSatisfyingTileSize(
    int64_t max_power_of_two_tile_size, int64_t min_power_of_two_tile_size,
    absl::Span<const ConstraintExpression> dim_constraints) {
  CHECK(
      absl::has_single_bit(static_cast<uint64_t>(max_power_of_two_tile_size)));
  CHECK(
      absl::has_single_bit(static_cast<uint64_t>(min_power_of_two_tile_size)));
  for (int64_t ts = max_power_of_two_tile_size;
       ts >= min_power_of_two_tile_size; ts /= 2) {
    if (SatisfiesConstraints(ts, dim_constraints)) {
      return ts;
    }
  }
  return std::nullopt;
}

// Returns the tile sizes to consider for the reduction dimension `dim`: the
// largest size that satisfies the tiling space's symbolic constraints (its
// full size, i.e. untiled, when unconstrained), plus one smaller size if
// tiling is expected to pay off.
std::vector<int64_t> SelectReductionTileSizes(
    const TilingSpace::DimensionInfo& dim, const TilingSpace& tiling_space) {
  const Shape& operand_shape = dim.hlo->operand(0)->shape();
  const int64_t reduction_size = dim.dimension_size;
  // GpuAlgebraicSimplifier replaces zero-sized reductions with broadcasts
  // before fusion.
  CHECK_GT(reduction_size, 0);
  const int64_t padded_full_size =
      static_cast<int64_t>(llvm::PowerOf2Ceil(reduction_size));

  llvm::SmallVector<ConstraintExpression> dim_constraints;
  for (const ConstraintExpression& factor : tiling_space.constraints()) {
    ConstraintExpression necessary =
        factor.ExtractNecessaryConstraintsForVar(dim.id.value());
    if (!necessary.is_satisfiable()) {
      return {};
    }
    if (!necessary.IsAlwaysSatisfied()) {
      dim_constraints.push_back(std::move(necessary));
    }
  }

  // TODO(b/592467685): Determine a reasonable minimum reduction tile size
  // (e.g., 4 vs 16).
  constexpr int64_t kMinReductionTileSize = 4;
  std::optional<int64_t> largest_size = FindLargestSatisfyingTileSize(
      padded_full_size, std::min(padded_full_size, kMinReductionTileSize),
      dim_constraints);
  if (!largest_size.has_value()) {
    return {};
  }

  int64_t minor_parallel_elements = 1;
  for (int64_t phys_dim : LayoutUtil::MinorToMajor(operand_shape)) {
    if (phys_dim == dim.hlo->dimensions(0)) {
      break;
    }
    minor_parallel_elements *= operand_shape.dimensions(phys_dim);
  }
  // Strided reductions can trade a smaller sequential reduction tile for a
  // wider coalesced parallel tile; contiguous reductions remain untiled. The
  // `> 64` and `>= 32` cut-offs are empirical heuristics.
  if (reduction_size <= 64 || minor_parallel_elements < 32) {
    return {*largest_size};
  }
  // A loop of 16 to 31 iterations for any dimension size: the tile that has to
  // fit in registers is at least 16 times smaller than the untiled one, so the
  // parallel tile can be that much wider. 16 is an empirical heuristic.
  const int64_t tiled_size =
      absl::bit_floor(static_cast<uint64_t>(reduction_size / 16));
  if (tiled_size >= *largest_size ||
      !SatisfiesConstraints(tiled_size, dim_constraints)) {
    return {*largest_size};
  }
  return {*largest_size, tiled_size};
}

// Whether the tiling search for `fusion_adaptor` should enumerate tile sizes
// for the reduction dimensions, i.e. consider emitting reductions as loops.
bool ShouldTileReductionDimensions(const HloFusionAdaptor& fusion_adaptor) {
  const HloModule* module =
      fusion_adaptor.GetRoots().front().instruction().GetModule();
  return module != nullptr &&
         module->config()
             .debug_options()
             .xla_gpu_experimental_enable_reduction_dimension_tiling();
}

// Returns power-of-two candidate tile sizes for a single dimension,
// padded for the Triton emitter.
absl::StatusOr<std::vector<int64_t>> SelectDimensionTileSizes(
    const TilingSpace::DimensionInfo& dim, bool tile_reduction_dims,
    const TilingSpace& tiling_space, const se::DeviceDescription& device_info) {
  // Prune tile sizes that unconditionally violate Triton hardware/emitter
  // limits (`VerifySubsetOfTritonConstraints` or boundary register limit)
  // before Cartesian product expansion in `GetCandidateTilings`.
  constexpr int64_t kMaxMMADimSize = 256;
  int64_t max_tile_size = std::numeric_limits<int64_t>::max();
  if (dim.hlo != nullptr && (dim.hlo->opcode() == HloOpcode::kDot ||
                             dim.hlo->opcode() == HloOpcode::kScaledDot ||
                             dim.hlo->opcode() == HloOpcode::kRaggedDot)) {
    max_tile_size = std::min(max_tile_size, kMaxMMADimSize);
  }
  if (dim.type == TilingSpace::DimensionSemantics::kParallel) {
    max_tile_size = std::min(max_tile_size, kMaxTensorNumElements);
    const int64_t max_boundary_elements = static_cast<int64_t>(
        kFractionOfRegistersEstimatedForBoundaryAndIotaTiles *
        device_info.registers_per_block_limit());
    if (max_boundary_elements > 0) {
      max_tile_size = std::min(max_tile_size, max_boundary_elements);
    }
  }

  std::vector<int64_t> sizes;
  if (dim.type == TilingSpace::DimensionSemantics::kSequential &&
      dim.hlo->opcode() == HloOpcode::kReduce) {
    sizes = tile_reduction_dims ? SelectReductionTileSizes(dim, tiling_space)
                                : std::vector<int64_t>{dim.dimension_size};
  } else if (dim.type == TilingSpace::DimensionSemantics::kSequential &&
             dim.hlo->opcode() == HloOpcode::kScan &&
             dim.dimension_size <= kMaxRowLocalScanDimSize) {
    sizes = {dim.dimension_size};
  } else {
    ABSL_ASSIGN_OR_RETURN(
        sizes,
        GetPowerOf2TileSizesInRange(dim.dimension_size, /*min_tile_size=*/1,
                                    max_tile_size));
  }
  // Triton emitter requires powers of two sizes.
  llvm::SmallVector<int64_t> padded = GetPaddedTileSizes(sizes);
  if (max_tile_size < std::numeric_limits<int64_t>::max()) {
    llvm::erase_if(padded, [max_tile_size](int64_t tile_size) {
      return tile_size > max_tile_size;
    });
  }
  return std::vector<int64_t>(padded.begin(), padded.end());
}

std::string GetFusionRootName(const HloFusionAdaptor& fusion_adaptor) {
  return fusion_adaptor.GetRoots().front().instruction().ToString(
      HloPrintOptions::ShortParsable());
}

absl::Status DumpAndLogTopKCandidates(
    const HloFusionAdaptor& fusion_adaptor,
    absl::Span<const TiledRunTimeData> candidates) {
  const HloInstruction& root = fusion_adaptor.GetRoots().front().instruction();
  std::string dump_path;
  if (const HloModule* module = root.GetModule()) {
    dump_path = module->config()
                    .debug_options()
                    .xla_gpu_dump_cost_model_top_k_candidates_to();
  }

  if (dump_path.empty()) {
    return absl::OkStatus();
  }

  const std::string fusion_name = GetFusionRootName(fusion_adaptor);

  std::string dump_content;
  absl::StrAppend(&dump_content, "=== Cost model top-", candidates.size(),
                  " candidates for: ", fusion_name, " ===\n");
  for (int i = 0; i < candidates.size(); ++i) {
    absl::StrAppend(&dump_content, "Candidate #", i, ": ", candidates[i], "\n");
  }

  absl::StrAppend(&dump_content, "\n");
  std::string resolved_path;
  if (!tsl::io::ResolveTestPrefixes(dump_path, resolved_path)) {
    return FailedPrecondition("Failed to resolve cost model dump path: %s",
                              dump_path);
  }
  tsl::Env* env = tsl::Env::Default();
  ABSL_RETURN_IF_ERROR(
      tsl::AppendStringToFile(env, resolved_path, dump_content));

  return absl::OkStatus();
}

absl::StatusOr<absl::InlinedVector<TiledRunTimeData, 4>>
FilterAndSortCandidates(
    std::vector<std::optional<TiledRunTimeData>> raw_candidates, int top_k,
    const HloFusionAdaptor& fusion_adaptor) {
  absl::InlinedVector<TiledRunTimeData, 4> candidates;
  for (auto& res : raw_candidates) {
    if (res.has_value()) {
      candidates.push_back(std::move(*res));
    }
  }
  VLOG(1) << absl::StrCat("Found ", candidates.size(),
                          " valid tiling candidates.");

  absl::c_stable_sort(
      candidates, [](const TiledRunTimeData& a, const TiledRunTimeData& b) {
        return a.runtime_data.exec_time < b.runtime_data.exec_time;
      });
  if (VLOG_IS_ON(2)) {
    const std::string fusion_name = GetFusionRootName(fusion_adaptor);
    for (int i = 0; i < candidates.size(); ++i) {
      if (i < top_k) {
        VLOG(2) << "[" << fusion_name << "] Candidate #" << i << ": "
                << candidates[i];
      } else {
        VLOG(3) << "[" << fusion_name << "] Candidate #" << i << ": "
                << candidates[i];
      }
    }
  }
  if (candidates.size() > top_k) {
    candidates.resize(top_k);
  }
  ABSL_RETURN_IF_ERROR(DumpAndLogTopKCandidates(fusion_adaptor, candidates));
  return candidates;
}

struct BaseTilingSpace {
  PooledOrFallbackMlirContext context;
  std::unique_ptr<TilingSpace> tiling_space;
};

struct ScoredCandidate {
  size_t original_index = 0;
  llvm::SmallVector<int64_t, 4> padded_tile_sizes;
  absl::Duration symbolic_exec_time = absl::InfiniteDuration();
  bool might_cse = false;
};

int64_t EvaluatePaddedTileSize(const OpTile& tile,
                               absl::Span<const int64_t> variable_values) {
  int64_t result = 1;
  for (const DimTile& dim_tile : tile.dim_tiles()) {
    result *= llvm::PowerOf2Ceil(dim_tile.size.Evaluate(variable_values));
  }
  return result;
}

// Pre-decoded symbolic expression for zero-call inline evaluation of constants
// and direct variable lookups inside candidate tiling loops.
struct FastSymbolicExpr {
  enum class Kind : uint8_t { kInvalid, kConstant, kVariable, kGeneral };
  Kind kind = Kind::kInvalid;
  int64_t val = 0;
  SymbolicExpr expr;

  static FastSymbolicExpr From(SymbolicExpr e, int64_t num_vars) {
    if (!e) {
      return {Kind::kInvalid, 0, e};
    }
    switch (e.GetType()) {
      case SymbolicExprType::kConstant:
        return {Kind::kConstant, e.GetValue(), e};
      case SymbolicExprType::kVariable: {
        const int64_t var_id = e.GetValue();
        if (var_id >= 0 && var_id < num_vars) {
          return {Kind::kVariable, var_id, e};
        }
        return {Kind::kGeneral, 0, e};
      }
      default:
        return {Kind::kGeneral, 0, e};
    }
  }

  std::optional<int64_t> SafeEval(
      absl::Span<const int64_t> variable_values) const {
    switch (kind) {
      case Kind::kConstant:
        return val;
      case Kind::kVariable:
        return variable_values[static_cast<size_t>(val)];
      case Kind::kGeneral:
        return expr.SafeEvaluate(variable_values);
      case Kind::kInvalid:
        return std::nullopt;
    }
  }

  int64_t Eval(absl::Span<const int64_t> variable_values) const {
    if (kind == Kind::kConstant) {
      return val;
    }
    if (kind == Kind::kVariable) {
      return variable_values[static_cast<size_t>(val)];
    }
    return expr.Evaluate(variable_values);
  }
};

struct SymbolicEarlyExitInfo {
  // True when symbolic cost evaluation is exact for non-CSE candidates.
  bool can_use = false;
  // True when symbolic cost evaluation is valid as a heuristic ranker under
  // fast autotuning (also includes `kConcatenate` and small-K `kDot`).
  bool can_symbolic_rank = false;
  // Groups of TiledHloInstructions sharing the same HloInstruction* (e.g.
  // softmax / RMSNorm / cross-entropy diamonds where `x` appears both inside
  // a reduction and outside), with pre-decoded tile size expressions. A
  // concrete tiling can only CSE two instructions in a group when their
  // evaluated tile sizes match for that candidate.
  std::vector<std::vector<absl::InlinedVector<FastSymbolicExpr, 4>>>
      duplicate_hlo_groups;
};

// Analyzes whether evaluating the cost model directly on
// `symbolic_tiled_computation` matches concrete tiling cost evaluation for
// candidates where no duplicate-HLO group collides on tile sizes.
SymbolicEarlyExitInfo AnalyzeSymbolicEarlyExit(
    const TiledHloComputation& symbolic_tiled_computation, int64_t num_vars) {
  SymbolicEarlyExitInfo info;
  constexpr int64_t kMaxMMADimSize = 256;
  const TilingSpace& tiling_space = symbolic_tiled_computation.tiling_space();
  bool exact_ok = true;
  for (const TilingSpace::DimensionInfo& dim : tiling_space.dimensions()) {
    if (dim.type == TilingSpace::DimensionSemantics::kReplica ||
        dim.peer_dim.has_value()) {
      return info;
    }
    // If a dot contracting dim can be covered by a single tile, concrete tiling
    // may hoist loop-invariant operands out of the dot region.
    if (dim.type == TilingSpace::DimensionSemantics::kSequential &&
        dim.hlo != nullptr &&
        (dim.hlo->opcode() == HloOpcode::kDot ||
         dim.hlo->opcode() == HloOpcode::kScaledDot) &&
        dim.dimension_size <= kMaxMMADimSize) {
      exact_ok = false;
    }
  }
  absl::flat_hash_map<const HloInstruction*,
                      std::vector<const TiledHloInstruction*>>
      hlo_to_tiled;
  bool can_rank = true;
  ForEachInstructionInTiledHloComputation(
      symbolic_tiled_computation, /*num_blocks_at_root=*/0,
      [&](const TiledHloInstruction* tiled_hlo,
          const RegionExecutionInfo& /*info_cur_hlo*/, bool /*in_dot_region*/) {
        if (!can_rank) {
          return;
        }
        const HloInstruction* hlo = tiled_hlo->hlo();
        switch (hlo->opcode()) {
          case HloOpcode::kConcatenate:
            exact_ok = false;
            break;
          case HloOpcode::kReduceWindow:
          case HloOpcode::kScan:
          case HloOpcode::kRaggedDot:
          case HloOpcode::kAllGather:
          case HloOpcode::kReduceScatter:
            can_rank = false;
            return;
          default:
            break;
        }
        hlo_to_tiled[hlo].push_back(tiled_hlo);
      });
  if (!can_rank) {
    return info;
  }
  for (auto& [hlo, group] : hlo_to_tiled) {
    if (group.size() >= 2) {
      std::vector<absl::InlinedVector<FastSymbolicExpr, 4>> fast_group;
      fast_group.reserve(group.size());
      for (const TiledHloInstruction* tiled : group) {
        const auto& dim_tiles = tiled->tile(0).dim_tiles();
        absl::InlinedVector<FastSymbolicExpr, 4> fast_sizes;
        fast_sizes.reserve(dim_tiles.size());
        for (const DimTile& dt : dim_tiles) {
          fast_sizes.push_back(FastSymbolicExpr::From(dt.size, num_vars));
        }
        fast_group.push_back(std::move(fast_sizes));
      }
      info.duplicate_hlo_groups.push_back(std::move(fast_group));
    }
  }
  info.can_symbolic_rank = true;
  info.can_use = exact_ok;
  return info;
}

bool CandidateMightCse(const SymbolicEarlyExitInfo& info,
                       absl::Span<const int64_t> variable_values) {
  if (info.duplicate_hlo_groups.empty()) {
    return false;
  }
  for (const auto& group : info.duplicate_hlo_groups) {
    for (size_t i = 0; i < group.size(); ++i) {
      const auto& sizes_i = group[i];
      const size_t rank = sizes_i.size();
      for (size_t j = i + 1; j < group.size(); ++j) {
        const auto& sizes_j = group[j];
        if (sizes_j.size() != rank) {
          continue;
        }
        bool same_sizes = true;
        for (size_t d = 0; d < rank; ++d) {
          if (sizes_i[d].Eval(variable_values) !=
              sizes_j[d].Eval(variable_values)) {
            same_sizes = false;
            break;
          }
        }
        if (same_sizes) {
          return true;
        }
      }
    }
  }
  return false;
}

absl::Duration EstimateSymbolicExecTime(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& symbolic_tiled_computation,
    absl::Span<const int64_t> variable_values,
    absl::Span<const int64_t> expanded_tile_sizes,
    const se::DeviceDescription& device_info,
    HloCostAnalysis::ShapeSizeFunction shape_size,
    absl::FunctionRef<int64_t(const HloInstruction*)> flops_fn) {
  SymbolicTileAccess tile_access{variable_values, expanded_tile_sizes};
  BlockLevelParameters block_level_parameters =
      BlockLevelParametersForTiling(symbolic_tiled_computation, tile_access);
  block_level_parameters.num_warps = EstimateNumWarpsImpl(
      fusion_adaptor, symbolic_tiled_computation, tile_access);
  if (tile_access.HasInvalidEval()) {
    return absl::InfiniteDuration();
  }
  absl::StatusOr<EstimateRunTimeData> estimate =
      EstimateRunTimeForTiledHloComputationImpl(
          fusion_adaptor, symbolic_tiled_computation, block_level_parameters,
          device_info, shape_size, flops_fn, tile_access,
          /*check_registers=*/false);
  if (!estimate.ok() || tile_access.HasInvalidEval()) {
    return absl::InfiniteDuration();
  }
  return estimate->exec_time;
}

// Evaluates a single tiling candidate using an already-borrowed `mlir_context`:
// clones `base_tiling_space`, assigns `padded_tile_sizes` to the clone, tiles
// the fusion, verifies Triton constraints, and estimates its run time.
absl::StatusOr<std::optional<TiledRunTimeData>> EvaluateCandidateWithContext(
    const HloFusionAdaptor& fusion_adaptor,
    const TilingSpace& base_tiling_space,
    absl::Span<const int64_t> padded_tile_sizes,
    mlir::MLIRContext* mlir_context, const se::DeviceDescription& device_info,
    HloCostAnalysis::ShapeSizeFunction shape_size,
    absl::FunctionRef<int64_t(const HloInstruction*)> flops_fn) {
  std::unique_ptr<TilingSpace> tiling_space =
      base_tiling_space.Clone(mlir_context);
  ABSL_RETURN_IF_ERROR(tiling_space->AssignTileSizes(padded_tile_sizes));
  VLOG(3) << "Trying tile sizes " << absl::StrJoin(padded_tile_sizes, ",");

  const absl::StatusOr<TiledHloComputation> tiled_computation =
      TiledHloComputation::Tile(fusion_adaptor, std::move(tiling_space));
  if (!tiled_computation.ok()) {
    // TODO: b/511080616 - GetCandidateTilings() must return only tilings that
    // can be tiled and we should treat all errors here as a failure.
    VLOG(3) << "[" << GetFusionRootName(fusion_adaptor)
            << "] Tiling failed for " << absl::StrJoin(padded_tile_sizes, ",")
            << " with error: " << tiled_computation.status().message();
    return std::nullopt;
  }
  if (const Decision valid =
          VerifyTritonConstraints(*tiled_computation, device_info);
      !valid) {
    VLOG(3) << "[" << GetFusionRootName(fusion_adaptor)
            << "] Triton constraints violated for tiling "
            << absl::StrJoin(padded_tile_sizes, ",") << ": " << valid.Explain();
    return std::nullopt;
  }

  ABSL_ASSIGN_OR_RETURN(
      std::optional<TiledRunTimeData> tiled_run_time_data,
      EstimateTiledRunTimeDataImpl(fusion_adaptor, *tiled_computation,
                                   device_info, shape_size, flops_fn));

  if (tiled_run_time_data.has_value()) {
    VLOG(2) << "Accepted tile sizes ["
            << absl::StrJoin(tiled_run_time_data->block_level_parameters
                                 .output_tile_sizes.front(),
                             ",")
            << "], sequential tile sizes ["
            << absl::StrJoin(tiled_run_time_data->block_level_parameters
                                 .sequential_tile_sizes,
                             ",")
            << "], exec_time " << tiled_run_time_data->runtime_data.exec_time;
  } else {
    VLOG(3) << "[" << GetFusionRootName(fusion_adaptor)
            << "] Rejected tile sizes " << absl::StrJoin(padded_tile_sizes, ",")
            << ": exceeds post-tiling register limit";
  }
  return tiled_run_time_data;
}

tsl::Future<TopKTiledRunTimeDataOrError> EvaluateRemainingCandidates(
    const HloFusionAdaptor& fusion_adaptor,
    std::shared_ptr<const BaseTilingSpace> base,
    std::vector<ScoredCandidate> remaining_candidates,
    std::vector<std::optional<TiledRunTimeData>> initial_results, int top_k,
    tsl::Executor* executor, MlirContextPool* mlir_context_pool,
    const se::DeviceDescription& device_info,
    HloCostAnalysis::ShapeSizeFunction shape_size,
    std::function<int64_t(const HloInstruction*)> flops_fn) {
  constexpr size_t kMinCandidatesPerChunk = 32;
  const bool run_inline =
      executor == &tsl::InlineExecutor::Instance() ||
      remaining_candidates.size() <= kMinCandidatesPerChunk;

  if (run_inline) {
    for (const ScoredCandidate& cand : remaining_candidates) {
      ABSL_ASSIGN_OR_RETURN(
          std::optional<TiledRunTimeData> result,
          EvaluateCandidateWithContext(fusion_adaptor, *base->tiling_space,
                                       cand.padded_tile_sizes,
                                       base->context.get(), device_info,
                                       shape_size, flops_fn));
      initial_results[cand.original_index] = std::move(result);
    }
    ABSL_ASSIGN_OR_RETURN(
        auto candidates,
        FilterAndSortCandidates(std::move(initial_results), top_k,
                                fusion_adaptor));
    return TopKTiledRunTimeDataOrError(std::move(candidates));
  }

  const size_t max_threads =
      std::max<size_t>(1, std::thread::hardware_concurrency());
  const size_t num_chunks = std::min(
      max_threads,
      CeilOfRatio(remaining_candidates.size(), kMinCandidatesPerChunk));
  const size_t chunk_size =
      CeilOfRatio(remaining_candidates.size(), num_chunks);

  using ChunkResult =
      std::vector<std::pair<size_t, std::optional<TiledRunTimeData>>>;
  std::vector<tsl::Future<ChunkResult>> chunk_futures;
  chunk_futures.reserve(num_chunks);

  for (size_t start = 0; start < remaining_candidates.size();
       start += chunk_size) {
    const size_t end =
        std::min(remaining_candidates.size(), start + chunk_size);
    std::vector<ScoredCandidate> chunk;
    chunk.reserve(end - start);
    for (size_t idx = start; idx < end; ++idx) {
      chunk.push_back(std::move(remaining_candidates[idx]));
    }
    chunk_futures.push_back(tsl::MakeFutureOn(
        *executor,
        [base, &fusion_adaptor, device_info = &device_info, shape_size,
         flops_fn, mlir_context_pool,
         chunk = std::move(chunk)]() mutable -> absl::StatusOr<ChunkResult> {
          // Borrow ONE MLIRContext per chunk outside the candidate loop to
          // avoid locking ObjectPool::mu_ twice per candidate.
          ABSL_ASSIGN_OR_RETURN(
              PooledOrFallbackMlirContext chunk_context,
              BorrowMlirContextOr(mlir_context_pool,
                                  base->tiling_space->mlir_context()));
          ChunkResult chunk_results;
          chunk_results.reserve(chunk.size());
          for (const ScoredCandidate& cand : chunk) {
            ABSL_ASSIGN_OR_RETURN(
                std::optional<TiledRunTimeData> result,
                EvaluateCandidateWithContext(
                    fusion_adaptor, *base->tiling_space, cand.padded_tile_sizes,
                    chunk_context.get(), *device_info, shape_size, flops_fn));
            chunk_results.emplace_back(cand.original_index, std::move(result));
          }
          return chunk_results;
        }));
  }

  // Run FilterAndSortCandidates inline on the completing thread (no extra
  // executor bounce).
  return tsl::JoinFutures(absl::MakeSpan(chunk_futures))
      .Map([&fusion_adaptor, top_k,
            all_results = std::move(initial_results)](
               const std::vector<ChunkResult>& chunk_results) mutable
               -> absl::StatusOr<TopKTiledRunTimeDataOrError> {
        for (const ChunkResult& chunk : chunk_results) {
          for (const auto& [orig_idx, res] : chunk) {
            if (res.has_value()) {
              all_results[orig_idx] = *res;
            }
          }
        }
        ABSL_ASSIGN_OR_RETURN(
            auto candidates,
            FilterAndSortCandidates(std::move(all_results), top_k,
                                    fusion_adaptor));
        return TopKTiledRunTimeDataOrError(std::move(candidates));
      });
}

tsl::Future<TopKTiledRunTimeDataOrError> TryFindTopKBestTilingsWithTilingSpace(
    const HloFusionAdaptor& fusion_adaptor, int top_k, tsl::Executor* executor,
    std::function<int64_t(const HloInstruction*)> flops_fn,
    mlir::MLIRContext* mlir_context, MlirContextPool* mlir_context_pool,
    const se::DeviceDescription& device_info,
    HloCostAnalysis::ShapeSizeFunction shape_size) {
  CHECK(executor == &tsl::InlineExecutor::Instance() ||
        mlir_context_pool != nullptr || mlir_context->isMultithreadingEnabled())
      << "Concurrent tiling evaluation requires either an MlirContextPool or "
         "an MLIRContext with multithreading enabled.";

  // When a context pool is provided, borrow a context for the base TilingSpace
  // as well, since this function may be called concurrently with the same
  // single-threaded `mlir_context`. Candidates clone from the base TilingSpace
  // asynchronously, so the context stays borrowed until the last candidate
  // releases `base`.
  ABSL_ASSIGN_OR_RETURN(PooledOrFallbackMlirContext context,
                        BorrowMlirContextOr(mlir_context_pool, mlir_context));
  auto base = std::make_shared<BaseTilingSpace>(
      BaseTilingSpace{std::move(context), nullptr});
  ABSL_ASSIGN_OR_RETURN(
      base->tiling_space,
      TilingSpace::Create(fusion_adaptor, base->context.get()));

  // Tile the fusion symbolically once, to collect constraints.
  const absl::StatusOr<TiledHloComputation> symbolic_tiled_computation =
      TiledHloComputation::Tile(fusion_adaptor, base->tiling_space->Clone());
  if (!symbolic_tiled_computation.ok()) {
    if (absl::IsInternal(symbolic_tiled_computation.status())) {
      return symbolic_tiled_computation.status();
    }
    VLOG(1) << "[" << GetFusionRootName(fusion_adaptor)
            << "] Symbolic tiling failed: "
            << symbolic_tiled_computation.status().message();
    return TopKTiledRunTimeDataOrError(
        FusionDecision::Forbid(symbolic_tiled_computation.status().message()));
  }
  const TilingSpace& candidate_tiling_space =
      symbolic_tiled_computation->tiling_space();

  // `sequential_tile_sizes` has one entry per sequential dimension, and
  // `SelectReductionTileSizes` only handles reductions over one dimension.
  // TODO(b/534676634): Support multi-dimension reductions.
  // TODO(b/595136591): Properly bound the reduction tiling search space. For
  // now, cap the number of independently tiled reductions as a workaround to
  // guard against unbounded 2^N search space growth in `GetCandidateTilings`,
  // where N is the number of reductions in the fusion that qualify for tiling
  // (see b/592705587#comment11).
  constexpr int kMaxTiledReductions = 3;
  const bool tile_reduction_dims =
      ShouldTileReductionDimensions(fusion_adaptor) &&
      absl::c_all_of(
          base->tiling_space->dimensions(),
          [](const TilingSpace::DimensionInfo& dim) {
            return dim.type != TilingSpace::DimensionSemantics::kSequential ||
                   (dim.hlo->opcode() == HloOpcode::kReduce &&
                    dim.hlo->dimensions().size() == 1);
          }) &&
      absl::c_count_if(
          base->tiling_space->dimensions(),
          [&candidate_tiling_space](const TilingSpace::DimensionInfo& dim) {
            return dim.type == TilingSpace::DimensionSemantics::kSequential &&
                   SelectReductionTileSizes(dim, candidate_tiling_space)
                           .size() > 1;
          }) <= kMaxTiledReductions;
  const bool fast_autotune = FastAutotuneEnabled();
  auto select_dim_sizes =
      [tile_reduction_dims, &candidate_tiling_space,
       &device_info](const TilingSpace::DimensionInfo& dim) {
        return SelectDimensionTileSizes(dim, tile_reduction_dims,
                                        candidate_tiling_space, device_info);
      };

  std::vector<llvm::SmallVector<int64_t, 4>> tilings;
  bool used_downsampled_dim_sizes = false;
  const bool space_has_dot = absl::c_any_of(
      candidate_tiling_space.dimensions(),
      [](const TilingSpace::DimensionInfo& dim) {
        return dim.hlo != nullptr &&
               HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot,
                                HloOpcode::kRaggedDot>(dim.hlo);
      });
  if (fast_autotune && !space_has_dot) {
    // Under fast autotuning, bound high-dimensional Cartesian product
    // candidate explosion (e.g. 4D/5D fusions with 1,000+ tilings) by pruning
    // non-sweet-spot tile sizes on the largest dimensions before Cartesian
    // expansion, prioritizing power-of-2 tile sizes in [16, 32, 64, 128, 256]
    // plus min and max.
    constexpr int64_t kMaxFastAutotuneCandidates = 64;
    const auto& dims = candidate_tiling_space.dimensions();
    std::vector<std::vector<int64_t>> per_dim_sizes(dims.size());
    bool has_empty = false;
    int64_t product = 1;
    for (size_t i = 0; i < dims.size(); ++i) {
      const TilingSpace::DimensionInfo& dim = dims[i];
      if (dim.type == TilingSpace::DimensionSemantics::kReplica) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(per_dim_sizes[i], select_dim_sizes(dim));
      for (const ConstraintExpression& factor :
           candidate_tiling_space.constraints()) {
        ConstraintExpression dim_constraint =
            factor.ExtractNecessaryConstraintsForVar(dim.id.value());
        if (dim_constraint.IsAlwaysSatisfied()) {
          continue;
        }
        llvm::erase_if(per_dim_sizes[i], [&](int64_t tile_size) {
          return !dim_constraint.IsSatisfiedBy({tile_size});
        });
      }
      if (per_dim_sizes[i].empty()) {
        has_empty = true;
        break;
      }
      const int64_t sz = static_cast<int64_t>(per_dim_sizes[i].size());
      if (product <= kMaxFastAutotuneCandidates) {
        product = (sz > kMaxFastAutotuneCandidates / product + 1)
                      ? (kMaxFastAutotuneCandidates + 1)
                      : (product * sz);
      }
    }
    if (!has_empty && product > kMaxFastAutotuneCandidates) {
      auto is_preferred_tile_size = [](int64_t v) {
        return v == 16 || v == 32 || v == 64 || v == 128 || v == 256;
      };
      auto compute_product = [&]() -> int64_t {
        int64_t p = 1;
        for (const auto& sizes : per_dim_sizes) {
          if (sizes.size() <= 1) {
            continue;
          }
          const int64_t sz = static_cast<int64_t>(sizes.size());
          if (sz > (kMaxFastAutotuneCandidates * 4) / p + 1) {
            return kMaxFastAutotuneCandidates * 4 + 1;
          }
          p *= sz;
        }
        return p;
      };
      while (compute_product() > kMaxFastAutotuneCandidates) {
        size_t best_dim = dims.size();
        size_t best_size = 2;
        for (size_t i = 0; i < dims.size(); ++i) {
          if (per_dim_sizes[i].size() > best_size) {
            best_size = per_dim_sizes[i].size();
            best_dim = i;
          }
        }
        if (best_dim == dims.size()) {
          break;
        }
        const auto& src = per_dim_sizes[best_dim];
        std::vector<int64_t> reduced;
        if (src.size() > 4) {
          reduced.reserve(src.size());
          for (size_t k = 0; k < src.size(); ++k) {
            if (k == 0 || k + 1 == src.size() ||
                is_preferred_tile_size(src[k])) {
              reduced.push_back(src[k]);
            }
          }
        }
        // If priority pruning did not shrink `src` (e.g. `src` already only
        // contains preferred sizes or has <= 4 elements) or collapsed too far
        // (< 3 elements), fall back to evenly spaced strided downsampling
        // preserving min and max.
        if (reduced.size() >= src.size() || reduced.size() < 3) {
          reduced.clear();
          reduced.reserve((src.size() + 2) / 2);
          for (size_t k = 0; k < src.size(); k += 2) {
            reduced.push_back(src[k]);
          }
          if (reduced.back() != src.back()) {
            reduced.push_back(src.back());
          }
        }
        if (reduced.size() == src.size()) {
          break;
        }
        per_dim_sizes[best_dim] = std::move(reduced);
        used_downsampled_dim_sizes = true;
      }
    }
    if (used_downsampled_dim_sizes) {
      ABSL_ASSIGN_OR_RETURN(
          tilings,
          candidate_tiling_space.GetCandidateTilings(
              [&per_dim_sizes](const TilingSpace::DimensionInfo& dim)
                  -> absl::StatusOr<std::vector<int64_t>> {
                return per_dim_sizes[dim.id.value()];
              }));
      // Safety fallback: if a multi-variable constraint eliminated all
      // downsampled candidates, fall back to the full candidate space so tile
      // legality is 100% preserved.
      if (tilings.empty()) {
        used_downsampled_dim_sizes = false;
      }
    }
  }
  if (!used_downsampled_dim_sizes) {
    ABSL_ASSIGN_OR_RETURN(
        tilings, candidate_tiling_space.GetCandidateTilings(select_dim_sizes));
  }
  VLOG(1) << absl::StrCat(
      "TryFindTopKBestTilingsForFusionAsync tiling_space evaluating ",
      tilings.size(), " tilings.");
  VLOG(2) << "TilingSpace for " << GetFusionRootName(fusion_adaptor) << ":\n"
          << candidate_tiling_space;

  const int64_t num_dimensions = candidate_tiling_space.num_dimensions();
  const int64_t num_vars =
      2 * num_dimensions + candidate_tiling_space.num_rt_vars();
  llvm::SmallVector<int64_t> variable_values(num_vars, 0);
  constexpr double kFractionOfSharedMemoryAvailable = 0.5;
  const double max_shared_memory =
      kFractionOfSharedMemoryAvailable * device_info.shared_memory_per_core();

  // Pre-flatten instructions, region hierarchy, operand slots, FLOPs,
  // pre-decoded symbolic tile expressions, and register/shared-memory metadata
  // once outside the candidate loop so both pre-filtering and fast non-dot
  // symbolic cost estimation do zero graph traversals, zero
  // HloFusionAdaptor::ContainsInstruction lookups, zero per-candidate hash-map
  // allocations, and zero out-of-line SymbolicExpr evaluations for constant or
  // direct-variable tile dimensions.
  struct FlatSymbolicNode {
    const TiledHloInstruction* tiled_hlo;
    const HloInstruction* hlo;
    int32_t parent_idx;
    double max_registers;
    int64_t regs_per_elem_0;
    int64_t elem_bytes_0;
    int64_t flops_per_elem;
    int32_t operand_slot;
    int32_t iota_dim;
    int64_t concat_num;
    int64_t concat_den;
    absl::InlinedVector<FastSymbolicExpr, 4> tile0_sizes;
    absl::InlinedVector<FastSymbolicExpr, 4> tile0_strides;
    absl::InlinedVector<FastSymbolicExpr, 4> reduce_op0_sizes;
    int64_t tile0_const_padded_size = 1;
    int64_t tile0_const_clamped_elements = 1;
    int64_t tile0_const_iota_size = 1;
    bool tile0_all_const = false;
    bool is_root;
    bool is_in_fusion;
    bool is_broadcast_or_const;
    bool is_iota;
    bool is_array_shape;
    bool single_tile;
    bool is_transpose_with_operands;
    bool is_reduce_with_operands;
    bool is_reduce_with_regions;
    bool parent_is_reduce;
    bool parent_is_concat;
  };
  std::vector<FlatSymbolicNode> flat_nodes;
  std::vector<const HloInstruction*> operand_hlos;
  std::vector<int64_t> operand_shape_sizes;
  absl::flat_hash_map<const HloInstruction*, int32_t> operand_to_slot;
  bool has_shmem_op = false;
  bool has_dot_op = false;
  const int64_t prefilter_warp_size = WarpSize(device_info);
  const auto symbolic_roots = symbolic_tiled_computation->roots();
  {
    struct BuildWorkItem {
      const TiledHloInstruction* tiled_hlo;
      int32_t parent_idx;
      int32_t region_id;
    };
    absl::InlinedVector<BuildWorkItem, 32> worklist;
    for (const auto* instruction : symbolic_tiled_computation->instructions()) {
      worklist.push_back({instruction, /*parent_idx=*/-1, /*region_id=*/-1});
    }
    while (!worklist.empty()) {
      auto [tiled_hlo, parent_idx, region_id] = worklist.back();
      worklist.pop_back();
      const HloInstruction* hlo = tiled_hlo->hlo();
      const HloOpcode op = hlo->opcode();
      if (op == HloOpcode::kDot || op == HloOpcode::kScaledDot ||
          op == HloOpcode::kRaggedDot) {
        has_dot_op = true;
      }
      const bool has_operands = !tiled_hlo->operands().empty();
      const bool is_transpose = has_operands && op == HloOpcode::kTranspose;
      const bool is_reduce = has_operands && op == HloOpcode::kReduce;
      const bool is_reduce_with_regions =
          op == HloOpcode::kReduce && has_operands &&
          !tiled_hlo->hlo_regions().empty();
      if (is_transpose || is_reduce) {
        has_shmem_op = true;
      }
      const bool is_root = absl::c_linear_search(symbolic_roots, tiled_hlo);
      const bool is_in_fusion = fusion_adaptor.ContainsInstruction(hlo);
      const bool is_iota = op == HloOpcode::kIota;
      const bool is_array_shape = hlo->shape().IsArray();
      const int32_t iota_dim =
          is_iota ? static_cast<int32_t>(
                        Cast<HloIotaInstruction>(hlo)->iota_dimension())
                  : 0;
      const double fraction =
          (is_root || !is_in_fusion || is_iota)
              ? kFractionOfRegistersEstimatedForBoundaryAndIotaTiles
              : 1.0;
      const double max_regs = fraction * device_info.registers_per_block_limit();
      const bool single_tile = tiled_hlo->tiles().size() == 1;
      const int64_t elem_bytes_0 = ShapeUtil::ByteSizeOfPrimitiveType(
          GetFirstShape(hlo, 0).element_type());
      const int64_t regs_per_elem_0 =
          single_tile
              ? CeilOfRatio(
                    primitive_util::BitWidth(GetFirstShape(hlo, 0).element_type()),
                    32)
              : 0;
      int32_t operand_slot = -1;
      int64_t node_flops_per_elem = 0;
      if (is_in_fusion) {
        node_flops_per_elem = flops_fn(hlo);
      } else {
        auto [it, inserted] =
            operand_to_slot.emplace(hlo, static_cast<int32_t>(operand_hlos.size()));
        if (inserted) {
          operand_hlos.push_back(hlo);
          operand_shape_sizes.push_back(shape_size(hlo->shape()));
        }
        operand_slot = it->second;
      }
      bool parent_is_reduce = false;
      bool parent_is_concat = false;
      int64_t concat_num = 1;
      int64_t concat_den = 1;
      if (parent_idx >= 0) {
        const HloInstruction* parent_hlo = flat_nodes[parent_idx].hlo;
        if (parent_hlo->opcode() == HloOpcode::kReduce &&
            !flat_nodes[parent_idx].tiled_hlo->operands().empty()) {
          parent_is_reduce = true;
        } else if (parent_hlo->opcode() == HloOpcode::kConcatenate) {
          parent_is_concat = true;
          const int64_t concat_dim = parent_hlo->concatenate_dimension();
          concat_num =
              parent_hlo->operand(region_id)->shape().dimensions(concat_dim);
          concat_den = parent_hlo->shape().dimensions(concat_dim);
        }
      }

      // Pre-decode tile(0) size (and stride for operands/roots) expressions
      // once outside the candidate loop.
      const auto& dim_tiles = tiled_hlo->tile(0).dim_tiles();
      absl::InlinedVector<FastSymbolicExpr, 4> tile0_sizes;
      tile0_sizes.reserve(dim_tiles.size());
      absl::InlinedVector<FastSymbolicExpr, 4> tile0_strides;
      if (!is_in_fusion || is_root) {
        tile0_strides.reserve(dim_tiles.size());
      }
      bool tile0_all_const = true;
      int64_t tile0_const_padded = 1;
      int64_t tile0_const_clamped = 1;
      int64_t tile0_const_iota = 1;
      const auto hlo_dims = (!is_in_fusion && is_array_shape)
                                ? hlo->shape().dimensions()
                                : absl::Span<const int64_t>{};
      for (size_t d = 0; d < dim_tiles.size(); ++d) {
        FastSymbolicExpr fs =
            FastSymbolicExpr::From(dim_tiles[d].size, num_vars);
        if (fs.kind == FastSymbolicExpr::Kind::kConstant && fs.val > 0) {
          tile0_const_padded *= llvm::PowerOf2Ceil(fs.val);
          if (!is_in_fusion && d < hlo_dims.size()) {
            tile0_const_clamped *= std::min(fs.val, hlo_dims[d]);
          }
          if (is_iota && static_cast<int32_t>(d) == iota_dim) {
            tile0_const_iota = fs.val;
          }
        } else {
          tile0_all_const = false;
        }
        tile0_sizes.push_back(fs);
        if (!is_in_fusion || is_root) {
          tile0_strides.push_back(
              FastSymbolicExpr::From(dim_tiles[d].stride, num_vars));
        }
      }
      absl::InlinedVector<FastSymbolicExpr, 4> reduce_op0_sizes;
      if (is_reduce || is_reduce_with_regions) {
        const auto& op0_dim_tiles = tiled_hlo->operand(0)->tile(0).dim_tiles();
        reduce_op0_sizes.reserve(op0_dim_tiles.size());
        for (const DimTile& dt : op0_dim_tiles) {
          reduce_op0_sizes.push_back(FastSymbolicExpr::From(dt.size, num_vars));
        }
      }

      const int32_t my_idx = static_cast<int32_t>(flat_nodes.size());
      flat_nodes.push_back(FlatSymbolicNode{
          /*tiled_hlo=*/tiled_hlo,
          /*hlo=*/hlo,
          /*parent_idx=*/parent_idx,
          /*max_registers=*/max_regs,
          /*regs_per_elem_0=*/regs_per_elem_0,
          /*elem_bytes_0=*/elem_bytes_0,
          /*flops_per_elem=*/node_flops_per_elem,
          /*operand_slot=*/operand_slot,
          /*iota_dim=*/iota_dim,
          /*concat_num=*/concat_num,
          /*concat_den=*/concat_den,
          /*tile0_sizes=*/std::move(tile0_sizes),
          /*tile0_strides=*/std::move(tile0_strides),
          /*reduce_op0_sizes=*/std::move(reduce_op0_sizes),
          /*tile0_const_padded_size=*/tile0_const_padded,
          /*tile0_const_clamped_elements=*/tile0_const_clamped,
          /*tile0_const_iota_size=*/tile0_const_iota,
          /*tile0_all_const=*/tile0_all_const,
          /*is_root=*/is_root,
          /*is_in_fusion=*/is_in_fusion,
          /*is_broadcast_or_const=*/
          (op == HloOpcode::kBroadcast || op == HloOpcode::kConstant),
          /*is_iota=*/is_iota,
          /*is_array_shape=*/is_array_shape,
          /*single_tile=*/single_tile,
          /*is_transpose_with_operands=*/is_transpose,
          /*is_reduce_with_operands=*/is_reduce,
          /*is_reduce_with_regions=*/is_reduce_with_regions,
          /*parent_is_reduce=*/parent_is_reduce,
          /*parent_is_concat=*/parent_is_concat,
      });
      for (const auto& [reg_i, region] :
           llvm::enumerate(tiled_hlo->hlo_regions())) {
        for (const auto& child : region.instructions()) {
          worklist.push_back({&*child, my_idx, static_cast<int32_t>(reg_i)});
        }
      }
    }
  }

  struct FlatRootInfo {
    const TiledHloInstruction* root;
    int64_t output_bytes;
    bool single_tile;
    absl::InlinedVector<FastSymbolicExpr, 4> tile0_sizes;
    absl::InlinedVector<FastSymbolicExpr, 4> tile0_strides;
  };
  absl::InlinedVector<FlatRootInfo, 4> flat_roots;
  flat_roots.reserve(symbolic_roots.size());
  bool all_roots_single_tile = true;
  for (const TiledHloInstruction* root : symbolic_roots) {
    const bool single_tile = root->tiles().size() == 1;
    all_roots_single_tile &= single_tile;
    const auto& dim_tiles = root->tile(0).dim_tiles();
    absl::InlinedVector<FastSymbolicExpr, 4> sizes;
    absl::InlinedVector<FastSymbolicExpr, 4> strides;
    sizes.reserve(dim_tiles.size());
    strides.reserve(dim_tiles.size());
    for (const DimTile& dt : dim_tiles) {
      sizes.push_back(FastSymbolicExpr::From(dt.size, num_vars));
      strides.push_back(FastSymbolicExpr::From(dt.stride, num_vars));
    }
    flat_roots.push_back(FlatRootInfo{
        /*root=*/root,
        /*output_bytes=*/GetShapeSizeRecursive(root->hlo()->shape(),
                                               shape_size),
        /*single_tile=*/single_tile,
        /*tile0_sizes=*/std::move(sizes),
        /*tile0_strides=*/std::move(strides),
    });
  }

  auto eval_fast_bandwidth_utilization =
      [&](const Shape& shape, absl::Span<const FastSymbolicExpr> sizes,
          absl::Span<const FastSymbolicExpr> strides,
          bool& has_invalid_eval) -> double {
    const int64_t num_dim_tiles = static_cast<int64_t>(sizes.size());
    int64_t contiguous_elements = 1;
    for (const auto dim_idx : shape.layout().minor_to_major()) {
      if (dim_idx >= num_dim_tiles) {
        break;
      }
      std::optional<int64_t> sz = sizes[dim_idx].SafeEval(variable_values);
      if (!sz.has_value() || *sz <= 0) {
        has_invalid_eval = true;
        break;
      }
      const int64_t tile_size = *sz;
      if (tile_size > 1) {
        std::optional<int64_t> st = strides[dim_idx].SafeEval(variable_values);
        if (!st.has_value() || *st <= 0) {
          has_invalid_eval = true;
          break;
        }
        if (*st != 1) {
          break;
        }
      }
      const int64_t dim_size = shape.dimensions(dim_idx);
      contiguous_elements *= std::min(tile_size, dim_size);
      if (tile_size < dim_size) {
        break;
      }
    }
    const int64_t contiguous_bytes_accessed =
        contiguous_elements *
        ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
    const int64_t transaction_size_bytes =
        device_info.dram_to_l2_transaction_size_bytes();
    const int64_t effective_bytes_accessed =
        transaction_size_bytes *
        CeilOfRatio(contiguous_bytes_accessed, transaction_size_bytes);
    return 1.0 * contiguous_bytes_accessed / effective_bytes_accessed;
  };

  const bool has_reduction_dims =
      NumReductionDimensions(candidate_tiling_space) > 0;
  const bool contains_scan_dim = absl::c_any_of(
      candidate_tiling_space.dimensions(),
      [](const TilingSpace::DimensionInfo& dim) {
        return dim.type == TilingSpace::DimensionSemantics::kSequential &&
               dim.hlo != nullptr && dim.hlo->opcode() == HloOpcode::kScan;
      });
  const bool use_fast_flat_symbolic = !has_dot_op && !contains_scan_dim;
  llvm::SmallVector<std::pair<int64_t, int64_t>, 4> parallel_dims_info;
  for (const auto& dim : candidate_tiling_space.dimensions()) {
    if (dim.type == TilingSpace::DimensionSemantics::kParallel) {
      parallel_dims_info.emplace_back(dim.dimension_size, dim.id.value());
    }
  }

  struct FlatOperandReadState {
    int64_t total_bytes_read = 0;
    double read_bandwidth_utilization_rate = 1.0;
    bool seen = false;
  };
  absl::InlinedVector<RegionExecutionInfo, 32> flat_region_infos(
      flat_nodes.size());
  absl::InlinedVector<RegionExecutionInfo, 32> flat_reduce_child_infos(
      flat_nodes.size());
  absl::InlinedVector<FlatOperandReadState, 16> flat_operand_reads(
      operand_hlos.size());

  auto evaluate_flat_symbolic_exec_time =
      [&](absl::Span<const int64_t> expanded_tile_sizes) -> absl::Duration {
    SymbolicTileAccess tile_access{variable_values, expanded_tile_sizes};
    bool has_invalid_eval = false;
    int64_t num_blocks = 1;
    for (const auto& [dim_size, dim_id] : parallel_dims_info) {
      num_blocks *= CeilOfRatio(dim_size, expanded_tile_sizes[dim_id]);
    }
    int64_t num_blocks_at_root = num_blocks;
    if (!flat_roots.empty()) {
      const Shape& root_shape = flat_roots.front().root->hlo()->shape();
      if (!root_shape.IsTuple()) {
        num_blocks_at_root = 1;
        const auto root_dims = root_shape.dimensions();
        const auto& root_sizes = flat_roots.front().tile0_sizes;
        const size_t n = std::min(root_dims.size(), root_sizes.size());
        for (size_t d = 0; d < n; ++d) {
          std::optional<int64_t> val = root_sizes[d].SafeEval(variable_values);
          if (!val.has_value() || *val <= 0) {
            return absl::InfiniteDuration();
          }
          num_blocks_at_root *= CeilOfRatio(root_dims[d], *val);
        }
      }
    }

    for (auto& op_read : flat_operand_reads) {
      op_read = FlatOperandReadState{};
    }

    int64_t flops = 0;
    int64_t largest_live_tile_for_warps = 1;
    int64_t largest_tile_registers = 1;
    int64_t largest_live_tile_for_shmem = 1;
    int64_t transpose_shmem_per_block = 0;
    int64_t reduce_shmem_bytes_per_warp = 0;

    for (size_t ni = 0; ni < flat_nodes.size(); ++ni) {
      const FlatSymbolicNode& node = flat_nodes[ni];
      RegionExecutionInfo info_cur_hlo;
      if (node.parent_idx < 0) {
        info_cur_hlo = RegionExecutionInfo{/*num_blocks=*/num_blocks_at_root};
      } else if (node.parent_is_reduce) {
        info_cur_hlo = flat_reduce_child_infos[node.parent_idx];
      } else if (node.parent_is_concat) {
        info_cur_hlo = flat_region_infos[node.parent_idx];
        info_cur_hlo.num_blocks =
            info_cur_hlo.num_blocks * node.concat_num / node.concat_den;
      } else {
        info_cur_hlo = flat_region_infos[node.parent_idx];
      }
      flat_region_infos[ni] = info_cur_hlo;

      if (node.is_reduce_with_regions) {
        RegionExecutionInfo child_info = info_cur_hlo;
        if (child_info.num_blocks != 0) {
          for (int64_t dim : node.hlo->dimensions()) {
            const int64_t dim_size =
                node.hlo->operand(0)->shape().dimensions(dim);
            std::optional<int64_t> ts_opt =
                node.reduce_op0_sizes[dim].SafeEval(variable_values);
            if (!ts_opt.has_value() || *ts_opt <= 0) {
              return absl::InfiniteDuration();
            }
            const int64_t tile_size = *ts_opt;
            const int64_t trip_count = CeilOfRatio(dim_size, tile_size);
            child_info.num_blocks *= trip_count;
            child_info.in_bound_read_fraction *=
                static_cast<double>(dim_size) /
                (trip_count * std::min(tile_size, dim_size));
          }
        }
        flat_reduce_child_infos[ni] = child_info;
      }

      int64_t padded_tile_size = 1;
      int64_t clamped_elements = 1;
      int64_t iota_dim_tile_size = 1;
      if (node.tile0_all_const) {
        padded_tile_size = node.tile0_const_padded_size;
        clamped_elements = node.tile0_const_clamped_elements;
        iota_dim_tile_size = node.tile0_const_iota_size;
      } else {
        const size_t rank = node.tile0_sizes.size();
        const auto hlo_dims =
            (node.is_in_fusion || !node.is_array_shape)
                ? absl::Span<const int64_t>{}
                : node.hlo->shape().dimensions();
        for (size_t d = 0; d < rank; ++d) {
          std::optional<int64_t> val =
              node.tile0_sizes[d].SafeEval(variable_values);
          if (!val.has_value() || *val <= 0) {
            return absl::InfiniteDuration();
          }
          const int64_t ts = *val;
          padded_tile_size *= llvm::PowerOf2Ceil(ts);
          if (!node.is_in_fusion && d < hlo_dims.size()) {
            clamped_elements *= std::min(ts, hlo_dims[d]);
          }
          if (node.is_iota && static_cast<int32_t>(d) == node.iota_dim) {
            iota_dim_tile_size = ts;
          }
        }
      }

      // Compute live tile size for EstimateNumWarps in the same pass.
      int64_t live_tile_size = 1;
      if (node.is_root || !node.is_in_fusion) {
        live_tile_size = padded_tile_size;
      } else if (node.is_broadcast_or_const) {
        live_tile_size = 1;
      } else {
        const int64_t base_pts =
            node.is_iota ? llvm::PowerOf2Ceil(iota_dim_tile_size)
                         : padded_tile_size;
        if (!node.is_array_shape) {
          live_tile_size = base_pts;
        } else {
          constexpr int64_t kBytesPerRegister = 4;
          const int64_t element_bytes =
              std::min<int64_t>(node.elem_bytes_0, kBytesPerRegister);
          live_tile_size =
              CeilOfRatio(base_pts * element_bytes, kBytesPerRegister);
        }
      }
      largest_live_tile_for_warps =
          std::max(largest_live_tile_for_warps, live_tile_size);

      if (has_reduction_dims) {
        int64_t num_registers = 0;
        if (node.single_tile) {
          num_registers = node.regs_per_elem_0 * padded_tile_size;
        } else {
          num_registers =
              NumRegisters(*node.tiled_hlo, [&](const OpTile& tile) {
                return tile_access.GetPaddedSize(tile);
              });
        }
        largest_tile_registers =
            std::max(largest_tile_registers, num_registers);
      }

      if (has_shmem_op) {
        largest_live_tile_for_shmem =
            std::max(largest_live_tile_for_shmem, padded_tile_size);
        if (node.is_transpose_with_operands) {
          transpose_shmem_per_block = std::max(
              transpose_shmem_per_block, padded_tile_size * node.elem_bytes_0);
        } else if (node.is_reduce_with_operands) {
          int64_t operand_tile_size = 1;
          for (const FastSymbolicExpr& expr : node.reduce_op0_sizes) {
            std::optional<int64_t> val = expr.SafeEval(variable_values);
            if (!val.has_value() || *val <= 0) {
              return absl::InfiniteDuration();
            }
            operand_tile_size *= llvm::PowerOf2Ceil(*val);
          }
          const int64_t reduced_tile_size =
              operand_tile_size / std::max<int64_t>(1, padded_tile_size);
          if (reduced_tile_size > prefilter_warp_size) {
            int64_t tile_bytes = padded_tile_size * node.elem_bytes_0;
            for (int64_t k = 1; k < node.tiled_hlo->tiles().size(); ++k) {
              tile_bytes +=
                  tile_access.GetPaddedSize(node.tiled_hlo->tile(k)) *
                  ShapeUtil::ByteSizeOfPrimitiveType(
                      GetFirstShape(node.hlo, k).element_type());
            }
            reduce_shmem_bytes_per_warp =
                std::max(reduce_shmem_bytes_per_warp, tile_bytes);
          }
        }
      }

      if (node.is_in_fusion) {
        flops += node.flops_per_elem * info_cur_hlo.num_blocks *
                 padded_tile_size;
      } else {
        const int64_t num_elements = info_cur_hlo.num_blocks * clamped_elements;
        const int64_t tile_bytes_read =
            std::llround(node.elem_bytes_0 * num_elements *
                         info_cur_hlo.in_bound_read_fraction);
        const double dram_utilization = eval_fast_bandwidth_utilization(
            GetFirstShape(node.hlo, 0), node.tile0_sizes, node.tile0_strides,
            has_invalid_eval);
        if (has_invalid_eval) {
          return absl::InfiniteDuration();
        }
        FlatOperandReadState& op_read = flat_operand_reads[node.operand_slot];
        op_read.seen = true;
        op_read.total_bytes_read += tile_bytes_read;
        op_read.read_bandwidth_utilization_rate =
            std::min(op_read.read_bandwidth_utilization_rate, dram_utilization);
      }
    }

    if (tile_access.HasInvalidEval() || has_invalid_eval) {
      return absl::InfiniteDuration();
    }

    const int64_t num_warps = GetNumWarps(largest_live_tile_for_warps);
    const int64_t num_threads = num_warps * prefilter_warp_size;
    const absl::Duration compute_time = GpuPerformanceModelBase::ComputeTime(
        device_info, flops, num_blocks, num_threads);

    absl::Duration read_time = absl::ZeroDuration();
    for (size_t slot = 0; slot < flat_operand_reads.size(); ++slot) {
      const FlatOperandReadState& op_read = flat_operand_reads[slot];
      if (!op_read.seen) {
        continue;
      }
      const int64_t dram_bytes =
          std::min(operand_shape_sizes[slot], op_read.total_bytes_read);
      read_time += GpuPerformanceModelBase::ReadTimeWithDRAMHeuristic(
          device_info, num_blocks, /*n_bytes_net=*/dram_bytes,
          /*n_bytes_total=*/op_read.total_bytes_read,
          /*element_type=*/operand_hlos[slot]->shape().element_type(),
          /*hbm_bandwidth_utilization_rate=*/
          op_read.read_bandwidth_utilization_rate);
    }

    absl::Duration write_time = absl::ZeroDuration();
    if (all_roots_single_tile) {
      for (const FlatRootInfo& root_info : flat_roots) {
        const double utilization = eval_fast_bandwidth_utilization(
            GetFirstShape(root_info.root->hlo(), 0), root_info.tile0_sizes,
            root_info.tile0_strides, has_invalid_eval);
        if (has_invalid_eval) {
          return absl::InfiniteDuration();
        }
        const double bytes_per_second =
            utilization * device_info.memory_bandwidth();
        write_time +=
            absl::Seconds(root_info.output_bytes / bytes_per_second);
      }
    } else {
      write_time = ComputeOutputWriteTime(symbolic_roots, device_info,
                                          shape_size, 1.0, tile_access);
      if (tile_access.HasInvalidEval()) {
        return absl::InfiniteDuration();
      }
    }

    absl::Duration exec_time =
        GpuPerformanceModelBase::CombineComputeAndMemoryAccessTime(
            compute_time, read_time + write_time);
    if (has_reduction_dims) {
      const int64_t estimated_shared_memory_per_block =
          has_shmem_op
              ? std::max(transpose_shmem_per_block,
                         reduce_shmem_bytes_per_warp *
                             GetNumWarps(largest_live_tile_for_shmem))
              : 0;
      BlockLevelParameters blp;
      blp.num_warps = num_warps;
      const absl::Duration overlap =
          compute_time + read_time + write_time - exec_time;
      exec_time += overlap / ResidentBlocksPerCoreFromMaxRegisters(
                                 largest_tile_registers, blp,
                                 estimated_shared_memory_per_block, num_blocks,
                                 device_info);
    }
    return exec_time;
  };

  // Fast O(rank) parallel-tile product upper bound for the common single-root
  // array case when every parallel dimension maps directly to a root tile dim.
  llvm::SmallVector<size_t, 4> root_parallel_cand_positions;
  int64_t max_root_parallel_product = std::numeric_limits<int64_t>::max();
  if (symbolic_roots.size() == 1 &&
      symbolic_roots.front()->hlo()->shape().IsArray() &&
      device_info.registers_per_block_limit() > 0) {
    llvm::SmallVector<int64_t, 8> root_tile_var_ids;
    for (const FastSymbolicExpr& fs : flat_roots.front().tile0_sizes) {
      if (fs.kind == FastSymbolicExpr::Kind::kVariable) {
        root_tile_var_ids.push_back(fs.val);
      }
    }
    size_t cand_pos = 0;
    for (const TilingSpace::DimensionInfo& dim :
         candidate_tiling_space.dimensions()) {
      if (dim.type == TilingSpace::DimensionSemantics::kReplica) {
        continue;
      }
      if (dim.type == TilingSpace::DimensionSemantics::kParallel &&
          absl::c_linear_search(root_tile_var_ids,
                                num_dimensions + dim.id.value())) {
        root_parallel_cand_positions.push_back(cand_pos);
      }
      ++cand_pos;
    }
    if (!root_parallel_cand_positions.empty()) {
      const int64_t root_regs_per_elem = std::max<int64_t>(
          1, CeilOfRatio(primitive_util::BitWidth(
                             symbolic_roots.front()->hlo()->shape().element_type()),
                         32));
      max_root_parallel_product =
          static_cast<int64_t>(
              kFractionOfRegistersEstimatedForBoundaryAndIotaTiles *
              device_info.registers_per_block_limit()) /
          root_regs_per_elem;
    }
  }

  SymbolicEarlyExitInfo symbolic_info =
      top_k > 0 ? AnalyzeSymbolicEarlyExit(*symbolic_tiled_computation, num_vars)
                : SymbolicEarlyExitInfo{};
  std::vector<ScoredCandidate> scored_candidates;
  scored_candidates.reserve(tilings.size());
  size_t num_might_cse = 0;

  for (llvm::SmallVector<int64_t, 4>& padded_tile_sizes : tilings) {
    if (!root_parallel_cand_positions.empty()) {
      int64_t parallel_prod = 1;
      bool exceeds_reg_limit = false;
      for (size_t pos : root_parallel_cand_positions) {
        int64_t ts = padded_tile_sizes[pos];
        if (ts > max_root_parallel_product / parallel_prod) {
          exceeds_reg_limit = true;
          break;
        }
        parallel_prod *= ts;
      }
      if (exceeds_reg_limit) {
        continue;
      }
    }

    // Early pruning invalid candidates as an optimization.
    if (Decision decision = VerifySubsetOfTritonConstraints(
            padded_tile_sizes, *base->tiling_space, device_info);
        !decision) {
      VLOG(3) << "[" << GetFusionRootName(fusion_adaptor)
              << "] Pre-filtering candidate violating Triton constraints: "
              << absl::StrJoin(padded_tile_sizes, ",") << ": "
              << decision.Explain();
      continue;
    }

    llvm::SmallVector<int64_t, 4> expanded_tile_sizes =
        candidate_tiling_space.ExpandTileSizes(padded_tile_sizes);
    absl::c_copy(expanded_tile_sizes,
                 variable_values.begin() + num_dimensions);
    auto get_padded_tile_size = [&](const OpTile& tile) {
      return EvaluatePaddedTileSize(tile, variable_values);
    };

    bool all_fit_in_registers = true;
    int64_t largest_live_tile_size = 1;
    int64_t transpose_shmem_per_block = 0;
    int64_t reduce_shmem_bytes_per_warp = 0;
    for (const FlatSymbolicNode& info : flat_nodes) {
      int64_t padded_0 = 1;
      if (info.tile0_all_const) {
        padded_0 = info.tile0_const_padded_size;
      } else {
        for (const FastSymbolicExpr& expr : info.tile0_sizes) {
          padded_0 *= llvm::PowerOf2Ceil(expr.Eval(variable_values));
        }
      }
      int64_t num_registers =
          info.single_tile
              ? info.regs_per_elem_0 * padded_0
              : NumRegisters(*info.tiled_hlo, get_padded_tile_size);
      if (num_registers > info.max_registers) {
        all_fit_in_registers = false;
        break;
      }
      if (has_shmem_op) {
        largest_live_tile_size = std::max(largest_live_tile_size, padded_0);
        if (info.is_transpose_with_operands) {
          transpose_shmem_per_block =
              std::max(transpose_shmem_per_block, padded_0 * info.elem_bytes_0);
        } else if (info.is_reduce_with_operands) {
          int64_t operand_tile_size = 1;
          for (const FastSymbolicExpr& expr : info.reduce_op0_sizes) {
            operand_tile_size *=
                llvm::PowerOf2Ceil(expr.Eval(variable_values));
          }
          const int64_t reduced_tile_size =
              operand_tile_size / std::max<int64_t>(1, padded_0);
          if (reduced_tile_size > prefilter_warp_size) {
            int64_t tile_bytes = padded_0 * info.elem_bytes_0;
            for (int64_t k = 1; k < info.tiled_hlo->tiles().size(); ++k) {
              tile_bytes +=
                  EvaluatePaddedTileSize(info.tiled_hlo->tile(k),
                                         variable_values) *
                  ShapeUtil::ByteSizeOfPrimitiveType(
                      GetFirstShape(info.tiled_hlo->hlo(), k).element_type());
            }
            reduce_shmem_bytes_per_warp =
                std::max(reduce_shmem_bytes_per_warp, tile_bytes);
          }
        }
      }
    }
    if (!all_fit_in_registers) {
      VLOG(3) << "[" << GetFusionRootName(fusion_adaptor)
              << "] Pre-filtering candidate exceeding register limit: "
              << absl::StrJoin(padded_tile_sizes, ",");
      continue;
    }

    if (has_shmem_op &&
        std::max(transpose_shmem_per_block,
                 reduce_shmem_bytes_per_warp *
                     GetNumWarps(largest_live_tile_size)) > max_shared_memory) {
      VLOG(3) << "Pre-filtering candidate exceeding shared memory limit: "
              << absl::StrJoin(padded_tile_sizes, ",");
      continue;
    }

    absl::Duration symbolic_exec_time = absl::InfiniteDuration();
    bool might_cse = false;
    const bool want_symbolic_score =
        symbolic_info.can_use ||
        (fast_autotune && symbolic_info.can_symbolic_rank);
    if (want_symbolic_score) {
      might_cse = CandidateMightCse(symbolic_info, variable_values);
      if (might_cse) {
        ++num_might_cse;
      }
      if (fast_autotune || !might_cse) {
        symbolic_exec_time =
            use_fast_flat_symbolic
                ? evaluate_flat_symbolic_exec_time(expanded_tile_sizes)
                : EstimateSymbolicExecTime(
                      fusion_adaptor, *symbolic_tiled_computation,
                      variable_values, expanded_tile_sizes, device_info,
                      shape_size, flops_fn);
      } else {
        symbolic_exec_time = absl::ZeroDuration();
      }
    }

    scored_candidates.push_back(ScoredCandidate{
        /*original_index=*/scored_candidates.size(),
        std::move(padded_tile_sizes),
        symbolic_exec_time,
        might_cse,
    });
  }

  if (scored_candidates.empty()) {
    VLOG(1) << "Found 0 valid tiling candidates.";
    return TopKTiledRunTimeDataOrError(
        absl::InlinedVector<TiledRunTimeData, 4>{});
  }

  std::vector<std::optional<TiledRunTimeData>> all_results(
      scored_candidates.size());

  // Fast-autotune bounded symbolic-ranked concrete tiling:
  // Score ALL candidates (including diamond/softmax/RMSNorm `might_cse`,
  // `kConcatenate`, and small-K `kDot` candidates) with the fast symbolic
  // estimator first, sort by `(symbolic_exec_time, original_index)`, and
  // concretely tile/verify only the top candidates. On exact non-CSE fusions,
  // lower-bound early exit stops immediately once `top_k` concrete results beat
  // the next symbolic estimate (typically 1 concrete `Tile()` call for
  // `top_k == 1`). On `might_cse` / heuristic-ranked fusions, evaluating the
  // top `min_valid_before_stop` valid candidates (2 for `top_k == 1`, capped at
  // 4 concrete evals) avoids concretely tiling 50-500 candidates while keeping
  // optimal or near-optimal tilings.
  if (fast_autotune && symbolic_info.can_symbolic_rank &&
      scored_candidates.size() > static_cast<size_t>(top_k)) {
    absl::c_sort(scored_candidates, [](const ScoredCandidate& a,
                                       const ScoredCandidate& b) {
      if (a.symbolic_exec_time != b.symbolic_exec_time) {
        return a.symbolic_exec_time < b.symbolic_exec_time;
      }
      return a.original_index < b.original_index;
    });

    const size_t min_valid_before_stop =
        top_k == 1 ? 2 : std::max<size_t>(static_cast<size_t>(top_k) * 2, 4);
    const size_t max_concrete_evals =
        top_k == 1 ? 4 : std::max<size_t>(static_cast<size_t>(top_k) * 4, 8);
    absl::InlinedVector<std::pair<absl::Duration, size_t>, 4> best_k;
    bool all_exact_no_cse = symbolic_info.can_use && (num_might_cse == 0);
    size_t concrete_evals = 0;
    size_t valid_results = 0;

    for (size_t idx = 0; idx < scored_candidates.size(); ++idx) {
      const ScoredCandidate& cand = scored_candidates[idx];
      if (all_exact_no_cse && best_k.size() >= static_cast<size_t>(top_k)) {
        const auto& [kth_time, kth_orig_idx] = best_k.back();
        if (cand.symbolic_exec_time > kth_time ||
            (cand.symbolic_exec_time == kth_time &&
             cand.original_index > kth_orig_idx)) {
          break;
        }
      }
      if (valid_results >= static_cast<size_t>(top_k) &&
          (valid_results >= min_valid_before_stop ||
           concrete_evals >= max_concrete_evals)) {
        break;
      }

      ++concrete_evals;
      ABSL_ASSIGN_OR_RETURN(
          std::optional<TiledRunTimeData> result,
          EvaluateCandidateWithContext(fusion_adaptor, *base->tiling_space,
                                       cand.padded_tile_sizes,
                                       base->context.get(), device_info,
                                       shape_size, flops_fn));
      if (!result.has_value()) {
        continue;
      }
      ++valid_results;
      const absl::Duration concrete_time = result->runtime_data.exec_time;
      if (all_exact_no_cse && concrete_time != cand.symbolic_exec_time) {
        all_exact_no_cse = false;
      }
      all_results[cand.original_index] = std::move(result);
      best_k.emplace_back(concrete_time, cand.original_index);
      absl::c_sort(best_k);
      if (best_k.size() > static_cast<size_t>(top_k)) {
        best_k.resize(top_k);
      }
    }

    ABSL_ASSIGN_OR_RETURN(
        auto candidates,
        FilterAndSortCandidates(std::move(all_results), top_k, fusion_adaptor));
    return TopKTiledRunTimeDataOrError(std::move(candidates));
  }

  // When symbolic cost estimation is exact for non-CSE candidates and there
  // are more surviving candidates than `top_k`, evaluate all `might_cse`
  // candidates concretely first, then verify exact candidates in ascending
  // `(symbolic_exec_time, original_index)` order and stop as soon as we have
  // `top_k` concrete results that no remaining unverified candidate can beat.
  // If any non-CSE candidate deviates from its symbolic estimate, or if too
  // many candidates might CSE / fail concrete constraints, fall back cleanly to
  // chunked evaluation of the remaining candidates.
  const size_t max_cse_prefix =
      std::max<size_t>(static_cast<size_t>(top_k) * 4, 24);
  if (symbolic_info.can_use &&
      scored_candidates.size() > static_cast<size_t>(top_k) &&
      num_might_cse <= max_cse_prefix) {
    absl::c_sort(scored_candidates, [](const ScoredCandidate& a,
                                       const ScoredCandidate& b) {
      if (a.might_cse != b.might_cse) {
        return a.might_cse > b.might_cse;
      }
      if (a.symbolic_exec_time != b.symbolic_exec_time) {
        return a.symbolic_exec_time < b.symbolic_exec_time;
      }
      return a.original_index < b.original_index;
    });

    const bool is_inline_executor =
        executor == &tsl::InlineExecutor::Instance();
    const size_t inline_prefix_limit =
        is_inline_executor
            ? scored_candidates.size()
            : std::min(scored_candidates.size(),
                       num_might_cse +
                           std::max<size_t>(static_cast<size_t>(top_k) * 2,
                                            16));
    absl::InlinedVector<std::pair<absl::Duration, size_t>, 4> best_k;
    auto cannot_beat_best_k = [&](const ScoredCandidate& cand) {
      if (cand.might_cse || best_k.size() < static_cast<size_t>(top_k)) {
        return false;
      }
      const auto& [kth_time, kth_orig_idx] = best_k.back();
      return cand.symbolic_exec_time > kth_time ||
             (cand.symbolic_exec_time == kth_time &&
              cand.original_index > kth_orig_idx);
    };

    size_t idx = 0;
    for (; idx < inline_prefix_limit; ++idx) {
      const ScoredCandidate& cand = scored_candidates[idx];
      if (cannot_beat_best_k(cand)) {
        ABSL_ASSIGN_OR_RETURN(
            auto candidates,
            FilterAndSortCandidates(std::move(all_results), top_k,
                                    fusion_adaptor));
        return TopKTiledRunTimeDataOrError(std::move(candidates));
      }
      ABSL_ASSIGN_OR_RETURN(
          std::optional<TiledRunTimeData> result,
          EvaluateCandidateWithContext(fusion_adaptor, *base->tiling_space,
                                       cand.padded_tile_sizes,
                                       base->context.get(), device_info,
                                       shape_size, flops_fn));
      if (!result.has_value()) {
        continue;
      }
      const absl::Duration concrete_time = result->runtime_data.exec_time;
      all_results[cand.original_index] = std::move(result);
      if (!cand.might_cse && concrete_time != cand.symbolic_exec_time) {
        // Runtime safety self-check: fall back to evaluating all remaining
        // candidates so we never miss a faster tiling.
        ++idx;
        break;
      }
      best_k.emplace_back(concrete_time, cand.original_index);
      absl::c_sort(best_k);
      if (best_k.size() > static_cast<size_t>(top_k)) {
        best_k.resize(top_k);
      }
      if (idx + 1 < scored_candidates.size() &&
          cannot_beat_best_k(scored_candidates[idx + 1])) {
        ABSL_ASSIGN_OR_RETURN(
            auto candidates,
            FilterAndSortCandidates(std::move(all_results), top_k,
                                    fusion_adaptor));
        return TopKTiledRunTimeDataOrError(std::move(candidates));
      }
    }

    if (idx == scored_candidates.size()) {
      ABSL_ASSIGN_OR_RETURN(
          auto candidates,
          FilterAndSortCandidates(std::move(all_results), top_k,
                                  fusion_adaptor));
      return TopKTiledRunTimeDataOrError(std::move(candidates));
    }

    std::vector<ScoredCandidate> remaining;
    remaining.reserve(scored_candidates.size() - idx);
    for (; idx < scored_candidates.size(); ++idx) {
      remaining.push_back(std::move(scored_candidates[idx]));
    }
    return EvaluateRemainingCandidates(
        fusion_adaptor, std::move(base), std::move(remaining),
        std::move(all_results), top_k, executor, mlir_context_pool, device_info,
        shape_size, std::move(flops_fn));
  }

  return EvaluateRemainingCandidates(
      fusion_adaptor, std::move(base), std::move(scored_candidates),
      std::move(all_results), top_k, executor, mlir_context_pool, device_info,
      shape_size, std::move(flops_fn));
}

}  // namespace

int64_t GpuPerformanceModelWithIndexingAnalysis::FlopsPerElement(
    const HloInstruction* instr) const {
  // Instruction that are only used for indexing are not counted for FLOPs.
  switch (instr->opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kConstant:
    case HloOpcode::kCopy:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kGather:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kIota:
    case HloOpcode::kPad:
    case HloOpcode::kParameter:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
    case HloOpcode::kTuple:
      return 0;
    case HloOpcode::kConcatenate: {
      // Same as GpuHloCostAnalysis::HandleConcatenate.
      auto* concat = Cast<HloConcatenateInstruction>(instr);
      int64_t dim = concat->concatenate_dimension();
      const int64_t warp_size = WarpSize(*device_info_);
      if (dim > 0 &&
          concat->operand(0)->shape().dimensions()[dim] % warp_size != 0) {
        return 400;
      }
      return 6;
    }
    case HloOpcode::kScan: {
      int64_t flops_per_scan_computation = 0;
      for (const HloInstruction* scan_instr :
           instr->called_computations()[0]->instructions()) {
        flops_per_scan_computation += FlopsPerElement(scan_instr);
      }
      // A scan produces one element per combiner application.
      return flops_per_scan_computation;
    }
    default:
      break;
  };

  // Get the FLOPs per element for elementwise operations that only depend on
  // the element type.
  if (instr->IsElementwise()) {
    return cost_analysis_.GetFlopsPerElementwiseOpElement(
        instr->shape().element_type(), instr->opcode());
  }

  if (instr->opcode() == HloOpcode::kReduce) {
    int64_t flops_per_reduce_computation = 0;
    for (const HloInstruction* reducer_instr :
         instr->called_computations()[0]->instructions()) {
      flops_per_reduce_computation += FlopsPerElement(reducer_instr);
    }

    auto operand_shape = instr->operand(0)->shape();

    // Size of reduction dimensions padded to power of 2.
    int64_t padded_reduction_factor = 1;
    for (int64_t dim : instr->dimensions()) {
      padded_reduction_factor *=
          llvm::PowerOf2Ceil(operand_shape.dimensions(dim));
    }

    // The Cost Model assumes that the reduction computation is applied N-1
    // times to reduce N elements. This is not true, because emitters will
    // generate a loop with N iterations. Also note that this calculation now
    // differs from `GpuHloCostAnalysis` because it accounts for power-of-two
    // padding of the reduction dimensions.
    return (padded_reduction_factor - 1) * flops_per_reduce_computation;
  }

  // Encountered unexpected instruction, call into a local `GpuHloCostAnalysis`
  // so concurrent `PriorityFusion` threads do not race on `cost_analysis_`.
  GpuHloCostAnalysis cost_analysis(
      GpuHloCostAnalysis::Options{shape_size_,
                                  /*per_second_rates=*/{},
                                  /*min_latencies_seconds=*/{},
                                  /*count_multiple_input_accesses=*/true},
      *hlo_op_profile_, device_info_->threads_per_warp());
  CHECK_OK(cost_analysis.RevisitInstruction(instr));

  return cost_analysis.flop_count(*instr) /
         ShapeUtil::ElementsInRecursive(instr->shape());
}

absl::StatusOr<EstimateRunTimeData>
GpuPerformanceModelWithIndexingAnalysis::EstimateRunTimeForTiledHloComputation(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation,
    const BlockLevelParameters& block_level_parameters) {
  return EstimateRunTimeForTiledHloComputationImpl(
      fusion_adaptor, tiled_hlo_computation, block_level_parameters,
      *device_info_, shape_size_,
      [this](const HloInstruction* hlo) { return FlopsPerElement(hlo); });
}

absl::StatusOr<EstimateRunTimeData>
GpuPerformanceModelWithIndexingAnalysis::EstimateRunTimeForTiledFusion(
    const HloFusionAdaptor& fusion_adaptor,
    const BlockLevelParameters& block_level_parameters) {
  ABSL_ASSIGN_OR_RETURN(PooledOrFallbackMlirContext context,
                        BorrowMlirContextOr(mlir_context_pool_, mlir_context_));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> tiling_space,
                        TilingSpace::Create(fusion_adaptor, context.get()));

  ABSL_ASSIGN_OR_RETURN(
      llvm::SmallVector<int64_t> tile_sizes,
      GetTilingSpaceConcreteSizes(*tiling_space, block_level_parameters,
                                  enable_same_shape_multi_output_fusion_));
  // Assign padded tile size as that what is a Triton emitter requirement.
  ABSL_RETURN_IF_ERROR(
      tiling_space->AssignTileSizes(GetPaddedTileSizes(tile_sizes)));

  ABSL_ASSIGN_OR_RETURN(
      TiledHloComputation tiled_hlo_computation,
      TiledHloComputation::Tile(fusion_adaptor, std::move(tiling_space)));
  return EstimateRunTimeForTiledHloComputationImpl(
      fusion_adaptor, tiled_hlo_computation, block_level_parameters,
      *device_info_, shape_size_,
      [&](const HloInstruction* hlo) { return FlopsPerElement(hlo); });
}

absl::StatusOr<EstimateRunTimeData>
GpuPerformanceModelWithIndexingAnalysis::EstimateRunTimeForTriton(
    const HloInstruction* instr,
    const BlockLevelParameters* block_level_parameters) {
  const auto& fusion_analysis = fusion_analysis_cache_->Get(*instr);

  if (block_level_parameters != nullptr) {
    return EstimateRunTimeForTiledFusion(fusion_analysis.fusion(),
                                         *block_level_parameters);
  }

  auto launch_config = TritonFusion::GetLaunchConfig(&fusion_analysis);
  if (!launch_config.has_value()) {
    return absl::InvalidArgumentError(
        "Could not get launch config for Triton fusion.");
  }
  return EstimateRunTimeForTiledFusion(fusion_analysis.fusion(),
                                       launch_config->block_level_parameters);
}

/*static*/
int64_t GpuPerformanceModelWithIndexingAnalysis::EstimateNumWarps(
    const HloFusionAdaptor& fusion_adaptor,
    const TiledHloComputation& tiled_hlo_computation) {
  return EstimateNumWarpsImpl(fusion_adaptor, tiled_hlo_computation);
}

namespace internal {

absl::flat_hash_map<const HloInstruction*, int64_t> PrecomputeFlopsMap(
    const HloFusionAdaptor& fusion_adaptor,
    absl::FunctionRef<int64_t(const HloInstruction*)> flops_per_element_fn) {
  auto post_order = fusion_adaptor.MakeInstructionPostOrder();
  absl::flat_hash_map<const HloInstruction*, int64_t> flops_map;
  flops_map.reserve(post_order.size());
  for (const HloInstructionAdaptor& instruction_adaptor : post_order) {
    flops_map.emplace(&instruction_adaptor.instruction(),
                      flops_per_element_fn(&instruction_adaptor.instruction()));
  }
  return flops_map;
}

}  // namespace internal

tsl::Future<TopKTiledRunTimeDataOrError>
GpuPerformanceModelWithIndexingAnalysis::TryFindTopKBestTilingsForFusionAsync(
    const HloFusionAdaptor& fusion_adaptor, int top_k,
    tsl::Executor* executor) {
  XLA_SCOPED_LOGGING_TIMER(
      "GpuPerformanceModelWithIndexingAnalysis::"
      "TryFindTopKBestTilingsForFusionAsync");
  if (!fusion_adaptor.GetRoots().empty() &&
      fusion_adaptor.GetRoots()[0].instruction().parent() != nullptr) {
    const HloInstruction& root = fusion_adaptor.GetRoots()[0].instruction();
    VLOG(1) << "TryFindTopKBestTilingsForFusionAsync adaptor root "
            << root.ToString(HloPrintOptions::ShortParsable()) << " parent "
            << root.parent()->name();
  }

  if (executor == nullptr) {
    executor = &tsl::InlineExecutor::Instance();
  }

  auto flops_map = std::make_shared<
      const absl::flat_hash_map<const HloInstruction*, int64_t>>(
      internal::PrecomputeFlopsMap(
          fusion_adaptor,
          [this](const HloInstruction* hlo) { return FlopsPerElement(hlo); }));

  auto flops_fn = [flops_map](const HloInstruction* hlo) -> int64_t {
    if (hlo->opcode() == HloOpcode::kParameter ||
        hlo->opcode() == HloOpcode::kTuple ||
        hlo->opcode() == HloOpcode::kGetTupleElement) {
      return 0;
    }
    auto it = flops_map->find(hlo);
    CHECK(it != flops_map->end())
        << "Missing precomputed FLOPs for " << hlo->name();
    return it->second;
  };

  return TryFindTopKBestTilingsWithTilingSpace(
      fusion_adaptor, top_k, executor, flops_fn, mlir_context_,
      mlir_context_pool_, *device_info_, shape_size_);
}

tsl::Future<TiledRunTimeDataOrError>
GpuPerformanceModelWithIndexingAnalysis::TryFindBestTilingForFusionAsync(
    const HloFusionAdaptor& fusion_adaptor, tsl::Executor* executor) {
  if (executor == nullptr) {
    executor = &tsl::InlineExecutor::Instance();
  }
  return TryFindTopKBestTilingsForFusionAsync(fusion_adaptor, /*top_k=*/1,
                                              executor)
      .Map([&fusion_adaptor](const TopKTiledRunTimeDataOrError& top_k_result)
               -> TiledRunTimeDataOrError {
        if (std::holds_alternative<FusionDecision>(top_k_result)) {
          return std::get<FusionDecision>(top_k_result);
        }
        const auto& tilings =
            std::get<absl::InlinedVector<TiledRunTimeData, 4>>(top_k_result);
        if (tilings.empty()) {
          return FusionDecision::Forbid("No valid tilings found.");
        }
        VLOG(1) << "TryFindBestTilingForFusionAsync "
                << fusion_adaptor.GetRoots().front().instruction().ToString(
                       HloPrintOptions::ShortParsable())
                << " best output_tile_sizes ["
                << absl::StrJoin(
                       tilings.front()
                           .block_level_parameters.output_tile_sizes.front(),
                       ",")
                << "], exec_time " << tilings.front().runtime_data.exec_time;
        return tilings.front();
      });
}

}  // namespace gpu
}  // namespace xla

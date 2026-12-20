/*Copyright 2023 The OpenXLA Authors.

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
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "tsl/platform/fingerprint.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/core/launch_dimensions.pb.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.pb.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/status_macros.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/sorted_range.h"

namespace xla::gpu {
namespace {

// Collisions are expected. Perfoming atomic file write.
absl::Status SetFileContent(absl::string_view path, absl::string_view content) {
  tsl::Env* env = tsl::Env::Default();
  absl::InsecureBitGen gen;
  std::string tmppath =
      absl::StrCat(path, ".tmp.",
                   absl::uniform_int_distribution<int>(
                       0, std::numeric_limits<int>::max())(gen));
  if (!env->CreateUniqueFileName(&tmppath, "")) {
    return absl::InternalError(
        absl::StrCat("Unable to create tempfile name for :", path));
  }
  bool has_atomic_move;
  ABSL_RETURN_IF_ERROR(env->HasAtomicMove(tmppath, &has_atomic_move));
  if (!has_atomic_move) {
    return absl::InternalError(
        absl::StrCat("Atomic move is not supported for :", path));
  }

  std::unique_ptr<tsl::WritableFile> file;
  ABSL_RETURN_IF_ERROR(env->NewWritableFile(tmppath, &file));
  ABSL_RETURN_IF_ERROR(file->Append(content));
  ABSL_RETURN_IF_ERROR(file->Close());

  return env->RenameFile(tmppath, std::string(path));
}

struct StructuralHashResult {
  uint64_t hash = 0;
  bool can_memoize = true;
  bool has_frontend_attrs = false;
  bool has_sharding = false;
};

// Canonical DFS structural hash for a fusion HloComputation used as a bucket
// key before exact structural verification. Traverses from root_instruction in
// operand order so the hash is independent of `comp.instructions()` list order,
// and includes opcode-specific attributes (scalar constants, dimensions,
// slices, dot dims, frontend attributes) to avoid bucket collisions.
StructuralHashResult ComputeStructuralHash(const HloComputation& comp) {
  StructuralHashResult result;
  const HloInstruction* root = comp.root_instruction();
  size_t h = absl::HashOf(comp.instruction_count(), comp.num_parameters(),
                          root->opcode(), root->shape());
  for (int64_t p = 0; p < comp.num_parameters(); ++p) {
    h = absl::HashOf(h, comp.parameter_instruction(p)->shape());
  }

  thread_local absl::flat_hash_map<const HloInstruction*, uint32_t> visited_id;
  visited_id.clear();
  if (visited_id.bucket_count() < static_cast<size_t>(comp.instruction_count())) {
    visited_id.reserve(comp.instruction_count());
  }
  absl::InlinedVector<const HloInstruction*, 32> stack;
  visited_id.emplace(root, 0);
  stack.push_back(root);
  uint32_t next_id = 1;

  while (!stack.empty()) {
    const HloInstruction* instr = stack.back();
    stack.pop_back();

    const HloOpcode op = instr->opcode();
    h = absl::HashOf(h, op, instr->operand_count(), instr->shape(),
                     instr->has_sharding());
    if (instr->has_sharding()) {
      result.has_sharding = true;
    }
    if (instr->has_statistics()) {
      result.can_memoize = false;
    }

    switch (op) {
      case HloOpcode::kParameter:
        h = absl::HashOf(h, instr->parameter_number());
        break;
      case HloOpcode::kConstant: {
        const Literal& lit = instr->literal();
        if (lit.shape().IsArray() && lit.element_count() <= 4) {
          h = absl::HashOf(
              h, absl::string_view(
                     reinterpret_cast<const char*>(lit.untyped_data()),
                     lit.size_bytes()));
        }
        break;
      }
      case HloOpcode::kBroadcast:
      case HloOpcode::kTranspose:
      case HloOpcode::kReduce:
        h = absl::HashOf(h, instr->dimensions());
        break;
      case HloOpcode::kSlice:
        h = absl::HashOf(h, instr->slice_starts(), instr->slice_limits(),
                         instr->slice_strides());
        break;
      case HloOpcode::kCompare:
        h = absl::HashOf(h, instr->comparison_direction());
        break;
      case HloOpcode::kIota:
        h = absl::HashOf(h, Cast<HloIotaInstruction>(instr)->iota_dimension());
        break;
      case HloOpcode::kConcatenate:
        h = absl::HashOf(h, instr->concatenate_dimension());
        break;
      case HloOpcode::kGetTupleElement:
        h = absl::HashOf(h, instr->tuple_index());
        break;
      case HloOpcode::kDot: {
        const DotDimensionNumbers& ddn = instr->dot_dimension_numbers();
        h = absl::HashOf(h, ddn.lhs_contracting_dimensions().size(),
                         ddn.rhs_contracting_dimensions().size(),
                         ddn.lhs_batch_dimensions().size(),
                         ddn.rhs_batch_dimensions().size());
        for (int64_t d : ddn.lhs_contracting_dimensions()) {
          h = absl::HashOf(h, d);
        }
        for (int64_t d : ddn.rhs_contracting_dimensions()) {
          h = absl::HashOf(h, d);
        }
        for (int64_t d : ddn.lhs_batch_dimensions()) {
          h = absl::HashOf(h, d);
        }
        for (int64_t d : ddn.rhs_batch_dimensions()) {
          h = absl::HashOf(h, d);
        }
        break;
      }
      default:
        break;
    }

    if (instr->has_frontend_attributes()) {
      result.has_frontend_attrs = true;
      const auto& fa_map = instr->frontend_attributes().map();
      absl::InlinedVector<std::pair<absl::string_view, absl::string_view>, 4>
          sorted_attrs;
      sorted_attrs.reserve(fa_map.size());
      for (const auto& [k, v] : fa_map) {
        sorted_attrs.emplace_back(k, v);
      }
      std::sort(sorted_attrs.begin(), sorted_attrs.end());
      for (const auto& [k, v] : sorted_attrs) {
        h = absl::HashOf(h, k, v);
      }
    }

    if (!instr->called_computations().empty()) {
      h = absl::HashOf(h, instr->called_computations().size());
      for (const HloComputation* callee : instr->called_computations()) {
        h = absl::HashOf(h, callee->instruction_count(),
                         callee->root_instruction()->opcode(),
                         callee->root_instruction()->shape());
        for (const HloInstruction* sub : callee->instructions()) {
          if (sub->has_frontend_attributes() || sub->has_sharding() ||
              sub->has_statistics()) {
            result.can_memoize = false;
            break;
          }
        }
      }
    }

    for (const HloInstruction* operand : instr->operands()) {
      auto [it, inserted] = visited_id.try_emplace(operand, next_id);
      if (inserted) {
        ++next_id;
        stack.push_back(operand);
      }
      h = absl::HashOf(h, it->second);
    }
  }

  if (visited_id.size() != static_cast<size_t>(comp.instruction_count())) {
    result.can_memoize = false;
  }
  result.hash = static_cast<uint64_t>(h);
  return result;
}

bool FrontendAttributesEqual(const HloInstruction& a, const HloInstruction& b) {
  if (a.has_frontend_attributes() != b.has_frontend_attributes()) {
    return false;
  }
  if (!a.has_frontend_attributes()) {
    return true;
  }
  const auto& map_a = a.frontend_attributes().map();
  const auto& map_b = b.frontend_attributes().map();
  if (map_a.size() != map_b.size()) {
    return false;
  }
  for (const auto& [k, v] : map_a) {
    auto it = map_b.find(k);
    if (it == map_b.end() || it->second != v) {
      return false;
    }
  }
  return true;
}

// Checks whether two computations are guaranteed to produce identical
// HloPrintOptions::Fingerprint() text without stringifying them.
bool ComputationsMatchForKernelFingerprint(const HloComputation& a,
                                           const HloComputation& b,
                                           bool a_has_frontend_attrs,
                                           bool b_has_frontend_attrs,
                                           bool a_has_sharding,
                                           bool b_has_sharding) {
  if (&a == &b) {
    return true;
  }
  if (a_has_frontend_attrs != b_has_frontend_attrs ||
      a_has_sharding != b_has_sharding) {
    return false;
  }
  if (a.instruction_count() != b.instruction_count() ||
      a.num_parameters() != b.num_parameters()) {
    return false;
  }
  for (int64_t p = 0; p < a.num_parameters(); ++p) {
    if (a.parameter_instruction(p)->shape() !=
        b.parameter_instruction(p)->shape()) {
      return false;
    }
  }
  if (!a.Equal(b, /*is_layout_sensitive=*/true)) {
    return false;
  }
  if (!a_has_frontend_attrs && !a_has_sharding) {
    return true;
  }
  thread_local absl::flat_hash_set<
      std::pair<const HloInstruction*, const HloInstruction*>>
      visited;
  visited.clear();
  if (visited.bucket_count() < static_cast<size_t>(a.instruction_count())) {
    visited.reserve(a.instruction_count());
  }
  absl::InlinedVector<std::pair<const HloInstruction*, const HloInstruction*>,
                      32>
      worklist;
  worklist.emplace_back(a.root_instruction(), b.root_instruction());
  while (!worklist.empty()) {
    const auto [inst1, inst2] = worklist.back();
    worklist.pop_back();
    if (!visited.insert({inst1, inst2}).second) {
      continue;
    }
    if (a_has_sharding && inst1->has_sharding() != inst2->has_sharding()) {
      return false;
    }
    if (a_has_frontend_attrs && !FrontendAttributesEqual(*inst1, *inst2)) {
      return false;
    }
    for (int64_t i = 0; i < inst1->operand_count(); ++i) {
      worklist.emplace_back(inst1->operand(i), inst2->operand(i));
    }
  }
  return true;
}

bool HasPromotableAlignment(const emitters::KernelArguments& kernel_arguments) {
  for (const emitters::KernelArgument& arg : kernel_arguments.args()) {
    if (arg.alignment() > 0 && arg.alignment() < 256) {
      return true;
    }
  }
  return false;
}

bool CanBenefitFromAlignmentPromotion(
    const emitters::KernelArguments& kernel_arguments) {
  for (const emitters::KernelArgument& arg : kernel_arguments.args()) {
    if (arg.alignment() > 16) {
      return true;
    }
  }
  return false;
}

absl::InlinedVector<int64_t, 8> ExtractAlignments(
    const emitters::KernelArguments& kernel_arguments) {
  absl::InlinedVector<int64_t, 8> alignments;
  alignments.reserve(kernel_arguments.args().size());
  for (const emitters::KernelArgument& arg : kernel_arguments.args()) {
    alignments.push_back(arg.alignment());
  }
  return alignments;
}

// Returns true iff a kernel compiled with `cand_aligns` can be soundly invoked
// with `req_args` (each required alignment equals or is a positive multiple of
// the candidate's compiled alignment; never weakens alignment guarantees).
bool IsAlignmentCompatible(absl::Span<const int64_t> cand_aligns,
                           absl::Span<const emitters::KernelArgument> req_args,
                           int* promotions_out) {
  if (cand_aligns.size() != req_args.size()) {
    return false;
  }
  int promotions = 0;
  for (size_t k = 0; k < req_args.size(); ++k) {
    const int64_t cand_align = cand_aligns[k];
    const int64_t req_align = req_args[k].alignment();
    if (cand_align == req_align) {
      continue;
    }
    if (cand_align > 0 && req_align >= cand_align &&
        (req_align % cand_align) == 0) {
      ++promotions;
      continue;
    }
    return false;
  }
  *promotions_out = promotions;
  return true;
}

// Builds a canonical fingerprint by replacing "(<exact_arg_fp>)" with an
// alignment-normalized argument list where positive alignments are replaced
// with "*", while preserving slice_index, aliased, written, invariant, and
// zero alignments verbatim.
std::optional<std::string> MakeCanonicalAlignmentFingerprint(
    absl::string_view fingerprint,
    const emitters::KernelArguments& kernel_arguments) {
  if (kernel_arguments.args().empty()) {
    return std::nullopt;
  }
  const std::string exact_arg_fp =
      emitters::GetArgumentFingerprint(kernel_arguments.args());
  const std::string needle = absl::StrCat("(", exact_arg_fp, ")");
  const size_t pos = fingerprint.find(needle);
  if (pos == absl::string_view::npos) {
    return std::nullopt;
  }

  std::string normalized;
  normalized.reserve(exact_arg_fp.size() + 2);
  normalized.push_back('(');
  bool first = true;
  for (const emitters::KernelArgument& arg : kernel_arguments.args()) {
    if (!first) {
      normalized.push_back(',');
    }
    first = false;
    if (arg.slice_index().has_value()) {
      absl::StrAppend(&normalized, *arg.slice_index());
    } else {
      normalized.push_back('u');
    }
    normalized.push_back('x');
    if (arg.alignment() > 0) {
      normalized.push_back('*');
    } else {
      normalized.push_back('0');
    }
    if (arg.aliased()) {
      normalized.push_back('a');
    }
    if (arg.written()) {
      normalized.push_back('w');
    }
    if (!arg.invariant()) {
      normalized.push_back('m');
    }
  }
  normalized.push_back(')');

  std::string canonical;
  canonical.reserve(fingerprint.size() - needle.size() + normalized.size());
  canonical.append(fingerprint.data(), pos);
  canonical.append(normalized);
  canonical.append(fingerprint.data() + pos + needle.size(),
                   fingerprint.size() - pos - needle.size());
  return canonical;
}

tsl::Future<KernelReuseCache::Kernel> WrapEntryFuture(
    tsl::Future<KernelReuseCache::Entry> future,
    emitters::KernelArguments kernel_arguments) {
  return std::move(future).Map(
      [kernel_arguments = std::move(kernel_arguments)](
          const KernelReuseCache::Entry& entry) mutable {
        return KernelReuseCache::Kernel{
            GpuKernelSpec{
                entry.kernel_name,
                entry.launch_dimensions,
                std::move(kernel_arguments),
                entry.shmem_bytes,
                entry.use_pdl,
                entry.tma_metadata,
            },
            entry.binary,
        };
      });
}

// Bounds how many front-end emission tasks (MLIR/Triton source generation) sit
// in a ThreadPool's FIFO queue at once. Without this gate, submitting 300+
// front-end tasks in a burst fills the pool queue ahead of the back-end
// CompileToTargetBinary tasks they produce, delaying the heaviest kernels by
// hundreds of milliseconds behind hundreds of small front-end tasks.
class FrontendScheduleGate {
 public:
  static FrontendScheduleGate& Instance() {
    static auto* gate = new FrontendScheduleGate();
    return *gate;
  }

  void Enqueue(tsl::thread::ThreadPool* pool,
               std::shared_ptr<absl::AnyInvocable<void()>> fn) {
    const int limit = std::max(1, pool->NumThreads() / 2);
    {
      absl::MutexLock lock(mu_);
      PoolState& state = pools_[pool];
      if (state.active >= limit) {
        state.pending.push_back(std::move(fn));
        return;
      }
      ++state.active;
    }
    Dispatch(pool, std::move(fn));
  }

 private:
  struct PoolState {
    int active = 0;
    std::deque<std::shared_ptr<absl::AnyInvocable<void()>>> pending;
  };

  void Dispatch(tsl::thread::ThreadPool* pool,
                std::shared_ptr<absl::AnyInvocable<void()>> fn) {
    pool->Schedule([this, pool, fn = std::move(fn)]() mutable {
      (*fn)();
      fn.reset();
      std::shared_ptr<absl::AnyInvocable<void()>> next;
      {
        absl::MutexLock lock(mu_);
        auto it = pools_.find(pool);
        if (it != pools_.end()) {
          if (!it->second.pending.empty()) {
            next = std::move(it->second.pending.front());
            it->second.pending.pop_front();
          } else if (--it->second.active <= 0) {
            pools_.erase(it);
          }
        }
      }
      if (next != nullptr) {
        // Post `next` to the back of `pool` so the CompileToTargetBinary task
        // just enqueued by `(*fn)()` runs ahead of subsequent front-end tasks.
        Dispatch(pool, std::move(next));
      }
    });
  }

  absl::Mutex mu_;
  absl::flat_hash_map<tsl::thread::ThreadPool*, PoolState> pools_
      ABSL_GUARDED_BY(mu_);
};

}  // namespace

constexpr int kCacheCompatibilityVersion = 4;

std::optional<KernelReuseCache::Entry> InMemoryKernelCache::Lookup(
    absl::string_view target_key, absl::string_view fingerprint,
    const emitters::KernelArguments& kernel_arguments) {
  const tsl::Fprint128 target_fp = tsl::Fingerprint128(target_key);
  const tsl::Fprint128 fp_hash = tsl::Fingerprint128(fingerprint);
  const HashKey exact_key{target_fp.low64, target_fp.high64, fp_hash.low64,
                          fp_hash.high64};

  {
    absl::MutexLock lock(mu_);
    if (auto it = entries_.find(exact_key); it != entries_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second->lru_it);
      return it->second->entry;
    }
  }

  if (!CanBenefitFromAlignmentPromotion(kernel_arguments)) {
    return std::nullopt;
  }

  std::optional<std::string> canonical_fp =
      MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
  if (!canonical_fp.has_value()) {
    return std::nullopt;
  }
  const tsl::Fprint128 canonical_hash = tsl::Fingerprint128(*canonical_fp);
  const HashKey canonical_key{target_fp.low64, target_fp.high64,
                              canonical_hash.low64, canonical_hash.high64};

  absl::MutexLock lock(mu_);
  auto idx_it = alignment_index_.find(canonical_key);
  if (idx_it == alignment_index_.end()) {
    return std::nullopt;
  }

  const auto& req_args = kernel_arguments.args();
  CacheNode* best_node = nullptr;
  int best_promotions = std::numeric_limits<int>::max();
  for (CacheNode* cand : idx_it->second) {
    int promotions = 0;
    if (IsAlignmentCompatible(cand->arg_alignments, req_args, &promotions) &&
        promotions < best_promotions) {
      best_promotions = promotions;
      best_node = cand;
    }
  }

  if (best_node == nullptr) {
    return std::nullopt;
  }
  lru_.splice(lru_.begin(), lru_, best_node->lru_it);
  return best_node->entry;
}

std::optional<tsl::Future<KernelReuseCache::Entry>>
InMemoryKernelCache::LookupFuture(
    absl::string_view target_key, absl::string_view fingerprint,
    const emitters::KernelArguments& kernel_arguments) {
  const tsl::Fprint128 target_fp = tsl::Fingerprint128(target_key);
  const tsl::Fprint128 fp_hash = tsl::Fingerprint128(fingerprint);
  const HashKey exact_key{target_fp.low64, target_fp.high64, fp_hash.low64,
                          fp_hash.high64};

  {
    absl::MutexLock lock(mu_);
    if (auto it = entries_.find(exact_key); it != entries_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second->lru_it);
      return tsl::Future<KernelReuseCache::Entry>(it->second->entry);
    }
    if (auto it = in_flight_.find(exact_key); it != in_flight_.end()) {
      return it->second->future;
    }
  }

  if (!CanBenefitFromAlignmentPromotion(kernel_arguments)) {
    return std::nullopt;
  }
  std::optional<std::string> canonical_fp =
      MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
  if (!canonical_fp.has_value()) {
    return std::nullopt;
  }
  const tsl::Fprint128 canonical_hash = tsl::Fingerprint128(*canonical_fp);
  const HashKey canonical_key{target_fp.low64, target_fp.high64,
                              canonical_hash.low64, canonical_hash.high64};

  absl::MutexLock lock(mu_);
  const auto& req_args = kernel_arguments.args();
  if (auto idx_it = alignment_index_.find(canonical_key);
      idx_it != alignment_index_.end()) {
    CacheNode* best_node = nullptr;
    int best_promotions = std::numeric_limits<int>::max();
    for (CacheNode* cand : idx_it->second) {
      int promotions = 0;
      if (IsAlignmentCompatible(cand->arg_alignments, req_args, &promotions) &&
          promotions < best_promotions) {
        best_promotions = promotions;
        best_node = cand;
      }
    }
    if (best_node != nullptr) {
      lru_.splice(lru_.begin(), lru_, best_node->lru_it);
      return tsl::Future<KernelReuseCache::Entry>(best_node->entry);
    }
  }
  if (auto idx_it = in_flight_alignment_index_.find(canonical_key);
      idx_it != in_flight_alignment_index_.end()) {
    InFlightNode* best_node = nullptr;
    int best_promotions = std::numeric_limits<int>::max();
    for (InFlightNode* cand : idx_it->second) {
      int promotions = 0;
      if (IsAlignmentCompatible(cand->arg_alignments, req_args, &promotions) &&
          promotions < best_promotions) {
        best_promotions = promotions;
        best_node = cand;
      }
    }
    if (best_node != nullptr) {
      return best_node->future;
    }
  }
  return std::nullopt;
}

InMemoryKernelCache::ReserveResult
InMemoryKernelCache::LookupOrRegisterInFlight(
    absl::string_view target_key, absl::string_view fingerprint,
    const emitters::KernelArguments& kernel_arguments,
    tsl::Future<KernelReuseCache::Entry> future) {
  const tsl::Fprint128 target_fp = tsl::Fingerprint128(target_key);
  const tsl::Fprint128 fp_hash = tsl::Fingerprint128(fingerprint);
  const HashKey exact_key{target_fp.low64, target_fp.high64, fp_hash.low64,
                          fp_hash.high64};

  // Fast path: probe exact key before computing canonical alignment string.
  {
    absl::MutexLock lock(mu_);
    if (auto it = entries_.find(exact_key); it != entries_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second->lru_it);
      return ReserveResult{
          tsl::Future<KernelReuseCache::Entry>(it->second->entry), 0};
    }
    if (auto it = in_flight_.find(exact_key); it != in_flight_.end()) {
      return ReserveResult{it->second->future, 0};
    }
  }

  const bool can_lookup_promo =
      CanBenefitFromAlignmentPromotion(kernel_arguments);
  const bool is_promotable = HasPromotableAlignment(kernel_arguments);
  std::optional<HashKey> canonical_key;
  if (can_lookup_promo || is_promotable) {
    if (std::optional<std::string> canonical_fp =
            MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
        canonical_fp.has_value()) {
      const tsl::Fprint128 canonical_hash = tsl::Fingerprint128(*canonical_fp);
      canonical_key = HashKey{target_fp.low64, target_fp.high64,
                              canonical_hash.low64, canonical_hash.high64};
    }
  }

  absl::MutexLock lock(mu_);
  if (auto it = entries_.find(exact_key); it != entries_.end()) {
    lru_.splice(lru_.begin(), lru_, it->second->lru_it);
    return ReserveResult{
        tsl::Future<KernelReuseCache::Entry>(it->second->entry), 0};
  }
  if (auto it = in_flight_.find(exact_key); it != in_flight_.end()) {
    return ReserveResult{it->second->future, 0};
  }

  if (can_lookup_promo && canonical_key.has_value()) {
    const auto& req_args = kernel_arguments.args();
    if (auto idx_it = alignment_index_.find(*canonical_key);
        idx_it != alignment_index_.end()) {
      CacheNode* best_node = nullptr;
      int best_promotions = std::numeric_limits<int>::max();
      for (CacheNode* cand : idx_it->second) {
        int promotions = 0;
        if (IsAlignmentCompatible(cand->arg_alignments, req_args,
                                  &promotions) &&
            promotions < best_promotions) {
          best_promotions = promotions;
          best_node = cand;
        }
      }
      if (best_node != nullptr) {
        lru_.splice(lru_.begin(), lru_, best_node->lru_it);
        return ReserveResult{
            tsl::Future<KernelReuseCache::Entry>(best_node->entry), 0};
      }
    }
    if (auto idx_it = in_flight_alignment_index_.find(*canonical_key);
        idx_it != in_flight_alignment_index_.end()) {
      InFlightNode* best_node = nullptr;
      int best_promotions = std::numeric_limits<int>::max();
      for (InFlightNode* cand : idx_it->second) {
        int promotions = 0;
        if (IsAlignmentCompatible(cand->arg_alignments, req_args,
                                  &promotions) &&
            promotions < best_promotions) {
          best_promotions = promotions;
          best_node = cand;
        }
      }
      if (best_node != nullptr) {
        return ReserveResult{best_node->future, 0};
      }
    }
  }

  auto node = std::make_unique<InFlightNode>();
  node->id = next_reservation_id_++;
  node->exact_key = exact_key;
  if (is_promotable && canonical_key.has_value()) {
    node->canonical_key = canonical_key;
    node->arg_alignments = ExtractAlignments(kernel_arguments);
  }
  node->future = std::move(future);
  const uint64_t reservation_id = node->id;
  InFlightNode* raw_node = node.get();
  in_flight_.emplace(exact_key, std::move(node));
  if (raw_node->canonical_key.has_value()) {
    in_flight_alignment_index_[*raw_node->canonical_key].push_back(raw_node);
  }
  return ReserveResult{std::nullopt, reservation_id};
}

void InMemoryKernelCache::CompleteInFlight(
    uint64_t reservation_id, absl::string_view target_key,
    absl::string_view fingerprint,
    const emitters::KernelArguments& kernel_arguments,
    const absl::StatusOr<KernelReuseCache::Entry>& result) {
  const tsl::Fprint128 target_fp = tsl::Fingerprint128(target_key);
  const tsl::Fprint128 fp_hash = tsl::Fingerprint128(fingerprint);
  const HashKey exact_key{target_fp.low64, target_fp.high64, fp_hash.low64,
                          fp_hash.high64};

  std::optional<HashKey> canonical_key;
  absl::InlinedVector<int64_t, 8> arg_alignments;
  if (result.ok() && HasPromotableAlignment(kernel_arguments)) {
    if (std::optional<std::string> canonical_fp =
            MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
        canonical_fp.has_value()) {
      const tsl::Fprint128 canonical_hash = tsl::Fingerprint128(*canonical_fp);
      canonical_key = HashKey{target_fp.low64, target_fp.high64,
                              canonical_hash.low64, canonical_hash.high64};
      arg_alignments = ExtractAlignments(kernel_arguments);
    }
  }

  absl::MutexLock lock(mu_);
  if (auto it = in_flight_.find(exact_key);
      it != in_flight_.end() && it->second->id == reservation_id) {
    InFlightNode* raw_node = it->second.get();
    if (raw_node->canonical_key.has_value()) {
      if (auto idx_it =
              in_flight_alignment_index_.find(*raw_node->canonical_key);
          idx_it != in_flight_alignment_index_.end()) {
        auto& bucket = idx_it->second;
        bucket.erase(std::remove(bucket.begin(), bucket.end(), raw_node),
                     bucket.end());
        if (bucket.empty()) {
          in_flight_alignment_index_.erase(idx_it);
        }
      }
    }
    in_flight_.erase(it);
  }

  if (result.ok()) {
    InsertLocked(exact_key, canonical_key, std::move(arg_alignments), *result);
  }
}

void InMemoryKernelCache::InsertLocked(
    const HashKey& exact_key, std::optional<HashKey> canonical_key,
    absl::InlinedVector<int64_t, 8> arg_alignments,
    const KernelReuseCache::Entry& entry) {
  if (entry.binary == nullptr || entry.binary->empty()) {
    return;
  }
  const size_t entry_bytes =
      entry.binary->size() + entry.kernel_name.size() + 256;
  if (entry_bytes > max_bytes_) {
    return;
  }

  if (auto it = entries_.find(exact_key); it != entries_.end()) {
    lru_.splice(lru_.begin(), lru_, it->second->lru_it);
    return;
  }

  while (current_bytes_ + entry_bytes > max_bytes_ && !lru_.empty()) {
    const HashKey victim_key = lru_.back();
    lru_.pop_back();
    auto victim_it = entries_.find(victim_key);
    if (victim_it == entries_.end()) {
      continue;
    }
    CacheNode* victim = victim_it->second.get();
    if (victim->canonical_key.has_value()) {
      if (auto idx_it = alignment_index_.find(*victim->canonical_key);
          idx_it != alignment_index_.end()) {
        auto& bucket = idx_it->second;
        bucket.erase(std::remove(bucket.begin(), bucket.end(), victim),
                     bucket.end());
        if (bucket.empty()) {
          alignment_index_.erase(idx_it);
        }
      }
    }
    current_bytes_ -= victim->bytes;
    entries_.erase(victim_it);
  }

  auto node = std::make_unique<CacheNode>();
  node->exact_key = exact_key;
  node->canonical_key = canonical_key;
  node->arg_alignments = std::move(arg_alignments);
  node->entry = entry;
  node->bytes = entry_bytes;
  lru_.push_front(exact_key);
  node->lru_it = lru_.begin();
  CacheNode* raw_node = node.get();
  entries_.emplace(exact_key, std::move(node));
  if (canonical_key.has_value()) {
    alignment_index_[*canonical_key].push_back(raw_node);
  }
  current_bytes_ += entry_bytes;
}

void InMemoryKernelCache::Insert(
    absl::string_view target_key, absl::string_view fingerprint,
    const emitters::KernelArguments& kernel_arguments,
    const KernelReuseCache::Entry& entry) {
  if (entry.binary == nullptr || entry.binary->empty()) {
    return;
  }
  const size_t entry_bytes =
      entry.binary->size() + entry.kernel_name.size() + 256;
  if (entry_bytes > max_bytes_) {
    return;
  }

  const tsl::Fprint128 target_fp = tsl::Fingerprint128(target_key);
  const tsl::Fprint128 fp_hash = tsl::Fingerprint128(fingerprint);
  const HashKey exact_key{target_fp.low64, target_fp.high64, fp_hash.low64,
                          fp_hash.high64};

  std::optional<HashKey> canonical_key;
  absl::InlinedVector<int64_t, 8> arg_alignments;
  if (HasPromotableAlignment(kernel_arguments)) {
    if (std::optional<std::string> canonical_fp =
            MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
        canonical_fp.has_value()) {
      const tsl::Fprint128 canonical_hash = tsl::Fingerprint128(*canonical_fp);
      canonical_key = HashKey{target_fp.low64, target_fp.high64,
                              canonical_hash.low64, canonical_hash.high64};
      arg_alignments = ExtractAlignments(kernel_arguments);
    }
  }

  absl::MutexLock lock(mu_);
  InsertLocked(exact_key, canonical_key, std::move(arg_alignments), entry);
}

void InMemoryKernelCache::Clear() {
  absl::MutexLock lock(mu_);
  entries_.clear();
  alignment_index_.clear();
  in_flight_.clear();
  in_flight_alignment_index_.clear();
  lru_.clear();
  current_bytes_ = 0;
}

void KernelReuseCache::Schedule(absl::AnyInvocable<void()> fn) const {
  tsl::thread::ThreadPool* pool = nullptr;
  {
    absl::ReaderMutexLock lock(m_);
    pool = thread_pool_;
  }
  if (pool != nullptr) {
    auto shared_fn =
        std::make_shared<absl::AnyInvocable<void()>>(std::move(fn));
    FrontendScheduleGate::Instance().Enqueue(pool, std::move(shared_fn));
  } else {
    fn();
  }
}

void KernelReuseCache::ParallelFor(
    int64_t total, int64_t min_chunk_size,
    absl::FunctionRef<void(int64_t start, int64_t end)> fn) const {
  if (total <= 0) {
    return;
  }
  tsl::thread::ThreadPool* pool = nullptr;
  {
    absl::MutexLock lock(m_);
    pool = thread_pool_;
  }
  const int64_t eff_min = std::max<int64_t>(1, min_chunk_size);
  if (pool == nullptr || pool->NumThreads() <= 1 || total <= eff_min) {
    fn(0, total);
    return;
  }
  const int64_t max_chunks =
      std::max<int64_t>(1, static_cast<int64_t>(pool->NumThreads()) * 2);
  const int64_t num_chunks =
      std::min<int64_t>(max_chunks, (total + eff_min - 1) / eff_min);
  if (num_chunks <= 1) {
    fn(0, total);
    return;
  }
  const int64_t chunk_size = (total + num_chunks - 1) / num_chunks;
  absl::InlinedVector<std::pair<int64_t, int64_t>, 64> ranges;
  ranges.reserve(num_chunks);
  for (int64_t start = 0; start < total; start += chunk_size) {
    ranges.emplace_back(start, std::min(total, start + chunk_size));
  }
  const int64_t scheduled = static_cast<int64_t>(ranges.size()) - 1;
  if (scheduled <= 0) {
    fn(0, total);
    return;
  }
  absl::BlockingCounter counter(scheduled);
  for (int64_t c = 0; c < scheduled; ++c) {
    const int64_t s = ranges[c].first;
    const int64_t e = ranges[c].second;
    pool->Schedule([&fn, &counter, s, e]() {
      fn(s, e);
      counter.DecrementCount();
    });
  }
  fn(ranges.back().first, ranges.back().second);
  counter.Wait();
}

void KernelReuseCache::WaitForPending() const {
  std::vector<tsl::Future<Entry>> pending;
  {
    absl::MutexLock lock(m_);
    pending.reserve(cache_.size());
    for (const auto& [_, cache_entry] : cache_) {
      pending.push_back(cache_entry.future);
    }
  }
  for (const tsl::Future<Entry>& future : pending) {
    (void)future.Await();
  }
}

uint32_t KernelReuseCache::InternBodyLocked(std::string body_fp) {
  if (auto it = body_to_id_.find(body_fp); it != body_to_id_.end()) {
    return it->second;
  }
  const uint32_t id = static_cast<uint32_t>(body_pool_.size());
  body_pool_.push_back(std::move(body_fp));
  body_to_id_.emplace(body_pool_.back(), id);
  return id;
}

uint32_t KernelReuseCache::GetOrComputeBodyId(
    const HloComputation* fused_computation) {
  {
    absl::ReaderMutexLock lock(m_);
    if (auto it = comp_body_cache_.find(fused_computation);
        it != comp_body_cache_.end()) {
      return it->second;
    }
  }

  const StructuralHashResult sh = ComputeStructuralHash(*fused_computation);

  absl::string_view dedup_name;
  if (sh.can_memoize) {
    if (const HloInstruction* fusion_instr =
            fused_computation->FusionInstruction();
        fusion_instr != nullptr &&
        !fusion_instr->metadata().deduplicated_name().empty()) {
      dedup_name = fusion_instr->metadata().deduplicated_name();
    }

    // Copy candidate descriptors under a brief shared lock, then run
    // structural equality checks lock-free so concurrent threads don't
    // serialize on m_.
    std::optional<MemoizedBody> dedup_cand;
    absl::InlinedVector<MemoizedBody, 4> struct_cands;
    {
      absl::ReaderMutexLock lock(m_);
      if (!dedup_name.empty()) {
        if (auto it = dedup_body_cache_.find(dedup_name);
            it != dedup_body_cache_.end()) {
          dedup_cand = it->second;
        }
      }
      if (auto it = structural_body_cache_.find(sh.hash);
          it != structural_body_cache_.end()) {
        struct_cands.assign(it->second.begin(), it->second.end());
      }
    }

    std::optional<uint32_t> matched_body_id;
    if (dedup_cand.has_value() &&
        ComputationsMatchForKernelFingerprint(
            *dedup_cand->computation, *fused_computation,
            dedup_cand->has_frontend_attrs, sh.has_frontend_attrs,
            dedup_cand->has_sharding, sh.has_sharding)) {
      matched_body_id = dedup_cand->body_id;
    } else {
      for (const MemoizedBody& candidate : struct_cands) {
        if (dedup_cand.has_value() &&
            candidate.computation == dedup_cand->computation) {
          continue;
        }
        if (ComputationsMatchForKernelFingerprint(
                *candidate.computation, *fused_computation,
                candidate.has_frontend_attrs, sh.has_frontend_attrs,
                candidate.has_sharding, sh.has_sharding)) {
          matched_body_id = candidate.body_id;
          break;
        }
      }
    }

    if (matched_body_id.has_value()) {
      absl::MutexLock lock(m_);
      comp_body_cache_.try_emplace(fused_computation, *matched_body_id);
      return *matched_body_id;
    }
  }

  auto print_options = HloPrintOptions::Fingerprint()
                           .set_print_only_essential_constants(false)
                           .set_print_operand_shape(false)
                           .set_print_original_value(false);
  std::string body_fp = fused_computation->ToString(print_options);

  absl::MutexLock lock(m_);
  const uint32_t body_id = InternBodyLocked(std::move(body_fp));
  comp_body_cache_.try_emplace(fused_computation, body_id);
  if (sh.can_memoize) {
    const MemoizedBody memo{fused_computation, body_id, sh.has_frontend_attrs,
                            sh.has_sharding};
    if (!dedup_name.empty()) {
      dedup_body_cache_.try_emplace(std::string(dedup_name), memo);
    }
    auto& bucket = structural_body_cache_[sh.hash];
    const bool already_present = std::any_of(
        bucket.begin(), bucket.end(),
        [&](const MemoizedBody& m) { return m.body_id == body_id; });
    if (!already_present && bucket.size() < 32) {
      bucket.push_back(memo);
    }
  }
  return body_id;
}

std::string KernelReuseCache::GetComputationFingerprint(
    const HloComputation* fused_computation,
    absl::Span<const emitters::KernelArgument> kernel_arguments,
    absl::string_view discriminator) {
  std::string arg_fp = emitters::GetArgumentFingerprint(kernel_arguments);
  const uint32_t body_id = GetOrComputeBodyId(fused_computation);
  absl::MutexLock lock(m_);
  return absl::StrCat(discriminator, "(", arg_fp, ")", body_pool_[body_id]);
}

absl::Status KernelReuseCache::Load(const CompilationCacheProto& proto) {
  if (proto.compatibility_version() != kCacheCompatibilityVersion) {
    LOG(WARNING) << "Provided CompilationCacheProto contains no longer "
                    "compatible data and needs to be regenerated.";
    return absl::OkStatus();
  }
  absl::MutexLock lock(m_);
  for (const auto& [name, entry] : tsl::KeySortedRange(proto.entries())) {
    ABSL_ASSIGN_OR_RETURN(
        LaunchDimensions launch_dimensions,
        LaunchDimensions::FromProto(entry.launch_dimensions()));
    std::shared_ptr<const std::vector<uint8_t>> binary =
        std::make_shared<const std::vector<uint8_t>>(
            entry.binary().data(),
            entry.binary().data() + entry.binary().size());
    TF_RET_CHECK(
        cache_
            .insert({entry.fingerprint(),
                     CacheEntry{tsl::Future<Entry>(
                                    Entry{name, launch_dimensions,
                                          entry.shmem_bytes(),
                                          std::move(binary)}),
                                /*hit=*/false, next_entry_id_++}})
            .second);
  }

  return absl::OkStatus();
}

CompilationCacheProto KernelReuseCache::Export() const {
  std::vector<std::pair<std::string, tsl::Future<Entry>>> entries_to_export;
  {
    absl::MutexLock lock(m_);
    for (const auto& [fingerprint, cache_entry] : tsl::KeySortedRange(cache_)) {
      if (!cache_entry.hit) {
        continue;
      }
      entries_to_export.emplace_back(fingerprint, cache_entry.future);
    }
  }

  CompilationCacheProto proto;
  proto.set_compatibility_version(kCacheCompatibilityVersion);
  for (const auto& [fingerprint, future] : entries_to_export) {
    const absl::StatusOr<Entry>& cache_entry = future.Await();
    if (!cache_entry.ok()) {
      // If a generator failed, the Future will hold an error.
      // We skip exporting these failed entries. Consumers of GetWithStatus
      // are responsible for handling potential errors from the Future.
      continue;
    }
    auto [it, inserted] = proto.mutable_entries()->emplace(
        cache_entry->kernel_name, CompilationCacheEntryProto{});
    CHECK(inserted) << cache_entry->kernel_name;
    CompilationCacheEntryProto& proto_entry = it->second;
    proto_entry.set_fingerprint(fingerprint);
    *proto_entry.mutable_launch_dimensions() =
        cache_entry->launch_dimensions.ToProto();
    proto_entry.set_shmem_bytes(cache_entry->shmem_bytes);
    if (cache_entry->binary != nullptr) {
      proto_entry.set_binary(absl::string_view(
          reinterpret_cast<const char*>(cache_entry->binary->data()),
          cache_entry->binary->size()));
    }
  }
  return proto;
}

absl::Status UpdateDiskKernelCache(absl::string_view path, const bool do_append,
                                   const CompilationCacheProto& current_cache) {
  CompilationCacheProto disk_cache;
  if (do_append) {
    ABSL_RETURN_IF_ERROR(tsl::ReadBinaryProto(tsl::Env::Default(),
                                              std::string(path), &disk_cache));
    if (disk_cache.compatibility_version() != kCacheCompatibilityVersion) {
      LOG(WARNING) << "Provided CompilationCacheProto contains no longer "
                      "compatible data and needs to be regenerated.";
      disk_cache.Clear();
    }
  }

  absl::flat_hash_set<std::string> kernel_fingerprints;
  for (const auto& [_, entry] : tsl::KeySortedRange(disk_cache.entries())) {
    kernel_fingerprints.insert(entry.fingerprint());
  }

  int stored_kernel_count = 0;
  for (const auto& [name, entry] :
       tsl::KeySortedRange(current_cache.entries())) {
    if (kernel_fingerprints.contains(entry.fingerprint())) {
      continue;
    }
    (*disk_cache.mutable_entries())[name] = entry;
    stored_kernel_count++;
  }

  disk_cache.set_compatibility_version(kCacheCompatibilityVersion);
  if (stored_kernel_count) {
    ABSL_RETURN_IF_ERROR(
        gpu::SetFileContent(path, disk_cache.SerializeAsString()));
    VLOG(2) << "Stored " << stored_kernel_count
            << " kernels in the cache file.";
  }
  return absl::OkStatus();
}

std::pair<tsl::Future<KernelReuseCache::Kernel>, bool>
KernelReuseCache::GetWithStatus(
    const HloComputation* fused_computation,
    const emitters::KernelArguments& kernel_arguments,
    absl::string_view discriminator,
    absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator) {
  std::string fingerprint = GetComputationFingerprint(
      fused_computation, kernel_arguments.args(), discriminator);
  VLOG(4) << "Fingerprint: ";
  XLA_VLOG_LINES(4, fingerprint);
  return GetWithStatus(std::move(fingerprint), kernel_arguments, generator);
}

std::optional<tsl::Future<KernelReuseCache::Kernel>>
KernelReuseCache::TryGetCached(
    absl::string_view fingerprint,
    const emitters::KernelArguments& kernel_arguments) {
  std::shared_ptr<InMemoryKernelCache> backing_cache;
  std::string target_key;

  {
    absl::MutexLock lock(m_);
    if (auto it = cache_.find(fingerprint); it != cache_.end()) {
      it->second.hit = true;
      return WrapEntryFuture(it->second.future, kernel_arguments);
    }
    if (!CanBenefitFromAlignmentPromotion(kernel_arguments)) {
      backing_cache = backing_cache_;
      if (backing_cache != nullptr) {
        target_key = target_key_;
      }
    }
  }

  std::optional<std::string> canonical_fp;
  if (CanBenefitFromAlignmentPromotion(kernel_arguments)) {
    canonical_fp =
        MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
    absl::MutexLock lock(m_);
    if (canonical_fp.has_value()) {
      if (auto idx_it = canonical_alignment_index_.find(*canonical_fp);
          idx_it != canonical_alignment_index_.end()) {
        const AlignmentEntry* best = nullptr;
        int best_promotions = std::numeric_limits<int>::max();
        for (const AlignmentEntry& cand : idx_it->second) {
          int promotions = 0;
          if (IsAlignmentCompatible(cand.arg_alignments,
                                    kernel_arguments.args(), &promotions) &&
              promotions < best_promotions) {
            best_promotions = promotions;
            best = &cand;
          }
        }
        if (best != nullptr) {
          if (auto cache_it = cache_.find(best->exact_fingerprint);
              cache_it != cache_.end()) {
            cache_it->second.hit = true;
          }
          return WrapEntryFuture(best->future, kernel_arguments);
        }
      }
    }
    backing_cache = backing_cache_;
    if (backing_cache != nullptr) {
      target_key = target_key_;
    }
  }

  if (backing_cache == nullptr) {
    return std::nullopt;
  }

  std::optional<tsl::Future<Entry>> hit =
      backing_cache->LookupFuture(target_key, fingerprint, kernel_arguments);
  if (!hit.has_value()) {
    return std::nullopt;
  }

  if (HasPromotableAlignment(kernel_arguments) && !canonical_fp.has_value()) {
    canonical_fp =
        MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
  }
  {
    absl::MutexLock lock(m_);
    auto [it, inserted] = cache_.try_emplace(
        std::string(fingerprint), CacheEntry{*hit, true, next_entry_id_});
    if (inserted) {
      ++next_entry_id_;
    }
    it->second.hit = true;
    if (inserted && canonical_fp.has_value() &&
        HasPromotableAlignment(kernel_arguments)) {
      canonical_alignment_index_[*canonical_fp].push_back(
          AlignmentEntry{ExtractAlignments(kernel_arguments), *hit,
                         std::string(fingerprint), it->second.id});
    }
  }
  return WrapEntryFuture(std::move(*hit), kernel_arguments);
}

std::optional<tsl::Future<KernelReuseCache::Entry>>
KernelReuseCache::TryGetCachedEntry(
    const HloComputation* fused_computation,
    const emitters::KernelArguments& kernel_arguments,
    absl::string_view discriminator, uint64_t* entry_id_out) {
  std::string arg_fp = emitters::GetArgumentFingerprint(kernel_arguments.args());

  // Fast path: check comp_body_cache_ + fast_cache_ under one lock.
  std::optional<uint32_t> known_body_id;
  {
    absl::MutexLock lock(m_);
    if (auto comp_it = comp_body_cache_.find(fused_computation);
        comp_it != comp_body_cache_.end()) {
      known_body_id = comp_it->second;
      if (auto fast_it = fast_cache_.find(
              FastCacheKeyView{*known_body_id, discriminator, arg_fp});
          fast_it != fast_cache_.end()) {
        if (entry_id_out != nullptr) {
          *entry_id_out = fast_it->second.id;
        }
        return fast_it->second.future;
      }
    }
  }

  const uint32_t body_id = known_body_id.has_value()
                               ? *known_body_id
                               : GetOrComputeBodyId(fused_computation);
  return TryGetCachedEntryByKey(body_id, kernel_arguments, arg_fp,
                                discriminator, entry_id_out);
}

std::optional<tsl::Future<KernelReuseCache::Entry>>
KernelReuseCache::TryGetCachedEntryByKey(
    uint32_t body_id, const emitters::KernelArguments& kernel_arguments,
    absl::string_view arg_fp, absl::string_view discriminator,
    uint64_t* entry_id_out) {
  std::string fingerprint;
  std::shared_ptr<InMemoryKernelCache> backing_cache;
  std::string target_key;
  const bool can_promo = CanBenefitFromAlignmentPromotion(kernel_arguments);

  {
    absl::MutexLock lock(m_);
    if (auto fast_it =
            fast_cache_.find(FastCacheKeyView{body_id, discriminator, arg_fp});
        fast_it != fast_cache_.end()) {
      if (entry_id_out != nullptr) {
        *entry_id_out = fast_it->second.id;
      }
      return fast_it->second.future;
    }
    fingerprint =
        absl::StrCat(discriminator, "(", arg_fp, ")", body_pool_[body_id]);
    if (auto it = cache_.find(fingerprint); it != cache_.end()) {
      it->second.hit = true;
      const uint64_t entry_id = it->second.id;
      fast_cache_.try_emplace(
          FastCacheKey{body_id, std::string(discriminator),
                       std::string(arg_fp)},
          FastCacheEntry{it->second.future, entry_id});
      if (entry_id_out != nullptr) {
        *entry_id_out = entry_id;
      }
      return it->second.future;
    }
    if (!can_promo) {
      backing_cache = backing_cache_;
      if (backing_cache != nullptr) {
        target_key = target_key_;
      }
    }
  }

  std::optional<std::string> canonical_fp;
  if (can_promo) {
    canonical_fp =
        MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
    absl::MutexLock lock(m_);
    if (canonical_fp.has_value()) {
      if (auto idx_it = canonical_alignment_index_.find(*canonical_fp);
          idx_it != canonical_alignment_index_.end()) {
        const AlignmentEntry* best = nullptr;
        int best_promotions = std::numeric_limits<int>::max();
        for (const AlignmentEntry& cand : idx_it->second) {
          int promotions = 0;
          if (IsAlignmentCompatible(cand.arg_alignments,
                                    kernel_arguments.args(), &promotions) &&
              promotions < best_promotions) {
            best_promotions = promotions;
            best = &cand;
          }
        }
        if (best != nullptr) {
          if (auto cache_it = cache_.find(best->exact_fingerprint);
              cache_it != cache_.end()) {
            cache_it->second.hit = true;
          }
          fast_cache_.try_emplace(
              FastCacheKey{body_id, std::string(discriminator),
                           std::string(arg_fp)},
              FastCacheEntry{best->future, best->id});
          if (entry_id_out != nullptr) {
            *entry_id_out = best->id;
          }
          return best->future;
        }
      }
    }
    backing_cache = backing_cache_;
    if (backing_cache != nullptr) {
      target_key = target_key_;
    }
  }

  if (backing_cache == nullptr) {
    return std::nullopt;
  }

  std::optional<tsl::Future<Entry>> hit =
      backing_cache->LookupFuture(target_key, fingerprint, kernel_arguments);
  if (!hit.has_value()) {
    return std::nullopt;
  }

  const bool is_promotable = HasPromotableAlignment(kernel_arguments);
  if (is_promotable && !canonical_fp.has_value()) {
    canonical_fp =
        MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
  }
  {
    absl::MutexLock lock(m_);
    auto [it, inserted] =
        cache_.try_emplace(fingerprint, CacheEntry{*hit, true, next_entry_id_});
    if (inserted) {
      ++next_entry_id_;
    }
    it->second.hit = true;
    const uint64_t entry_id = it->second.id;
    if (inserted && is_promotable && canonical_fp.has_value()) {
      canonical_alignment_index_[*canonical_fp].push_back(
          AlignmentEntry{ExtractAlignments(kernel_arguments), *hit,
                         std::move(fingerprint), entry_id});
    }
    fast_cache_.try_emplace(
        FastCacheKey{body_id, std::string(discriminator), std::string(arg_fp)},
        FastCacheEntry{*hit, entry_id});
    if (entry_id_out != nullptr) {
      *entry_id_out = entry_id;
    }
  }
  return *hit;
}

std::pair<tsl::Future<KernelReuseCache::Kernel>, bool>
KernelReuseCache::GetWithStatus(
    std::string fingerprint, const emitters::KernelArguments& kernel_arguments,
    absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator) {
  // Fast path: check exact hit before computing canonical alignment string.
  {
    absl::MutexLock lock(m_);
    if (auto it = cache_.find(fingerprint); it != cache_.end()) {
      it->second.hit = true;
      tsl::Future<Entry> entry_future = it->second.future;
      return {WrapEntryFuture(std::move(entry_future), kernel_arguments),
              /*was_cached=*/true};
    }
  }

  const bool can_promo = CanBenefitFromAlignmentPromotion(kernel_arguments);
  const bool is_promotable = HasPromotableAlignment(kernel_arguments);
  std::optional<std::string> canonical_fp;
  if (can_promo || is_promotable) {
    canonical_fp =
        MakeCanonicalAlignmentFingerprint(fingerprint, kernel_arguments);
  }

  tsl::Promise<Entry> pending_promise;
  tsl::Future<Entry> entry_future;
  std::shared_ptr<InMemoryKernelCache> backing_cache;
  std::string target_key;
  std::string fp_for_backing;

  {
    absl::MutexLock lock(m_);
    if (auto it = cache_.find(fingerprint); it != cache_.end()) {
      it->second.hit = true;
      entry_future = it->second.future;
      return {WrapEntryFuture(std::move(entry_future), kernel_arguments),
              /*was_cached=*/true};
    }

    if (can_promo && canonical_fp.has_value()) {
      if (auto idx_it = canonical_alignment_index_.find(*canonical_fp);
          idx_it != canonical_alignment_index_.end()) {
        const AlignmentEntry* best = nullptr;
        int best_promotions = std::numeric_limits<int>::max();
        for (const AlignmentEntry& cand : idx_it->second) {
          int promotions = 0;
          if (IsAlignmentCompatible(cand.arg_alignments,
                                    kernel_arguments.args(), &promotions) &&
              promotions < best_promotions) {
            best_promotions = promotions;
            best = &cand;
          }
        }
        if (best != nullptr) {
          if (auto cache_it = cache_.find(best->exact_fingerprint);
              cache_it != cache_.end()) {
            cache_it->second.hit = true;
          }
          return {WrapEntryFuture(best->future, kernel_arguments),
                  /*was_cached=*/true};
        }
      }
    }

    auto [promise, future] = tsl::MakePromise<Entry>();
    pending_promise = std::move(promise);
    entry_future = future;
    backing_cache = backing_cache_;
    if (backing_cache != nullptr) {
      target_key = target_key_;
      fp_for_backing = fingerprint;
    }
    const uint64_t entry_id = next_entry_id_++;
    if (is_promotable && canonical_fp.has_value()) {
      canonical_alignment_index_[*canonical_fp].push_back(
          AlignmentEntry{ExtractAlignments(kernel_arguments), entry_future,
                         fingerprint, entry_id});
    }
    cache_.emplace(std::move(fingerprint),
                   CacheEntry{std::move(future), /*hit=*/true, entry_id});
  }

  // Lock m_ is released before probing the backing cache or running
  // generator().
  uint64_t reservation_id = 0;
  if (backing_cache != nullptr) {
    InMemoryKernelCache::ReserveResult reserve =
        backing_cache->LookupOrRegisterInFlight(target_key, fp_for_backing,
                                                kernel_arguments, entry_future);
    if (reserve.existing.has_value()) {
      std::move(*reserve.existing)
          .OnReady([promise = std::move(pending_promise)](
                       const absl::StatusOr<Entry>& result) mutable {
            promise.Set(result);
          });
      return {WrapEntryFuture(std::move(entry_future), kernel_arguments),
              /*was_cached=*/true};
    }
    reservation_id = reserve.reservation_id;
  }

  tsl::Future<Entry> gen_future = generator();
  std::optional<emitters::KernelArguments> args_for_backing;
  if (backing_cache != nullptr) {
    args_for_backing = kernel_arguments;
  }
  gen_future.OnReady(
      [promise = std::move(pending_promise),
       backing_cache = std::move(backing_cache), reservation_id,
       target_key = std::move(target_key), fp = std::move(fp_for_backing),
       args_for_backing = std::move(args_for_backing)](
          const absl::StatusOr<Entry>& result) mutable {
        if (backing_cache != nullptr && args_for_backing.has_value()) {
          backing_cache->CompleteInFlight(reservation_id, target_key, fp,
                                          *args_for_backing, result);
        }
        promise.Set(result);
      });

  return {WrapEntryFuture(std::move(entry_future), kernel_arguments),
          /*was_cached=*/false};
}

}  // namespace xla::gpu

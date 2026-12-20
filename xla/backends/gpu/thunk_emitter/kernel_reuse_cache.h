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
#ifndef XLA_BACKENDS_GPU_THUNK_EMITTER_KERNEL_REUSE_CACHE_H_
#define XLA_BACKENDS_GPU_THUNK_EMITTER_KERNEL_REUSE_CACHE_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/hash/hash.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.pb.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla::gpu {

class InMemoryKernelCache;

// Cache for compiled kernels, keyed by fingerprint.
// This cache supports asynchronous generation of entries through `tsl::Future`.
// Thread safe.
class KernelReuseCache {
 public:
  struct Kernel {
    GpuKernelSpec spec;
    // Reference counted so that consumers can share the binary instead of
    // copying it. Default-initialized to an empty vector so `binary` is
    // non-null even for default-constructed entries.
    std::shared_ptr<const std::vector<uint8_t>> binary =
        std::make_shared<const std::vector<uint8_t>>();
  };
  struct Entry {
    std::string kernel_name;
    LaunchDimensions launch_dimensions;
    int64_t shmem_bytes = 0;
    // Reference counted so that consumers can share the binary instead of
    // copying it. Default-initialized to an empty vector so `binary` is
    // non-null even for default-constructed entries.
    std::shared_ptr<const std::vector<uint8_t>> binary =
        std::make_shared<const std::vector<uint8_t>>();
    stream_executor::gpu::TmaMetadata tma_metadata;
    bool use_pdl = false;
  };

  absl::Status Load(const CompilationCacheProto& proto);
  // Exporting skips kernels that were loaded but not used during emission.
  CompilationCacheProto Export() const;

  bool IsEmpty() const {
    absl::MutexLock lock(m_);
    return cache_.empty();
  }

  void Clear() {
    absl::MutexLock lock(m_);
    cache_.clear();
    canonical_alignment_index_.clear();
    fast_cache_.clear();
    comp_body_cache_.clear();
    dedup_body_cache_.clear();
    structural_body_cache_.clear();
    body_to_id_.clear();
    body_pool_.clear();
    next_entry_id_ = 1;
  }

  // Attaches a shared bounded in-memory backing cache for cross-compilation
  // kernel reuse (e.g., autotuning -> full-module emission).
  void SetBackingCache(std::shared_ptr<InMemoryKernelCache> backing_cache,
                       std::string target_key) {
    absl::MutexLock lock(m_);
    backing_cache_ = std::move(backing_cache);
    target_key_ = std::move(target_key);
  }

  // Configures an optional thread pool used by emitters to offload MLIR/Triton
  // source generation off the main emission thread.
  void SetThreadPool(tsl::thread::ThreadPool* thread_pool) {
    absl::MutexLock lock(m_);
    thread_pool_ = thread_pool;
  }

  tsl::thread::ThreadPool* thread_pool() const {
    absl::MutexLock lock(m_);
    return thread_pool_;
  }

  // Schedules `fn` on the configured thread pool if present; otherwise runs it
  // inline.
  void Schedule(absl::AnyInvocable<void()> fn) const;

  // Executes `fn(start, end)` over `[0, total)` in parallel chunks on the
  // configured thread pool (with the calling thread participating), or inline
  // if no thread pool is configured or `total <= min_chunk_size`.
  // Must NOT be called from a worker thread of `thread_pool_`.
  void ParallelFor(
      int64_t total, int64_t min_chunk_size,
      absl::FunctionRef<void(int64_t start, int64_t end)> fn) const;

  // Waits for all in-flight asynchronous entry generations to complete.
  void WaitForPending() const;

  // Resolves or computes the canonical body id for `fused_computation`.
  // Thread-safe; structural hashing and equality checks run without holding m_.
  uint32_t GetOrComputeBodyId(const HloComputation* fused_computation);

  // Computes the computation fingerprint, memoizing canonical body printing
  // across structurally identical fusion computations within the same module.
  std::string GetComputationFingerprint(
      const HloComputation* fused_computation,
      absl::Span<const emitters::KernelArgument> kernel_arguments,
      absl::string_view discriminator = "");

  // Retrieves the cache entry for the given computation, or generates it
  // asynchronously using the given generator function and stores it in the
  // cache.
  std::pair<tsl::Future<Kernel>, bool /*was_cached*/> GetWithStatus(
      const HloComputation* fused_computation,
      const emitters::KernelArguments& kernel_arguments,
      absl::string_view discriminator,
      absl::FunctionRef<tsl::Future<Entry>()> generator);

  // Read-only cache lookup across per-module cache, per-module alignment
  // index, and backing InMemoryKernelCache (including in-flight entries).
  // Returns std::nullopt on miss without registering a pending entry.
  std::optional<tsl::Future<Kernel>> TryGetCached(
      absl::string_view fingerprint,
      const emitters::KernelArguments& kernel_arguments);

  // Fast read-only cache lookup by computation, arguments, and discriminator.
  // Returns the raw Future<Entry> directly (avoiding full-body fingerprint
  // concatenation and Future::Map wrapping on hits) or std::nullopt on miss.
  // If `entry_id_out` is non-null, writes a stable per-cache-entry ID on hit.
  std::optional<tsl::Future<Entry>> TryGetCachedEntry(
      const HloComputation* fused_computation,
      const emitters::KernelArguments& kernel_arguments,
      absl::string_view discriminator, uint64_t* entry_id_out = nullptr);

  // Fast read-only cache lookup using a precomputed `body_id` (from
  // `GetOrComputeBodyId`) and `arg_fp` (from `GetArgumentFingerprint`).
  std::optional<tsl::Future<Entry>> TryGetCachedEntryByKey(
      uint32_t body_id, const emitters::KernelArguments& kernel_arguments,
      absl::string_view arg_fp, absl::string_view discriminator,
      uint64_t* entry_id_out = nullptr);

  // Retrieves the cache entry for the given fingerprint, or generates it
  // asynchronously using the given generator function and stores it in the
  // cache.
  //
  // A non-OK status is returned if the entry is not found and the generator
  // failed.
  std::pair<tsl::Future<Kernel>, bool /*was_cached*/> GetWithStatus(
      std::string fingerprint,
      const emitters::KernelArguments& kernel_arguments,
      absl::FunctionRef<tsl::Future<Entry>()> generator);

 private:
  struct CacheEntry {
    tsl::Future<Entry> future;
    // Tracks whether this entry was actually used during emission. Unused ones
    // can appear from loading a partially compatible cache file and should not
    // be exported.
    bool hit = false;
    uint64_t id = 0;
  };

  struct AlignmentEntry {
    absl::InlinedVector<int64_t, 8> arg_alignments;
    tsl::Future<Entry> future;
    std::string exact_fingerprint;
    uint64_t id = 0;
  };

  struct FastCacheEntry {
    tsl::Future<Entry> future;
    uint64_t id = 0;
  };

  struct MemoizedBody {
    const HloComputation* computation = nullptr;
    uint32_t body_id = 0;
    bool has_frontend_attrs = false;
    bool has_sharding = false;
  };

  struct FastCacheKey {
    uint32_t body_id = 0;
    std::string discriminator;
    std::string arg_fp;
  };

  struct FastCacheKeyView {
    uint32_t body_id = 0;
    absl::string_view discriminator;
    absl::string_view arg_fp;
  };

  struct FastCacheKeyHash {
    using is_transparent = void;
    size_t operator()(const FastCacheKey& k) const {
      return absl::HashOf(k.body_id, k.discriminator, k.arg_fp);
    }
    size_t operator()(const FastCacheKeyView& k) const {
      return absl::HashOf(k.body_id, k.discriminator, k.arg_fp);
    }
  };

  struct FastCacheKeyEq {
    using is_transparent = void;
    bool operator()(const FastCacheKey& a, const FastCacheKey& b) const {
      return a.body_id == b.body_id && a.discriminator == b.discriminator &&
             a.arg_fp == b.arg_fp;
    }
    bool operator()(const FastCacheKey& a, const FastCacheKeyView& b) const {
      return a.body_id == b.body_id && a.discriminator == b.discriminator &&
             a.arg_fp == b.arg_fp;
    }
    bool operator()(const FastCacheKeyView& a, const FastCacheKey& b) const {
      return a.body_id == b.body_id && a.discriminator == b.discriminator &&
             a.arg_fp == b.arg_fp;
    }
  };

  // Interns `body_fp` into `body_pool_` and returns its stable id.
  uint32_t InternBodyLocked(std::string body_fp)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(m_);

  mutable absl::Mutex m_;
  uint64_t next_entry_id_ ABSL_GUARDED_BY(m_) = 1;
  absl::flat_hash_map<std::string /*fingerprint*/, CacheEntry> cache_
      ABSL_GUARDED_BY(m_);
  absl::flat_hash_map<std::string /*canonical_fp*/,
                      absl::InlinedVector<AlignmentEntry, 2>>
      canonical_alignment_index_ ABSL_GUARDED_BY(m_);
  absl::flat_hash_map<FastCacheKey, FastCacheEntry, FastCacheKeyHash,
                      FastCacheKeyEq>
      fast_cache_ ABSL_GUARDED_BY(m_);

  // Per-module memoization of canonical computation body strings to avoid
  // repeatedly stringifying identical fusion bodies.
  std::deque<std::string> body_pool_ ABSL_GUARDED_BY(m_);
  absl::flat_hash_map<absl::string_view, uint32_t> body_to_id_
      ABSL_GUARDED_BY(m_);
  absl::flat_hash_map<const HloComputation*, uint32_t> comp_body_cache_
      ABSL_GUARDED_BY(m_);
  absl::flat_hash_map<std::string /*deduplicated_name*/, MemoizedBody>
      dedup_body_cache_ ABSL_GUARDED_BY(m_);
  absl::flat_hash_map<uint64_t /*structural_hash*/,
                      absl::InlinedVector<MemoizedBody, 2>>
      structural_body_cache_ ABSL_GUARDED_BY(m_);

  std::shared_ptr<InMemoryKernelCache> backing_cache_ ABSL_GUARDED_BY(m_);
  std::string target_key_ ABSL_GUARDED_BY(m_);
  tsl::thread::ThreadPool* thread_pool_ ABSL_GUARDED_BY(m_) = nullptr;
};

// Bounded, thread-safe in-memory cache of compiled kernel entries shared across
// GpuCompiler invocations (e.g., autotuning -> full-module compilation).
// Supports sound upward argument alignment promotion (e.g., 16 -> 256 bytes)
// and in-flight deduplication across concurrent compilations.
class InMemoryKernelCache {
 public:
  static constexpr size_t kDefaultMaxBytes = size_t{512} * 1024 * 1024;

  struct ReserveResult {
    // Set when a matching completed or in-flight entry already exists.
    std::optional<tsl::Future<KernelReuseCache::Entry>> existing;
    // Non-zero when this caller registered a new in-flight entry and must call
    // `CompleteInFlight` once generation completes.
    uint64_t reservation_id = 0;
  };

  explicit InMemoryKernelCache(size_t max_bytes = kDefaultMaxBytes)
      : max_bytes_(max_bytes) {}

  std::optional<KernelReuseCache::Entry> Lookup(
      absl::string_view target_key, absl::string_view fingerprint,
      const emitters::KernelArguments& kernel_arguments);

  // Looks up a completed or in-flight entry without registering on miss.
  std::optional<tsl::Future<KernelReuseCache::Entry>> LookupFuture(
      absl::string_view target_key, absl::string_view fingerprint,
      const emitters::KernelArguments& kernel_arguments);

  // Looks up a completed or in-flight entry; on miss, registers `future` as
  // in-flight so concurrent compilations share the same compilation.
  ReserveResult LookupOrRegisterInFlight(
      absl::string_view target_key, absl::string_view fingerprint,
      const emitters::KernelArguments& kernel_arguments,
      tsl::Future<KernelReuseCache::Entry> future);

  // Finalizes an in-flight registration from `LookupOrRegisterInFlight`.
  void CompleteInFlight(uint64_t reservation_id, absl::string_view target_key,
                        absl::string_view fingerprint,
                        const emitters::KernelArguments& kernel_arguments,
                        const absl::StatusOr<KernelReuseCache::Entry>& result);

  void Insert(absl::string_view target_key, absl::string_view fingerprint,
              const emitters::KernelArguments& kernel_arguments,
              const KernelReuseCache::Entry& entry);

  void Clear();

 private:
  struct HashKey {
    uint64_t target_lo;
    uint64_t target_hi;
    uint64_t fp_lo;
    uint64_t fp_hi;

    bool operator==(const HashKey& other) const = default;

    template <typename H>
    friend H AbslHashValue(H h, const HashKey& k) {
      return H::combine(std::move(h), k.target_lo, k.target_hi, k.fp_lo,
                        k.fp_hi);
    }
  };

  struct CacheNode {
    HashKey exact_key;
    std::optional<HashKey> canonical_key;
    absl::InlinedVector<int64_t, 8> arg_alignments;
    KernelReuseCache::Entry entry;
    size_t bytes = 0;
    std::list<HashKey>::iterator lru_it;
  };

  struct InFlightNode {
    uint64_t id = 0;
    HashKey exact_key;
    std::optional<HashKey> canonical_key;
    absl::InlinedVector<int64_t, 8> arg_alignments;
    tsl::Future<KernelReuseCache::Entry> future;
  };

  void InsertLocked(const HashKey& exact_key,
                    std::optional<HashKey> canonical_key,
                    absl::InlinedVector<int64_t, 8> arg_alignments,
                    const KernelReuseCache::Entry& entry)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  size_t max_bytes_;
  absl::Mutex mu_;
  uint64_t next_reservation_id_ ABSL_GUARDED_BY(mu_) = 1;
  size_t current_bytes_ ABSL_GUARDED_BY(mu_) = 0;
  std::list<HashKey> lru_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<HashKey, std::unique_ptr<CacheNode>> entries_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<HashKey, absl::InlinedVector<CacheNode*, 2>>
      alignment_index_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<HashKey, std::unique_ptr<InFlightNode>> in_flight_
      ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<HashKey, absl::InlinedVector<InFlightNode*, 2>>
      in_flight_alignment_index_ ABSL_GUARDED_BY(mu_);
};

// Add kernels to the cache file. Binaries are taken from binaries_to_cache,
// all other kernel properties are taken from current_cache.
// do_append makes an existing file be loaded first.
absl::Status UpdateDiskKernelCache(absl::string_view path, bool do_append,
                                   const CompilationCacheProto& current_cache);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_THUNK_EMITTER_KERNEL_REUSE_CACHE_H_

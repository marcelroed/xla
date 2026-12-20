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

#include "xla/core/autotuner/config_assigner.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/protobuf.h"
#include "xla/autotune_cache.pb.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/gpu/core/autotuner/autotuner_status_key.h"
#include "xla/core/autotuner/autotune_fingerprint.h"
#include "xla/core/autotuner/autotuner.h"
#include "xla/core/autotuner/autotuner_cache_interface.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/autotuner/codegen_orchestrator.h"
#include "xla/core/autotuner/hlo_extractor.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/dump.h"
#include "xla/status_macros.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/lib/math/math_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {
namespace {

// It is important to fingerprint the entire module not just the autotuning
// candidates, to avoid collisions in the key-value store when several
// distinct modules have the same fusions, and are compiled at different
// times by the same PjRt client.
//
// TODO(b/394763704): Eliminate the sharding feature when we have offline
// autotuning. See below for an explanation of some issues.
//
// Theoretically, we also want to include the hash of the module config
// to ensure that a module compiled twice with different configs is
// autotuned twice.
//
// This is important since the config could e.g. affect codegen, or the
// space of possible parameters for autotuning. As a result, the autotuning
// results could look very different for the same module.
//
// Why is it not done here? Well, proto serialization is non-deterministic
// and may change across different builds. Which means that users who run
// on several hosts with different CPUs may end up generating different
// fingerprints for the same module config. They would then fail to
// exchange results through the key value store, which would lead to
// deadlocks. Therefore, we don't hash the module config here.
//
// The flip side is this: if we compile the same module twice in the same
// client, but with a different module config each time, we may hit the
// cache the second time and recover potentially inferior, or incomplete
// autotuning results.
std::string GetKvStoreKey(
    const HloModule* module, int shard_index,
    const std::vector<std::unique_ptr<CodegenBackend>>& codegen_backends,
    bool is_new_format) {
  std::vector<std::string> names;
  names.reserve(codegen_backends.size());
  for (const auto& backend : codegen_backends) {
    names.push_back(std::string(backend->name()));
  }
  absl::c_sort(names);
  std::string backend_names = absl::StrJoin(names, ",");
  uint32_t backend_fingerprint = tsl::Fingerprint32(backend_names);
  absl::string_view prefix =
      is_new_format ? "autotune_cache_" : "autotune_results_";
  return absl::StrCat(prefix, module->GetFingerprint128(), "_",
                      backend_fingerprint, "_", shard_index);
}

absl::StatusOr<std::optional<ConfigAssigner::Config>> ParseForcedConfig(
    absl::string_view force_config, const CodegenOrchestrator& orchestrator) {
  if (force_config.empty()) {
    return std::nullopt;
  }
  autotuner::Config config_proto;
  bool parsed =
      tsl::protobuf::TextFormat::ParseFromString(force_config, &config_proto);
  if (!parsed) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to parse force_config as textproto: ", force_config));
  }
  CodegenBackend* matched_backend = nullptr;
  for (const auto& backend : orchestrator.codegen_backends()) {
    if (backend->backend() == config_proto.backend()) {
      matched_backend = backend.get();
      break;
    }
  }
  if (matched_backend == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Backend ", Backend_Name(config_proto.backend()),
        " in force_config is not registered with the orchestrator."));
  }
  return ConfigAssigner::Config{
      matched_backend,
      std::make_unique<BackendConfig>(config_proto.backend_config())};
}

bool SameConfig(const ConfigAssigner::Config& lhs,
                const ConfigAssigner::Config& rhs) {
  return lhs.codegen_backend == rhs.codegen_backend &&
         lhs.backend_config != nullptr && rhs.backend_config != nullptr &&
         tsl::protobuf::util::MessageDifferencer::Equals(*lhs.backend_config,
                                                         *rhs.backend_config);
}

ConfigAssigner::Config CloneConfig(const ConfigAssigner::Config& config) {
  return ConfigAssigner::Config{
      config.codegen_backend,
      std::make_unique<BackendConfig>(*config.backend_config)};
}

int64_t ClampToPowerOfTwoInRange(int64_t val, int64_t lo, int64_t hi) {
  int64_t clamped = std::clamp(val, lo, hi);
  int64_t p = 1;
  while (p * 2 <= clamped) {
    p *= 2;
  }
  return std::max(p, lo);
}

bool IsBlasLtBackend(autotuner::Backend backend) {
  return backend == autotuner::Backend::CUBLASLT ||
         backend == autotuner::Backend::CUBLASLT_FISSION ||
         backend == autotuner::Backend::HIPBLASLT ||
         backend == autotuner::Backend::HIPBLASLT_FISSION;
}

inline bool FastAutotuneEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("XLA_DISABLE_FAST_AUTOTUNE");
    return v == nullptr || absl::string_view(v) != "1";
  }();
  return enabled;
}

struct TierBCandidates {
  std::vector<ConfigAssigner::Config> candidates;
  // True when candidates[0] is already validated verbatim by the backend's
  // GetSupportedConfigs (standalone CUBLASLT rank-0 or a TRITON config already
  // present in GetSupportedConfigs), allowing Phase 2 to skip a redundant
  // Compile verification.
  bool skip_compile_verification = false;
};

TierBCandidates BuildTierBCandidates(
    const HloInstruction* instr, const ConfigAssigner::Config& bucket_winner) {
  TierBCandidates result;
  if (bucket_winner.codegen_backend == nullptr ||
      bucket_winner.backend_config == nullptr) {
    return result;
  }

  const autotuner::Backend winner_backend =
      bucket_winner.codegen_backend->backend();

  // CRITICAL CORRECTNESS GUARD: NEVER copy a GemmKey (algorithm_proto /
  // workspace_size) across different (B, M, N, K) shapes. When the bucket
  // winner is cuBLASLt / hipBLASLt (standalone or fission), share ONLY the
  // winning backend preference and query that backend's rank-0 heuristic
  // config specifically for `instr` (0 Triton compiles).
  if (IsBlasLtBackend(winner_backend)) {
    absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
        per_backend_configs =
            bucket_winner.codegen_backend->GetSupportedConfigs(*instr);
    if (!per_backend_configs.ok() || per_backend_configs->empty() ||
        (*per_backend_configs)[0] == nullptr) {
      return result;
    }
    result.candidates.push_back(ConfigAssigner::Config{
        bucket_winner.codegen_backend, std::move((*per_backend_configs)[0])});
    // Standalone CUBLASLT rank-0 heuristic config is already validated by
    // GetSupportedConfigs (BlasLt::MatmulPlan::GetAlgorithms). When
    // FastAutotuneEnabled() is active, CUBLASLT_FISSION rank-0 is likewise
    // validated by FissionBackend::GetSupportedConfigs (GemmRewriter +
    // BlasLt::MatmulPlan::GetAlgorithms on single-dot fusions), so skip the
    // redundant Phase-2 Compile verification.
    if ((winner_backend == autotuner::Backend::CUBLASLT ||
         (FastAutotuneEnabled() &&
          winner_backend == autotuner::Backend::CUBLASLT_FISSION)) &&
        result.candidates[0].backend_config != nullptr &&
        result.candidates[0].backend_config->has_gemm()) {
      result.skip_compile_verification = true;
    }
    return result;
  }

  if (winner_backend == autotuner::Backend::TRITON &&
      bucket_winner.backend_config->has_triton()) {
    absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
        per_backend_configs =
            bucket_winner.codegen_backend->GetSupportedConfigs(*instr);
    if (!per_backend_configs.ok() || per_backend_configs->empty()) {
      return result;
    }

    const AutotuneResult::TritonGemmKey& w =
        bucket_winner.backend_config->triton();
    int64_t min_m = std::numeric_limits<int64_t>::max();
    int64_t max_m = 0;
    int64_t min_n = std::numeric_limits<int64_t>::max();
    int64_t max_n = 0;
    int64_t min_k = std::numeric_limits<int64_t>::max();
    int64_t max_k = 0;
    bool any_tma = false;
    bool any_ws = false;

    std::optional<size_t> closest_idx;
    double best_dist = std::numeric_limits<double>::infinity();
    auto log2_dist = [](int64_t a, int64_t b) -> double {
      if (a <= 0 || b <= 0) {
        return 10.0;
      }
      return std::abs(std::log2(static_cast<double>(a)) -
                      std::log2(static_cast<double>(b)));
    };

    for (size_t idx = 0; idx < per_backend_configs->size(); ++idx) {
      if ((*per_backend_configs)[idx] == nullptr ||
          !(*per_backend_configs)[idx]->has_triton()) {
        continue;
      }
      const AutotuneResult::TritonGemmKey& c =
          (*per_backend_configs)[idx]->triton();
      // If the bucket winner's config is already verbatim in
      // GetSupportedConfigs, apply directly without a Phase-2 Compile check.
      if (tsl::protobuf::util::MessageDifferencer::Equals(c, w)) {
        result.candidates.push_back(ConfigAssigner::Config{
            bucket_winner.codegen_backend,
            std::move((*per_backend_configs)[idx])});
        result.skip_compile_verification = FastAutotuneEnabled();
        return result;
      }
      min_m = std::min(min_m, c.block_m());
      max_m = std::max(max_m, c.block_m());
      min_n = std::min(min_n, c.block_n());
      max_n = std::max(max_n, c.block_n());
      min_k = std::min(min_k, c.block_k());
      max_k = std::max(max_k, c.block_k());
      any_tma = any_tma || c.is_tma_allowed();
      any_ws = any_ws || c.is_warp_specialization_allowed();

      const double dist =
          2.0 * log2_dist(c.block_m(), w.block_m()) +
          2.0 * log2_dist(c.block_n(), w.block_n()) +
          2.0 * log2_dist(c.block_k(), w.block_k()) +
          1.0 * log2_dist(c.num_warps(), w.num_warps()) +
          0.5 * static_cast<double>(std::abs(c.num_stages() - w.num_stages())) +
          (c.is_tma_allowed() != w.is_tma_allowed() ? 0.5 : 0.0);
      if (dist < best_dist) {
        best_dist = dist;
        closest_idx = idx;
      }
    }

    if (!closest_idx.has_value()) {
      return result;
    }

    if (min_m <= max_m && min_n <= max_n && min_k <= max_k) {
      auto clamped_bc = std::make_unique<BackendConfig>();
      AutotuneResult::TritonGemmKey* clamped = clamped_bc->mutable_triton();
      *clamped = w;
      clamped->set_block_m(ClampToPowerOfTwoInRange(w.block_m(), min_m, max_m));
      clamped->set_block_n(ClampToPowerOfTwoInRange(w.block_n(), min_n, max_n));
      clamped->set_block_k(ClampToPowerOfTwoInRange(w.block_k(), min_k, max_k));
      if (!any_tma) {
        clamped->set_is_tma_allowed(false);
      }
      if (!any_ws) {
        clamped->set_is_warp_specialization_allowed(false);
      }
      // If clamping produces a config already verbatim in GetSupportedConfigs,
      // apply directly without a Phase-2 Compile check.
      for (size_t idx = 0; idx < per_backend_configs->size(); ++idx) {
        if ((*per_backend_configs)[idx] != nullptr &&
            (*per_backend_configs)[idx]->has_triton() &&
            tsl::protobuf::util::MessageDifferencer::Equals(
                (*per_backend_configs)[idx]->triton(), *clamped)) {
          result.candidates.push_back(ConfigAssigner::Config{
              bucket_winner.codegen_backend,
              std::move((*per_backend_configs)[idx])});
          result.skip_compile_verification = FastAutotuneEnabled();
          return result;
        }
      }
      if (!FastAutotuneEnabled()) {
        result.candidates.push_back(ConfigAssigner::Config{
            bucket_winner.codegen_backend, std::move(clamped_bc)});
      }
    }

    ConfigAssigner::Config closest{
        bucket_winner.codegen_backend,
        std::move((*per_backend_configs)[*closest_idx])};
    if (result.candidates.empty() ||
        !SameConfig(result.candidates[0], closest)) {
      result.candidates.push_back(std::move(closest));
    }
    // When FastAutotuneEnabled() is active, `closest` is already validated by
    // TritonBackend::GetSupportedConfigs (SMEM-filtered and cost-model-ranked
    // for `instr`), so apply it directly without a Phase-2 Triton compile.
    if (FastAutotuneEnabled() && result.candidates.size() == 1) {
      result.skip_compile_verification = true;
    }
    return result;
  }

  return result;
}

}  // namespace

absl::StatusOr<std::unique_ptr<ConfigAssigner>> ConfigAssigner::Create(
    Options options,
    std::unique_ptr<AutotunerCacheInterface> absl_nullable cache,
    std::unique_ptr<CodegenOrchestrator> absl_nonnull orchestrator,
    std::unique_ptr<Autotuner> absl_nullable autotuner,
    tsl::thread::ThreadPool* thread_pool) {
  ABSL_ASSIGN_OR_RETURN(std::optional<Config> forced_config,
                        ParseForcedConfig(options.force_config, *orchestrator));
  return absl::WrapUnique(new ConfigAssigner(
      std::move(options), std::move(cache), std::move(orchestrator),
      std::move(autotuner), thread_pool, std::move(forced_config)));
}

absl::Status ConfigAssigner::AssignConfigs(
    HloModule* module, const InstructionFilterFn& should_assign_config) {
  std::vector<EquivalentInstructions> instruction_groups =
      ExtractEquivalentInstructions(*module, should_assign_config);
  if (instruction_groups.empty()) {
    VLOG(1) << "No instructions to autotune.";
    return absl::OkStatus();
  }
  VLOG(1) << "Finding configs for " << instruction_groups.size()
          << " unique instructions.";

  ABSL_ASSIGN_OR_RETURN(std::vector<Config> configs,
                        GetConfigsForAll(instruction_groups));

  for (int i = 0; i < instruction_groups.size(); i++) {
    auto& instructions = instruction_groups[i];
    Config config = std::move(configs[i]);
    if (options_.dump_hlos) {
      ABSL_RETURN_IF_ERROR(DumpHlo(*instructions[0], config));
    }
    for (auto* instr : instructions) {
      ABSL_RETURN_IF_ERROR(orchestrator_->ApplyConfig(*instr, config));
    }
  }
  if (autotuner_ != nullptr) {
    ABSL_RETURN_IF_ERROR(autotuner_->DumpTuningLogs());
  }
  return absl::OkStatus();
}

absl::Status ConfigAssigner::AssignConfigs(
    HloModule* module, const InstructionFilterFn& should_assign_config,
    MultiProcessKeyValueStore& sharding_kv_store) {
  // Sharding the instructions only makes sense if we can have different
  // configs for different shards, which only happens due to online tuning, and
  // requires the cache to exchange results across shards.
  if (!options_.allow_autotuning || optimal_config_cache_ == nullptr) {
    VLOG(1) << "Falling back to non-sharded config assignment as online "
               "tuning or caching is disabled.";
    return AssignConfigs(module, should_assign_config);
  }

  int total_shards = sharding_kv_store.process_count;
  int my_shard_index = sharding_kv_store.process_index;

  // 1. Get all the instructions that needs a config assignment.
  std::vector<EquivalentInstructions> all_instruction_groups =
      ExtractEquivalentInstructions(*module, should_assign_config);
  if (all_instruction_groups.empty()) {
    VLOG(1) << "No instructions to autotune.";
    return absl::OkStatus();
  }

  // 2. Shard and get configs for instructions in the current shard.
  const size_t bucket_size = tsl::MathUtil::CeilOfRatio<size_t>(
      all_instruction_groups.size(), static_cast<size_t>(total_shards));
  const size_t start =
      std::min(bucket_size * my_shard_index, all_instruction_groups.size());
  const size_t end =
      std::min(start + bucket_size, all_instruction_groups.size());
  std::vector<EquivalentInstructions> instruction_groups;
  instruction_groups.reserve(end - start);
  for (size_t i = start; i < end; ++i) {
    instruction_groups.push_back(all_instruction_groups[i]);
  }

  // 3. Autotune instructions for this shard. Use cached configs if available,
  // otherwise get and cache the best config.
  VLOG(1) << "Shard " << my_shard_index << "/" << total_shards
          << ": finding configs for " << instruction_groups.size() << "/"
          << all_instruction_groups.size() << " unique instructions ";

  ABSL_ASSIGN_OR_RETURN(std::vector<Config> configs,
                        GetConfigsForAll(instruction_groups));

  std::vector<const HloInstruction*> autotuned_instructions;
  autotuned_instructions.reserve(instruction_groups.size());
  for (int i = 0; i < instruction_groups.size(); ++i) {
    autotuned_instructions.push_back(instruction_groups[i][0]);
  }
  if (autotuner_ != nullptr) {
    ABSL_RETURN_IF_ERROR(autotuner_->DumpTuningLogs());
  }

  // 4. Store the results for this shard as a serialized string to the KV store.
  KeyValueStoreInterface& kv_store = *sharding_kv_store.key_value_store;
  const std::string local_key =
      GetKvStoreKey(module, my_shard_index, orchestrator_->codegen_backends(),
                    options_.use_new_cache_format);
  std::string local_results;
  if (!autotuned_instructions.empty()) {
    ABSL_ASSIGN_OR_RETURN(local_results, optimal_config_cache_->Serialize(
                                             autotuned_instructions));
  }
  absl::StatusOr<std::string> stored_result = kv_store.TryGet(local_key);
  if (stored_result.status().code() == absl::StatusCode::kNotFound) {
    VLOG(2) << "Storing results for " << local_key;
    absl::Status set_result = kv_store.Set(local_key, local_results);
    if (absl::IsAlreadyExists(set_result)) {
      VLOG(2) << "Shard " << my_shard_index << " tried to store results at "
              << local_key << " but lost a race to do so";
    } else if (!set_result.ok()) {
      return set_result;
    } else {
      VLOG(2) << "Shard " << my_shard_index << " stored results at "
              << local_key;
    }
  } else if (!stored_result.ok()) {
    return stored_result.status();
  } else {
    VLOG(2) << "Results already exist for " << local_key << ", skipping store.";
  }

  // 5. Load the autotune results of other shards from the KV store and update
  // the current shard's cache by deserializing the results.
  for (int i = 0; i < total_shards; ++i) {
    if (i == my_shard_index) {
      continue;
    }
    const std::string remote_key =
        GetKvStoreKey(module, i, orchestrator_->codegen_backends(),
                      options_.use_new_cache_format);
    VLOG(2) << "Shard " << my_shard_index << ": waiting for results from shard "
            << i << " / " << total_shards << " at " << remote_key;
    // TODO(b/361009609): reset to infinite duration once issue with MPI is
    // fixed. https://github.com/google/jax/issues/22995.
    ABSL_ASSIGN_OR_RETURN(std::string remote_results,
                          kv_store.Get(remote_key, absl::Hours(24)));
    if (!remote_results.empty()) {
      ABSL_RETURN_IF_ERROR(optimal_config_cache_->Deserialize(remote_results));
    }
  }

  // 6. Apply the results to all candidate instructions, must be already in
  // cache_ due to step 3 and 5 above.
  for (auto& instruction_group : all_instruction_groups) {
    CHECK(!instruction_group.empty());
    std::optional<Config> cached_config = LookUp(instruction_group[0]);
    if (!cached_config.has_value()) {
      return absl::InternalError(absl::StrCat(
          "Autotuning failed for HLO: ", instruction_group[0]->ToString(),
          ". No configuration found in cache after synchronizing results "
          "across all shards."));
    }
    if (options_.dump_hlos) {
      ABSL_RETURN_IF_ERROR(DumpHlo(*instruction_group[0], *cached_config));
    }
    for (auto* instr : instruction_group) {
      ABSL_RETURN_IF_ERROR(orchestrator_->ApplyConfig(*instr, *cached_config));
    }
  }

  return absl::OkStatus();
}

absl::Status ConfigAssigner::AssignConfig(HloInstruction* instr) {
  ABSL_ASSIGN_OR_RETURN(std::vector<Config> configs,
                        GetConfigsForAll({{instr}}));
  if (options_.dump_hlos) {
    ABSL_RETURN_IF_ERROR(DumpHlo(*instr, configs[0]));
  }
  ABSL_RETURN_IF_ERROR(orchestrator_->ApplyConfig(*instr, configs[0]));
  if (autotuner_ != nullptr) {
    ABSL_RETURN_IF_ERROR(autotuner_->DumpTuningLogs());
  }
  return absl::OkStatus();
}

absl::StatusOr<std::optional<ConfigAssigner::Config>>
ConfigAssigner::GetForcedOrCachedConfig(const HloInstruction* instr) {
  if (VLOG_IS_ON(1)) {
    HloPrintOptions print_options;
    if (VLOG_IS_ON(4)) {
      print_options.set_print_subcomputation_mode(
          HloPrintOptions::PrintSubcomputationMode::kFullBodies);
    }
    VLOG(1) << "Getting config for HLO: " << instr->ToString(print_options);
  }
  if (forced_config_.has_value()) {
    VLOG(1) << "Using forced config: "
            << forced_config_->codegen_backend->name() << " : "
            << forced_config_->backend_config->ShortDebugString();
    return Config{
        forced_config_->codegen_backend,
        std::make_unique<BackendConfig>(*forced_config_->backend_config)};
  }
  std::optional<Config> cached_config = LookUp(instr);
  if (cached_config.has_value()) {
    VLOG(1) << "Using cached config: " << cached_config->ToString();
    return std::move(cached_config);
  }

  if (options_.expect_all_instructions_in_cache) {
    absl::Status s = absl::NotFoundError(absl::StrCat(
        "No cached config found for HLO instr: ", instr->ToString()));
    tsl::errors::InsertPayloads(
        s, {{std::string(gpu::kAutotuneCacheRequiredErrorPayloadKey), ""}});
    return s;
  }

  return std::nullopt;
}

tsl::Future<std::optional<ConfigAssigner::Config>>
ConfigAssigner::GetConfigUsingEstimations(const HloInstruction* instr) {
  if (options_.backends_to_prefer_estimated_configs.empty()) {
    return std::nullopt;
  }
  absl::StatusOr<std::vector<Config>> configs = GetEstimatedConfigs(instr);
  if (!configs.ok()) {
    VLOG(1) << "Failed to find compilable estimated config: "
            << configs.status();
    return std::nullopt;
  }

  if (configs->empty()) {
    VLOG(2) << "No estimated configs, skipping";
    return std::nullopt;
  }

  // Under fast autotune, BLOCK_LEVEL_EMITTER estimated configs are already
  // validated for tiling/SMEM legality by the backend and cost model; return
  // the top-ranked config directly instead of compiling & discarding every
  // candidate before cuDNN autotuning can even begin.
  if (FastAutotuneEnabled() && !options_.compile_all_supported_configs &&
      configs->front().codegen_backend->backend() ==
          autotuner::Backend::BLOCK_LEVEL_EMITTER) {
    Config top_config = std::move(configs->front());
    if (options_.allow_autotuning) {
      if (absl::Status s = Insert(instr, top_config); !s.ok()) {
        return tsl::Future<std::optional<Config>>(std::move(s));
      }
    }
    return std::optional<Config>(std::move(top_config));
  }

  // Compile on the thread pool so that instructions compile in parallel.
  // With compile_all_supported_configs, GetFirstCompilableConfig awaits the
  // thread pool itself, which must not be done from a pool thread.
  tsl::Executor* executor =
      thread_pool_ != nullptr && !options_.compile_all_supported_configs
          ? thread_pool_->AsExecutor()
          : &tsl::InlineExecutor::Instance();
  return tsl::MakeFutureOn(
      *executor,
      [this, instr, configs = std::move(*configs)]() mutable
          -> absl::StatusOr<std::optional<Config>> {
        absl::StatusOr<Config> config =
            GetFirstCompilableConfig(instr, std::move(configs));
        if (!config.ok()) {
          VLOG(1) << "Failed to find compilable estimated config: "
                  << config.status();
          return std::nullopt;
        }
        // TODO (b/577053481): Estimated configs may be interpreted as tuned
        // configs with the current caching approach. We need to distinguish
        // them
        if (options_.allow_autotuning) {
          ABSL_RETURN_IF_ERROR(Insert(instr, *config));
        }
        return std::move(*config);
      });
}

tsl::Future<ConfigAssigner::Config> ConfigAssigner::GetTunedOrFallbackConfig(
    const HloInstruction* instr) {
  // TODO (b/446870267): Improve the cache fallback logic as we move to offline
  // autotuning.
  // Autotuning disabled, pick the first config that compiles
  if (!options_.allow_autotuning) {
    return GetFirstCompilableConfigOrDefault(instr);
  }

  TF_RET_CHECK(autotuner_ != nullptr)
      << "Cannot autotune HLO: " << instr->ToString()
      << ". Autotuner is not initialized.";
  VLOG(1) << "Getting tuned config for HLO: " << instr->ToString();
  return autotuner_->GetTunedConfig(instr).Map(
      [this, instr](Config config) -> absl::StatusOr<Config> {
        ABSL_RETURN_IF_ERROR(Insert(instr, config));
        return std::move(config);
      });
}

absl::StatusOr<ConfigAssigner::Config> ConfigAssigner::GetFirstCompilableConfig(
    const HloInstruction* instr, std::vector<Config> supported_configs) {
  if (options_.compile_all_supported_configs) {
    tsl::Future<std::vector<CodegenOrchestrator::MaybeExecutableCandidate>>
        maybe_candidates = orchestrator_->CompileAll(
            *instr, std::move(supported_configs), thread_pool_);
    ABSL_ASSIGN_OR_RETURN(
        std::vector<CodegenOrchestrator::MaybeExecutableCandidate> candidates,
        std::move(maybe_candidates).Await());
    for (auto& candidate : candidates) {
      if (candidate.executable.ok()) {
        VLOG(1) << "Using first compilable config after compiling all supported"
                   " configs: "
                << candidate.config.ToString();
        return std::move(candidate.config);
      }
    }
  } else {
    for (Config& config : supported_configs) {
      auto executable = orchestrator_->Compile(*instr, config);
      if (executable.ok()) {
        VLOG(1) << "Using first compilable config: " << config.ToString();
        return std::move(config);
      }
    }
  }

  return absl::NotFoundError(
      "All supported configs failed to compile for HLO.");
}

absl::StatusOr<std::vector<ConfigAssigner::Config>>
ConfigAssigner::GetEstimatedConfigs(const HloInstruction* instr) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<CodegenOrchestrator::EstimatedConfig> estimated_configs,
      orchestrator_->GetSupportedConfigsWithEstimates(
          *instr, options_.backends_to_prefer_estimated_configs));

  // Order estimated configs putting configs with estimates first.
  absl::c_stable_sort(estimated_configs,
                      [](const CodegenOrchestrator::EstimatedConfig& a,
                         const CodegenOrchestrator::EstimatedConfig& b) {
                        if (a.estimated_runtime.has_value() &&
                            b.estimated_runtime.has_value()) {
                          return *a.estimated_runtime < *b.estimated_runtime;
                        }
                        return a.estimated_runtime.has_value();
                      });

  std::vector<Config> configs;
  configs.reserve(estimated_configs.size());
  for (auto& config : estimated_configs) {
    if (!config.estimated_runtime.has_value()) {
      break;
    }
    configs.push_back(std::move(config.config));
  }
  return configs;
}

absl::StatusOr<ConfigAssigner::Config>
ConfigAssigner::GetFirstCompilableConfigOrDefault(const HloInstruction* instr) {
  std::optional<autotuner::Backend> default_backend;
  if (options_.default_backend_fn) {
    default_backend = options_.default_backend_fn(*instr);
  }
  absl::StatusOr<std::vector<Config>> supported_configs =
      orchestrator_->GetSupportedConfigs(*instr);
  if (default_backend.has_value() && supported_configs.ok()) {
    // Move the configs of `default_backend` to the front, keeping the order
    // within each backend, so that they are tried first.
    absl::c_stable_partition(*supported_configs, [&](const Config& config) {
      return config.codegen_backend->backend() == *default_backend;
    });
  }
  std::optional<absl::StatusOr<Config>> default_config;
  // If there is only one candidate and it matches the default config, we will
  // return it whether compilation succeeds or falls back to the default, so
  // skip the compilation check.
  if (!options_.compile_all_supported_configs && supported_configs.ok() &&
      supported_configs->size() == 1) {
    default_config = orchestrator_->GetDefaultConfig(*instr);
    if (default_config->ok() &&
        SameConfig(**default_config, (*supported_configs)[0])) {
      VLOG(1) << "Skipping compilation check for sole config matching default: "
              << (*supported_configs)[0].ToString();
      return std::move((*supported_configs)[0]);
    }
  }
  absl::StatusOr<Config> supported_config =
      supported_configs.ok()
          ? GetFirstCompilableConfig(instr, std::move(*supported_configs))
          : supported_configs.status();
  if (supported_config.ok()) {
    return supported_config;
  }

  if (!default_config.has_value()) {
    default_config = orchestrator_->GetDefaultConfig(*instr);
  }
  if (default_config->ok()) {
    VLOG(1) << "Using default config: " << (*default_config)->ToString();
    return std::move(*default_config);
  }

  VLOG(1) << "Failed to get default config: " << default_config->status();
  return absl::InternalError(absl::StrCat(
      "No supported config found for HLO: ", instr->ToString(),
      "; Supported configs status: ", supported_config.status().ToString(),
      "; Default config status: ", default_config->status().ToString()));
}

std::optional<ConfigAssigner::Config> ConfigAssigner::LookUp(
    const HloInstruction* instr) const {
  if (optimal_config_cache_ == nullptr) {
    return std::nullopt;
  }
  auto cached_config = optimal_config_cache_->Lookup(instr);
  if (!cached_config.has_value()) {
    return std::nullopt;
  }
  VLOG(1) << "Found cached config for HLO: " << instr->ToString();
  for (const auto& codegen_backend : orchestrator_->codegen_backends()) {
    if (codegen_backend->backend() == cached_config->codegen_backend) {
      auto backend_config =
          std::make_unique<BackendConfig>(cached_config->backend_config);
      return Config{codegen_backend.get(), std::move(backend_config)};
    }
  }
  LOG(WARNING) << "Ignoring cached config from backend "
               << Backend_Name(cached_config->codegen_backend) << " for HLO '"
               << instr->ToString() << "'"
               << ", because this backend is not registered with the "
                  "autotuner.";
  return std::nullopt;
}

absl::Status ConfigAssigner::Insert(const HloInstruction* instr,
                                    const ConfigAssigner::Config& config) {
  if (optimal_config_cache_ == nullptr) {
    return absl::OkStatus();
  }
  AutotunerCacheInterface::Config cached_config;
  cached_config.codegen_backend = config.codegen_backend->backend();
  cached_config.backend_config = *config.backend_config;
  return optimal_config_cache_->Insert(instr, cached_config);
}

std::vector<ConfigAssigner::Config> ConfigAssigner::PrepareTierBCandidates(
    const HloInstruction* instr, const Config& bucket_winner) const {
  return BuildTierBCandidates(instr, bucket_winner).candidates;
}

absl::StatusOr<std::vector<ConfigAssigner::Config>>
ConfigAssigner::GetConfigsForAll(
    const std::vector<InstructionGroup>& instruction_groups) {
  const size_t num_groups = instruction_groups.size();
  std::vector<tsl::Future<std::optional<Config>>> non_tuned_configs;
  non_tuned_configs.reserve(num_groups);
  for (const InstructionGroup& instr_group : instruction_groups) {
    const HloInstruction* instr = instr_group[0];
    // First we attempt to get a forced or cached config.
    // This is done synchronously.
    // An error here signifies config assignment error.
    absl::StatusOr<std::optional<Config>> config =
        GetForcedOrCachedConfig(instr);
    if (!config.ok() || config->has_value()) {
      non_tuned_configs.push_back(std::move(config));
      continue;
    }

    // If applicable, use the estimated config.
    // The candidate configs may be compiled on the thread pool.
    non_tuned_configs.push_back(GetConfigUsingEstimations(instr));
  }

  // Fixed-size result vector so pointers to resolved Configs remain stable
  // across phases.
  std::vector<std::optional<absl::StatusOr<Config>>> resolved(num_groups);
  std::vector<size_t> unresolved_indices;
  for (size_t i = 0; i < num_groups; ++i) {
    absl::StatusOr<std::optional<Config>> config =
        std::move(non_tuned_configs[i]).Await();
    if (!config.ok()) {
      resolved[i].emplace(config.status());
      continue;
    }
    if (config->has_value()) {
      resolved[i].emplace(std::move(**config));
      continue;
    }
    unresolved_indices.push_back(i);
  }

  if (!unresolved_indices.empty()) {
    if (!options_.allow_autotuning || !options_.similarity_key_fn) {
      std::vector<std::pair<size_t, tsl::Future<Config>>> future_configs;
      future_configs.reserve(unresolved_indices.size());
      for (size_t i : unresolved_indices) {
        // Tuning can happen on the thread pool but must be started from this
        // thread because some backends' GetSupportedConfigs are not
        // thread-safe.
        future_configs.push_back(
            {i, GetTunedOrFallbackConfig(instruction_groups[i][0])});
      }
      for (auto& [i, future] : future_configs) {
        resolved[i].emplace(std::move(future).Await());
      }
    } else {
      // Cross-kernel autotuning config sharing (Tier A exact + Tier B bucket).
      std::vector<std::optional<SimilarityInfo>> sim_infos(num_groups);
      for (size_t i = 0; i < num_groups; ++i) {
        sim_infos[i] = options_.similarity_key_fn(*instruction_groups[i][0]);
      }

      absl::flat_hash_map<std::string, const Config*> exact_winners;
      absl::flat_hash_map<std::string, const Config*> bucket_winners;
      absl::flat_hash_set<std::string> claimed_exact;
      absl::flat_hash_set<std::string> claimed_bucket;

      // Seed winners from already-cached / estimated configs.
      for (size_t i = 0; i < num_groups; ++i) {
        if (!resolved[i].has_value() || !resolved[i]->ok() ||
            !sim_infos[i].has_value()) {
          continue;
        }
        const Config* cfg_ptr = &(**resolved[i]);
        if (!sim_infos[i]->exact_key.empty()) {
          exact_winners.try_emplace(sim_infos[i]->exact_key, cfg_ptr);
          claimed_exact.insert(sim_infos[i]->exact_key);
        }
        if (!sim_infos[i]->bucket_key.empty()) {
          bucket_winners.try_emplace(sim_infos[i]->bucket_key, cfg_ptr);
          claimed_bucket.insert(sim_infos[i]->bucket_key);
        }
      }

      std::vector<size_t> phase1_indices;
      std::vector<size_t> tier_b_followers;
      std::vector<size_t> tier_a_followers;
      for (size_t i : unresolved_indices) {
        const std::optional<SimilarityInfo>& sim = sim_infos[i];
        if (!sim.has_value() ||
            (sim->exact_key.empty() && sim->bucket_key.empty())) {
          phase1_indices.push_back(i);
        } else if (!sim->exact_key.empty() &&
                   claimed_exact.contains(sim->exact_key)) {
          tier_a_followers.push_back(i);
        } else if (!sim->bucket_key.empty() &&
                   claimed_bucket.contains(sim->bucket_key)) {
          tier_b_followers.push_back(i);
          if (!sim->exact_key.empty()) {
            claimed_exact.insert(sim->exact_key);
          }
        } else {
          phase1_indices.push_back(i);
          if (!sim->exact_key.empty()) {
            claimed_exact.insert(sim->exact_key);
          }
          if (!sim->bucket_key.empty()) {
            claimed_bucket.insert(sim->bucket_key);
          }
        }
      }

      VLOG(1) << "Config sharing plan for " << unresolved_indices.size()
              << " uncached groups: " << phase1_indices.size()
              << " Phase-1 representatives, " << tier_b_followers.size()
              << " Tier-B bucket siblings, " << tier_a_followers.size()
              << " Tier-A exact siblings.";

      // Phase 1: Tune unbucketed instructions and 1 representative per bucket.
      std::vector<std::pair<size_t, tsl::Future<Config>>> phase1_futures;
      phase1_futures.reserve(phase1_indices.size());
      for (size_t i : phase1_indices) {
        phase1_futures.push_back(
            {i, GetTunedOrFallbackConfig(instruction_groups[i][0])});
      }
      for (auto& [i, future] : phase1_futures) {
        resolved[i].emplace(std::move(future).Await());
        if (resolved[i]->ok() && sim_infos[i].has_value()) {
          const Config* cfg_ptr = &(**resolved[i]);
          if (!sim_infos[i]->exact_key.empty()) {
            exact_winners.try_emplace(sim_infos[i]->exact_key, cfg_ptr);
          }
          if (!sim_infos[i]->bucket_key.empty()) {
            bucket_winners.try_emplace(sim_infos[i]->bucket_key, cfg_ptr);
          }
        }
      }

      // Phase 2: Resolve Tier B bucket siblings (prepare candidates on main
      // thread, verify compilation in parallel on thread pool).
      tsl::Executor* executor = thread_pool_ != nullptr
                                    ? thread_pool_->AsExecutor()
                                    : &tsl::InlineExecutor::Instance();
      std::vector<std::pair<size_t, tsl::Future<Config>>> tier_b_futures;
      std::vector<size_t> fallback_indices;
      for (size_t i : tier_b_followers) {
        const HloInstruction* instr = instruction_groups[i][0];
        auto it = bucket_winners.find(sim_infos[i]->bucket_key);
        if (it == bucket_winners.end()) {
          fallback_indices.push_back(i);
          continue;
        }
        const Config* winner_ptr = it->second;
        // TritonBackend::GetSupportedConfigs is thread-safe (read-only +
        // MlirContextPool), so when FastAutotuneEnabled() is active and a
        // thread pool is available, run Triton Tier-B candidate selection in
        // parallel instead of serially on the main thread.
        if (FastAutotuneEnabled() && thread_pool_ != nullptr &&
            winner_ptr->codegen_backend != nullptr &&
            winner_ptr->codegen_backend->backend() ==
                autotuner::Backend::TRITON) {
          tier_b_futures.push_back(
              {i, tsl::MakeFutureOn(
                      *executor,
                      [this, instr, winner_ptr]() -> absl::StatusOr<Config> {
                        TierBCandidates tier_b =
                            BuildTierBCandidates(instr, *winner_ptr);
                        if (tier_b.candidates.empty()) {
                          return absl::NotFoundError(
                              "No Tier-B shared candidates found.");
                        }
                        if (tier_b.skip_compile_verification &&
                            tier_b.candidates.size() == 1) {
                          VLOG(1) << "Tier-B direct validated config for "
                                  << instr->name() << ": "
                                  << tier_b.candidates[0].ToString();
                          return std::move(tier_b.candidates[0]);
                        }
                        for (Config& candidate : tier_b.candidates) {
                          if (orchestrator_->Compile(*instr, candidate).ok()) {
                            VLOG(1) << "Tier-B shared config compiled for "
                                    << instr->name() << ": "
                                    << candidate.ToString();
                            return std::move(candidate);
                          }
                        }
                        return absl::NotFoundError(
                            "All Tier-B shared candidates failed to compile.");
                      })});
          continue;
        }
        TierBCandidates tier_b = BuildTierBCandidates(instr, *winner_ptr);
        if (tier_b.candidates.empty()) {
          fallback_indices.push_back(i);
          continue;
        }
        // Apply directly without a redundant Phase-2 Compile check when the
        // candidate is already validated verbatim by GetSupportedConfigs
        // (CUBLASLT / CUBLASLT_FISSION rank-0 or a TRITON config from
        // GetSupportedConfigs).
        if (tier_b.skip_compile_verification &&
            tier_b.candidates.size() == 1) {
          VLOG(1) << "Tier-B direct validated config for " << instr->name()
                  << ": " << tier_b.candidates[0].ToString();
          absl::Status insert_status = Insert(instr, tier_b.candidates[0]);
          if (!insert_status.ok()) {
            resolved[i].emplace(insert_status);
          } else {
            resolved[i].emplace(std::move(tier_b.candidates[0]));
            if (!sim_infos[i]->exact_key.empty()) {
              exact_winners.try_emplace(sim_infos[i]->exact_key,
                                        &(**resolved[i]));
            }
          }
          continue;
        }
        tier_b_futures.push_back(
            {i, tsl::MakeFutureOn(
                    *executor,
                    [this, instr,
                     candidates = std::move(tier_b.candidates)]() mutable
                        -> absl::StatusOr<Config> {
                      for (Config& candidate : candidates) {
                        if (orchestrator_->Compile(*instr, candidate).ok()) {
                          VLOG(1) << "Tier-B shared config compiled for "
                                  << instr->name() << ": "
                                  << candidate.ToString();
                          return std::move(candidate);
                        }
                      }
                      return absl::NotFoundError(
                          "All Tier-B shared candidates failed to compile.");
                    })});
      }
      for (auto& [i, future] : tier_b_futures) {
        absl::StatusOr<Config> cfg = std::move(future).Await();
        if (!cfg.ok()) {
          VLOG(1) << "Tier-B sharing failed for "
                  << instruction_groups[i][0]->name()
                  << "; falling back to normal tuning.";
          fallback_indices.push_back(i);
          continue;
        }
        absl::Status insert_status = Insert(instruction_groups[i][0], *cfg);
        if (!insert_status.ok()) {
          resolved[i].emplace(insert_status);
          continue;
        }
        resolved[i].emplace(std::move(*cfg));
        if (!sim_infos[i]->exact_key.empty()) {
          exact_winners.try_emplace(sim_infos[i]->exact_key, &(**resolved[i]));
        }
      }

      // Phase 3: Normal tuning fallback for any Tier B sibling that could not
      // derive or compile a shared config.
      if (!fallback_indices.empty()) {
        std::vector<std::pair<size_t, tsl::Future<Config>>> fallback_futures;
        fallback_futures.reserve(fallback_indices.size());
        for (size_t i : fallback_indices) {
          fallback_futures.push_back(
              {i, GetTunedOrFallbackConfig(instruction_groups[i][0])});
        }
        for (auto& [i, future] : fallback_futures) {
          resolved[i].emplace(std::move(future).Await());
          if (resolved[i]->ok() && sim_infos[i].has_value() &&
              !sim_infos[i]->exact_key.empty()) {
            exact_winners.try_emplace(sim_infos[i]->exact_key,
                                      &(**resolved[i]));
          }
        }
      }

      // Phase 4: Resolve Tier A exact siblings (0 compiles, 0 profiling).
      std::vector<size_t> tier_a_fallback_indices;
      for (size_t i : tier_a_followers) {
        auto it = exact_winners.find(sim_infos[i]->exact_key);
        if (it == exact_winners.end()) {
          tier_a_fallback_indices.push_back(i);
          continue;
        }
        Config cloned = CloneConfig(*it->second);
        VLOG(1) << "Tier-A exact config reused for "
                << instruction_groups[i][0]->name() << ": "
                << cloned.ToString();
        absl::Status insert_status = Insert(instruction_groups[i][0], cloned);
        if (!insert_status.ok()) {
          resolved[i].emplace(insert_status);
        } else {
          resolved[i].emplace(std::move(cloned));
        }
      }
      if (!tier_a_fallback_indices.empty()) {
        std::vector<std::pair<size_t, tsl::Future<Config>>> fallback_futures;
        fallback_futures.reserve(tier_a_fallback_indices.size());
        for (size_t i : tier_a_fallback_indices) {
          fallback_futures.push_back(
              {i, GetTunedOrFallbackConfig(instruction_groups[i][0])});
        }
        for (auto& [i, future] : fallback_futures) {
          resolved[i].emplace(std::move(future).Await());
        }
      }
    }
  }

  absl::Status combined_status = absl::OkStatus();
  int num_failures = 0;
  for (size_t i = 0; i < num_groups; ++i) {
    CHECK(resolved[i].has_value());
    combined_status.Update(resolved[i]->status());
    if (!resolved[i]->ok()) {
      LOG(ERROR)
          << "Could not get config for HLO: "
          << instruction_groups[i][0]->ToString(
                 HloPrintOptions().set_print_subcomputation_mode(
                     HloPrintOptions::PrintSubcomputationMode::kFullBodies))
          << ". Status: " << resolved[i]->status();
      num_failures++;
    }
  }

  if (!combined_status.ok() && num_failures > 1) {
    return tsl::errors::CreateWithUpdatedMessage(
        combined_status,
        absl::StrCat(
            "Failed to get configs for: ", num_failures, " out of ",
            num_groups,
            " instructions. See logs for all failures. Example failure: \n",
            combined_status.message()));
  }
  ABSL_RETURN_IF_ERROR(combined_status);

  std::vector<Config> configs;
  configs.reserve(num_groups);
  for (auto& config_or : resolved) {
    if (config_or->ok()) {
      configs.push_back(std::move(**config_or));
    }
  }
  return configs;
}

absl::Status ConfigAssigner::DumpHlo(const HloInstruction& instr,
                                     const Config& config) {
  const HloModule* parent_module = instr.GetModule();
  std::unique_ptr<HloModule> module = ExtractInstructionIntoNewModule(instr);
  module->set_name(std::string(instr.name()));
  HloPrintOptions print_options =
      HloPrintOptions().set_print_large_constants(true);
  // To stay within filename limits.
  constexpr size_t kMaxInstructionNameLength = 120;
  std::string id =
      absl::StrCat("autotuner_", dump_counter_++, ".",
                   instr.name().substr(0, kMaxInstructionNameLength), ".",
                   AutotuneFingerprintToString(GetHloFingerprint(instr)));
  DumpToFileInDirOrStdout(*parent_module, "", absl::StrCat(id, ".before.txt"),
                          module->ToString(print_options));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ABSL_RETURN_IF_ERROR(orchestrator_->ApplyConfig(*root, config));
  DumpToFileInDirOrStdout(*parent_module, "", absl::StrCat(id, ".after.txt"),
                          module->ToString(print_options));
  return absl::OkStatus();
}

std::string ConfigAssigner::Options::ToString() const {
  std::string backends = absl::StrJoin(
      backends_to_prefer_estimated_configs, ", ",
      [](std::string* out, autotuner::Backend backend) {
        absl::StrAppend(out, "\"", autotuner::Backend_Name(backend), "\"");
      });
  return absl::StrFormat(
      R"json({
  "expect_all_instructions_in_cache": %v,
  "allow_autotuning": %v,
  "backends_to_prefer_estimated_configs": [%s],
  "dump_hlos": %v,
  "use_new_cache_format": %v,
  "compile_all_supported_configs": %v,
  "force_config": "%s"
})json",
      expect_all_instructions_in_cache, allow_autotuning, backends, dump_hlos,
      use_new_cache_format, compile_all_supported_configs, force_config);
}

AutotunerCacheInterface::CacheStats ConfigAssigner::GetCacheStats() const {
  if (optimal_config_cache_ == nullptr) {
    return {};
  }
  return optimal_config_cache_->GetCacheStats();
}

}  // namespace xla

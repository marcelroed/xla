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

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/clone_broadcast_for_mutators.h"
#include "xla/hlo/transforms/hlo_graph_analyzer.h"
#include "xla/hlo/transforms/preopt_hlo_cleanup.h"
#include "xla/hlo/transforms/scan_tape_remat.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/unrolled_subgraph_outliner.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_verifier.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/command_line_flags.h"
#include "tsl/platform/init_main.h"

namespace {

struct CliOptions {
  std::string input_path;
  std::string input_format = "hlo";
  std::string out_proto_path;
  std::string out_text_path;
  std::string analyze_json_path;
  bool analyze = false;
  bool auto_preprocess = false;
  bool scan_tape_remat = false;
  bool preopt_cleanup = false;
  bool clone_broadcast = false;
  bool outline_unrolled = false;
  bool all = false;
  bool verify = true;
  int min_outline_ops = 32;
  int min_outline_occurrences = 3;
  int min_outline_saved_ops = 128;
  int max_outline_output_mb = 128;
};

absl::Status RunMain(const CliOptions& opts) {
  std::unique_ptr<xla::HloModule> module;
  if (opts.input_format == "proto") {
    std::string raw;
    ABSL_RETURN_IF_ERROR(
        tsl::ReadFileToString(tsl::Env::Default(), opts.input_path, &raw));
    xla::HloModuleProto proto;
    if (!proto.ParseFromString(raw)) {
      return absl::InvalidArgumentError("Failed to parse HloModuleProto");
    }
    ABSL_ASSIGN_OR_RETURN(
        auto config,
        xla::HloModule::CreateModuleConfigFromProto(proto, xla::DebugOptions()));
    ABSL_ASSIGN_OR_RETURN(module,
                          xla::HloModule::CreateFromProto(proto, config));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        module, xla::LoadModuleFromFile(opts.input_path, opts.input_format));
  }

  xla::UnrolledSubgraphOutlinerConfig outliner_cfg;
  outliner_cfg.min_block_ops = opts.min_outline_ops;
  outliner_cfg.min_occurrences = opts.min_outline_occurrences;
  outliner_cfg.min_total_saved_ops = opts.min_outline_saved_ops;
  outliner_cfg.max_output_bytes_per_block =
      opts.max_outline_output_mb > 0
          ? static_cast<int64_t>(opts.max_outline_output_mb) * 1024 * 1024
          : 0;

  bool run_scan_tape_remat = opts.scan_tape_remat || opts.all;
  bool run_preopt_cleanup = opts.preopt_cleanup || opts.all;
  bool run_clone_broadcast = opts.clone_broadcast || opts.all;
  bool run_outline_unrolled = opts.outline_unrolled || opts.all;

  if (opts.analyze || !opts.analyze_json_path.empty() || opts.auto_preprocess) {
    xla::HloGraphAnalyzerConfig analyzer_cfg;
    analyzer_cfg.outliner_config = outliner_cfg;
    xla::HloGraphAnalyzer analyzer(analyzer_cfg);
    ABSL_ASSIGN_OR_RETURN(xla::HloGraphAnalysisReport rep,
                          analyzer.Analyze(*module));

    if (opts.analyze) {
      std::cout << rep.ToString() << std::flush;
    }
    if (!opts.analyze_json_path.empty()) {
      ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(
          tsl::Env::Default(), opts.analyze_json_path, rep.ToJson()));
      std::cerr << "[hlo-preprocess] wrote analysis JSON to "
                << opts.analyze_json_path << "\n";
    }
    if (opts.auto_preprocess) {
      std::cerr << "[hlo-preprocess] --auto pass selection ("
                << rep.RecommendedPasses().size() << " recommendation(s)):\n";
      for (const xla::PassRecommendation& rec : rep.RecommendedPasses()) {
        std::cerr << "  - " << rec.pass_name << " [confidence="
                  << xla::ConfidenceToString(rec.confidence)
                  << ", auto=" << (rec.auto_applicable ? "yes" : "no")
                  << "]: " << rec.estimated_impact << "\n";
        if (!rec.auto_applicable) {
          continue;
        }
        if (rec.pass_name == "scan-tape-remat") {
          run_scan_tape_remat = true;
        } else if (rec.pass_name == "preopt-hlo-cleanup") {
          run_preopt_cleanup = true;
        } else if (rec.pass_name == "clone-broadcast-for-mutators") {
          run_clone_broadcast = true;
        } else if (rec.pass_name == "unrolled-subgraph-outliner") {
          run_outline_unrolled = true;
        }
      }
      if (!rep.loop_invariant_while_findings.empty() ||
          rep.lossless_chained_converts > 0) {
        run_preopt_cleanup = true;
      }
    }
  }

  bool changed = false;
  if (run_preopt_cleanup) {
    xla::PreoptHloCleanupPass pass;
    ABSL_ASSIGN_OR_RETURN(bool c, pass.Run(module.get()));
    changed |= c;
    std::cerr << "[hlo-preprocess] preopt_cleanup changed=" << c << "\n";
  }
  if (run_scan_tape_remat) {
    xla::ScanTapeRematPass pass;
    ABSL_ASSIGN_OR_RETURN(bool c, pass.Run(module.get()));
    changed |= c;
    std::cerr << "[hlo-preprocess] scan_tape_remat changed=" << c << "\n";
  }
  if (run_clone_broadcast) {
    xla::CloneBroadcastForMutatorsPass pass;
    ABSL_ASSIGN_OR_RETURN(bool c, pass.Run(module.get()));
    changed |= c;
    std::cerr << "[hlo-preprocess] clone_broadcast changed=" << c << "\n";
  }
  if (run_outline_unrolled) {
    xla::UnrolledSubgraphOutliner pass(outliner_cfg);
    ABSL_ASSIGN_OR_RETURN(bool c, pass.Run(module.get()));
    changed |= c;
    std::cerr << "[hlo-preprocess] outline_unrolled changed=" << c << " ("
              << pass.last_outlined_blocks().size() << " group(s))\n";
    for (const xla::OutlinedBlockSummary& blk : pass.last_outlined_blocks()) {
      std::cerr << absl::StrFormat(
          "  - %s: %dx %d ops (raw %d), %d inputs, outputs %d -> %d "
          "materialized (%.2f -> %.2f MB, evicted_sinks=%d, remat_outputs=%d, "
          "saved=%d ops)\n",
          blk.outlined_callee_name, blk.instance_count, blk.pruned_block_ops,
          blk.raw_block_ops, blk.input_count, blk.raw_output_count,
          blk.materialized_output_count, blk.raw_output_bytes / 1e6,
          blk.materialized_output_bytes / 1e6, blk.evicted_sink_ops,
          blk.rematerialized_boundary_outputs, blk.estimated_saved_ops);
    }
  }
  if (changed) {
    xla::HloDCE dce;
    ABSL_RETURN_IF_ERROR(dce.Run(module.get()).status());
  }

  if (opts.verify) {
    xla::HloVerifier verifier(/*layout_sensitive=*/false,
                              /*allow_mixed_precision=*/true);
    ABSL_RETURN_IF_ERROR(verifier.Run(module.get()).status());
    std::cerr << "[hlo-preprocess] HloVerifier PASSED\n";
  }

  if (!opts.out_proto_path.empty()) {
    std::string serialized;
    if (!module->ToProto().SerializeToString(&serialized)) {
      return absl::InternalError("Failed to serialize HloModuleProto");
    }
    ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(
        tsl::Env::Default(), opts.out_proto_path, serialized));
  }
  if (!opts.out_text_path.empty()) {
    ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(
        tsl::Env::Default(), opts.out_text_path, module->ToString()));
  }
  return absl::OkStatus();
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions opts;

  std::vector<tsl::Flag> flags = {
      tsl::Flag("input", &opts.input_path, "Input HLO file path."),
      tsl::Flag("format", &opts.input_format, "Input format: hlo or proto."),
      tsl::Flag("out_proto", &opts.out_proto_path,
                "Output binary HloModuleProto."),
      tsl::Flag("out_text", &opts.out_text_path, "Output HLO text file."),
      tsl::Flag("analyze", &opts.analyze,
                "Print automated HLO graph analysis & pass recommendations."),
      tsl::Flag("analyze_json", &opts.analyze_json_path,
                "Write structured HLO graph analysis report as JSON."),
      tsl::Flag("auto", &opts.auto_preprocess,
                "Automatically run all profitable recommended pre-processing "
                "passes discovered by HloGraphAnalyzer."),
      tsl::Flag("scan_tape_remat", &opts.scan_tape_remat,
                "Run ScanTapeRematPass."),
      tsl::Flag("preopt_cleanup", &opts.preopt_cleanup,
                "Run PreoptHloCleanupPass."),
      tsl::Flag("clone_broadcast", &opts.clone_broadcast,
                "Run CloneBroadcastForMutatorsPass."),
      tsl::Flag("outline_unrolled", &opts.outline_unrolled,
                "Run UnrolledSubgraphOutliner with frontier pruning."),
      tsl::Flag("all", &opts.all, "Run all pre-processing passes."),
      tsl::Flag("verify", &opts.verify,
                "Run HloVerifier after pre-processing."),
      tsl::Flag("min_outline_ops", &opts.min_outline_ops,
                "Minimum instructions per outlined block."),
      tsl::Flag("min_outline_occurrences", &opts.min_outline_occurrences,
                "Minimum isomorphic instances to outline."),
      tsl::Flag("min_outline_saved_ops", &opts.min_outline_saved_ops,
                "Profitability gate: minimum total saved ops."),
      tsl::Flag("max_outline_output_mb", &opts.max_outline_output_mb,
                "Profitability gate: max materialized output MiB per block "
                "(<=0 disables)."),
  };

  std::string usage = tsl::Flags::Usage(argv[0], flags);
  bool parsed = tsl::Flags::Parse(&argc, argv, flags);
  tsl::port::InitMain(usage.c_str(), &argc, &argv);
  if (!parsed || opts.input_path.empty()) {
    std::cerr << usage << "\n";
    return 1;
  }

  absl::Status st = RunMain(opts);
  if (!st.ok()) {
    std::cerr << "ERROR: " << st << "\n";
    return 2;
  }
  return 0;
}

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/hlo_preprocess_passes.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_verifier.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/command_line_flags.h"
#include "tsl/platform/init_main.h"

namespace {

absl::Status RunMain(const std::string& input_path,
                     const std::string& input_format,
                     const std::string& out_proto_path,
                     const std::string& out_text_path, bool analyze,
                     bool scan_tape_remat, bool clone_broadcast,
                     bool outline_unrolled, bool verify) {
  std::unique_ptr<xla::HloModule> module;
  if (input_format == "proto") {
    std::string raw;
    TF_RETURN_IF_ERROR(
        tsl::ReadFileToString(tsl::Env::Default(), input_path, &raw));
    xla::HloModuleProto proto;
    if (!proto.ParseFromString(raw)) {
      return absl::InvalidArgumentError("Failed to parse HloModuleProto");
    }
    TF_ASSIGN_OR_RETURN(
        auto config,
        xla::HloModule::CreateModuleConfigFromProto(proto, xla::DebugOptions()));
    TF_ASSIGN_OR_RETURN(module, xla::HloModule::CreateFromProto(proto, config));
  } else {
    TF_ASSIGN_OR_RETURN(module,
                        xla::LoadModuleFromFile(input_path, input_format));
  }

  if (analyze) {
    xla::HloDiagnosticReport rep = xla::AnalyzeHloModule(*module);
    std::cout << rep.ToString() << std::flush;
  }

  bool changed = false;
  if (scan_tape_remat) {
    xla::ScanTapeRematPass pass;
    TF_ASSIGN_OR_RETURN(bool c, pass.Run(module.get()));
    changed |= c;
    std::cerr << "[hlo-preprocess] scan_tape_remat changed=" << c << "\n";
  }
  if (clone_broadcast) {
    xla::CloneBroadcastForMutatorsPass pass;
    TF_ASSIGN_OR_RETURN(bool c, pass.Run(module.get()));
    changed |= c;
    std::cerr << "[hlo-preprocess] clone_broadcast changed=" << c << "\n";
  }
  if (outline_unrolled) {
    xla::UnrolledSubgraphOutlinerPass pass;
    TF_ASSIGN_OR_RETURN(bool c, pass.Run(module.get()));
    changed |= c;
    std::cerr << "[hlo-preprocess] outline_unrolled changed=" << c << "\n";
  }
  if (changed) {
    xla::HloDCE dce;
    TF_RETURN_IF_ERROR(dce.Run(module.get()).status());
  }

  if (verify) {
    xla::HloVerifier verifier(/*layout_sensitive=*/false,
                              /*allow_mixed_precision=*/true);
    TF_RETURN_IF_ERROR(verifier.Run(module.get()).status());
    std::cerr << "[hlo-preprocess] HloVerifier PASSED\n";
  }

  if (!out_proto_path.empty()) {
    std::string serialized;
    if (!module->ToProto().SerializeToString(&serialized)) {
      return absl::InternalError("Failed to serialize HloModuleProto");
    }
    TF_RETURN_IF_ERROR(tsl::WriteStringToFile(tsl::Env::Default(),
                                              out_proto_path, serialized));
  }
  if (!out_text_path.empty()) {
    TF_RETURN_IF_ERROR(tsl::WriteStringToFile(
        tsl::Env::Default(), out_text_path, module->ToString()));
  }
  return absl::OkStatus();
}

}  // namespace

int main(int argc, char** argv) {
  std::string input_path;
  std::string input_format = "hlo";
  std::string out_proto_path;
  std::string out_text_path;
  bool analyze = false;
  bool scan_tape_remat = false;
  bool clone_broadcast = false;
  bool outline_unrolled = false;
  bool all = false;
  bool verify = true;

  std::vector<tsl::Flag> flags = {
      tsl::Flag("input", &input_path, "Input HLO file path."),
      tsl::Flag("format", &input_format, "Input format: hlo or proto."),
      tsl::Flag("out_proto", &out_proto_path, "Output binary HloModuleProto."),
      tsl::Flag("out_text", &out_text_path, "Output HLO text file."),
      tsl::Flag("analyze", &analyze, "Print automated HLO diagnostic report."),
      tsl::Flag("scan_tape_remat", &scan_tape_remat,
                "Run ScanTapeRematPass."),
      tsl::Flag("clone_broadcast", &clone_broadcast,
                "Run CloneBroadcastForMutatorsPass."),
      tsl::Flag("outline_unrolled", &outline_unrolled,
                "Run UnrolledSubgraphOutlinerPass."),
      tsl::Flag("all", &all, "Run all pre-processing passes."),
      tsl::Flag("verify", &verify, "Run HloVerifier after pre-processing."),
  };

  std::string usage = tsl::Flags::Usage(argv[0], flags);
  bool parsed = tsl::Flags::Parse(&argc, argv, flags);
  tsl::port::InitMain(usage.c_str(), &argc, &argv);
  if (!parsed || input_path.empty()) {
    std::cerr << usage << "\n";
    return 1;
  }
  if (all) {
    scan_tape_remat = true;
    clone_broadcast = true;
    outline_unrolled = true;
  }

  absl::Status st =
      RunMain(input_path, input_format, out_proto_path, out_text_path, analyze,
              scan_tape_remat, clone_broadcast, outline_unrolled, verify);
  if (!st.ok()) {
    std::cerr << "ERROR: " << st << "\n";
    return 2;
  }
  return 0;
}

#include "cli.h"

#include <charconv>
#include <cstring>
#include <iostream>
#include <optional>

namespace onnx_bench {

namespace {

std::optional<Provider> ParseProvider(const std::string& value) {
  if (value == "cpu") return Provider::kCpu;
  if (value == "cuda") return Provider::kCuda;
  if (value == "nnapi") return Provider::kNnapi;
  return std::nullopt;
}

// Returns the value for a `--flag value` pair and advances i, or nullptr
// (leaving *error set) if this was the last argument.
const char* NextValue(int argc, char** argv, int* i, const char* flag,
                       std::string* error) {
  if (*i + 1 >= argc) {
    *error = std::string("missing value for ") + flag;
    return nullptr;
  }
  return argv[++*i];
}

// Reads the integer after `flag`. The whole argument has to be a number, so
// "10abc" is an error and not 10.
bool NextInt(int argc, char** argv, int* i, const char* flag, int* out,
             std::string* error) {
  const char* value = NextValue(argc, argv, i, flag, error);
  if (!value) return false;
  const char* end = value + std::strlen(value);
  auto [ptr, ec] = std::from_chars(value, end, *out);
  if (ec != std::errc() || ptr != end) {
    *error = std::string("invalid number for ") + flag + ": " + value;
    return false;
  }
  return true;
}

}  // namespace

const char* ToString(Provider provider) {
  switch (provider) {
    case Provider::kCpu:
      return "cpu";
    case Provider::kCuda:
      return "cuda";
    case Provider::kNnapi:
      return "nnapi";
  }
  return "unknown";
}

void PrintUsage(const char* program_name) {
  std::cout <<
      "Usage: " << program_name << " --model <path> [options]\n"
      "\n"
      "Required:\n"
      "  --model <path>          Path to the .onnx model file\n"
      "\n"
      "Benchmark options:\n"
      "  --provider <p>          cpu | cuda | nnapi (default: cpu)\n"
      "  --iterations <n>        Timed iterations (default: 100)\n"
      "  --warmup <n>            Warmup iterations, discarded (default: 10)\n"
      "  --threads <n>           Intra-op thread count (default: 1)\n"
      "  --batch-size <n>        Value used for dynamic batch dim 0 (default: 1)\n"
      "  --csv <path>            CSV file to append results to (default: results.csv)\n"
      "\n"
      "NNAPI options (Android only):\n"
      "  --nnapi-fp16            Set NNAPI_FLAG_USE_FP16\n"
      "  --nnapi-nchw            Set NNAPI_FLAG_USE_NCHW (requires Android API 29+)\n"
      "  --nnapi-cpu-disabled    Set NNAPI_FLAG_CPU_DISABLED (requires API 29+).\n"
      "                          Fails session creation for nodes NNAPI accepted but\n"
      "                          can only run via its internal CPU reference impl.\n"
      "                          Does NOT stop ORT from silently keeping nodes NNAPI\n"
      "                          never accepted on CPUExecutionProvider -- use\n"
      "                          --verify-provider for that (see docs/ANDROID.md).\n"
      "\n"
      "Diagnostics:\n"
      "  --verify-provider       Enable VERBOSE ORT logging + a per-node EP\n"
      "                          assignment report; warns loudly on heavy CPU fallback\n"
      "  --device-info           Record SoC / OS version into the CSV row\n"
      "\n"
      "  --help                  Print this message\n";
}

bool ParseArgs(int argc, char** argv, BenchConfig* config, std::string* error) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];

    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return false;
    } else if (arg == "--model") {
      const char* v = NextValue(argc, argv, &i, "--model", error);
      if (!v) return false;
      config->model_path = v;
    } else if (arg == "--provider") {
      const char* v = NextValue(argc, argv, &i, "--provider", error);
      if (!v) return false;
      auto p = ParseProvider(v);
      if (!p) {
        *error = std::string("unknown provider: ") + v;
        return false;
      }
      config->provider = *p;
    } else if (arg == "--iterations") {
      if (!NextInt(argc, argv, &i, "--iterations", &config->iterations, error)) return false;
    } else if (arg == "--warmup") {
      if (!NextInt(argc, argv, &i, "--warmup", &config->warmup, error)) return false;
    } else if (arg == "--threads") {
      if (!NextInt(argc, argv, &i, "--threads", &config->threads, error)) return false;
    } else if (arg == "--batch-size") {
      if (!NextInt(argc, argv, &i, "--batch-size", &config->batch_size, error)) return false;
    } else if (arg == "--csv") {
      const char* v = NextValue(argc, argv, &i, "--csv", error);
      if (!v) return false;
      config->csv_path = v;
    } else if (arg == "--nnapi-fp16") {
      config->nnapi_use_fp16 = true;
    } else if (arg == "--nnapi-nchw") {
      config->nnapi_use_nchw = true;
    } else if (arg == "--nnapi-cpu-disabled") {
      config->nnapi_cpu_disabled = true;
    } else if (arg == "--verify-provider") {
      config->verify_provider = true;
    } else if (arg == "--device-info") {
      config->device_info = true;
    } else {
      *error = "unknown argument: " + arg;
      return false;
    }
  }

  if (config->model_path.empty()) {
    *error = "--model is required";
    return false;
  }
  if (config->iterations <= 0) {
    *error = "--iterations must be positive";
    return false;
  }
  if (config->warmup < 0) {
    *error = "--warmup must be non-negative";
    return false;
  }
  if (config->threads <= 0) {
    *error = "--threads must be positive";
    return false;
  }
  if (config->batch_size <= 0) {
    *error = "--batch-size must be positive";
    return false;
  }

  return true;
}

}  // namespace onnx_bench

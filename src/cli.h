#pragma once

#include <cstdint>
#include <string>

namespace onnx_bench {

enum class Provider { kCpu, kCuda, kNnapi };

struct BenchConfig {
  std::string model_path;
  Provider provider = Provider::kCpu;
  int iterations = 100;
  int warmup = 10;
  int threads = 1;
  int batch_size = 1;
  std::string csv_path = "results.csv";

  bool verify_provider = false;
  bool nnapi_use_fp16 = false;
  bool nnapi_use_nchw = false;
  bool nnapi_cpu_disabled = false;
  bool device_info = false;
};

// Parses argv into a BenchConfig. Returns false (and prints usage) on
// --help or on a parse error; in the error case `error` holds the reason.
bool ParseArgs(int argc, char** argv, BenchConfig* config, std::string* error);

void PrintUsage(const char* program_name);

const char* ToString(Provider provider);

}  // namespace onnx_bench

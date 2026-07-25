#include <exception>
#include <iostream>

#include "cli.h"
#include "session.h"

int main(int argc, char** argv) {
  onnx_bench::BenchConfig config;
  std::string error;

  if (!onnx_bench::ParseArgs(argc, argv, &config, &error)) {
    if (!error.empty()) {
      std::cerr << "error: " << error << "\n\n";
      onnx_bench::PrintUsage(argv[0]);
      return 1;
    }
    return 0;  // --help already printed usage
  }

  try {
    onnx_bench::RunBenchmark(config);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }

  return 0;
}

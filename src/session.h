#pragma once

#include "cli.h"
#include "stats.h"

namespace onnx_bench {

// Runs the benchmark and appends one row to the CSV. Throws
// std::runtime_error, for example if the provider is not in this build.
void RunBenchmark(const BenchConfig& config);

}  // namespace onnx_bench

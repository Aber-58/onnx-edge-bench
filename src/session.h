#pragma once

#include "cli.h"
#include "stats.h"

namespace onnx_bench {

// Runs the full benchmark described by `config`: creates the ORT session
// with the requested execution provider, runs warmup + timed iterations
// against synthetic inputs, computes stats, and appends one row to the
// configured CSV.
//
// This is the single run loop shared by every provider (CPU, CUDA, NNAPI)
// and every platform (desktop, Android) -- provider selection only changes
// which execution provider is appended to the session options before the
// loop runs.
//
// Throws std::runtime_error on failure (bad model path, provider not
// available on this build/platform, NNAPI unable to run the model with
// --nnapi-cpu-disabled, etc).
void RunBenchmark(const BenchConfig& config);

}  // namespace onnx_bench

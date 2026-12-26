#include "session.h"

#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>

#ifdef ONNX_BENCH_HAVE_NNAPI
#include <nnapi_provider_factory.h>
#endif

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>

#include "device_info.h"

namespace onnx_bench {

namespace {

constexpr double kFallbackWarningThreshold = 0.80;

// Bound input tensors plus the buffers backing them. Ort::Value only wraps
// pointers into these buffers, so they must outlive every Session::Run call
// that uses the bound values.
struct OwnedInput {
  std::vector<float> f32;
  std::vector<int64_t> i64;
  std::vector<int32_t> i32;
  std::vector<uint8_t> u8;
};

struct BoundInputs {
  std::vector<Ort::AllocatedStringPtr> name_holders;
  std::vector<const char*> names;
  std::vector<Ort::Value> values;
  std::vector<OwnedInput> owned;  // parallel to `values`, keeps data alive
};

struct BoundOutputNames {
  std::vector<Ort::AllocatedStringPtr> name_holders;
  std::vector<const char*> names;
};

std::vector<int64_t> ResolveShape(const std::vector<int64_t>& shape, int batch_size) {
  std::vector<int64_t> resolved = shape;
  for (size_t i = 0; i < resolved.size(); ++i) {
    if (resolved[i] < 0) {
      resolved[i] = (i == 0) ? batch_size : 1;
    }
  }
  return resolved;
}

int64_t ShapeElementCount(const std::vector<int64_t>& shape) {
  int64_t count = 1;
  for (int64_t d : shape) count *= d;
  return count;
}

// Generates random inputs matching the model's declared input shapes/types.
// Dynamic dim 0 (batch) is filled from `batch_size`; other dynamic dims
// default to 1 -- covers the common single-dynamic-batch-dim benchmarking
// case. Models with other dynamic dims or exotic element types will throw.
BoundInputs GenerateInputs(Ort::Session& session, int batch_size) {
  Ort::AllocatorWithDefaultOptions allocator;
  Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  BoundInputs bound;
  size_t num_inputs = session.GetInputCount();
  bound.owned.resize(num_inputs);

  for (size_t i = 0; i < num_inputs; ++i) {
    bound.name_holders.push_back(session.GetInputNameAllocated(i, allocator));
    bound.names.push_back(bound.name_holders.back().get());

    Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = ResolveShape(tensor_info.GetShape(), batch_size);
    ONNXTensorElementDataType elem_type = tensor_info.GetElementType();
    int64_t count = ShapeElementCount(shape);

    OwnedInput& buf = bound.owned[i];
    std::mt19937 rng(42u + static_cast<unsigned>(i));

    switch (elem_type) {
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
        buf.f32.resize(count);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : buf.f32) v = dist(rng);
        bound.values.push_back(Ort::Value::CreateTensor<float>(
            memory_info, buf.f32.data(), buf.f32.size(), shape.data(), shape.size()));
        break;
      }
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
        buf.i64.resize(count);
        std::uniform_int_distribution<int64_t> dist(0, 127);
        for (auto& v : buf.i64) v = dist(rng);
        bound.values.push_back(Ort::Value::CreateTensor<int64_t>(
            memory_info, buf.i64.data(), buf.i64.size(), shape.data(), shape.size()));
        break;
      }
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: {
        buf.i32.resize(count);
        std::uniform_int_distribution<int32_t> dist(0, 127);
        for (auto& v : buf.i32) v = dist(rng);
        bound.values.push_back(Ort::Value::CreateTensor<int32_t>(
            memory_info, buf.i32.data(), buf.i32.size(), shape.data(), shape.size()));
        break;
      }
      case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: {
        buf.u8.resize(count);
        std::uniform_int_distribution<int> dist(0, 255);
        for (auto& v : buf.u8) v = static_cast<uint8_t>(dist(rng));
        bound.values.push_back(Ort::Value::CreateTensor<uint8_t>(
            memory_info, buf.u8.data(), buf.u8.size(), shape.data(), shape.size()));
        break;
      }
      default:
        throw std::runtime_error(
            "model input '" + std::string(bound.names.back()) +
            "' has an element type not supported for synthetic input "
            "generation (supported: float32, int64, int32, uint8)");
    }
  }

  return bound;
}

BoundOutputNames GetOutputNames(Ort::Session& session) {
  Ort::AllocatorWithDefaultOptions allocator;
  BoundOutputNames out;
  size_t num_outputs = session.GetOutputCount();
  for (size_t i = 0; i < num_outputs; ++i) {
    out.name_holders.push_back(session.GetOutputNameAllocated(i, allocator));
    out.names.push_back(out.name_holders.back().get());
  }
  return out;
}

const char* ExecutionProviderName(Provider provider) {
  switch (provider) {
    case Provider::kCpu:
      return "CPUExecutionProvider";
    case Provider::kCuda:
      return "CUDAExecutionProvider";
    case Provider::kNnapi:
      return "NnapiExecutionProvider";
  }
  return "";
}

// Appends the execution provider requested by `cfg` to `options`. Shared by
// the benchmarked session and the (separate) --verify-provider diagnostic
// session, so both always see identical provider configuration.
std::string ConfigureExecutionProvider(const BenchConfig& cfg, Ort::SessionOptions* options) {
  std::string nnapi_flags_desc;

  switch (cfg.provider) {
    case Provider::kCpu:
      break;  // CPU EP is implicitly available; nothing to append.

    case Provider::kCuda: {
#ifdef ONNX_BENCH_HAVE_CUDA
      OrtCUDAProviderOptions cuda_options{};
      options->AppendExecutionProvider_CUDA(cuda_options);
#else
      throw std::runtime_error(
          "--provider cuda requested but this binary was built without CUDA "
          "support; reconfigure with -DONNX_BENCH_ENABLE_CUDA=ON");
#endif
      break;
    }

    case Provider::kNnapi: {
#ifdef ONNX_BENCH_HAVE_NNAPI
      uint32_t flags = NNAPI_FLAG_USE_NONE;
      std::vector<std::string> set_flags;
      if (cfg.nnapi_use_fp16) {
        flags |= NNAPI_FLAG_USE_FP16;
        set_flags.push_back("fp16");
      }
      if (cfg.nnapi_use_nchw) {
        flags |= NNAPI_FLAG_USE_NCHW;
        set_flags.push_back("nchw");
      }
      if (cfg.nnapi_cpu_disabled) {
        flags |= NNAPI_FLAG_CPU_DISABLED;
        set_flags.push_back("cpu_disabled");
      }
      for (size_t i = 0; i < set_flags.size(); ++i) {
        if (i) nnapi_flags_desc += ',';
        nnapi_flags_desc += set_flags[i];
      }
      // NNAPI_FLAG_CPU_DISABLED only fails session creation for nodes NNAPI
      // itself accepted but can only run via its internal CPU reference
      // implementation. It does NOT stop ORT's partitioner from silently
      // leaving nodes NNAPI never accepted on CPUExecutionProvider -- that
      // case is only caught by --verify-provider's node-assignment report,
      // confirmed empirically on-device (a model with 0 NNAPI-assigned nodes
      // runs to completion under --nnapi-cpu-disabled with no error at all).
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(*options, flags));
#else
      throw std::runtime_error(
          "--provider nnapi requested but this binary was not cross-compiled "
          "for Android (NNAPI is Android-only); see build_android.sh");
#endif
      break;
    }
  }

  return nnapi_flags_desc;
}

// Parses the ORT profiling trace to report how many node executions landed
// on each execution provider, prints a human-readable breakdown to stderr,
// and prints a loud warning if too much of the model fell back to CPU. This
// is what lets --verify-provider answer "did it actually run on the
// accelerator" instead of taking ORT's word for it silently.
std::string SummarizeProviderAssignment(const std::string& profile_path, Provider provider) {
  std::ifstream in(profile_path);
  if (!in) {
    std::cerr << "[onnx-bench] WARNING: --verify-provider could not open "
                 "profiling trace '"
              << profile_path << "'\n";
    return "trace_unavailable";
  }

  nlohmann::json trace;
  try {
    in >> trace;
  } catch (const std::exception& e) {
    std::cerr << "[onnx-bench] WARNING: --verify-provider could not parse "
                 "profiling trace: "
              << e.what() << "\n";
    return "trace_unparseable";
  }

  std::map<std::string, int> counts_by_provider;
  int total_nodes = 0;
  for (const auto& event : trace) {
    if (!event.is_object()) continue;
    auto cat_it = event.find("cat");
    if (cat_it == event.end() || *cat_it != "Node") continue;
    auto args_it = event.find("args");
    if (args_it == event.end() || !args_it->contains("provider")) continue;
    std::string provider_name = (*args_it)["provider"].get<std::string>();
    ++counts_by_provider[provider_name];
    ++total_nodes;
  }

  if (total_nodes == 0) {
    std::cerr << "[onnx-bench] WARNING: --verify-provider found no per-node "
                 "provider info in the profiling trace; cannot confirm "
                 "whether the model actually ran on "
              << ExecutionProviderName(provider) << ".\n";
    return "no_node_data";
  }

  std::cerr << "[onnx-bench] Provider assignment (" << total_nodes
            << " node executions):\n";
  std::ostringstream report;
  bool first = true;
  for (const auto& kv : counts_by_provider) {
    double pct = 100.0 * kv.second / total_nodes;
    std::cerr << "    " << kv.first << ": " << kv.second << " (" << std::fixed
               << std::setprecision(1) << pct << "%)\n";
    if (!first) report << ';';
    report << kv.first << '=' << kv.second;
    first = false;
  }

  if (provider != Provider::kCpu) {
    const char* target_ep = ExecutionProviderName(provider);
    auto it = counts_by_provider.find(target_ep);
    int target_count = it != counts_by_provider.end() ? it->second : 0;
    double target_fraction = static_cast<double>(target_count) / total_nodes;

    if (target_fraction < kFallbackWarningThreshold) {
      std::cerr
          << "\n"
             "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
             "!! WARNING: only "
          << std::fixed << std::setprecision(1) << (target_fraction * 100.0)
          << "% of node executions ran on " << target_ep << ".\n"
          << "!! The rest fell back to CPU -- this '--provider "
          << ToString(provider)
          << "' timing is NOT a clean accelerator measurement.\n"
             "!! Common causes: unsupported ops, dynamic shapes, an fp32 "
             "model (try INT8/quantized), or weak device driver support.\n"
             "!! See docs/REFERENCE.md for how to get a quantized model.\n"
             "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n";
    }
  }

  return report.str();
}

// Builds a dedicated, throwaway session with profiling enabled purely to
// inspect per-node EP assignment. Kept separate from the benchmarked
// session so profiling instrumentation overhead never pollutes the timed
// latencies reported for a normal run.
std::string VerifyProviderAssignment(Ort::Env& env, const BenchConfig& cfg) {
  Ort::SessionOptions diag_options;
  diag_options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_VERBOSE);
  ConfigureExecutionProvider(cfg, &diag_options);
  diag_options.EnableProfiling("onnx_bench_profile");

  Ort::Session diag_session(env, cfg.model_path.c_str(), diag_options);

  BoundInputs inputs = GenerateInputs(diag_session, cfg.batch_size);
  BoundOutputNames outputs = GetOutputNames(diag_session);
  diag_session.Run(Ort::RunOptions{nullptr}, inputs.names.data(), inputs.values.data(),
                    inputs.values.size(), outputs.names.data(), outputs.names.size());

  Ort::AllocatorWithDefaultOptions allocator;
  Ort::AllocatedStringPtr profile_path = diag_session.EndProfilingAllocated(allocator);
  std::string path(profile_path.get());

  std::string report = SummarizeProviderAssignment(path, cfg.provider);
  std::remove(path.c_str());
  return report;
}

}  // namespace

void RunBenchmark(const BenchConfig& cfg) {
  Ort::Env env(cfg.verify_provider ? ORT_LOGGING_LEVEL_VERBOSE : ORT_LOGGING_LEVEL_WARNING,
               "onnx-bench");

  std::string provider_report;
  if (cfg.verify_provider) {
    provider_report = VerifyProviderAssignment(env, cfg);
  }

  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(cfg.threads);
  std::string nnapi_flags_desc = ConfigureExecutionProvider(cfg, &session_options);

  Ort::Session session(env, cfg.model_path.c_str(), session_options);

  BoundInputs inputs = GenerateInputs(session, cfg.batch_size);
  BoundOutputNames outputs = GetOutputNames(session);

  for (int i = 0; i < cfg.warmup; ++i) {
    session.Run(Ort::RunOptions{nullptr}, inputs.names.data(), inputs.values.data(),
                inputs.values.size(), outputs.names.data(), outputs.names.size());
  }

  std::vector<double> latencies_ms;
  latencies_ms.reserve(cfg.iterations);
  for (int i = 0; i < cfg.iterations; ++i) {
    auto start = std::chrono::steady_clock::now();
    session.Run(Ort::RunOptions{nullptr}, inputs.names.data(), inputs.values.data(),
                inputs.values.size(), outputs.names.data(), outputs.names.size());
    auto end = std::chrono::steady_clock::now();
    latencies_ms.push_back(std::chrono::duration<double, std::milli>(end - start).count());
  }

  LatencyStats stats = ComputeStats(latencies_ms);

  CsvRow row;
  row.timestamp_iso8601 = CurrentTimestampIso8601();
  row.provider = ToString(cfg.provider);
  row.model_name = cfg.model_path;
  row.iterations = cfg.iterations;
  row.warmup = cfg.warmup;
  row.batch_size = cfg.batch_size;
  row.threads = cfg.threads;
  row.stats = stats;
  row.throughput_infer_per_sec = stats.mean_ms > 0.0
                                      ? (1000.0 * cfg.batch_size / stats.mean_ms)
                                      : 0.0;
  row.peak_rss_mb = GetPeakRssMb();
  row.nnapi_flags = nnapi_flags_desc;
  row.provider_report = provider_report;
  if (cfg.device_info) {
    DeviceInfo device = GetDeviceInfo();
    row.soc = device.soc;
    row.os_version = device.os_version;
  }

  AppendCsvRow(cfg.csv_path, row);

  std::cout << "provider=" << row.provider << " iterations=" << stats.count
            << " mean_ms=" << stats.mean_ms << " median_ms=" << stats.median_ms
            << " p90_ms=" << stats.p90_ms << " p99_ms=" << stats.p99_ms
            << " stddev_ms=" << stats.stddev_ms
            << " throughput_infer_per_sec=" << row.throughput_infer_per_sec
            << " peak_rss_mb=" << row.peak_rss_mb << "\n";
  std::cout << "csv: " << cfg.csv_path << "\n";
}

}  // namespace onnx_bench

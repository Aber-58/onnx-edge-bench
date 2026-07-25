#pragma once

#include <string>
#include <vector>

namespace onnx_bench {

struct LatencyStats {
  int count = 0;
  double mean_ms = 0.0;
  double median_ms = 0.0;
  double stddev_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
  double p90_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
};

// Computes summary statistics over per-iteration latencies (milliseconds).
// `latencies_ms` need not be sorted; this function does not modify it.
LatencyStats ComputeStats(const std::vector<double>& latencies_ms);

// One row of the shared results CSV. Every execution provider (CPU, CUDA,
// NNAPI) and every platform (desktop, Android) produces rows in this same
// schema so a single CSV can be diffed/plotted across providers.
struct CsvRow {
  std::string timestamp_iso8601;
  std::string provider;
  std::string model_name;
  int iterations = 0;
  int warmup = 0;
  int batch_size = 0;
  int threads = 0;
  LatencyStats stats;
  double throughput_infer_per_sec = 0.0;  // batch_size * 1000 / mean_ms
  double peak_rss_mb = 0.0;               // process high-water-mark RSS
  std::string nnapi_flags;    // e.g. "fp16,cpu_disabled"; empty if not nnapi
  std::string provider_report;  // e.g. "42/48 nodes on NNAPI (87%)"; empty unless --verify-provider
  std::string soc;            // empty unless --device-info
  std::string os_version;     // empty unless --device-info
};

// Appends `row` to the CSV at `path`, writing the header first if the file
// doesn't already exist (or is empty).
void AppendCsvRow(const std::string& path, const CsvRow& row);

// Current UTC time as an ISO-8601 string, used to stamp CSV rows.
std::string CurrentTimestampIso8601();

// Process resident-set-size high-water-mark (peak RSS) so far, in MB. Reads
// /proc/self/status VmHWM -- available on both desktop Linux and Android
// (both are Linux-kernel procfs), so no platform branching is needed.
double GetPeakRssMb();

}  // namespace onnx_bench

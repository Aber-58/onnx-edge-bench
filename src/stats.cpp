#include "stats.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>

namespace onnx_bench {

namespace {

double Percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted[0];
  double rank = p * static_cast<double>(sorted.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(rank));
  size_t hi = static_cast<size_t>(std::ceil(rank));
  if (lo == hi) return sorted[lo];
  double frac = rank - static_cast<double>(lo);
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

bool FileExistsAndNonEmpty(const std::string& path) {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) return false;
  return st.st_size > 0;
}

// Wraps a field in double quotes (doubling any embedded quotes) if it
// contains a comma, quote, or newline. Plain fields are left untouched.
std::string CsvEscape(const std::string& field) {
  bool needs_quoting = field.find_first_of(",\"\n") != std::string::npos;
  if (!needs_quoting) return field;
  std::string out = "\"";
  for (char c : field) {
    if (c == '"') out += '"';
    out += c;
  }
  out += '"';
  return out;
}

}  // namespace

LatencyStats ComputeStats(const std::vector<double>& latencies_ms) {
  LatencyStats stats;
  if (latencies_ms.empty()) return stats;

  std::vector<double> sorted = latencies_ms;
  std::sort(sorted.begin(), sorted.end());

  stats.count = static_cast<int>(sorted.size());
  stats.min_ms = sorted.front();
  stats.max_ms = sorted.back();

  double sum = 0.0;
  for (double v : sorted) sum += v;
  stats.mean_ms = sum / static_cast<double>(sorted.size());

  double variance = 0.0;
  for (double v : sorted) variance += (v - stats.mean_ms) * (v - stats.mean_ms);
  variance /= static_cast<double>(sorted.size());
  stats.stddev_ms = std::sqrt(variance);

  stats.median_ms = Percentile(sorted, 0.50);
  stats.p90_ms = Percentile(sorted, 0.90);
  stats.p95_ms = Percentile(sorted, 0.95);
  stats.p99_ms = Percentile(sorted, 0.99);

  return stats;
}

double GetPeakRssMb() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      double value_kb = 0.0;
      iss >> value_kb;
      return value_kb / 1024.0;
    }
  }
  return 0.0;  // /proc unavailable or VmHWM missing; leave as 0 rather than guess
}

std::string CurrentTimestampIso8601() {
  auto now = std::chrono::system_clock::now();
  std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_utc{};
  gmtime_r(&t, &tm_utc);
  std::ostringstream oss;
  oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

void AppendCsvRow(const std::string& path, const CsvRow& row) {
  bool write_header = !FileExistsAndNonEmpty(path);

  std::ofstream out(path, std::ios::app);
  if (write_header) {
    out << "timestamp,provider,model,iterations,warmup,batch_size,threads,"
           "mean_ms,median_ms,stddev_ms,min_ms,max_ms,p90_ms,p95_ms,p99_ms,"
           "throughput_infer_per_sec,peak_rss_mb,"
           "nnapi_flags,provider_report,soc,os_version\n";
  }

  const LatencyStats& s = row.stats;
  out << CsvEscape(row.timestamp_iso8601) << ','
      << CsvEscape(row.provider) << ','
      << CsvEscape(row.model_name) << ','
      << row.iterations << ','
      << row.warmup << ','
      << row.batch_size << ','
      << row.threads << ','
      << s.mean_ms << ','
      << s.median_ms << ','
      << s.stddev_ms << ','
      << s.min_ms << ','
      << s.max_ms << ','
      << s.p90_ms << ','
      << s.p95_ms << ','
      << s.p99_ms << ','
      << row.throughput_infer_per_sec << ','
      << row.peak_rss_mb << ','
      << CsvEscape(row.nnapi_flags) << ','
      << CsvEscape(row.provider_report) << ','
      << CsvEscape(row.soc) << ','
      << CsvEscape(row.os_version) << '\n';
}

}  // namespace onnx_bench

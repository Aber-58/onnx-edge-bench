// Tests for argument parsing, latency statistics and the CSV writer. No framework:
// a failed CHECK prints its line and the program exits with 1.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "cli.h"
#include "stats.h"

using namespace onnx_bench;

static int failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n";   \
      ++failures;                                                          \
    }                                                                      \
  } while (0)

static bool Near(double a, double b) { return std::fabs(a - b) < 1e-9; }

static bool Parse(std::vector<std::string> args, BenchConfig* config, std::string* error) {
  args.insert(args.begin(), "onnx-bench");
  std::vector<char*> argv;
  for (auto& arg : args) argv.push_back(arg.data());
  return ParseArgs(static_cast<int>(argv.size()), argv.data(), config, error);
}

static void TestStats() {
  // Unsorted on purpose. Mean 3, population variance 2.
  LatencyStats s = ComputeStats({5, 1, 4, 2, 3});
  CHECK(s.count == 5);
  CHECK(Near(s.min_ms, 1) && Near(s.max_ms, 5));
  CHECK(Near(s.mean_ms, 3) && Near(s.median_ms, 3));
  CHECK(Near(s.stddev_ms, std::sqrt(2.0)));
  CHECK(Near(s.p90_ms, 4.6));  // interpolated between 4 and 5

  CHECK(Near(ComputeStats({1, 2}).median_ms, 1.5));

  LatencyStats one = ComputeStats({7});
  CHECK(Near(one.p99_ms, 7) && Near(one.stddev_ms, 0));

  CHECK(ComputeStats({}).count == 0);
}

static void TestParsing() {
  BenchConfig config;
  std::string error;
  CHECK(Parse({"--model", "m.onnx", "--provider", "nnapi", "--iterations", "20", "--warmup", "0",
               "--nnapi-fp16"},
              &config, &error));
  CHECK(config.model_path == "m.onnx" && config.provider == Provider::kNnapi);
  CHECK(config.iterations == 20 && config.warmup == 0 && config.nnapi_use_fp16);

  const std::vector<std::vector<std::string>> invalid = {
      {},
      {"--model"},
      {"--model", "m.onnx", "--provider", "tpu"},
      {"--model", "m.onnx", "--iterations", "0"},
      {"--model", "m.onnx", "--iterations", "10abc"},
      {"--model", "m.onnx", "--iterations", "99999999999"},
      {"--model", "m.onnx", "--warmup", "-1"},
      {"--model", "m.onnx", "--nope"},
  };
  for (const auto& args : invalid) {
    BenchConfig ignored;
    error.clear();
    CHECK(!Parse(args, &ignored, &error));
    CHECK(!error.empty());
  }
}

static void TestCsv() {
  auto path = std::filesystem::temp_directory_path() / "onnx_bench_unit_test.csv";
  std::filesystem::remove(path);

  CsvRow row;
  row.provider = "nnapi";
  row.model_name = "m.onnx";
  row.nnapi_flags = "fp16,nchw";  // contains a comma and has to be quoted
  AppendCsvRow(path.string(), row);
  AppendCsvRow(path.string(), row);

  std::ifstream in(path);
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  CHECK(lines.size() == 3);  // one header, two rows
  if (lines.size() == 3) {
    CHECK(lines[0].rfind("timestamp,provider,model", 0) == 0);
    CHECK(lines[1].find("\"fp16,nchw\"") != std::string::npos);
  }
  std::filesystem::remove(path);
}

int main() {
  TestStats();
  TestParsing();
  TestCsv();
  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "all checks passed\n";
  return 0;
}

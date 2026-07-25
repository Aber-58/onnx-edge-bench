# onnx-bench

A small C++ CLI for benchmarking ONNX models against different ONNX Runtime
execution providers -- CPU, CUDA (desktop), and NNAPI (Android) -- using one
shared timing/stats harness so results across providers and platforms are
directly comparable in a single CSV.

Every provider runs through the exact same warmup+timed loop in
`src/session.cpp`; provider selection only changes which execution provider
gets appended to the ORT session options before that loop runs.

## Build (desktop Linux, CPU / CUDA)

```sh
./build.sh                              # CPU only
ONNX_BENCH_ENABLE_CUDA=ON ./build.sh    # + CUDA provider
```

Fetches a prebuilt ONNX Runtime Linux x64 package (CPU or `-gpu-` variant)
from the [official GitHub releases](https://github.com/microsoft/onnxruntime/releases)
via CMake `FetchContent`. Override the version with
`-DONNXRUNTIME_VERSION=<ver>` (default `1.22.0`, verified to exist for both
the desktop tarball and the Android AAR below).

```sh
./build/onnx-bench --model model.onnx --provider cpu --iterations 100 --csv results.csv
```

## Build (Android arm64-v8a, NNAPI)

**Real device only.** NNAPI acceleration is meaningless on the emulator (no
NPU/DSP to delegate to) -- everything below assumes a physical arm64 phone
connected over USB with USB debugging enabled.

### Toolchain

- **Android NDK r27c** (LTS, July 2024) --
  https://developer.android.com/ndk/downloads. r28/r29 also work; r27c is
  what this was built and tested against.
- `cmake/android-arm64.toolchain.cmake` wraps the NDK's own
  `build/cmake/android.toolchain.cmake`, pinned to `arm64-v8a`,
  `ANDROID_PLATFORM=android-27` (NNAPI's minimum -- see caveats below), and
  `ANDROID_STL=c++_shared`.

```sh
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh
```

Output in `build-android/`: `onnx-bench`, `libonnxruntime.so`,
`libc++_shared.so` -- all three need to go on the device (see workflow
below).

### Where ONNX Runtime comes from

`cmake/FetchOnnxRuntimeAndroid.cmake` fetches the official
`onnxruntime-android` AAR from Maven Central and extracts it with CMake
(the `.aar` is a plain zip; `FetchContent`'s auto-extraction doesn't
recognize the extension so it's extracted manually). The AAR ships both
`jni/arm64-v8a/libonnxruntime.so` **and** a `headers/` directory
(`onnxruntime_c_api.h`, `onnxruntime_cxx_api.h`, `nnapi_provider_factory.h`,
...) matched to the exact ORT version -- so no separate header fetch and no
building ONNX Runtime from source is needed for native (non-JNI) use. This
was verified by hand: `unzip -l onnxruntime-android-1.22.0.aar` shows
`headers/` and `jni/<abi>/` at the archive root.

Override the version with `-DONNXRUNTIME_ANDROID_VERSION=<ver>` (default
`1.22.0`).

**Manual fallback**, for when Maven Central isn't reachable from the build
machine:

```sh
curl -L -o onnxruntime-android.aar \
  https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar
mkdir -p /tmp/ort-android-aar && cd /tmp/ort-android-aar && unzip ../onnxruntime-android.aar
cd -
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh \
  -DONNXRUNTIME_ANDROID_AAR_DIR=/tmp/ort-android-aar
```

## Full adb workflow

```sh
# 1. Build
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh

# 2. Push binary + runtime libs + model
adb shell mkdir -p /data/local/tmp/onnx-bench
adb push build-android/onnx-bench       /data/local/tmp/onnx-bench/
adb push build-android/libonnxruntime.so /data/local/tmp/onnx-bench/
adb push build-android/libc++_shared.so  /data/local/tmp/onnx-bench/
adb push your-model.onnx                /data/local/tmp/onnx-bench/
adb shell chmod +x /data/local/tmp/onnx-bench/onnx-bench

# 3. Run CPU, then NNAPI -- same CSV, so both land side by side
adb shell "cd /data/local/tmp/onnx-bench && ./onnx-bench \
  --model your-model.onnx --provider cpu \
  --iterations 50 --csv results.csv --device-info"

adb shell "cd /data/local/tmp/onnx-bench && ./onnx-bench \
  --model your-model.onnx --provider nnapi --verify-provider \
  --iterations 50 --csv results.csv --device-info"

# 4. Pull the CSV and plot
adb pull /data/local/tmp/onnx-bench/results.csv .
python3 scripts/plot_results.py results.csv --out comparison.png
```

`onnx-bench` finds `libonnxruntime.so` / `libc++_shared.so` next to itself
via an embedded `$ORIGIN` runpath -- no `LD_LIBRARY_PATH` needed. (Note: on
the Android NDK toolchain, CMake's `BUILD_RPATH`/`INSTALL_RPATH` target
properties alone did *not* reach the linker in testing; the project passes
`-Wl,-rpath,$ORIGIN` explicitly via `target_link_options` to guarantee it.)

## NNAPI specifics

### CLI flags

| Flag | NNAPI flag | Notes |
|---|---|---|
| `--nnapi-fp16` | `NNAPI_FLAG_USE_FP16` | fp16 relaxation, may help perf, may cost accuracy |
| `--nnapi-nchw` | `NNAPI_FLAG_USE_NCHW` | requires Android API 29+ |
| `--nnapi-cpu-disabled` | `NNAPI_FLAG_CPU_DISABLED` | requires API 29+; see caveat below |

### `--verify-provider`: seeing whether it actually ran on the accelerator

`--provider nnapi` silently succeeding tells you nothing -- ORT falls back
to its own CPU kernels per-node with no error if NNAPI can't take a node.
`--verify-provider`:

1. Runs a **separate, throwaway** diagnostic session (so profiling
   instrumentation overhead never pollutes the timed benchmark numbers) with
   `SetLogSeverityLevel(VERBOSE)` and `EnableProfiling` turned on.
2. Runs one inference, ends profiling, and parses the resulting ORT
   profiling trace -- each `"cat": "Node"` event carries an
   `"args": {"provider": ...}` field, which is ORT's supported mechanism for
   per-node EP assignment (not log-scraping).
3. Prints a per-provider node-count table to stderr, and if less than 80% of
   node executions landed on the requested accelerator, prints a loud
   warning block.

Example, verified on-device (Sony Xperia, Snapdragon 888 / SM8350, Android
13) against `mobilenetv2-12.onnx` with its original **dynamic batch
dimension**:

```
[onnx-bench] Provider assignment (59 node executions):
    CPUExecutionProvider: 59 (100.0%)

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!! WARNING: only 0.0% of node executions ran on NnapiExecutionProvider.
!! The rest fell back to CPU -- this '--provider nnapi' timing is NOT a
!! clean accelerator measurement.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
```

**Root cause, confirmed on the same device**: NNAPI needs fully static
shapes to compile a model *at session-creation time* -- a symbolic/dynamic
batch dimension (`["batch_size", 3, 224, 224]`, as shipped in the ONNX Model
Zoo's `mobilenetv2-12.onnx`) makes NNAPI reject the entire graph before a
single input is ever run. Freezing the batch dim to a static value (e.g. via
`onnx`'s Python API, setting `dim_value = 1` on the batch dimension of every
input/output) fixed it -- the same model then showed:

```
[onnx-bench] Provider assignment (1 node executions):
    NnapiExecutionProvider: 1 (100.0%)
```

(NNAPI fuses large chunks of the graph into one compiled subgraph, so "1
node execution" here means the whole model compiled as a single NNAPI unit
-- not that only one original op ran.)

**If your model has a dynamic batch dimension, freeze it to a static value
before benchmarking NNAPI.** This is a more common cause of 100% CPU
fallback than op coverage.

### `--nnapi-cpu-disabled`: what it actually guards against

The flag's name suggests "error out if NNAPI would use CPU" -- the reality,
**confirmed empirically on-device**, is narrower:

- It fails **NNAPI model creation** for nodes NNAPI *did* accept into its
  subgraph but that only have a CPU-backed implementation inside NNAPI's own
  driver stack (its internal `nnapi-reference` software implementation).
- It does **not** stop ORT's own graph partitioner from silently leaving
  nodes NNAPI never accepted at all on ORT's `CPUExecutionProvider` -- which
  is exactly the dynamic-batch-dimension case above. Running that model with
  `--provider nnapi --nnapi-cpu-disabled` completed with **no error**, at
  CPU-provider speed, despite 0% of nodes running on NNAPI.

**`--verify-provider` is the only reliable way to catch a fully-silent
fallback; `--nnapi-cpu-disabled` alone is not sufficient for an honest
comparison.** Use both together.

### fp32 vs. quantized: five real measurements, not a guess

On the same device, with the batch dimension frozen so NNAPI actually
accepted the graph, five quantization strategies were tried end to end:

| Model | Provider | Nodes on NNAPI | Mean latency | Throughput | Peak RSS |
|---|---|---|---|---|---|
| fp32, static shape | cpu | -- | 184.6 ms | 5.4/s | -- |
| fp32, static shape | nnapi | 100% (1 fused subgraph) | 419.4 ms | 2.4/s | -- |
| dynamic-quantized INT8 (`quantize_dynamic`, signed) | cpu | -- | 170.8 ms | 5.9/s | -- |
| dynamic-quantized INT8 (`quantize_dynamic`, signed) | nnapi | 25% | 551.0 ms | 1.8/s | -- |
| static QDQ INT8, calibrated, **signed** weights | both | -- | -- | -- | -- |
| static QDQ INT8, calibrated, **unsigned** weights | cpu | -- | 68.5 ms | 14.6/s | 42.5 MB |
| static QDQ INT8, calibrated, **unsigned** weights | nnapi | 66.7% | 397.0 ms | 2.5/s | 73.5 MB |

(Throughput/peak-RSS columns left blank for the first two runs -- those
predate `throughput_infer_per_sec`/`peak_rss_mb` being added to the CSV
schema. The signed-weight QDQ row has no numbers at all: NNAPI refused to
**load** that model, see below.)

**NNAPI was slower than CPU in every single configuration**, including the
textbook-correct one. The path taken, in order:

1. **fp32** -- baseline, NNAPI accepted the whole graph but ran 2.3x slower.
2. **Dynamic quantization** (`quantize_dynamic`, no calibration data
   needed) -- the cheap option. Its `DynamicQuantizeLinear`/`*Integer` ops
   are barely supported by NNAPI, so most of the graph fell back to CPU
   *and* was 3.2x slower overall.
3. **Static QDQ quantization with a calibration dataset, signed INT8
   weights** -- the textbook-correct approach for mobile NPU delegation.
   NNAPI didn't just fall back on it: it **refused to load the model at
   all** (`error: The input/initializer of graph doesn't have valid type,
   name: classifier.1.weight_quantized type: 3`) -- ORT's NNAPI EP does not
   support signed INT8 weights for that layer. Confirmed the model itself
   was fine by running it on CPU (worked immediately).
4. **Static QDQ quantization, unsigned INT8 weights** -- NNAPI's older,
   more broadly-supported quantization scheme. This finally loaded, and
   NNAPI genuinely ran 66.7% of the graph -- but was still 5.8x slower than
   CPU, and used 1.7x the peak memory (73.5 MB vs. 42.5 MB), consistent with
   running an NNAPI driver stack *and* a CPU fallback partition at once.

This is a real, verified result and the reason the flags/warnings above
exist: **do not trust an NNAPI number without `--verify-provider` next to
it.** The bottleneck here is almost certainly the Snapdragon 888's NNAPI
*driver*, not the quantization approach -- NNAPI acceleration depends
heavily on the device's driver quality (Qualcomm vs. MediaTek vs. others
vary widely), which is exactly why there is no substitute for measuring on
the actual target device instead of trusting a `--provider nnapi` flag at
face value.

**Document your test device's SoC** by passing `--device-info` -- it's
recorded in the CSV's `soc`/`os_version` columns per run (read via
`__system_property_get` on Android, no `getprop` subprocess spawn needed).
The device used for all numbers above: **Qualcomm SM8350 (Snapdragon 888),
Android 13 (API 33)**.

## CSV schema

One shared schema across every provider and platform:

```
timestamp,provider,model,iterations,warmup,batch_size,threads,
mean_ms,median_ms,stddev_ms,min_ms,max_ms,p90_ms,p95_ms,p99_ms,
throughput_infer_per_sec,peak_rss_mb,
nnapi_flags,provider_report,soc,os_version
```

`throughput_infer_per_sec` is `batch_size * 1000 / mean_ms`. `peak_rss_mb` is
the process's resident-set-size high-water-mark (`VmHWM` from
`/proc/self/status`, read once after the timed loop) -- identical mechanism
on desktop Linux and Android since both are Linux-kernel procfs, no platform
branching needed. `nnapi_flags` lists which NNAPI flags were set (e.g.
`fp16,cpu_disabled`), empty for cpu/cuda runs. `provider_report` is only
populated by `--verify-provider` (e.g. `CPUExecutionProvider=59` or
`CPUExecutionProvider=159;NnapiExecutionProvider=53`). `soc`/`os_version`
are only populated by `--device-info`.

## Plotting CPU vs NNAPI

```sh
python3 scripts/plot_results.py results.csv --out comparison.png
```

Groups rows by model, draws one bar per provider (fixed colors: cpu blue,
cuda orange, nnapi aqua) with stddev error bars. Requires `matplotlib`.

## Test models

`.onnx` model files aren't committed to this repo (large binaries don't
belong in git history for a repo this size) -- pull them from the ONNX
Model Zoo instead:

```sh
curl -L -o models/mobilenetv2-12.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
curl -L -o models/squeezenet1.1-7.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
```

MobileNetV2 ships with a dynamic batch dimension, which NNAPI rejects
outright (see below) -- freeze it to a static value and upgrade the opset
(needed for QDQ quantization) with:

```sh
python3 models/prepare_models.py
```

`models/quantize_static_int8.py` and `models/quantize_squeezenet.py`
reproduce the static QDQ INT8 quantization used in `BENCHMARK.md` (synthetic
calibration data, unsigned weights -- the scheme that loads under ORT's
Android NNAPI EP; see `BENCHMARK.md` for why signed weights don't).

## Known limitations

- **Synthetic inputs only.** Inputs are random data shaped from the model's
  declared input shapes; dynamic dim 0 (batch) is filled from
  `--batch-size`, other dynamic dims default to 1. Covers the common
  single-dynamic-batch-dim case; models with other dynamic dims will throw.
  Not meant for correctness/accuracy checks -- purely latency benchmarking.
- **16KB page size.** Some newer Android devices ship 16KB kernel pages.
  `onnx-bench` itself is linked with `-Wl,-z,max-page-size=16384` regardless
  of NDK version, but the prebuilt `libonnxruntime.so` pulled from the AAR
  is only as aligned as whatever NDK Microsoft built that release with
  (1.22.0's was built with NDK r28, which 16KB-aligns by default).
- **API 27 floor, API 29 needed for two flags.** `ANDROID_PLATFORM` is set
  to `android-27` (NNAPI's own minimum). `--nnapi-nchw` and
  `--nnapi-cpu-disabled` are silently ignored by NNAPI itself below API 29.
- **CUDA is compile/link-verified only** in this repo's own testing (no GPU
  in the environment used to build this) -- the registration code path
  (`OrtSessionOptions::AppendExecutionProvider_CUDA`) is standard ORT usage
  and mirrors the NNAPI branch's structure, but hasn't been run against a
  real GPU here.

## Project layout

```
CMakeLists.txt
cmake/
  FetchOnnxRuntimeDesktop.cmake   # Linux x64 CPU/CUDA prebuilt fetch
  FetchOnnxRuntimeAndroid.cmake   # Android AAR fetch + manual-path fallback
  android-arm64.toolchain.cmake   # NDK toolchain wrapper
src/
  main.cpp                        # entry point
  cli.h / cli.cpp                 # BenchConfig, argv parsing
  session.h / session.cpp         # the ONE run loop shared by every provider
  stats.h / stats.cpp             # latency stats + CSV append (provider-agnostic)
  device_info.h / device_info.cpp # --device-info: SoC + OS version
scripts/
  plot_results.py                 # CPU vs NNAPI bar chart
build.sh                          # desktop build
build_android.sh                  # Android cross-compile
```

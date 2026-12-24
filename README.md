# onnx-bench

A small C++ command-line tool that measures ONNX models on different ONNX Runtime execution providers: CPU, NNAPI
(Android) and CUDA (desktop, builds but has never been run on a GPU). All providers use the same warmup and timing
loop in `src/session.cpp` and write to one CSV.

**Result:** on a Snapdragon 888, NNAPI was slower than the CPU in every configuration it could run. Measurements and
method: [BENCHMARK.md](BENCHMARK.md).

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

This needs a physical arm64 phone connected over USB with USB debugging enabled. The emulator has no
accelerator.

### Toolchain

- **Android NDK r27c** (LTS, July 2024) --
  https://developer.android.com/ndk/downloads. r28/r29 also work; r27c is
  what this was built and tested against.
- `cmake/android-arm64.toolchain.cmake` wraps the NDK's own
  `build/cmake/android.toolchain.cmake`, pinned to `arm64-v8a`,
  `ANDROID_PLATFORM=android-27` (NNAPI's minimum, see "Known limitations"), and
  `ANDROID_STL=c++_shared`.

```sh
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh
```

Output in `build-android/`: `onnx-bench`, `libonnxruntime.so`,
`libc++_shared.so`. All three go on the device (see workflow below).

### Where ONNX Runtime comes from

`cmake/FetchOnnxRuntimeAndroid.cmake` fetches the official
`onnxruntime-android` AAR from Maven Central and extracts it with CMake
(the `.aar` is a plain zip; `FetchContent`'s auto-extraction doesn't
recognize the extension so it's extracted manually). The AAR ships both
`jni/arm64-v8a/libonnxruntime.so` **and** a `headers/` directory
(`onnxruntime_c_api.h`, `onnxruntime_cxx_api.h`, `nnapi_provider_factory.h`,
...) matched to the exact ORT version, so no separate header fetch and no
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
via an embedded `$ORIGIN` runpath, so `LD_LIBRARY_PATH` is not needed. (Note: on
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

### `--verify-provider`: where did the model run?

ONNX Runtime runs a node on its own CPU kernels if NNAPI cannot take it, without an error. `--verify-provider`
shows this:

1. It opens a separate diagnostic session with verbose logging and profiling, so the timed runs are not affected.
2. It runs one inference and reads the provider of each node from the profiling trace (`"cat": "Node"` events,
   `"args": {"provider": ...}`).
3. It prints the node count per provider and a warning if less than 80% ran on the requested accelerator.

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

NNAPI needs static shapes to compile a model when the session is created. The ONNX Model Zoo's
`mobilenetv2-12.onnx` has a symbolic batch dimension (`["batch_size", 3, 224, 224]`), so NNAPI rejected the whole
graph. With the batch dimension set to 1 the same model showed:

```
[onnx-bench] Provider assignment (1 node executions):
    NnapiExecutionProvider: 1 (100.0%)
```

NNAPI compiles the graph as one unit, so one node execution here is the whole model.

If your model has a dynamic batch dimension, freeze it before measuring NNAPI (`models/prepare_models.py`).

### What `--nnapi-cpu-disabled` does not catch

The flag makes model creation fail for nodes that NNAPI accepted but would run on its internal CPU implementation
(`nnapi-reference`). It does nothing about nodes that NNAPI never accepted. The dynamic-batch model above ran with
this flag without an error, at CPU speed, with 0% of its nodes on NNAPI. Use `--verify-provider` as well.

`--device-info` records the chipset and OS version in the CSV columns `soc` and `os_version`.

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
`/proc/self/status`, read once after the timed loop), the same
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

The `.onnx` files are not in this repo. Download them from the ONNX Model Zoo:

```sh
curl -L -o models/mobilenetv2-12.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
curl -L -o models/squeezenet1.1-7.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
```

MobileNetV2 ships with a dynamic batch dimension, which NNAPI rejects
outright (see above). Freeze it to a static value and upgrade the opset
(needed for QDQ quantization) with:

```sh
python3 models/prepare_models.py
```

`models/quantize_static_int8.py` and `models/quantize_squeezenet.py`
reproduce the static QDQ INT8 quantization used in `BENCHMARK.md` (synthetic
calibration data, unsigned weights: the scheme that loads under ORT's
Android NNAPI EP; see `BENCHMARK.md` for why signed weights don't).

## Known limitations

- **Synthetic inputs only.** Inputs are random data shaped from the model's
  declared input shapes; dynamic dim 0 (batch) is filled from
  `--batch-size`, other dynamic dims default to 1. Covers the common
  single-dynamic-batch-dim case; models with other dynamic dims will throw.
  This measures latency only, not accuracy.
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
  session.h / session.cpp         # run loop shared by every provider
  stats.h / stats.cpp             # latency stats + CSV append (provider-agnostic)
  device_info.h / device_info.cpp # --device-info: SoC + OS version
scripts/
  plot_results.py                 # CPU vs NNAPI bar chart
build.sh                          # desktop build
build_android.sh                  # Android cross-compile
```

# Building and running on Android

Commands run from the repository root.

This needs a physical arm64 phone connected over USB with USB debugging enabled. The emulator has no
accelerator.

### Toolchain

Built and tested with [Android NDK r27c](https://developer.android.com/ndk/downloads), for arm64-v8a and API 27.

```sh
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh
```

Output in `build-android/`: `onnx-bench`, `libonnxruntime.so`,
`libc++_shared.so`. All three go on the device (see the workflow below).

### Where ONNX Runtime comes from

CMake downloads the official `onnxruntime-android` package from Maven Central. It contains the library and the C++
headers. `-DONNXRUNTIME_ANDROID_VERSION=<version>` selects another version (default `1.22.0`).

If the build machine cannot reach Maven Central, download the package by hand:

```sh
curl -L -o onnxruntime-android.aar \
  https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar
mkdir -p /tmp/ort-android-aar && cd /tmp/ort-android-aar && unzip ../onnxruntime-android.aar
cd -
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh \
  -DONNXRUNTIME_ANDROID_AAR_DIR=/tmp/ort-android-aar
```

## Run it on the phone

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

# 3. Run CPU, then NNAPI, into the same CSV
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

`onnx-bench` looks for the two libraries in its own folder, so `LD_LIBRARY_PATH` is not needed.

## NNAPI specifics

### CLI flags

| Flag | NNAPI flag | Notes |
|---|---|---|
| `--nnapi-fp16` | `NNAPI_FLAG_USE_FP16` | allows fp16, may cost accuracy |
| `--nnapi-nchw` | `NNAPI_FLAG_USE_NCHW` | requires Android API 29+ |
| `--nnapi-cpu-disabled` | `NNAPI_FLAG_CPU_DISABLED` | requires API 29+; see below |

### `--verify-provider`: where did the model run?

ONNX Runtime runs a node on its own CPU kernels if NNAPI cannot take it, without an error. `--verify-provider`
shows this:

1. It opens a separate session with profiling, so the timed runs are not affected.
2. It runs one inference and reads the provider of each node from the profiling trace (`"cat": "Node"` events,
   `"args": {"provider": ...}`).
3. It prints the node count per provider and a warning if less than 80% ran on the requested accelerator.

Example from the phone, `mobilenetv2-12.onnx` with its original dynamic batch dimension:

```
[onnx-bench] Provider assignment (59 node executions):
    CPUExecutionProvider: 59 (100.0%)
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

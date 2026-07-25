# Investigation: does NNAPI actually accelerate anything here?

A written record of a benchmarking investigation done with `onnx-bench`
(this repo) on a real Android device, comparing ONNX Runtime's CPU execution
provider against its NNAPI execution provider across two CNN architectures
and five quantization strategies. The short answer turned out to be "no, not
on this device" -- but the more useful result is *why*, and what it took to
confirm that honestly instead of trusting a `--provider nnapi` flag at face
value.

## Setup

- **Tool**: `onnx-bench` (this repo) -- a native C++ CLI, cross-compiled for
  Android arm64-v8a, run directly on-device via `adb shell` (no APK/Flutter
  wrapper).
- **Device**: Sony Xperia (Qualcomm SM8350 / Snapdragon 888), Android 13
  (API 33), captured via `onnx-bench --device-info`.
- **ONNX Runtime**: 1.22.0, official `onnxruntime-android` AAR (NNAPI EP
  included).
- **Method**: 5 warmup iterations discarded, 20 timed iterations per run,
  same synthetic-input harness for every provider so the only variable is
  provider/model/quantization. `--verify-provider` (ORT's profiling-trace
  per-node EP assignment) used on every NNAPI run to confirm what actually
  executed where, rather than trusting the flag.

## Why this needed its own investigation

Enabling an execution provider flag and getting a number back is not the
same as confirming acceleration happened. ONNX Runtime silently falls back
to CPU per-node when an execution provider can't handle something -- a
`--provider nnapi` run can complete successfully and report a number while
0% of the model actually ran on NNAPI. Trusting that number without
checking is how "NNAPI-accelerated" claims end up being wrong in practice.
`onnx-bench --verify-provider` exists specifically to close that gap, by
parsing ORT's own profiling trace for per-node provider assignment instead
of assuming.

## Results

| # | Model | Quantization | Provider | NNAPI node share | Mean latency | Throughput | Peak RSS |
|---|---|---|---|---|---|---|---|
| 1 | MobileNetV2 | fp32 | cpu | -- | 184.6 ms | 5.4/s | -- |
| 2 | MobileNetV2 | fp32 | nnapi | 100% | 419.4 ms | 2.4/s | -- |
| 3 | MobileNetV2 | dynamic INT8 (signed) | cpu | -- | 170.8 ms | 5.9/s | -- |
| 4 | MobileNetV2 | dynamic INT8 (signed) | nnapi | 25% | 551.0 ms | 1.8/s | -- |
| 5 | MobileNetV2 | static QDQ INT8, signed | both | -- | **model rejected by NNAPI at load time** | -- | -- |
| 6 | MobileNetV2 | static QDQ INT8, unsigned | cpu | -- | 68.5 ms | 14.6/s | 42.5 MB |
| 7 | MobileNetV2 | static QDQ INT8, unsigned | nnapi | 67% | 397.0 ms | 2.5/s | 73.5 MB |
| 8 | SqueezeNet 1.1 | fp32 | cpu | -- | 152.5 ms | 6.6/s | 36.4 MB |
| 9 | SqueezeNet 1.1 | fp32 | nnapi | 100% | 171.6 ms | 5.8/s | 84.9 MB |
| 10 | SqueezeNet 1.1 | static QDQ INT8, unsigned | cpu | -- | 40.7 ms | 24.6/s | 32.9 MB |
| 11 | SqueezeNet 1.1 | static QDQ INT8, unsigned | nnapi | 57% | 146.3 ms | 6.8/s | 71.5 MB |

Rows 1/3 predate the throughput/peak-RSS columns being added to the CSV
schema, hence the blanks there.

**NNAPI was slower than CPU in all eleven runs, across two architecturally
different models (MobileNetV2's inverted residuals vs. SqueezeNet's fire
modules) and every quantization scheme tried.** CPU-side, quantization
delivered exactly the expected win (MobileNetV2: 184.6 ms -> 68.5 ms, 2.7x;
SqueezeNet: 152.5 ms -> 40.7 ms, 3.7x) -- ORT's CPU kernels are clearly doing
their job. NNAPI never caught up, and in the best case (fp32 SqueezeNet) was
still 13% slower with 100% node coverage.

## What was tried, and what each attempt ruled out

1. **fp32, as-shipped MobileNetV2** -- had a dynamic batch dimension.
   Result: NNAPI rejected the entire graph before running anything (0%
   coverage). This ruled out "NNAPI is just slow" as the *first* finding --
   it hadn't run at all. Root cause: NNAPI compiles a fixed graph at
   session-creation time and can't do that with a symbolic shape.
2. **fp32, static shape** (both models) -- confirmed NNAPI *can* accept the
   full graph (100% coverage both times) once the shape issue is removed.
   Still slower than CPU on both. This ruled out "the harness never really
   engaged NNAPI" as an explanation.
3. **Dynamic INT8 quantization** (`quantize_dynamic`, no calibration data) --
   the cheapest quantization path. Its op set (`DynamicQuantizeLinear`,
   `*Integer` ops) is poorly covered by NNAPI -- coverage dropped to 25% and
   latency got worse, not better. Ruled out "any quantization helps."
4. **Static QDQ INT8, signed weights** -- the textbook-correct approach for
   mobile NPU delegation: calibration dataset, standard
   QuantizeLinear/DequantizeLinear ops. NNAPI didn't gracefully fall back on
   this one -- it refused to **load the model at all**
   (`the input/initializer of graph doesn't have valid type ... type: 3`),
   an ORT NNAPI EP limitation around signed INT8 weights for that layer.
   Confirmed the model itself was sound by loading it on CPU, which worked
   immediately. Ruled out "we just did static quantization wrong."
5. **Static QDQ INT8, unsigned weights** -- NNAPI's older, more broadly
   supported quantization scheme. This is the configuration that should
   have been the strongest case for acceleration. It loaded, NNAPI genuinely
   executed the majority of both graphs (67% / 57%), and was still 3.6-5.8x
   slower than CPU, while using 1.7-2.2x the peak memory of the CPU run
   (consistent with running an NNAPI driver stack *and* a CPU fallback
   partition simultaneously). This is the strongest evidence in the whole
   investigation: even doing everything "right" didn't produce a win.

## Conclusion

The bottleneck is almost certainly the Snapdragon 888's NNAPI driver
implementation on this Android build, not a mistake in quantization
strategy or benchmark methodology -- the same negative result reproduced
across two unrelated architectures and the one scheme (static QDQ, unsigned)
considered best practice for mobile NPU delegation. NNAPI driver quality is
well known to vary significantly by chipset vendor and Android version; this
is a concrete, on-device data point for that variance rather than a
theoretical caveat. Practically: **measure on the actual target device
before trusting an NNAPI (or any hardware-delegate) acceleration claim** --
which is exactly what `--verify-provider`, the loud CPU-fallback warning,
and the `soc`/`os_version` CSV columns in this tool are for.

## Reproducing this

Models used (not committed to this repo -- see "Why models aren't
committed" in `README.md`):

- MobileNetV2: [`onnx/models` model zoo, `mobilenetv2-12.onnx`](https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx)
- SqueezeNet 1.1: [`onnx/models` model zoo, `squeezenet1.1-7.onnx`](https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx)

Both ship with a dynamic batch dimension and need it frozen to a static
value before NNAPI will accept them (see README's NNAPI caveats section for
why, and the snippet to do it). `models/quantize_static_int8.py` and
`models/quantize_squeezenet.py` reproduce the static QDQ INT8 quantization
(synthetic calibration data, unsigned weights -- the scheme that actually
loads under ORT's NNAPI EP).

```sh
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh
# push binary + libs + a static-shape model, per README.md's adb workflow
./onnx-bench --model your-model.onnx --provider cpu    --csv results.csv --device-info
./onnx-bench --model your-model.onnx --provider nnapi  --csv results.csv --device-info --verify-provider
python3 scripts/plot_results.py results.csv
```

See `README.md` for the full build/adb workflow, CLI flags, and CSV schema.

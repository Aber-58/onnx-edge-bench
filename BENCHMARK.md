# NNAPI and CPU on a Snapdragon 888

On a Snapdragon 888 with Android 13, ONNX Runtime's NNAPI provider was slower than its CPU provider in all
five configurations it could run. This file records the measurements and how each result was checked.

## Setup

- **Tool:** `onnx-bench` (this repo), cross-compiled for Android arm64-v8a and run through `adb shell`.
- **Device:** Sony Xperia (Qualcomm SM8350 / Snapdragon 888), Android 13 (API 33).
- **ONNX Runtime:** 1.22.0, official `onnxruntime-android` AAR.
- **Method:** 5 warmup iterations discarded, 20 timed iterations per run, synthetic inputs, one CPU thread (the
  default), the same loop for both providers.
- **Raw data:** [`results/`](results/) has the CSV files for rows 1 to 4. The raw files for rows 6 to 11 are lost.
- **Provider check:** `--verify-provider` on every NNAPI run. ONNX Runtime silently runs a node on the CPU when a
  provider cannot take it, so a run with `--provider nnapi` can finish without using NNAPI at all. The check reads
  the provider of each node from ONNX Runtime's profiling trace.

## Results

| # | Model | Quantization | Provider | NNAPI node share | Mean latency | Throughput | Peak RSS |
|---|---|---|---|---|---|---|---|
| 1 | MobileNetV2 | fp32 | cpu | -- | 184.6 ms | 5.4/s | -- |
| 2 | MobileNetV2 | fp32 | nnapi | 100% | 419.4 ms | 2.4/s | -- |
| 3 | MobileNetV2 | dynamic INT8, signed | cpu | -- | 170.8 ms | 5.9/s | -- |
| 4 | MobileNetV2 | dynamic INT8, signed | nnapi | 25% | 551.0 ms | 1.8/s | -- |
| 5 | MobileNetV2 | static QDQ INT8, signed | nnapi | -- | rejected at load time | -- | -- |
| 6 | MobileNetV2 | static QDQ INT8, unsigned | cpu | -- | 68.5 ms | 14.6/s | 42.5 MB |
| 7 | MobileNetV2 | static QDQ INT8, unsigned | nnapi | 67% | 397.0 ms | 2.5/s | 73.5 MB |
| 8 | SqueezeNet 1.1 | fp32 | cpu | -- | 152.5 ms | 6.6/s | 36.4 MB |
| 9 | SqueezeNet 1.1 | fp32 | nnapi | 100% | 171.6 ms | 5.8/s | 84.9 MB |
| 10 | SqueezeNet 1.1 | static QDQ INT8, unsigned | cpu | -- | 40.7 ms | 24.6/s | 32.9 MB |
| 11 | SqueezeNet 1.1 | static QDQ INT8, unsigned | nnapi | 57% | 146.3 ms | 6.8/s | 71.5 MB |

Peak RSS is missing in rows 1 to 4 because the column was added to the CSV later. Throughput is
`batch_size * 1000 / mean_ms`.

NNAPI came closest with fp32 SqueezeNet, where it ran the whole graph and was 13% slower. On the CPU, static
quantization helped as expected: 2.7x for MobileNetV2 (184.6 to 68.5 ms) and 3.7x for SqueezeNet (152.5 to
40.7 ms). Both INT8 models were calibrated with random data, so read these as speed results only.

## Accuracy

Measured on 26 December 2026 on an x86 PC with ONNX Runtime 1.32.0, on the 3,925 validation images of Imagenette (10
ImageNet classes; the model still chooses among all 1,000). Raw numbers: [`results/accuracy.csv`](results/accuracy.csv).

| MobileNetV2 | Calibration | Top-1 | Same prediction as FP32 |
|---|---|---|---|
| FP32 | -- | 79.0% | 100% |
| static QDQ INT8, unsigned | 100 random tensors | 13.6% | 14.6% |
| static QDQ INT8, unsigned | 100 training images | 76.5% | 88.6% |

The random calibration uses the same settings as the model in rows 6 and 7. The INT8 model with image calibration was
not timed on the phone, and the accuracy of the SqueezeNet models was not measured.

## Steps

1. **fp32, MobileNetV2 as shipped.** The model has a dynamic batch dimension. NNAPI compiles a fixed graph when the
   session is created and rejected all of it, so 0% ran on NNAPI and there was no error.
2. **fp32, static shape, both models.** NNAPI took the full graph and was still slower than the CPU.
3. **Dynamic INT8 (`quantize_dynamic`).** NNAPI barely covers its operators (`DynamicQuantizeLinear`, `*Integer`).
   Coverage fell to 25% and latency rose.
4. **Static QDQ INT8, signed weights.** NNAPI refused to load the model
   (`the input/initializer of graph doesn't have valid type ... type: 3`). The same model loads and runs on the CPU
   provider.
5. **Static QDQ INT8, unsigned weights.** The model loaded and 67% / 57% of the nodes ran on NNAPI. It was 3.6x to
   5.8x slower than the CPU and used 1.7x to 2.2x the peak memory.

## Limits

The result held for two different architectures and every quantization that NNAPI would load. The likely cause is
the NNAPI driver of this chipset and Android build. That is an assumption: I did not profile the driver, and I
measured one device only. Results on other phones can differ, so measure on the device you ship to.

I also did not control which CPU cores ran the benchmark or record clock speed and temperature. The Snapdragon 888 has
fast and slow cores, so the absolute CPU times may be better on a fast core. That would make NNAPI look worse, not
better.

## Reproducing this

Models (not in this repo, see [docs/REFERENCE.md](docs/REFERENCE.md)):

- MobileNetV2: [`mobilenetv2-12.onnx`](https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx)
- SqueezeNet 1.1: [`squeezenet1.1-7.onnx`](https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx)

`models/prepare_models.py` freezes the batch dimension. `models/quantize_static_int8.py` and
`models/quantize_squeezenet.py` create the static INT8 models (synthetic calibration data, unsigned weights).
`models/eval_accuracy_imagenette.py` measures the accuracy.

```sh
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build_android.sh
# push binary + libs + a static-shape model, see docs/ANDROID.md
./onnx-bench --model your-model.onnx --provider cpu    --csv results.csv --device-info
./onnx-bench --model your-model.onnx --provider nnapi  --csv results.csv --device-info --verify-provider
python3 scripts/plot_results.py results.csv
```

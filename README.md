# onnx-edge-bench

[![CI](https://github.com/Aber-58/onnx-edge-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Aber-58/onnx-edge-bench/actions/workflows/ci.yml)

A C++ command-line tool that measures how fast an ONNX model runs on a phone, and checks which processor really ran it.

I wanted to know whether Android's accelerator interface NNAPI makes a model faster on my phone. On a Snapdragon 888 it
did not. The CPU was faster in all five configurations that NNAPI could load:

![Mean latency on CPU and NNAPI for five model configurations](docs/cpu_vs_nnapi.png)

- Static INT8 quantization was the change that helped: MobileNetV2 went from 184.6 to 68.5 ms on the CPU.
  That INT8 model was fast but nearly useless, because I had calibrated it with random data (see below).
- NNAPI can fail silently. ONNX Runtime ran the original MobileNetV2 entirely on the CPU although NNAPI was requested,
  without an error. `--verify-provider` detects this.

This is one phone, with random inputs and one CPU thread. Method, all runs and open questions are in
[BENCHMARK.md](BENCHMARK.md).

## Calibration mistake

I first quantized MobileNetV2 with random calibration data and only measured speed. When I checked the accuracy later,
on a PC with the 3,925 validation images of [Imagenette](https://github.com/fastai/imagenette), most of it was gone:

| MobileNetV2 | Top-1 accuracy |
|---|---|
| FP32 | 79.0% |
| Static INT8, calibrated with random data | 13.6% |
| Static INT8, calibrated with 100 training images | 76.5% |

I have not timed the INT8 model with image calibration on the phone yet. The script is
[`models/eval_accuracy_imagenette.py`](models/eval_accuracy_imagenette.py).

## Try it

Linux x86-64 with CMake 3.19 or newer and a C++17 compiler. CMake downloads ONNX Runtime 1.22.

```sh
./build.sh
curl -L -o squeezenet.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
./build/onnx-bench --model squeezenet.onnx --iterations 100 --verify-provider
```

`./build/onnx-bench --help` lists all options. For a phone, see [docs/ANDROID.md](docs/ANDROID.md).

## How it works

1. Load the model with the chosen provider (`cpu`, `nnapi` or `cuda`) and create random inputs in the right shape.
2. Discard the warmup runs, then time each run with a monotonic clock.
3. Append mean, median, standard deviation, percentiles and peak memory to a CSV file.

With `--verify-provider`, a second session first runs the model once with ONNX Runtime's profiler. The tool counts how
many nodes each provider ran and warns if less than 80% ran on the requested one. The timed session has no profiler.

| Path | Content |
|---|---|
| `src/session.cpp` | benchmark loop and provider check |
| `src/stats.cpp`, `src/cli.cpp` | statistics, CSV output, arguments |
| `tests/` | unit tests and one end-to-end run on a tiny model |
| `results/` | measurements |
| `models/` | scripts that prepare and quantize the test models |
| [`docs/REFERENCE.md`](docs/REFERENCE.md) | CSV columns, test models, known limitations |

```sh
ctest --test-dir build --output-on-failure
```

CUDA support compiles, but I have never run it on a GPU.

## License

[MIT](LICENSE)

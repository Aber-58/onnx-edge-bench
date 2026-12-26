# Reference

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

## Test models

The `.onnx` files are not in this repo. Download them from the ONNX Model Zoo:

```sh
curl -L -o models/mobilenetv2-12.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
curl -L -o models/squeezenet1.1-7.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
```

MobileNetV2 ships with a dynamic batch dimension, which NNAPI rejects
outright (see [ANDROID.md](ANDROID.md)). Freeze it to a static value and upgrade the opset
(needed for QDQ quantization) with:

```sh
python3 models/prepare_models.py
```

`models/quantize_static_int8.py` and `models/quantize_squeezenet.py`
reproduce the static QDQ INT8 quantization used in [`BENCHMARK.md`](../BENCHMARK.md) (synthetic
calibration data, unsigned weights: the scheme that loads under ORT's
Android NNAPI EP; see [`BENCHMARK.md`](../BENCHMARK.md) for why signed weights don't).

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

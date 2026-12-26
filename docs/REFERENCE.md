# Reference

## CSV columns

```
timestamp,provider,model,iterations,warmup,batch_size,threads,
mean_ms,median_ms,stddev_ms,min_ms,max_ms,p90_ms,p95_ms,p99_ms,
throughput_infer_per_sec,peak_rss_mb,
nnapi_flags,provider_report,soc,os_version
```

- `throughput_infer_per_sec` is `batch_size * 1000 / mean_ms`.
- `peak_rss_mb` is the peak memory of the process (`VmHWM` in `/proc/self/status`).
- `nnapi_flags` lists the NNAPI flags that were set, for example `fp16,cpu_disabled`.
- `provider_report` needs `--verify-provider`, for example `CPUExecutionProvider=159;NnapiExecutionProvider=53`.
- `soc` and `os_version` need `--device-info`.

## Test models

The models are not in this repo. They come from the ONNX Model Zoo:

```sh
curl -L -o models/mobilenetv2-12.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
curl -L -o models/squeezenet1.1-7.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
python3 models/prepare_models.py
```

`prepare_models.py` sets the batch dimension to 1, because NNAPI rejects dynamic shapes.
`models/quantize_static_int8.py` and `models/quantize_squeezenet.py` then create the INT8 models.

## Known limitations

- Inputs are random, so the tool measures latency and not accuracy.
- Only the first dimension of an input may be dynamic. Other dynamic dimensions are set to 1, which some models reject.
- The minimum is Android API 27. `--nnapi-nchw` and `--nnapi-cpu-disabled` have no effect below API 29.
- The CUDA provider compiles, but was never run on a GPU.

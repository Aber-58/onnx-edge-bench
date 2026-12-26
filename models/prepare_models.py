#!/usr/bin/env python3
"""Freezes the dynamic batch dim and upgrades the opset on the two ONNX Model
Zoo models used in BENCHMARK.md, producing the inputs that
quantize_static_int8.py / quantize_squeezenet.py expect.

Run after downloading the source models (see docs/REFERENCE.md, "Test models"
section for the curl commands):

    python3 models/prepare_models.py
"""

import onnx
from onnx import version_converter


def freeze_batch_dim(model, batch_size=1):
    for io in list(model.graph.input) + list(model.graph.output):
        dim0 = io.type.tensor_type.shape.dim[0]
        if dim0.dim_param:
            dim0.Clear()
            dim0.dim_value = batch_size
    return model


def prepare(source_path, static_path, upgraded_path, target_opset=13):
    model = onnx.load(source_path)
    model = freeze_batch_dim(model)
    onnx.save(model, static_path)
    print(f"wrote {static_path} (static batch dim)")

    model13 = version_converter.convert_version(model, target_opset)
    onnx.save(model13, upgraded_path)
    print(f"wrote {upgraded_path} (opset {target_opset}, needed for per-tensor QDQ quantization)")


if __name__ == "__main__":
    prepare("mobilenetv2-12.onnx", "mobilenetv2-12-static.onnx", "mobilenetv2-13-static.onnx")
    prepare("squeezenet1.1-7.onnx", "squeezenet1.1-static.onnx", "squeezenet1.1-13.onnx")

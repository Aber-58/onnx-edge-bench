#!/usr/bin/env python3
"""Static INT8 quantization of MobileNetV2 for BENCHMARK.md.

Calibrated with random data. That is enough to measure speed, but the resulting model
reaches only 13.6% top-1 (eval_accuracy_imagenette.py). Use real images for a usable model.
"""

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


class SyntheticCalibrationDataReader(CalibrationDataReader):
    def __init__(self, input_name, shape, n_samples=100, seed=0):
        rng = np.random.default_rng(seed)
        # about the range of ImageNet-normalized images
        self._data = [
            {input_name: rng.normal(0.0, 1.0, size=shape).astype(np.float32)}
            for _ in range(n_samples)
        ]
        self._iter = iter(self._data)

    def get_next(self):
        return next(self._iter, None)


if __name__ == "__main__":
    input_model = "mobilenetv2-13-static.onnx"
    output_model = "mobilenetv2-13-int8-static-qdq-uint8.onnx"
    input_name = "input"
    shape = (1, 3, 224, 224)

    reader = SyntheticCalibrationDataReader(input_name, shape, n_samples=100)
    quantize_static(
        input_model,
        output_model,
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QUInt8,  # NNAPI refused to load signed weights
        per_channel=False,
    )
    print(f"wrote {output_model}")

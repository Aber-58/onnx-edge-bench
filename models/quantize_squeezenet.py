#!/usr/bin/env python3
"""One-off script: static QDQ INT8 quantization of squeezenet1.1-13.onnx.

Same approach as quantize_static_int8.py (unsigned QUInt8 weights, the
scheme confirmed to load under ORT's Android NNAPI EP), applied to a second
model architecture to check whether the NNAPI-vs-CPU finding is
MobileNetV2-specific or systemic to this device's NNAPI driver.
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
        self._data = [
            {input_name: rng.normal(0.0, 1.0, size=shape).astype(np.float32)}
            for _ in range(n_samples)
        ]
        self._iter = iter(self._data)

    def get_next(self):
        return next(self._iter, None)


if __name__ == "__main__":
    input_model = "squeezenet1.1-13.onnx"
    output_model = "squeezenet1.1-13-int8-static-qdq-uint8.onnx"
    input_name = "data"
    shape = (1, 3, 224, 224)

    reader = SyntheticCalibrationDataReader(input_name, shape, n_samples=100)
    quantize_static(
        input_model,
        output_model,
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QUInt8,
        per_channel=False,
    )
    print(f"wrote {output_model}")

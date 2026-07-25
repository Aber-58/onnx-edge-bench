#!/usr/bin/env python3
"""One-off script: static QDQ INT8 quantization of mobilenetv2-12-static.onnx.

Not part of the onnx-bench CLI -- this is model-prep tooling used once to
produce the quantized model referenced in the README/benchmark writeup.
Calibration data is synthetic (random, ImageNet-normalized-range noise)
since no labeled calibration dataset was set up; sufficient to exercise the
quantization + NNAPI-acceptance question this script exists to answer, not
intended to validate classification accuracy of the resulting model.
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
        # Roughly ImageNet-normalized range so activation distributions are
        # in a plausible ballpark for a MobileNetV2-style input.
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
        weight_type=QuantType.QUInt8,  # NNAPI's mature quantized path is unsigned end-to-end
        per_channel=False,
    )
    print(f"wrote {output_model}")

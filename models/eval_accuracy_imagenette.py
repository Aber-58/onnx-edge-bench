#!/usr/bin/env python3
"""Top-1 accuracy of MobileNetV2 in FP32 and in static INT8, calibrated once with
random data (as in quantize_static_int8.py) and once with 100 training images.

    pip install onnx onnxruntime pillow numpy
    python3 models/eval_accuracy_imagenette.py DIR

DIR must contain mobilenetv2-12.onnx and the unpacked imagenette2-320 folder.
Runs on the CPU of the PC, not on the phone.
"""

import glob
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import version_converter
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image

# Imagenette folder -> ImageNet class index
CLASS_INDEX = {
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
    "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701,
}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
N_CALIBRATION = 100


def preprocess(path):
    """Resize the short side to 256, crop the central 224x224 pixels, normalize."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = 256 / min(w, h)
    image = image.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
    w, h = image.size
    left, top = (w - 224) // 2, (h - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))
    return ((np.asarray(image, np.float32).transpose(2, 0, 1) / 255 - MEAN) / STD)[None]


class Reader(CalibrationDataReader):
    def __init__(self, samples):
        self._iter = iter([{"input": x} for x in samples])

    def get_next(self):
        return next(self._iter, None)


def prepare_fp32(source, target):
    model = onnx.load(source)
    for io in list(model.graph.input) + list(model.graph.output):
        dim0 = io.type.tensor_type.shape.dim[0]
        if dim0.dim_param:
            dim0.Clear()
            dim0.dim_value = 1
    onnx.save(version_converter.convert_version(model, 13), target)


def quantize(source, target, samples):
    quantize_static(
        source,
        target,
        Reader(samples),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QUInt8,
        per_channel=False,
    )


def main(folder):
    data = f"{folder}/imagenette2-320"
    fp32 = f"{folder}/mobilenetv2-13-fp32.onnx"
    int8_random = f"{folder}/mobilenetv2-13-int8-random.onnx"
    int8_images = f"{folder}/mobilenetv2-13-int8-images.onnx"
    prepare_fp32(f"{folder}/mobilenetv2-12.onnx", fp32)

    rng = np.random.default_rng(0)
    noise = [rng.normal(0, 1, (1, 3, 224, 224)).astype(np.float32) for _ in range(N_CALIBRATION)]
    quantize(fp32, int8_random, noise)

    train = sorted(glob.glob(f"{data}/train/*/*.JPEG"))
    chosen = np.random.default_rng(1).choice(len(train), N_CALIBRATION, replace=False)
    quantize(fp32, int8_images, [preprocess(train[i]) for i in chosen])

    val = sorted(glob.glob(f"{data}/val/*/*.JPEG"))
    labels = np.array([CLASS_INDEX[path.split("/")[-2]] for path in val])
    print("images", len(val), "onnxruntime", ort.__version__)
    reference = None
    for name, path in [("fp32", fp32), ("int8_random", int8_random), ("int8_images", int8_images)]:
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        predicted = np.array(
            [int(np.argmax(session.run(None, {"input": preprocess(p)})[0])) for p in val]
        )
        reference = predicted if reference is None else reference
        top1, agree = (predicted == labels).mean(), (predicted == reference).mean()
        print(f"{name} top1={100 * top1:.1f}% agree_with_fp32={100 * agree:.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])

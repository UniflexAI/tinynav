"""Calibrate INT8 Q/K/V projections for TinyNav's FP16 DINOv2 export."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static


def frames(paths):
    # Match Dinov2TRT.preprocess_image without importing the CUDA runtime.
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot read calibration frame: {path}")
        gray = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_CUBIC)
        pixels = (gray.astype(np.float32) / 255 - mean) / std
        yield {"pixel_values": pixels[None].astype(np.float32)}


class Reader(CalibrationDataReader):
    def __init__(self, paths):
        self.inputs = frames(paths)

    def get_next(self):
        return next(self.inputs, None)


def channel_peaks(model, names, paths):
    outputs = model.graph.output
    for name in names:
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT16, [None, None, None]))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    del outputs[-len(names):]
    peaks = {}
    for inputs in frames(paths):
        for name, x in zip(names, session.run(names, inputs)):
            peaks[name] = np.maximum(peaks.get(name, 0), np.abs(x).max(axis=(0, 1)).astype(np.float32))
    return peaks


def smooth_qkv(model, paths):
    groups = defaultdict(list)
    for node in model.graph.node:
        if node.op_type == "MatMul" and node.name.endswith(("/query/MatMul", "/key/MatMul", "/value/MatMul")):
            groups[node.input[0]].append(node)
    if not groups or any(len(group) != 3 for group in groups.values()):
        raise ValueError("Expected shared DINOv2 query, key and value inputs")

    weights = {w.name: w for w in model.graph.initializer}
    peaks = channel_peaks(model, list(groups), paths)
    for name, group in groups.items():
        # SmoothQuant: divide the preceding LayerNorm by s and multiply the
        # three weight matrices by s. No extra operations at inference time.
        matrices = [weights[n.input[1]] for n in group]
        wmax = np.maximum.reduce([np.abs(numpy_helper.to_array(w)).max(axis=1) for w in matrices])
        scale = np.maximum(peaks[name], 1e-5) ** 0.6 / np.maximum(wmax.astype(np.float32), 1e-5) ** 0.4
        norm = name.rsplit("/", 1)[0].strip("/").replace("/", ".")
        for suffix in (".weight", ".bias"):
            w = weights[norm + suffix]
            w.CopyFrom(numpy_helper.from_array((numpy_helper.to_array(w) / scale).astype(np.float16), w.name))
        for w in matrices:
            w.CopyFrom(numpy_helper.from_array((numpy_helper.to_array(w) * scale[:, None]).astype(np.float16), w.name))
    return [n.name for group in groups.values() for n in group]


def quantize(src, dst, paths):
    # Opset 19 supports FP16 scales on QuantizeLinear and DequantizeLinear.
    model = onnx.version_converter.convert_version(onnx.load(src), 19)
    nodes = smooth_qkv(model, paths)
    quantize_static(
        model, dst, Reader(paths), nodes_to_quantize=nodes, op_types_to_quantize=["MatMul"],
        per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        extra_options={"ActivationSymmetric": True, "OpTypesToExcludeOutputQuantization": ["MatMul"]},
    )
    onnx.checker.check_model(str(dst))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("frames", type=Path, nargs="+")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Choose a different output path to preserve the FP16 model")
    quantize(args.source, args.output, args.frames)

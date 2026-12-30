"""Build a SuperPoint plan on the GPU where it will run. No calibration data needed here."""
import argparse
from pathlib import Path

import tensorrt as trt


def build(source, output, int8):
    if source.resolve() == output.resolve():
        raise ValueError("Choose a separate output path")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(source.read_bytes()):
        raise ValueError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    layers = [net.get_layer(i) for i in range(net.num_layers)]
    quantized = any(layer.type == trt.LayerType.QUANTIZE for layer in layers)
    if int8 != quantized:
        raise ValueError("Pass --int8 with explicit Q/DQ weights only, or use the original ONNX for FP16")
    output_types = {"kpts": trt.float32, "scores": trt.float32, "descps": trt.float16, "mask": trt.bool}
    if {net.get_output(i).name for i in range(net.num_outputs)} != set(output_types):
        raise ValueError("Unexpected SuperPoint outputs")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if int8:
        config.set_flag(trt.BuilderFlag.INT8)
    # Keep the normal dynamic profile. With 8.5.2 we observed out-of-frame
    # coordinates at narrower widths, so specialize to TRTBase's actual input.
    optimum = (1, 1, 320, 424)
    minimum = (1, 1, 240, 272)
    if trt.__version__.startswith("8."):
        minimum = optimum
        net.get_input(0).shape = optimum
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2048 << 20)
        if int8:
            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            for layer in layers:
                if layer.type == trt.LayerType.TOPK:
                    layer.precision = trt.float16

    profile = builder.create_optimization_profile()
    profile.set_shape("image", minimum, optimum, optimum)
    if config.add_optimization_profile(profile) != 0:
        raise RuntimeError("Invalid SuperPoint profile")
    for i in range(net.num_outputs):
        tensor = net.get_output(i)
        tensor.dtype = output_types[tensor.name]
    plan = builder.build_serialized_network(net, config)
    if plan is None:
        raise RuntimeError("SuperPoint engine build failed")
    output.write_bytes(bytes(plan))
    print(f"TensorRT {trt.__version__} built {output} with image profile {minimum} to {optimum}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--int8", action="store_true", help="Expect a calibrated, explicit-Q/DQ ONNX")
    args = ap.parse_args()
    build(args.source, args.output, args.int8)

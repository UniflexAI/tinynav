#!/usr/bin/env bash
# Snapshot only the target JetPack SDK files needed to build and run the bindings.
set -eu
out=$1
lib=/usr/lib/aarch64-linux-gnu
cuda=/usr/local/cuda-12.6/targets/aarch64-linux
test -f /etc/nv_tegra_release && grep -q '^# R36 ' /etc/nv_tegra_release || exit 1
test "$(readlink -f "$lib/libnvinfer.so.10")" = "$lib/libnvinfer.so.10.7.0"
mkdir -p "$out"/{include,lib,bin}
cp -a "$cuda/include/." "$out/include/"
cp /usr/include/aarch64-linux-gnu/Nv*.h "$out/include/"
mkdir -p "$out/include/onnx"
cp "$out/include/NvOnnxParser.h" "$out/include/onnx/"
cp /usr/src/tensorrt/bin/trtexec "$out/bin/"
cp /usr/lib/python3.10/dist-packages/tensorrt/__init__.py "$out/"
grep -q '10\.7\.0' "$out/__init__.py"
for name in nvinfer nvinfer_plugin nvonnxparser nvinfer_dispatch nvinfer_lean; do
    cp -L "$lib/lib$name.so.10" "$out/lib/lib$name.so.10"
    ln -sf "lib$name.so.10" "$out/lib/lib$name.so"
done
cp "$lib/libnvinfer_builder_resource.so.10.7.0" "$out/lib/"
cp -L "$cuda/lib/libcudart.so.12" "$cuda/lib/libcudla.so.1" "$out/lib/"

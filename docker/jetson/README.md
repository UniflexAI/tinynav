# Jetson navigation image

Run on the target Orin with JetPack development headers, CUDA 12.6, TensorRT 10.7.0, the NVIDIA Docker runtime and Buildx. The host provides the SDK and GPU driver. The ROS 2 Jazzy container uses Ubuntu 24.04 and Python 3.12. It compiles its own TensorRT Python extension. Only the pure Python package initializer is taken from the host Python package.

From the repository root, run

```bash
git lfs pull
docker/jetson/build.sh
```

The script builds in stages to limit peak memory. Allow swap on an 8 GB board. Run on an idle device. Set JOBS=2 to limit GTSAM native compilation. Set UBUNTU_MIRROR to a local Ubuntu ports mirror if needed. The script caches packages, SDK files and source archives in .jetson-inputs. Use a new JETSON_INPUTS directory when changing SDK or source revisions. Docker BuildKit also caches the compiler work directories. The final tinynav:jazzy-jetson tag is updated after a GPU import check. Keep SDK files, plans and images local to the device.

## Build the navigation engines

Keep ONNX inputs and generated plans in a dedicated host directory. The Docker context excludes them. Use git-lfs materialized files from the same checkout. The following uses the four default navigation networks.

```bash
mkdir -p .jetson-inputs/models
cp tinynav/models/{Makefile,superpoint_fp16_dynamic.onnx,lightglue_fp16.onnx,retinify_0_1_5_dynamic.onnx,dinov2_base_224x224_fp16.onnx} .jetson-inputs/models/
docker run --rm --runtime nvidia --network none \
    -v "$PWD/.jetson-inputs/models:/models" tinynav:jazzy-jetson \
    make -C /models TRTEXEC='trtexec --skipInference' superpoint retinify lightglue dinov2
```

Use an empty model directory after changing GPU or TensorRT. The make targets can otherwise reuse old plans.

## Offline shell

```bash
docker run -it --rm --runtime nvidia --network none --shm-size=1g \
    -v "$PWD/.jetson-inputs/models:/tinynav/tinynav/models:ro" \
    -v "$PWD/recordings:/recordings:ro" tinynav:jazzy-jetson
```

Launch ROS nodes and bag playback inside the same isolated container. Run python tests/test_input_aligner_csv_cases.py to check the input filter. No host networking or robot access is required.

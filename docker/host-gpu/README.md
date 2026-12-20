# Use the host GPU libraries on x86_64

The root Dockerfile uses ROS 2 Jazzy, Ubuntu 24.04 and Python 3.12. The default
`gpu-0` stage installs a pinned CUDA runtime and TensorRT for x86_64 or server
arm64 (SBSA). Setting `HOST_GPU=1` selects `gpu-1` on x86_64. That stage sets
the CUDA paths and an image label for `run.sh`. The entrypoint checks that
the required host libraries and tools are mounted.

**Jetson Orin** uses the [on-device build](../jetson/README.md). Stock JetPack 6
ships TensorRT bindings for Python 3.10. The Jetson build compiles the binding
for Python 3.12 against the JetPack SDK. Do not use the SBSA packages on Jetson.

## Requirements

- An x86_64 Ubuntu 24.04 host with an NVIDIA GPU and driver, Docker and the
  NVIDIA container runtime.
- CUDA 12 in `/usr/local/cuda-12.x`. If multiple versions are installed, point
  `/usr/local/cuda` at the version to use.
- NVIDIA's TensorRT 10 deb packages for CUDA 12, including `libnvinfer10`,
  `python3-libnvinfer` for Python 3.12 and `libnvinfer-bin` for `trtexec`.

cuDNN is optional. The launcher mounts the host's cuDNN libraries when present.
Install the version required by any additional plugins you use.

## Check and build

Run from the repository root. The build helper selects host libraries when the
checks pass. Otherwise it builds the complete image on desktop and server hosts.

```bash
bash docker/host-gpu/host_check.sh
git lfs pull
bash docker/host-gpu/build.sh              # tag tinynav:local
bash docker/host-gpu/build.sh --no-app     # omit the web app and Flutter
bash docker/host-gpu/build.sh --host-gpu   # require host libraries
bash docker/host-gpu/build.sh --full       # use the complete image
```

For a direct build, use the CUDA version printed by
`bash docker/host-gpu/host_check.sh --build-args`. For example, on CUDA 12.8 run

```bash
docker build --build-arg HOST_GPU=1 --build-arg HOST_GPU_CUDA=12.8 -t tinynav:local .
```

## Run

```bash
bash docker/host-gpu/run.sh                       # mount this checkout at /tinynav
bash docker/host-gpu/run.sh -- bash /tinynav/scripts/run_rosbag_examples.sh
bash docker/host-gpu/run.sh --no-workspace        # use the code in the image
```

For a host-GPU image, `run.sh` checks that the host CUDA version matches the
image label. It passes `--gpus all` and mounts these paths read-only.

- The selected CUDA toolkit directory.
- TensorRT, ONNX parser and available cuDNN libraries in
  `/usr/lib/x86_64-linux-gnu`, mounted file by file.
- TensorRT packages in `/usr/lib/python3.12/dist-packages`,
  `/usr/src/tensorrt/bin` and, when present, `/usr/bin/trtexec`.

Use `bash docker/host-gpu/host_check.sh --mounts` to print the exact mounts.
`TINYNAV_SKIP_GPU_CHECK=1` bypasses the entrypoint check for CPU-only tests.

## Verify

Run inside the container.

```bash
python -c "import tensorrt; print(tensorrt.__version__)"
trtexec --version
make -C /tinynav/tinynav/models all
```

Rebuild the image after changing CUDA versions. Regenerate the TensorRT plans
after changing the GPU or TensorRT version. Use a clean plan directory to avoid
reusing older engines.

Run the script tests from the repository root.

```bash
python3 -m unittest discover -s docker/host-gpu -p 'test_*.py'
```

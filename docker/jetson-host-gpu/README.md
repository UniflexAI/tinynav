# TinyNav image for Jetson that reuses the host's JetPack (`HOST_GPU=1`)

The root `Dockerfile` builds TinyNav on a JetPack base image, which carries CUDA, cuDNN
and the TensorRT libraries inside the image. A Jetson running JetPack already has the
very same libraries on the host. Built with `HOST_GPU=1`, the same `Dockerfile` leaves
them out and the host's copies are mounted read-only when the container starts.
Everything else is the same recipe; the default build (`HOST_GPU=0`) is unchanged.
This directory holds the scripts to check a host, build and run it.

| | Default image | `HOST_GPU=1` image |
|---|---|---|
| CUDA, cuDNN, TensorRT libraries | inside the image | from the host, mounted read-only |
| TensorRT Python binding, `trtexec` | inside | from the host, mounted read-only |
| Base | JetPack base image | `ros:humble` |
| Web app (Flutter) | inside | inside by default; `--no-app` leaves it out |
| Platforms | x86_64 and Jetson | Jetson only |

Size, measured without the web app: about **4.4 GB compressed**
to download or copy, instead of about 8.9 GB, and about half the disk space. A
dependency-only change rebuilds only the last layers.

## Requirements

| | Needed |
|---|---|
| Device | NVIDIA Jetson Orin (Nano, NX, AGX) |
| JetPack | **6.1 – 6.2.x**: L4T R36.4 or a later R36 release, i.e. CUDA 12.6, cuDNN 9, TensorRT 10 (10.3 from JetPack, or a later 10.x installed from the CUDA repository) |
| Host packages | the JetPack runtime (`sudo apt install nvidia-jetpack`), so that `/usr/local/cuda-12.6`, the TensorRT and cuDNN libraries, TensorRT's Python binding (`python3-libnvinfer`) and `trtexec` (`libnvinfer-bin`) exist |
| Docker | with the NVIDIA container runtime (`docker info` lists `nvidia` under Runtimes) |

Not supported: JetPack 5.x (L4T R35) and 6.0 (R36.3, TensorRT 8.6), JetPack 7, x86_64
machines. Use the default build there.

Check a device first; nothing on it is changed:

```bash
bash docker/jetson-host-gpu/host_check.sh
```

```text
✅ L4T R36.4.3
✅ TensorRT 10.3.0.30-1+cuda12.5
✅ TensorRT Python binding
✅ trtexec
✅ CUDA 12.6
✅ libnvinfer.so.10
...
✅ Docker with the nvidia runtime
This host can run the host-GPU image.
```

Each failed line says what is missing and how to fix it.

## Build

On the Jetson itself (the host is checked first):

```bash
git lfs pull
bash docker/jetson-host-gpu/build.sh            # tags tinynav:jetson-host-gpu
bash docker/jetson-host-gpu/build.sh --no-app   # without the web app, smaller and faster
```

On an x86_64 machine through arm64 emulation (`qemu-user-static` / binfmt). Expect
hours: gtsam and several other packages compile under emulation.

```bash
bash docker/jetson-host-gpu/build.sh --cross
```

The image carries no TensorRT at all, so the same image runs on any supported host,
whatever its TensorRT 10 version.

Or plain Docker, from the repository root:

```bash
docker build --build-arg HOST_GPU=1 --build-arg BASE=ros:humble \
  -t tinynav:jetson-host-gpu .
```

## Run

```bash
bash docker/jetson-host-gpu/run.sh                       # a shell, this checkout at /tinynav
bash docker/jetson-host-gpu/run.sh -- bash /tinynav/scripts/run_rosbag_examples.sh
bash docker/jetson-host-gpu/run.sh --no-workspace        # the code baked into the image
```

`run.sh` checks the host, then starts the container with the same arguments as
`.devcontainer/devcontainer.json` (host network, `/dev`, X11, `~/.local/share/tinynav`),
the NVIDIA runtime, and these read-only mounts from the host:

- `/usr/local/cuda-12.6`;
- every `libnvinfer*`, `libnvonnxparser*` and `libcudnn*` library in
  `/usr/lib/aarch64-linux-gnu` (cuDNN 9 is split into several libraries, and TensorRT
  loads its builder resource when building engines), file by file, so the container
  keeps its own system libraries;
- TensorRT's Python packages (`tensorrt`, `tensorrt_lean`, `tensorrt_dispatch`) in
  `/usr/lib/python3.10/dist-packages`, and `/usr/src/tensorrt/bin` (`trtexec`);
- `/usr/lib/aarch64-linux-gnu/nvidia`, only when the NVIDIA runtime does not provide it
  itself (newer runtimes do, and write into it).

To start it another way, mount the same paths: `host_check.sh --mounts` prints them as
`host:container:ro`. Without them the container stops at start and says what is
missing. `TINYNAV_SKIP_GPU_CHECK=1` starts it anyway, for CPU-only use and checks
(TensorRT cannot load then).

The VS Code dev container keeps using the root image: its run arguments cannot list
the host's libraries file by file.

## Verify on a device

Inside the container:

```bash
python -c "import tensorrt; print(tensorrt.__version__)"   # the host's version, e.g. 10.3.0
trtexec --version
make -C /tinynav/tinynav/models all                        # builds the TensorRT engines on this GPU
```

TensorRT engines (`*.plan`) are specific to the GPU and TensorRT version that built
them, exactly as with the root image.

## When the host changes

Everything GPU-related comes from the host when the container starts, so upgrading
TensorRT within 10.x (for example to 10.7 from NVIDIA's CUDA repository) needs no
rebuild: run `host_check.sh` again and rebuild the TensorRT engines. A JetPack with a
different CUDA or cuDNN series, or Ubuntu release, is not covered until the `HOST_GPU`
parts of the root Dockerfile and this directory are updated for it.

## In the root Dockerfile

`HOST_GPU=1` changes these steps, each marked there: the base (`BASE=ros:humble`, set by
`build.sh`), TensorRT (not installed), ROS's apt key and source (already in
`ros:humble`), `colcon-override-check` (missing in `ros:humble`), the entrypoint's mount
check, and the final environment (`image-1`: CUDA paths and `TINYNAV_HOST_GPU`).
`WITH_APP=0` leaves out the web app in either build.

Tests for the scripts:

```bash
python3 -m unittest discover -s docker/jetson-host-gpu -p 'test_*.py'
```

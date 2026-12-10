# TinyNav image that reuses the host's CUDA, cuDNN and TensorRT (`HOST_GPU=1`)

The root `Dockerfile` builds TinyNav on a CUDA base image (JetPack on a Jetson), which
carries CUDA, cuDNN and the TensorRT libraries inside the image. A Jetson running JetPack,
or an x86_64 machine with NVIDIA's packages installed, already has these libraries on the
host. Built with `HOST_GPU=1`, the same `Dockerfile` leaves them out and the host's
copies are mounted read-only when the container starts. Everything else is the same
recipe; the default build (`HOST_GPU=0`) is unchanged.

`build.sh` checks the host first: when it matches, it builds the host-GPU image;
otherwise it builds the default, complete image, so it is safe to use on any machine.

| | Default image | `HOST_GPU=1` image |
|---|---|---|
| CUDA, cuDNN, TensorRT libraries | inside the image | from the host, mounted read-only |
| TensorRT Python binding, `trtexec` | inside | from the host, mounted read-only |
| Base | CUDA / JetPack base image | `ros:humble` |
| Web app (Flutter) | inside | inside by default; `--no-app` leaves it out |
| Platforms | x86_64 and Jetson | Jetson and x86_64, when the host matches |

Size on a Jetson, measured without the web app: about **4.4 GB compressed** to download
or copy, instead of about 8.9 GB, and about half the disk space. A dependency-only
change rebuilds only the last layers.

## Requirements

On every host: TensorRT 10 with its Python binding (`python3-libnvinfer`) and `trtexec`
(`libnvinfer-bin`), cuDNN 9 and CUDA 12, installed from NVIDIA's packages, and Docker
with the NVIDIA container runtime (`docker info` lists `nvidia` under Runtimes).

| | Jetson | x86_64 |
|---|---|---|
| Device | NVIDIA Jetson Orin (Nano, NX, AGX) | a PC with an NVIDIA GPU and its driver |
| System | **JetPack 6.1 – 6.2.x**: L4T R36.4 or a later R36 release | **Ubuntu 22.04**, the image's release, so the host's libraries load in it |
| CUDA | 12.6, from JetPack | any 12.x in `/usr/local/cuda-12.x` (the one `/usr/local/cuda` points to, if several) |
| TensorRT | 10.3 from JetPack, or a later 10.x from the CUDA repository | any 10.x built for CUDA 12 (the `libnvinfer10` package version ends in `+cuda12.x`) |
| Packages | `sudo apt install nvidia-jetpack` | NVIDIA's `cuda-toolkit-12-x`, `cudnn9-cuda-12`, `tensorrt` (or `libnvinfer10`, `python3-libnvinfer`, `libnvinfer-bin`) from the CUDA repository |

Not covered, where `build.sh` builds the default image: JetPack 5.x (L4T R35) and 6.0
(R36.3, TensorRT 8.6), JetPack 7, other Ubuntu releases, CUDA 13, TensorRT from a tar
or pip instead of the deb packages.

Check a host first; nothing on it is changed:

```bash
bash docker/host-gpu/host_check.sh
```

```text
✅ Ubuntu 22.04
✅ TensorRT 10.13.0.35-1+cuda12.9
✅ TensorRT Python binding
✅ trtexec
✅ CUDA 12.8
✅ libnvinfer.so.10
...
✅ Docker with the nvidia runtime
This host can run the host-GPU image.
```

Each failed line says what is missing and how to fix it.

## Build

On the host itself (it is checked first):

```bash
git lfs pull
bash docker/host-gpu/build.sh              # tags tinynav:local
bash docker/host-gpu/build.sh --no-app     # without the web app, smaller and faster
bash docker/host-gpu/build.sh --host-gpu   # fail instead of building the complete image
bash docker/host-gpu/build.sh --full       # the complete image, without checking
```

For a Jetson, on an x86_64 machine through arm64 emulation (`qemu-user-static` /
binfmt). Expect hours: gtsam and several other packages compile under emulation.

```bash
bash docker/host-gpu/build.sh --cross
```

The image carries no TensorRT at all, so the same image runs on any matching host of
its architecture and CUDA version, whatever its TensorRT 10 version.

Or plain Docker, from the repository root (`host_check.sh --build-args` prints the
last two arguments for this host):

```bash
docker build --build-arg HOST_GPU=1 --build-arg BASE=ros:humble \
  --build-arg HOST_ARCH=x86_64 --build-arg HOST_GPU_CUDA=12.8 -t tinynav:local .
```

## Run

```bash
bash docker/host-gpu/run.sh                       # a shell, this checkout at /tinynav
bash docker/host-gpu/run.sh -- bash /tinynav/scripts/run_rosbag_examples.sh
bash docker/host-gpu/run.sh --no-workspace        # the code baked into the image
```

`run.sh` starts either image. For a host-GPU image it checks the host and that its CUDA
version is still the one the image was built for, then starts the container with the
same arguments as `.devcontainer/devcontainer.json` (host network, `/dev`, X11,
`~/.local/share/tinynav`), the GPU (`--runtime nvidia` on a Jetson, `--gpus all` on
x86_64), and these read-only mounts from the host:

- `/usr/local/cuda-12.x`;
- every `libnvinfer*`, `libnvonnxparser*` and `libcudnn*` library in
  `/usr/lib/<arch>-linux-gnu` (cuDNN 9 is split into several libraries, and TensorRT
  loads its builder resource when building engines), file by file, so the container
  keeps its own system libraries;
- TensorRT's Python packages (`tensorrt`, `tensorrt_lean`, `tensorrt_dispatch`) in
  `/usr/lib/python3.10/dist-packages`, and `/usr/src/tensorrt/bin` (`trtexec`), plus
  `/usr/bin/trtexec` when it exists (TensorRT 10.14+ from the CUDA repository installs
  the real `trtexec` there and only a link in `/usr/src/tensorrt/bin`);
- on a Jetson, `/usr/lib/aarch64-linux-gnu/nvidia`, only when the NVIDIA runtime does
  not provide it itself (newer runtimes do, and write into it).

To start it another way, mount the same paths: `host_check.sh --mounts` prints them as
`host:container:ro`. Without them the container stops at start and says what is
missing. `TINYNAV_SKIP_GPU_CHECK=1` starts it anyway, for CPU-only use and checks
(TensorRT cannot load then).

The VS Code dev container keeps using the root image: its run arguments cannot list
the host's libraries file by file.

## Verify on a host

Inside the container:

```bash
python -c "import tensorrt; print(tensorrt.__version__)"   # the host's version
trtexec --version
make -C /tinynav/tinynav/models all                        # builds the TensorRT engines on this GPU
```

TensorRT engines (`*.plan`) are specific to the GPU and TensorRT version that built
them, exactly as with the root image.

## When the host changes

Everything GPU-related comes from the host when the container starts, so upgrading
TensorRT within 10.x or cuDNN within 9.x needs no rebuild: run `host_check.sh` again
and rebuild the TensorRT engines. A different CUDA version needs a rebuild (`run.sh`
says so). A different CUDA or cuDNN series, or Ubuntu release, is not covered until
the `HOST_GPU` parts of the root Dockerfile and this directory are updated for it.

## In the root Dockerfile

`HOST_GPU=1` changes these steps, each marked there: the base (`BASE=ros:humble`, set by
`build.sh`), `ARCH` (from `HOST_ARCH`, since `ros:humble` does not set it), TensorRT (not
installed), ROS's apt key and source (already in `ros:humble`), `colcon-override-check`
(missing in `ros:humble`), the entrypoint's mount check, and the final environment
(`image-1`: CUDA paths for `HOST_GPU_CUDA`, `TINYNAV_HOST_GPU` and a label `run.sh`
reads). `WITH_APP=0` leaves out the web app in either build.

Tests for the scripts:

```bash
python3 -m unittest discover -s docker/host-gpu -p 'test_*.py'
```

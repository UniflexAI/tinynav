# FROM nvidia/cuda:12.2.2-devel-ubuntu22.04 for amd64
# FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0 for arm64
#
# HOST_GPU=1 builds a smaller image for Jetson that reuses the host's JetPack: CUDA,
# cuDNN and the TensorRT libraries are left out and mounted read-only from the host at
# run time; only the TensorRT Python binding and trtexec are added, at the host's
# version. Use docker/jetson-host-gpu/build.sh, which also sets BASE=ros:humble.
# See docker/jetson-host-gpu/README.md.
ARG BASE=uniflexai/base_image:latest
ARG HOST_GPU=0
ARG TRT_VERSION=10.3.0.30-1+cuda12.5
FROM ${BASE} AS build
# the HOST_GPU base (ros:humble) does not set ARCH; HOST_GPU=1 is Jetson only
ENV ARCH=${ARCH:-aarch64}
RUN echo "ARCH is $ARCH"

# Configure image
ARG PYTHON_VERSION=3.10
ARG DEBIAN_FRONTEND=noninteractive

# Install apt dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo \
    build-essential cmake \
    git git-lfs openssh-client \
    nano vim less util-linux tree \
    htop atop nvtop \
    sed gawk grep curl wget zip unzip \
    tcpdump sysstat screen tmux \
    libglib2.0-0 libgl1-mesa-glx libegl1-mesa \
    speech-dispatcher portaudio19-dev libgeos-dev \
    libceres-dev \
    python${PYTHON_VERSION} python${PYTHON_VERSION}-venv \
    && rm -rf /var/lib/apt/lists/*

# Setup `python`
RUN ln -sf /usr/bin/python3 /usr/bin/python

# Install TensorRT based on architecture
# HOST_GPU=1: the Python binding and trtexec only, unpacked without their library
# dependencies (the host's libraries are mounted at run time). TensorRT 10.3 comes from
# the Jetson repository, 10.4 - 10.7 (installed on the host from the CUDA repository)
# from the CUDA repository.
ARG HOST_GPU
ARG TRT_VERSION
ARG JETSON_REPO=https://repo.download.nvidia.com/jetson
ARG CUDA_REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64
RUN if [ "$HOST_GPU" = "1" ]; then \
        case "$TRT_VERSION" in \
            10.3.*) key=${JETSON_REPO}/jetson-ota-public.asc; src="${JETSON_REPO}/common r36.4 main" ;; \
            10.[4-7].*) key=${CUDA_REPO}/3bf863cc.pub; src="${CUDA_REPO}/ /" ;; \
            *) echo "HOST_GPU=1 supports TensorRT 10.3 - 10.7, not '$TRT_VERSION'"; exit 1 ;; \
        esac \
        && apt-get update && apt-get install -y --no-install-recommends gnupg ca-certificates \
        && curl -fsSL "$key" | gpg --dearmor -o /usr/share/keyrings/tensorrt-host-gpu.gpg \
        && echo "deb [signed-by=/usr/share/keyrings/tensorrt-host-gpu.gpg] $src" > /etc/apt/sources.list.d/tensorrt-host-gpu.list \
        && apt-get update && cd /tmp \
        && apt-get download python3-libnvinfer=${TRT_VERSION} libnvinfer-bin=${TRT_VERSION} \
        && dpkg -x python3-libnvinfer_*.deb / && dpkg -x libnvinfer-bin_*.deb / \
        && rm -f /tmp/*.deb /etc/apt/sources.list.d/tensorrt-host-gpu.list /usr/share/keyrings/tensorrt-host-gpu.gpg \
        && rm -rf /var/lib/apt/lists/*; \
    elif [ "$ARCH" = "x86_64" ]; then \
        echo "Installing TensorRT 10.13.0.35-1+cuda12.9 for x86_64"; \
        apt-get update && apt-get install -y --no-install-recommends \
            libnvinfer10=10.13.0.35-1+cuda12.9 \
            libnvinfer-plugin10=10.13.0.35-1+cuda12.9 \
            libnvinfer-lean10=10.13.0.35-1+cuda12.9 \
            libnvinfer-vc-plugin10=10.13.0.35-1+cuda12.9 \
            libnvinfer-dispatch10=10.13.0.35-1+cuda12.9 \
            libnvonnxparsers10=10.13.0.35-1+cuda12.9 \
            libnvinfer-bin=10.13.0.35-1+cuda12.9 \
            libnvinfer-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-headers-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-plugin-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-headers-plugin-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-lean-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-vc-plugin-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-dispatch-dev=10.13.0.35-1+cuda12.9 \
            libnvonnxparsers-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-samples=10.13.0.35-1+cuda12.9 \
            libnvinfer-win-builder-resource10=10.13.0.35-1+cuda12.9 \
            python3-libnvinfer=10.13.0.35-1+cuda12.9 \
            python3-libnvinfer-dispatch=10.13.0.35-1+cuda12.9 \
            python3-libnvinfer-lean=10.13.0.35-1+cuda12.9 \
            python3-libnvinfer-dev=10.13.0.35-1+cuda12.9 \
            libnvinfer-headers-python-plugin-dev=10.13.0.35-1+cuda12.9 \
        && rm -rf /var/lib/apt/lists/*; \
    elif [ "$ARCH" = "aarch64" ]; then \
        echo "Installing TensorRT 10.13.2.6-1+cuda13.0 for aarch64"; \
        apt-get update && apt-get install -y --no-install-recommends \
            tensorrt=10.3.0.30-1+cuda12.5 \
        && rm -rf /var/lib/apt/lists/*; \
    else \
        echo "Unsupported architecture: $arch"; exit 1; \
    fi

# ros2
RUN apt-get update && apt-get install -y software-properties-common \
    && rm -rf /var/lib/apt/lists/*
RUN add-apt-repository universe
# (the HOST_GPU base, ros:humble, has ROS's key and source already; a second entry conflicts)
RUN if [ "$HOST_GPU" != "1" ]; then \
        curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
        && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | tee /etc/apt/sources.list.d/ros2.list > /dev/null; \
    fi
RUN apt-get update && apt-get install -y ros-humble-desktop \
    ros-humble-image-transport-plugins \
    ros-humble-compressed-image-transport \
    python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

# env
ENV RMW_FASTRTPS_PUBLICATION_MODE=ASYNCHRONOUS
ENV FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA
# Limit OpenBLAS worker threads globally to avoid high CPU on small NumPy/SciPy
# workloads on Jetson. See OpenBLAS fix context: https://github.com/OpenMathLib/OpenBLAS/pull/4388
ENV OPENBLAS_NUM_THREADS=1
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
ENV CYCLONEDDS_URI=/tinynav/scripts/cyclone_dds_localhost.xml
ENV PATH=$PATH:/usr/src/tensorrt/bin/

# install cyclonedds for unitree sdk
RUN git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
RUN cd cyclonedds && mkdir build && cd build && cmake .. -DCMAKE_INSTALL_PREFIX=../install && make -j$(nproc) && make install
ENV CYCLONEDDS_HOME="/cyclonedds/install"

# gazebo
RUN curl https://packages.osrfoundation.org/gazebo.gpg --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
RUN echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null
RUN apt-get update
RUN apt-get install -y ignition-fortress ros-humble-ros-gz-bridge


WORKDIR /3rdparty

# realsense sdk: 2.56.x
# realsense fw: 5.17.0.10
# reference: https://dev.realsenseai.com/docs/firmware-releases-d400#d400-series-firmware-downloads
RUN apt-get update && apt-get install -y --no-install-recommends \
    libudev-dev pkg-config libusb-1.0-0-dev libglfw3-dev libssl-dev libgl1-mesa-dev libglu1-mesa cmake \
    libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/IntelRealSense/librealsense.git -b r/256 \
    && cd librealsense \
    && mkdir -p /etc/udev/rules.d && cp config/99-realsense-libusb.rules /etc/udev/rules.d/. \
    && mkdir build \
    && cd build \
    && cmake ../ -DFORCE_LIBUVC=true -DCMAKE_BUILD_TYPE=release -DBUILD_EXAMPLES=true -DCHECK_FOR_UPDATES=OFF \
    && make -j$(nproc) \
    && make install
    
# realsense ros2 wrapper
ENV ROS_DISTRO=humble
RUN mkdir -p ros2_ws/src \
    && cd ros2_ws/src \
    && git clone https://github.com/UniflexAI/realsense-ros.git -b ros2-master \
    && cd /3rdparty/ros2_ws \
    && apt-get update && apt-get install -y python3-rosdep \
    && (test -f /etc/ros/rosdep/sources.list.d/20-default.list || rosdep init) \
    && rosdep update \
    && rosdep install -i --from-path src --rosdistro $ROS_DISTRO --skip-keys=librealsense2 -y && rm -rf /var/lib/apt/lists/* \
    && . /opt/ros/humble/setup.sh \
    && colcon build

RUN echo "source /3rdparty/ros2_ws/install/local_setup.bash" >> ~/.bashrc

# Create a .tmux.conf file and enable mouse mode
RUN echo 'setw -g mouse on' > /root/.tmux.conf

# clang-tidy
RUN apt-get update && \
    apt-get install -y clang-tidy ros-humble-ament-clang-tidy ros-humble-ament-lint \
    && rm -rf /var/lib/apt/lists/*

# gtsam from source
RUN apt-get update && apt-get install -y python3-pip \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install pyparsing==3.1.1
RUN git clone https://github.com/dvorak0/gtsam.git -b yzf/add_smart_factor_python_export \
    && cd gtsam \
    && mkdir build && cd build \
    && cmake -DCMAKE_BUILD_TYPE=Release -DGTSAM_BUILD_PYTHON=ON -DGTSAM_THROW_CHEIRALITY_EXCEPTION=OFF .. \
    && make -j2
ENV PYTHONPATH="/3rdparty/gtsam/build/python:${PYTHONPATH}"

# plotjuggler ROS2 String JSON parser patch
RUN apt-get update && apt-get install -y --no-install-recommends \
    nlohmann-json3-dev \
    ros-humble-plotjuggler \
    ros-humble-plotjuggler-ros \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /3rdparty/plotjuggler_ws/src \
    && git clone https://github.com/dvorak0/plotjuggler-ros-plugins.git /3rdparty/plotjuggler_ws/src/plotjuggler_ros \
    && cd /3rdparty/plotjuggler_ws \
    && . /opt/ros/humble/setup.sh \
    && colcon build --packages-select plotjuggler_ros --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo
RUN echo "source /3rdparty/plotjuggler_ws/install/local_setup.bash" >> ~/.bashrc

# foxglove streaming
RUN apt-get update && apt-get install -y \
    ros-humble-foxglove-bridge \
    ros-humble-foxglove-msgs \
    ros-humble-foxglove-compressed-video-transport \
    && rm -rf /var/lib/apt/lists/*

# Override apt-installed message_filters with UniflexAI/message_filters humble branch
# (--allow-overriding needs colcon-override-check, which the HOST_GPU base lacks)
RUN if [ "$HOST_GPU" = "1" ]; then \
        apt-get update && apt-get install -y python3-colcon-override-check && rm -rf /var/lib/apt/lists/*; \
    fi
RUN mkdir -p /3rdparty/message_filters_ws/src \
    && git clone --branch humble https://github.com/UniflexAI/message_filters.git /3rdparty/message_filters_ws/src/message_filters \
    && cd /3rdparty/message_filters_ws \
    && . /opt/ros/humble/setup.sh \
    && colcon build --packages-select message_filters --allow-overriding message_filters
RUN echo "source /3rdparty/message_filters_ws/install/local_setup.bash" >> ~/.bashrc

# clean
RUN apt-get clean && rm -rf /var/lib/apt/lists/*

# the project
WORKDIR /tinynav
USER root

# Install uv
RUN curl -LsSf https://astral.sh/uv/0.7.3/install.sh | sh && test -f /root/.local/bin/uv
ENV PATH=$PATH:/root/.local/bin/

# Pre-create venv and sync dependencies at build time
WORKDIR /tinynav
COPY . /tinynav
RUN rm -rf .venv
RUN /root/.local/bin/uv venv /opt/venv --system-site-packages --seed
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONPATH="/tinynav:/3rdparty/gtsam/build/python:/opt/venv/lib/python3.10/site-packages"
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
# lekiwi conflicts with unitree (lerobot vs unitree-sdk2py dependency clash), so only unitree is included by default.
# To use lekiwi instead, replace --extra unitree with --extra lekiwi.
RUN /root/.local/bin/uv sync --python /opt/venv/bin/python --extra unitree

# build decord from source
RUN git clone --recursive https://github.com/dmlc/decord.git /tmp/decord \
    && cd /tmp/decord \
    && mkdir -p build \
    && cd build \
    && cmake .. -DUSE_CUDA=0 -DCMAKE_BUILD_TYPE=Release \
    && make -j"$(nproc)" \
    && cd ../python \
    && /usr/bin/python3 setup.py install \
    && cp -f /tmp/decord/build/libdecord.so /usr/local/lib/libdecord.so \
    && DECORD_PKG_DIR=$(/usr/bin/python3 -c "import site; print(site.getsitepackages()[0] + '/decord')") \
    && ln -sf /usr/local/lib/libdecord.so "${DECORD_PKG_DIR}/libdecord.so" \
    && rm -rf /tmp/decord

# Write entrypoint.sh (model build prompt only)
RUN cat > /usr/local/bin/entrypoint.sh <<'EOF'
#!/usr/bin/env bash
set -e

# HOST_GPU=1 image: the host's CUDA, cuDNN and TensorRT must be mounted
# (docker/jetson-host-gpu/run.sh does it)
if [[ -n "${TINYNAV_HOST_GPU:-}" && "${TINYNAV_SKIP_GPU_CHECK:-0}" != 1 ]]; then
  missing=()
  for lib in libnvinfer.so.10 libnvinfer_plugin.so.10 libnvonnxparser.so.10 libcudnn.so.9; do
    [[ -e "/usr/lib/aarch64-linux-gnu/$lib" ]] || missing+=("$lib")
  done
  [[ -d "$CUDA_HOME" ]] || missing+=("$CUDA_HOME (CUDA)")
  if (( ${#missing[@]} )); then
    echo "[entrypoint] This image uses the host's CUDA, cuDNN and TensorRT ($TINYNAV_HOST_GPU)." >&2
    echo "[entrypoint] Not mounted: ${missing[*]}" >&2
    echo "[entrypoint] Start it with docker/jetson-host-gpu/run.sh, or see docker/jetson-host-gpu/README.md." >&2
    echo "[entrypoint] TINYNAV_SKIP_GPU_CHECK=1 starts it anyway (no TensorRT: CPU-only use and checks)." >&2
    exit 1
  fi
fi

MODEL_DIR="/tinynav/tinynav/models"
PLAN_COUNT=$(ls "$MODEL_DIR"/*.plan 2>/dev/null | wc -l || true)

if [[ "$PLAN_COUNT" -eq 0 ]]; then
  echo
  echo "======================================================"
  echo " Model Optimization for Your Platform"
  echo "======================================================"
  echo "No TensorRT engine (*.plan) files found in:"
  echo "  $MODEL_DIR"
  echo
  echo "This step will run 'make all' to generate them."
  echo "It may take 5–10 minutes."
  echo "This only needs to happen once per platform — we'll reuse '*_${ARCH}.plan' next time."
  echo
  read -p "Do you want to generate models now? [y/N]: " reply
  case "$reply" in
    [yY]|[yY][eE][sS])
      echo "[entrypoint] Starting model build..."
      make -C "$MODEL_DIR" all
      echo "[entrypoint] Model build finished."
      ;;
    *)
      echo "[entrypoint] Skipping model build."
      ;;
  esac
else
  echo "[entrypoint] Found $PLAN_COUNT plan file(s), skipping model build prompt."
fi

exec "$@"
EOF

RUN chmod +x /usr/local/bin/entrypoint.sh

# Flutter — install stable via git (arch-agnostic: works on x86_64 and aarch64)
# WITH_APP=0 leaves out the web app and its toolchain.
ARG WITH_APP=1
RUN if [ "$WITH_APP" = "1" ]; then \
        git clone https://github.com/flutter/flutter.git -b stable --depth 1 /opt/flutter \
        && git config --global --add safe.directory /opt/flutter; \
    fi
ENV PATH="/opt/flutter/bin:$PATH"
RUN if [ "$WITH_APP" = "1" ]; then \
        flutter config --enable-web \
        && flutter precache --web \
        && cd /tinynav/app/frontend \
        && flutter pub get \
        && flutter build web --release --suppress-analytics; \
    fi

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]

# The image: as built above, or with HOST_GPU=1 what the host supplies at run time
# (docker/jetson-host-gpu/run.sh mounts it read-only): CUDA under /usr/local/cuda-<version>,
# the TensorRT and cuDNN libraries in /usr/lib/aarch64-linux-gnu, and the driver through
# the NVIDIA container runtime.
FROM build AS image-0

FROM build AS image-1
ARG TRT_VERSION
ARG HOST_GPU_CUDA=12.6
ENV CUDA_HOME=/usr/local/cuda-${HOST_GPU_CUDA}
ENV PATH=$PATH:/usr/local/cuda-${HOST_GPU_CUDA}/bin
ENV LD_LIBRARY_PATH=/usr/local/cuda-${HOST_GPU_CUDA}/targets/aarch64-linux/lib:/usr/lib/aarch64-linux-gnu/nvidia
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=all
ENV TINYNAV_HOST_GPU="cuda-${HOST_GPU_CUDA} cudnn-9 tensorrt-${TRT_VERSION}"
LABEL org.tinynav.host-gpu="cuda-${HOST_GPU_CUDA} cudnn-9 tensorrt-${TRT_VERSION}"

FROM image-${HOST_GPU}

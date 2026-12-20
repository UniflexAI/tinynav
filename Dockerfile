ARG HOST_GPU=0
ARG BASE=ros:jazzy-ros-core
FROM ${BASE} AS native
ARG DEBIAN_FRONTEND=noninteractive
ARG BUILD_JOBS=3
RUN apt-get -o Acquire::Retries=4 update && apt-get -o Acquire::Retries=4 install -y --no-install-recommends \
    build-essential cmake ninja-build git curl python3-dev python3-venv python3-pyparsing python3-numpy \
    libboost-serialization-dev libboost-system-dev libboost-filesystem-dev libboost-thread-dev \
    libboost-program-options-dev libboost-date-time-dev libboost-timer-dev libboost-regex-dev \
    libeigen3-dev libtbb-dev libceres-dev pybind11-dev && rm -rf /var/lib/apt/lists/*
ARG GTSAM_REV=1c5ea5addb92a3d44ef8d50a119637dc52bb9310
ARG GTSAM_SOURCE=https://codeload.github.com/dvorak0/gtsam/tar.gz/${GTSAM_REV}
WORKDIR /3rdparty/gtsam
RUN curl -fsSL --retry 4 "$GTSAM_SOURCE" -o /tmp/src.tgz \
    && tar xzf /tmp/src.tgz --strip-components=1 && rm /tmp/src.tgz
# A single generated pybind11 translation unit can take over 7 GiB.
# Serialize the Python targets and protect the Ninja tree across builds.
RUN --mount=type=cache,target=/tmp/gtsam-build,sharing=locked \
    cmake -S . -B /tmp/gtsam-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGTSAM_BUILD_PYTHON=ON -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
      -DGTSAM_USE_SYSTEM_PYBIND=ON -DGTSAM_THROW_CHEIRALITY_EXCEPTION=OFF \
      -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
      -DGTSAM_USE_SYSTEM_EIGEN=ON -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
    && cmake --build /tmp/gtsam-build --target CppUnitLite gtsam gtsam_unstable -j "$((BUILD_JOBS*2))" \
    && cmake --build /tmp/gtsam-build --target gtsam_py gtsam_unstable_py -j1 \
    && cmake --install /tmp/gtsam-build --prefix /usr/local \
    && mkdir -p build/python && cp -a /tmp/gtsam-build/python/gtsam /tmp/gtsam-build/python/gtsam_unstable build/python/ && ldconfig

FROM ${BASE} AS ros
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get -o Acquire::Retries=4 update && apt-get -o Acquire::Retries=4 install -y --no-install-recommends \
    build-essential cmake git curl python3-dev python3-venv python3-gdbm pybind11-dev libceres-dev \
    libboost-serialization1.83.0 libboost-filesystem1.83.0 libboost-timer1.83.0 libboost-regex1.83.0 \
    libboost-program-options1.83.0 libboost-thread1.83.0 libtbb12 libgl1 libegl1 libglib2.0-0t64 \
    ros-jazzy-cv-bridge ros-jazzy-tf2-ros-py ros-jazzy-message-filters ros-jazzy-sensor-msgs-py \
    ros-jazzy-rosbag2 ros-jazzy-rosbag2-storage-default-plugins ros-jazzy-visualization-msgs \
    tmux unzip zip python3-colcon-common-extensions && rm -rf /var/lib/apt/lists/*

FROM ${BASE} AS python-deps
RUN curl -fsSL --retry 4 https://github.com/astral-sh/uv/releases/download/0.7.3/uv-$(uname -m)-unknown-linux-gnu.tar.gz -o /tmp/uv.tgz \
    && tar -xzf /tmp/uv.tgz --strip-components=1 -C /usr/local/bin --wildcards '*/uv' && rm /tmp/uv.tgz
WORKDIR /tinynav
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
ARG UV_FIND_LINKS
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv --system-site-packages --python /usr/bin/python3 \
    && uv export --frozen --no-dev --no-emit-project -o /tmp/requirements.txt > /dev/null \
    && uv pip sync ${UV_FIND_LINKS:+--no-index} --python /opt/venv/bin/python --require-hashes /tmp/requirements.txt

# Download the CUDA runtime, TensorRT Python bindings and trtexec from the
# Ubuntu 24.04 repository. Check every package even when using a local mirror.
FROM ${BASE} AS nvidia
ARG NVIDIA_REPO=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404
COPY docker/*.sha256 /manifest/
WORKDIR /packages
RUN set -eu; case "$(dpkg --print-architecture)" in amd64) repo=x86_64;; arm64) repo=sbsa;; *) exit 1;; esac; \
    while read -r hash file; do \
        curl -fsSL --retry 4 "$NVIDIA_REPO/$repo/$file" -o "$file"; \
        echo "$hash  $file" | sha256sum -c -; \
    done < "/manifest/$repo.sha256"

FROM ros AS gpu-0
RUN --mount=type=bind,from=nvidia,source=/packages,target=/packages \
    dpkg -i /packages/*.deb && ldconfig
ENV CUDA_HOME=/usr/local/cuda-12.9
ENV LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64
FROM ros AS gpu-1
RUN test "$(dpkg --print-architecture)" = amd64 || { echo "HOST_GPU=1 requires amd64. For Jetson use docker/jetson/build.sh." >&2; exit 1; }
ARG HOST_GPU_CUDA=12.6
ENV CUDA_HOME=/usr/local/cuda-${HOST_GPU_CUDA}
ENV LD_LIBRARY_PATH=/usr/local/cuda-${HOST_GPU_CUDA}/targets/x86_64-linux/lib:/usr/lib/x86_64-linux-gnu/nvidia
ENV TINYNAV_HOST_GPU="cuda-${HOST_GPU_CUDA} tensorrt-10"
LABEL org.tinynav.host-gpu="cuda-${HOST_GPU_CUDA} tensorrt-10"

FROM gpu-${HOST_GPU} AS build
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=all \
    RMW_FASTRTPS_PUBLICATION_MODE=ASYNCHRONOUS FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA \
    OPENBLAS_NUM_THREADS=1 CYCLONEDDS_URI=/tinynav/scripts/cyclone_dds_localhost.xml
ENV PATH=/opt/venv/bin:/usr/src/tensorrt/bin:${PATH}
# TinyNav's fork supplies InputAligner in addition to the standard filters.
ARG FILTERS_REV=61a415176de3ab157ccef771a1151720eaa53f18
WORKDIR /3rdparty/message_filters_ws
RUN mkdir -p src/message_filters \
    && curl -fsSL --retry 4 "https://codeload.github.com/UniflexAI/message_filters/tar.gz/$FILTERS_REV" -o /tmp/filters.tgz \
    && tar xf /tmp/filters.tgz -C src/message_filters --strip-components=1 && rm /tmp/filters.tgz \
    && . /opt/ros/jazzy/setup.sh \
    && colcon build --packages-select message_filters --cmake-args -DBUILD_TESTING=OFF
COPY --from=python-deps /usr/local/bin/uv /usr/local/bin/uv
COPY --from=python-deps /opt/venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
WORKDIR /tinynav
COPY tinynav/cpp tinynav/cpp
RUN cmake -S tinynav/cpp -B /tmp/cpp -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
    && cmake --build /tmp/cpp -j2 \
    && cmake --install /tmp/cpp --prefix /opt/venv/lib/python3.12/site-packages/tinynav && rm -rf /tmp/cpp

FROM build AS navigation
COPY --from=native /usr/local/lib/ /usr/local/lib/
COPY --from=native /3rdparty/gtsam/build/python /3rdparty/gtsam/build/python
ENV PYTHONPATH=/tinynav:/3rdparty/gtsam/build/python
RUN ldconfig && ln -sf /usr/bin/python3 /usr/bin/python \
    && echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc \
    && echo "source /3rdparty/message_filters_ws/install/local_setup.bash" >> /root/.bashrc
# PyPI publishes the decord wheel for x86_64 only.
RUN --mount=type=bind,source=docker/decord-ffmpeg6.patch,target=/fix.patch \
    if [ "$(dpkg --print-architecture)" = arm64 ]; then \
    apt-get update && apt-get install -y --no-install-recommends \
      libavcodec-dev libavformat-dev libavutil-dev libavfilter-dev libavdevice-dev libswscale-dev \
    && rm -rf /var/lib/apt/lists/* \
    && git clone https://github.com/dmlc/decord.git /tmp/decord \
    && cd /tmp/decord \
    && git checkout d2e56190286ae394032a8141885f76d5372bd44b \
    && git submodule update --init --recursive \
    && git apply /fix.patch \
    && mkdir -p build \
    && cd build \
    && cmake .. -DUSE_CUDA=0 -DCMAKE_BUILD_TYPE=Release \
    && make -j3 \
    && cd ../python \
    && cp -r decord /opt/venv/lib/python3.12/site-packages/ \
    && cp -f /tmp/decord/build/libdecord.so /usr/local/lib/libdecord.so \
    && DECORD_PKG_DIR=/opt/venv/lib/python3.12/site-packages/decord \
    && ln -sf /usr/local/lib/libdecord.so "${DECORD_PKG_DIR}/libdecord.so" \
    && rm -rf /tmp/decord; \
    fi
COPY . /tinynav
RUN . /opt/ros/jazzy/setup.sh && . /3rdparty/message_filters_ws/install/local_setup.sh \
    && python -c "from rclpy.experimental.events_executor import EventsExecutor; from message_filters import InputAligner; from gtsam_unstable import SmartStereoProjectionPoseFactor; import tinynav.tinynav_cpp_bind; import decord" \
    && if [ -z "${TINYNAV_HOST_GPU:-}" ]; then \
        python -c "from tinynav.core import perception_node, planning_node, build_map_node, map_node"; \
    fi
# Write entrypoint.sh (model build prompt only)
RUN cat > /usr/local/bin/entrypoint.sh <<'EOF'
#!/usr/bin/env bash
set -e

# HOST_GPU=1 image: the host's CUDA and TensorRT must be mounted
# (docker/host-gpu/run.sh does it)
if [[ -n "${TINYNAV_HOST_GPU:-}" && "${TINYNAV_SKIP_GPU_CHECK:-0}" != 1 ]]; then
  missing=()
  for lib in libnvinfer.so.10 libnvinfer_plugin.so.10 libnvonnxparser.so.10; do
    [[ -e "/usr/lib/$(uname -m)-linux-gnu/$lib" ]] || missing+=("$lib")
  done
  [[ -d "$CUDA_HOME" ]] || missing+=("$CUDA_HOME (CUDA)")
  [[ -e /usr/lib/python3.12/dist-packages/tensorrt/__init__.py ]] || missing+=("TensorRT's Python binding")
  [[ -x /usr/src/tensorrt/bin/trtexec ]] || missing+=("trtexec")
  if (( ${#missing[@]} )); then
    echo "[entrypoint] This image uses the host's CUDA and TensorRT ($TINYNAV_HOST_GPU)." >&2
    echo "[entrypoint] Not mounted: ${missing[*]}" >&2
    echo "[entrypoint] Start it with docker/host-gpu/run.sh, or see docker/host-gpu/README.md." >&2
    echo "[entrypoint] TINYNAV_SKIP_GPU_CHECK=1 starts it anyway (no TensorRT: CPU-only use and checks)." >&2
    exit 1
  fi
fi

source /opt/ros/jazzy/setup.bash
source /3rdparty/message_filters_ws/install/local_setup.bash
for overlay in ros2_ws plotjuggler_ws; do
  if [ -f "/3rdparty/$overlay/install/local_setup.bash" ]; then
    source "/3rdparty/$overlay/install/local_setup.bash"
  fi
done
ARCH=$(uname -m)
MODEL_DIR="/tinynav/tinynav/models"
PLAN_COUNT=$(ls "$MODEL_DIR"/*.plan 2>/dev/null | wc -l || true)

if [[ "$PLAN_COUNT" -eq 0 && -t 0 ]]; then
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
elif [[ "$PLAN_COUNT" -gt 0 ]]; then
  echo "[entrypoint] Found $PLAN_COUNT plan file(s), skipping model build prompt."
fi

exec "$@"
EOF

RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]

# Default development image adds hardware, simulation and visualization tools.
FROM navigation AS development
WORKDIR /3rdparty
ENV CMAKE_BUILD_PARALLEL_LEVEL=3
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-desktop ros-jazzy-image-transport-plugins ros-jazzy-ros-gz \
    libavcodec-dev libavformat-dev libavutil-dev libavfilter-dev libavdevice-dev libswscale-dev \
    sudo git-lfs openssh-client tree htop atop nvtop gawk lsb-release clang-tidy vim less wget nano tcpdump sysstat screen iproute2 \
    speech-dispatcher portaudio19-dev libgeos-dev python3-setuptools python3-rosdep \
    nlohmann-json3-dev ros-jazzy-plotjuggler ros-jazzy-plotjuggler-ros \
    ros-jazzy-foxglove-bridge ros-jazzy-foxglove-msgs ros-jazzy-foxglove-compressed-video-transport \
    && rm -rf /var/lib/apt/lists/*
# realsense sdk: 2.56.x
# realsense fw: 5.17.0.10
# reference: https://dev.realsenseai.com/docs/firmware-releases-d400#d400-series-firmware-downloads
RUN apt-get update && apt-get install -y --no-install-recommends \
    libudev-dev pkg-config libusb-1.0-0-dev libglfw3-dev libssl-dev libgl1-mesa-dev libglu1-mesa cmake \
    libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/IntelRealSense/librealsense.git -b r/256 \
    && cd librealsense \
    && mkdir -p /etc/udev/rules.d && cp config/99-realsense-libusb.rules /etc/udev/rules.d/. \
    && mkdir build \
    && cd build \
    && cmake ../ -DFORCE_LIBUVC=true -DCMAKE_BUILD_TYPE=release -DBUILD_EXAMPLES=true -DCHECK_FOR_UPDATES=OFF \
    && make -j3 \
    && make install

# realsense ros2 wrapper
RUN mkdir -p ros2_ws/src \
    && cd ros2_ws/src \
    && git clone --depth 1 https://github.com/UniflexAI/realsense-ros.git -b ros2-master \
    && cd /3rdparty/ros2_ws \
    && apt-get update \
    && (test -f /etc/ros/rosdep/sources.list.d/20-default.list || rosdep init) \
    && rosdep update \
    && rosdep install -i --from-path src --rosdistro $ROS_DISTRO --skip-keys=librealsense2 -y && rm -rf /var/lib/apt/lists/* \
    && . /opt/ros/jazzy/setup.sh \
    && colcon build

RUN echo "source /3rdparty/ros2_ws/install/local_setup.bash" >> ~/.bashrc

# Create a .tmux.conf file and enable mouse mode
RUN echo 'setw -g mouse on' > /root/.tmux.conf
# plotjuggler ROS2 String JSON parser patch
RUN mkdir -p /3rdparty/plotjuggler_ws/src \
    && git clone --depth 1 https://github.com/dvorak0/plotjuggler-ros-plugins.git /3rdparty/plotjuggler_ws/src/plotjuggler_ros \
    && cd /3rdparty/plotjuggler_ws \
    && . /opt/ros/jazzy/setup.sh \
    && colcon build --packages-select plotjuggler_ros --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo
RUN echo "source /3rdparty/plotjuggler_ws/install/local_setup.bash" >> ~/.bashrc

WORKDIR /
# install cyclonedds for unitree sdk
RUN git clone --depth 1 https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x
RUN cd cyclonedds && mkdir build && cd build && cmake .. -DCMAKE_INSTALL_PREFIX=../install && make -j3 && make install
ENV CYCLONEDDS_HOME="/cyclonedds/install"
WORKDIR /tinynav
RUN uv sync --frozen --no-install-project --extra unitree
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

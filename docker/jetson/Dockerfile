# Local ARM64 build. The "inputs" context is assembled by build.sh.
FROM ros:jazzy-ros-core AS toolchain
RUN --mount=from=inputs,source=debs,target=/debs \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends /debs/*.deb
ENV CC=clang CXX=clang++

FROM toolchain AS geometry
WORKDIR /src
RUN --mount=from=inputs,source=gtsam.tgz,target=/gtsam.tgz \
    tar xzf /gtsam.tgz --strip-components=1
# Clang diagnoses the integer overload used on floating-point residuals.
RUN sed -i 's/abs(state\./std::abs(state./g' gtsam/constrained/ConstrainedOptimizer.h
ARG JOBS=3
RUN --mount=type=cache,id=tn-jet-gtsam,target=/obj,sharing=locked \
    cmake -S . -B /obj -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGTSAM_BUILD_PYTHON=ON -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
      -DGTSAM_USE_SYSTEM_PYBIND=ON -DGTSAM_THROW_CHEIRALITY_EXCEPTION=OFF \
      -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
      -DGTSAM_USE_SYSTEM_EIGEN=ON -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
    && cmake --build /obj --target CppUnitLite gtsam gtsam_unstable -j "$JOBS" \
    && cmake --build /obj --target gtsam_py gtsam_unstable_py -j2 \
    && cmake --install /obj --prefix /usr/local \
    && mkdir /bindings && cp -a /obj/python/gtsam /obj/python/gtsam_unstable /bindings/

FROM toolchain AS trt
WORKDIR /src
RUN --mount=from=inputs,source=trt107.tgz,target=/trt.tgz \
    tar xzf /trt.tgz --strip-components=1
RUN --mount=type=cache,id=tn-jet-trt,target=/tmp/trt,sharing=locked --mount=from=inputs,source=sdk,target=/sdk \
    cmake -S python -B /tmp/trt -G Ninja -DCMAKE_CXX_FLAGS="-O1 -g0 -Wno-deprecated-declarations" \
      -DEXT_PATH=/sdk -DTARGET=aarch64 -DTENSORRT_MODULE=tensorrt -DTENSORRT_ROOT=/sdk -DTENSORRT_BUILD=/sdk/lib \
      -DCUDA_INCLUDE_DIRS=/sdk/include -DPYBIND11_DIR=/usr/include -DONNX_INC_DIR=/sdk/include \
      -DPYTHON_MAJOR_VERSION=3 -DPYTHON_MINOR_VERSION=12 \
      -DPY_INCLUDE=/usr/include/python3.12 -DPY_CONFIG_INCLUDE=/usr/include/aarch64-linux-gnu/python3.12 \
    && cmake --build /tmp/trt -j2 && cp -r /tmp/trt/tensorrt /binding && cp /sdk/__init__.py /binding/

FROM toolchain AS extensions
WORKDIR /3rdparty/message_filters_ws
RUN --mount=from=inputs,source=filters.tgz,target=/filters.tgz \
    mkdir -p src/message_filters && tar xf /filters.tgz -C src/message_filters --strip-components=1 \
    && . /opt/ros/jazzy/setup.sh && colcon build --packages-select message_filters --cmake-args -DBUILD_TESTING=OFF
WORKDIR /tmp/decord
COPY --from=inputs /decord/ ./
RUN --mount=type=bind,source=docker/decord-ffmpeg6.patch,target=/fix.patch \
    git apply /fix.patch && cmake -S . -B build -G Ninja -DUSE_CUDA=0 -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build -j2 && mkdir /bindings && cp -r python/decord /bindings/ \
    && cp build/libdecord.so /bindings/decord/
WORKDIR /src
COPY tinynav/cpp/ ./
RUN cmake -S . -B /tmp/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF \
    && cmake --build /tmp/cpp -j2 && cmake --install /tmp/cpp --prefix /bindings/tinynav

FROM toolchain AS python
COPY --from=inputs /uv /usr/local/bin/uv
WORKDIR /tinynav
COPY pyproject.toml uv.lock ./
ARG UV_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv --system-site-packages --python /usr/bin/python3 \
    && uv export --frozen --no-dev --no-emit-project -o /tmp/requirements.txt >/dev/null \
    && UV_LINK_MODE=copy UV_HTTP_TIMEOUT=180 uv pip sync --python /opt/venv/bin/python --require-hashes /tmp/requirements.txt

FROM python AS navigation
COPY --from=inputs /sdk/lib/ /opt/jet/lib/
COPY --from=inputs /sdk/bin/ /opt/jet/bin/
COPY --from=trt /binding/ /opt/venv/lib/python3.12/site-packages/tensorrt/
COPY --from=extensions /3rdparty/message_filters_ws/install/ /3rdparty/message_filters_ws/install/
COPY --from=extensions /bindings/ /opt/venv/lib/python3.12/site-packages/
COPY --from=geometry /usr/local/lib/ /usr/local/lib/
COPY --from=geometry /bindings/ /opt/venv/lib/python3.12/site-packages/
ENV PATH=/opt/venv/bin:/opt/jet/bin:$PATH PYTHONPATH=/tinynav \
    VIRTUAL_ENV=/opt/venv UV_PROJECT_ENVIRONMENT=/opt/venv \
    LD_LIBRARY_PATH=/opt/jet/lib:/usr/lib/aarch64-linux-gnu/nvidia \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=all \
    RMW_FASTRTPS_PUBLICATION_MODE=ASYNCHRONOUS FASTDDS_BUILTIN_TRANSPORTS=LARGE_DATA OPENBLAS_NUM_THREADS=1
COPY docker/jetson/entrypoint.sh /usr/local/bin/nav-jet
COPY tinynav/ tinynav/
COPY scripts/ scripts/
COPY tests/ tests/
COPY tool/ tool/
RUN ldconfig && nav-jet python -c "from rclpy.experimental.events_executor import EventsExecutor; from message_filters import InputAligner; from gtsam_unstable import SmartStereoProjectionPoseFactor; import tinynav.tinynav_cpp_bind, decord, cv_bridge"
ENTRYPOINT ["/usr/local/bin/nav-jet"]
CMD ["bash"]

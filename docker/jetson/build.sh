#!/usr/bin/env bash
# Run on the target Jetson with Docker BuildKit and the JetPack development SDK.
set -euo pipefail
cd "$(dirname "$0")/../.."
cache=${JETSON_INPUTS:-"$PWD/.jetson-inputs"}
mkdir -p "$cache"
cache=$(realpath "$cache")
image=${IMAGE:-tinynav:jazzy-jetson}
test "$(uname -m)" = aarch64
docker/jetson/sdk.sh "$cache/sdk"

fetch() {
    local file="$cache/$1" url=$2 sha=$3
    if ! test -s "$file"; then
        curl -fLsS --retry 4 "$url" -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
}
onnx=https://raw.githubusercontent.com/onnx/onnx-tensorrt/10.7-GA
fetch sdk/include/onnx/errorHelpers.hpp "$onnx/errorHelpers.hpp" 7ee8da85df1a8be77e68518653f27554d031454fcae7bed44ef2ad48ace24cc6
fetch sdk/include/onnx/Status.hpp "$onnx/Status.hpp" c7b3527b9dfc8ab4d9cbcd1de14bf246059377b5388e87f338a7010c180a8ece
fetch gtsam.tgz https://codeload.github.com/dvorak0/gtsam/tar.gz/1c5ea5addb92a3d44ef8d50a119637dc52bb9310 f79bebe7e73311ca2cf579aedaa792a05539f590d7d7a8791bf73211d2a10121
fetch filters.tgz https://codeload.github.com/UniflexAI/message_filters/tar.gz/61a415176de3ab157ccef771a1151720eaa53f18 b553775b2c3a943314c66aa94097ded1df5ca3c45e32026202a6a738e3a948b2
fetch trt107.tgz https://codeload.github.com/NVIDIA/TensorRT/tar.gz/refs/heads/release/10.7 7a54a6d0cbb63eebc6fbf8a471fcd8af200765665585276b1d649bef255c7e6b
if ! test -x "$cache/uv"; then
    curl -fsSL --retry 4 https://github.com/astral-sh/uv/releases/download/0.7.3/uv-aarch64-unknown-linux-gnu.tar.gz |
        tar xz -C "$cache" --strip-components=1 uv-aarch64-unknown-linux-gnu/uv
fi
echo "7a8e061982f97d21f23b0802187d994ca977ef397168d4a4c496fcc3bf4db82d  $cache/uv" | sha256sum -c -
if ! test -d "$cache/decord"; then
    src=$(mktemp -d)
    trap 'rm -rf "$src"' EXIT
    git clone https://github.com/dmlc/decord.git "$src"
    git -C "$src" checkout d2e56190286ae394032a8141885f76d5372bd44b
    git -C "$src" submodule update --init --recursive
    mkdir "$cache/decord"
    tar -C "$src" --exclude=.git -cf - . | tar -C "$cache/decord" -xf -
fi

# Resolve packages in the same Noble rootfs. APT checks signatures and package hashes.
base=ros:jazzy-ros-core
key=$(docker image inspect "$base" --format '{{.Id}}' 2>/dev/null || (docker pull "$base" >&2 && docker image inspect "$base" --format '{{.Id}}'))
key="$key $(sha256sum docker/jetson/packages)"
if [[ $(cat "$cache/apt-key" 2>/dev/null || :) != "$key" ]]; then
    docker run --rm --runtime runc --network host -v "$cache:/inputs" -v "$PWD/docker/jetson/packages:/packages:ro" \
        -e UBUNTU_MIRROR --entrypoint bash "$base" -ec '
        if [ -n "$UBUNTU_MIRROR" ]; then sed -i "s@http://ports.ubuntu.com/ubuntu-ports@$UBUNTU_MIRROR@g" /etc/apt/sources.list.d/ubuntu.sources; fi
        apt-get -o Acquire::Retries=4 update
        apt-get -o Acquire::Retries=4 install --download-only -y --no-install-recommends $(cat /packages)
        mkdir -p /inputs/debs
        rm -f /inputs/debs/*.deb
        cp /var/cache/apt/archives/*.deb /inputs/debs/'
    echo "$key" >"$cache/apt-key"
fi
# Keep peak RAM bounded on the 8 GB board.
for stage in geometry trt extensions navigation; do
    docker buildx build --load --network=host --build-context inputs="$cache" \
        -f docker/jetson/Dockerfile --build-arg JOBS="${JOBS:-3}" --target "$stage" \
        -t "$image-$stage" .
done
docker run --rm --runtime nvidia --network none "$image-navigation" python -c '
from tinynav.core import perception_node, planning_node, map_node, build_map_node
from cuda import cudart
import tensorrt as trt
assert trt.__version__ == "10.7.0" and cudart.cudaGetDeviceCount()[1] > 0'
docker tag "$image-navigation" "$image"

#!/bin/bash
# Build TinyNav from this checkout: the host-GPU image (the root Dockerfile with
# HOST_GPU=1, which takes CUDA, cuDNN and TensorRT from the host) when host_check.sh
# accepts this host, otherwise the default, complete image.
#
#   bash docker/host-gpu/build.sh [--tag TAG] [--no-app] [--host-gpu | --full]
#   On another machine, for Jetsons, through arm64 emulation (qemu-user-static / binfmt):
#     bash docker/host-gpu/build.sh --cross [--tag TAG] [--no-app]
#
#   --tag TAG       image tag (default tinynav:local)
#   --no-app        leave out the web app and Flutter (smaller, faster to build)
#   --host-gpu      build the host-GPU image or fail, never the complete one
#   --full          build the complete image without checking the host
#   --base IMAGE    the ros:jazzy-ros-core to start the host-GPU image from (default ros:jazzy-ros-core)
#   anything after -- goes to docker build as is
#
# The host-GPU image carries no TensorRT, so it keeps working when the host's TensorRT
# 10 is upgraded. Run `git lfs pull` first: the image copies this checkout, models included.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
tag=tinynav:local
base=ros:jazzy-ros-core
want=auto
cross=0
args=()
while [ $# -gt 0 ]; do
  case $1 in
    --tag) tag=$2; shift 2 ;;
    --no-app) args+=(--build-arg WITH_APP=0); shift ;;
    --host-gpu) want=host-gpu; shift ;;
    --full) want=full; shift ;;
    --base) base=$2; shift 2 ;;
    --cross) cross=1; shift ;;
    --) shift; break ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

cd "$repo"
if [ "$cross" = 1 ]; then
  # for Jetsons on JetPack 6 (CUDA 12.6)
  kind=host-gpu
  args=(--platform linux/arm64 --build-arg HOST_ARCH=aarch64 --build-arg HOST_GPU_CUDA=12.6 "${args[@]}")
elif [ "$want" = full ]; then
  kind=full
elif host_args=$(bash "$here/host_check.sh" --build-args); then
  kind=host-gpu
  read -r -a host_args <<<"$(tr '\n' ' ' <<<"$host_args")"
  args=("${host_args[@]}" "${args[@]}")
elif [ "$want" = host-gpu ]; then
  echo "This host cannot use the host-GPU image (above)." >&2
  exit 1
else
  kind=full
  echo "This host does not match the host-GPU image (above): building the complete image instead." >&2
fi

if [ "$kind" = host-gpu ]; then
  docker build --build-arg HOST_GPU=1 --build-arg BASE="$base" "${args[@]}" "$@" -f Dockerfile -t "$tag" .
else
  docker build "${args[@]}" "$@" -f Dockerfile -t "$tag" .
fi
echo "Built $kind image $tag"
docker image inspect -f '{{.Id}} {{.Architecture}} {{.Size}}' "$tag"

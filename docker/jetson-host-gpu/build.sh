#!/bin/bash
# Build the Jetson image that reuses the host's JetPack (the root Dockerfile with
# HOST_GPU=1) from this checkout.
#
#   On the Jetson itself (checks the host first):
#     bash docker/jetson-host-gpu/build.sh [--tag TAG] [--no-app]
#   On another machine, through arm64 emulation (qemu-user-static / binfmt):
#     bash docker/jetson-host-gpu/build.sh --cross [--tag TAG] [--no-app]
#   The image carries no TensorRT, so one build serves every supported TensorRT 10 host.
#
#   --tag TAG       image tag (default tinynav:jetson-host-gpu)
#   --no-app        leave out the web app and Flutter (smaller, faster to build)
#   --base IMAGE    an arm64 ros:humble to start from (default ros:humble)
#   anything after -- goes to docker build as is
#
# Run `git lfs pull` first: the image copies this checkout, models included.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
tag=tinynav:jetson-host-gpu
base=ros:humble
cross=0
args=()
while [ $# -gt 0 ]; do
  case $1 in
    --tag) tag=$2; shift 2 ;;
    --no-app) args+=(--build-arg WITH_APP=0); shift ;;
    --base) base=$2; shift 2 ;;
    --cross) cross=1; shift ;;
    --) shift; break ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ "$cross" = 1 ]; then
  args=(--platform linux/arm64 --build-arg HOST_GPU_CUDA=12.6 "${args[@]}")
else
  if ! host_args=$(bash "$here/host_check.sh" --build-args); then
    echo "This host cannot build for itself (above). On another machine use --cross." >&2
    exit 1
  fi
  read -r -a host_args <<<"$(tr '\n' ' ' <<<"$host_args")"
  args=("${host_args[@]}" "${args[@]}")
fi

cd "$repo"
docker build --build-arg HOST_GPU=1 --build-arg BASE="$base" "${args[@]}" "$@" -f Dockerfile -t "$tag" .
docker image inspect -f '{{.Id}} {{.Architecture}} {{.Size}}' "$tag"

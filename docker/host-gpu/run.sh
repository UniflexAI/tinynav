#!/bin/bash
# Start a TinyNav image built by build.sh. A host-GPU image gets the host's CUDA, optional cuDNN
# and TensorRT mounted read-only; a complete image runs as it is.
#
#   bash docker/host-gpu/run.sh [--image IMAGE] [--name NAME] [--no-workspace] [-- COMMAND ...]
#
#   --image IMAGE    the image to run (default tinynav:local, as build.sh tags it)
#   --name NAME      a container name
#   --no-workspace   use the code baked into the image instead of mounting this checkout
#                    at /tinynav (mounting it is what the dev container does)
#   COMMAND          what to run (default: bash)
#
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
image=tinynav:local
name=()
workspace=(-v "$repo:/tinynav")
while [ $# -gt 0 ]; do
  case $1 in
    --image) image=$2; shift 2 ;;
    --name) name=(--name "$2"); shift 2 ;;
    --no-workspace) workspace=(); shift ;;
    --) shift; break ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1 (put the command after --)" >&2; exit 2 ;;
  esac
done
command=("$@")
[ ${#command[@]} -gt 0 ] || command=(bash)

if ! label=$(docker image inspect -f '{{index .Config.Labels "org.tinynav.host-gpu"}}' "$image" 2>/dev/null); then
  echo "No image $image: build it first (bash docker/host-gpu/build.sh)." >&2
  exit 1
fi

gpu=(--gpus all)

if [ -n "$label" ] && [ "$label" != "<no value>" ]; then
  # A host-GPU image, e.g. "cuda-12.6 tensorrt-10"
  if ! verdict=$(bash "$here/host_check.sh" 2>&1); then
    echo "$verdict" >&2
    exit 1
  fi
  image_cuda=$(sed -n 's/^cuda-\([0-9.]*\) .*/\1/p' <<<"$label")
  host_cuda=$(bash "$here/host_check.sh" --build-args | sed -n 's/^--build-arg HOST_GPU_CUDA=//p')
  if [ "$image_cuda" != "$host_cuda" ]; then
    echo "$image was built for CUDA $image_cuda, this host has CUDA $host_cuda: rebuild it (bash docker/host-gpu/build.sh)." >&2
    exit 1
  fi
  while IFS= read -r mount; do
    gpu+=(-v "$mount")
  done < <(bash "$here/host_check.sh" --mounts)
fi

tty=(-i)
[ -t 0 ] && [ -t 1 ] && tty=(-it)
mkdir -p "$HOME/.local/share/tinynav"
exec docker run "${tty[@]}" --rm "${name[@]}" \
  --privileged --network host \
  -e DISPLAY="${DISPLAY:-}" -e GDK_SCALE=2 \
  -v /tmp/.X11-unix:/tmp/.X11-unix -v /dev:/dev -v /etc/localtime:/etc/localtime \
  --device-cgroup-rule='c 81:* rwm' --device-cgroup-rule='c 234:* rwm' --shm-size=16gb \
  -v "$HOME/.local/share/tinynav:/root/.local/share/tinynav" \
  "${workspace[@]}" "${gpu[@]}" \
  "$image" "${command[@]}"

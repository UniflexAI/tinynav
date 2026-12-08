#!/bin/bash
set -euo pipefail

# Usage: run_rosbag_record.sh [--output DIR]
#   If --output is not given, a timestamped dir is created under XDG_DATA_HOME/tinynav/rosbags.

output_dir=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output|-o) output_dir="$2"; shift 2 ;;
        *) echo "Usage: $0 [--output DIR]" >&2; exit 1 ;;
    esac
done

if [ -z "$output_dir" ]; then
    xdg_data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
    record_root="${xdg_data_home}/tinynav/rosbags"
    timestamp="$(date +%Y%m%d_%H%M%S)"
    output_dir="${record_root}/map_record_${timestamp}"
    mkdir -p "${record_root}"
else
    mkdir -p "$(dirname "$output_dir")"
fi

# The Looper bridge's forwarded streams, not the camera's raw ones. The bridge is
# already the camera's only USB subscriber (see looper_bridge_cpp.cpp: one infra1
# subscription feeds both its syncer and the 10 Hz sampler, "no second USB copy");
# recording /camera/* adds a second reader, and on the USB2 link (031, 41 MB/s) that
# drops the image streams to 7-10 Hz. /slam/* is local DDS, so it costs the camera
# nothing. The keyframe triplet is already paired by the bridge and stamped with the
# pose's stamp, so the offline build needs no triplet sync at all.
#
# mcap, like pilot's deploy/record_bag*.sh: one format for every recorded bag. The
# map build reads the storage id off the bag's metadata.yaml, so it follows.
ros2 bag record \
    --output "${output_dir}" \
    --storage mcap \
    --max-cache-size 2147483648 \
    /slam/keyframe_odom \
    /slam/keyframe_image \
    /slam/keyframe_depth \
    /slam/color_10hz \
    /slam/camera_info \
    /slam/infra2/camera_info \
    /slam/color/camera_info \
    /tf_static

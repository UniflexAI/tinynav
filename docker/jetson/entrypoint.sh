#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
source /3rdparty/message_filters_ws/install/local_setup.bash
exec "$@"

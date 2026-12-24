# Go2 V8.1 observer on the native Nano rig

This is an opt-in, read-only viewer for the existing ROS 2 Humble lab deployment.
It does not send goals, change a planner or publish a velocity. The accompanying
launcher keeps the rig's existing velocity remap to /go2_v77_dryrun/cmd_vel.
Do not run another navigation stack alongside it.

The branch contains the observer and web assets. The lab launcher mounts the
existing ~/workspaces/tinynav-native navigation checkout unchanged because the
newer main checkout requires a different ROS executor. The lab image, map,
models107, SDK, IMU sampler, status sampler and map-limited launcher must already
be installed on the Nano. This is not a generic installation script.

## Build on the target

Hydrate tinynav/models/go2-v80.onnx with Git LFS. Use the same TensorRT 10.7
installation for the build and runtime. Reuse a validated plan on that device
when the weights and runtime are unchanged.

```sh
repo=$(git rev-parse --show-toplevel)
view="$repo/scripts/go2_view"
export VIEW_RUNTIME="$HOME/v81power"
mkdir -p "$VIEW_RUNTIME"
(cd "$VIEW_RUNTIME" && python3 "$view/build_plan.py")
g++ -std=c++17 -O3 -shared -fPIC "$view/project.cpp" -o "$VIEW_RUNTIME/project.so"
```

With the old native stack stopped, set VIEW_BIND to the Nano's private tailnet
IP and run bash scripts/go2_view/nano.sh. Open http://HOST:8777/go2/ over the
private network. No authentication layer is provided. Keep the port private.
The separate Flutter entry point assumes the same hostname and HTTP.
Check /tmp/go2.log inside uniflex-v81 for observer errors.
For rollback, stop uniflex-v81 before restarting the previous stack.

## Data flow

- early.py mirrors the stereo result in the perception process before pose
  optimization. An unavailable reader never blocks the writer. This adapter
  assumes the native single stereo worker and the 544x640 rectified camera.
- observer.py consumes the latest pair, camera calibration, IMU and odometry.
  It uses CPU stereo if shared depth is over 430 ms old and the second camera
  is synchronized within 5 ms. It skips an unmatched frame beyond 600 ms.
  The depth difference is measured between input stamps. A current stereo
  pair can have zero stamp difference and still incur processing latency.
- Only the viewer consumes these estimates. The local grid is a visualization
  heuristic. The renderer uses one existing ONNX/TensorRT network plus CPU
  projection, tracking and compositing. Grayscale tone mapping and the Go2
  sprite run on the client. Body motion is illustrative.
- A /frame request activates rendering for four seconds. No recordings are
  written. Inference stops after the last viewer disconnects. Navigation and
  sensor subscriptions continue. The UI reports processing through JPEG
  encoding, excluding camera exposure, browser and transport.

When a live odometry packet arrives with a stamp over 230 ms behind the
left camera, the observer requires a recent gyro sample and a synchronized
stereo pair. It uses image-to-image motion and gyro rotation locally, without
extrapolating translation from that old odometry. The HUD marks this mode
and shows the odometry stamp gap separately. This only affects rendering.
It cannot correct timing or drift in the native navigation stack.

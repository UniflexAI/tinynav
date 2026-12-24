# Go2 V8.3 Full View on a second Jetson

Use this guide for branch `xiaole/go2-v80-onnx`, with the V8.3 viewer and Web client.
It adds a **read-only** display to a running TinyNav ROS 2 graph. The observer
renders frames, the monitor serves device and OCC data, and Flutter displays
both in Operate. No new ONNX weights are needed. This profile has no joystick,
goal submission or motion control.

## 1. Check the target

The reference rig uses Jetson Orin Nano MAXN_SUPER, CUDA 12, TensorRT 10.7,
ROS 2 Humble, Python 3.10 and NVIDIA Docker. This viewer uses the Humble lab
environment even though the main repository also documents Jazzy. Run the
following in a ROS shell on the target. Use the same ROS domain and compatible
DDS settings as the running robot.

```bash
echo "${ROS_DOMAIN_ID:-0}"
ros2 topic list | grep -E 'infra[12]|camera_info|odometry|/imu$|/planning/'
ros2 topic info -v /camera/camera/infra1/image_rect_raw
ss -ltn | grep -E ':(8000|8777|8781) ' || true
```

| Input | Required format or role |
| --- | --- |
| `/camera/camera/infra1/image_rect_raw` and `/camera/camera/infra2/image_rect_raw` | Rectified stereo, width 544, height 640, mono8 or 8UC1. For the stereo fallback the stamps must differ by less than 5 ms. |
| `/camera/camera/infra2/camera_info` | Matching calibration with positive focal length and negative P[3] for the baseline. The observer also reads `/slam/camera_info`. |
| `/slam/odometry` or `/slam/odometry_visual` | Fused or visual pose with timestamps on the camera clock. |
| `/go2_v77_dryrun/imu` | sensor_msgs/Imu, needed for visual-only fallback or stale pose. The launch below remaps this input to the robot's real IMU topic. |
| `/planning/height_map`, `/planning/obstacle_mask`, `/planning/occupied_voxels` | Native OCC layers for 2D and 3D. Global localization is optional for Full View. |

If the camera geometry differs, adapt the crop, intrinsics and depth pipeline
before using this configuration. An arbitrary monocular MP4 cannot supply these
inputs. Keep the three HTTP ports on a trusted private network. They have no
login. If port 8000 is in use, coordinate with the existing API owner before
switching profiles. Do not start another driver, planner or control stack.

## 2. Fetch the branch and build on the target

Use Bash. Keep this shell for steps 2 to 4. Pick an unused checkout directory.
The selective LFS pull below is sufficient for the display, assuming the
existing navigation stack already has its own models.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --branch xiaole/go2-v80-onnx --single-branch \
  git@github.com:UniflexAI/tinynav.git "$HOME/tinynav-v82"
cd "$HOME/tinynav-v82"
git lfs pull --include="tinynav/models/go2-v80.onnx"
echo '973eb1df6cde542af99e3ef865bb418f68a8c7ca6d5748e1a2dfa4db1795b2aa  tinynav/models/go2-v80.onnx' | sha256sum -c -
git rev-parse --short HEAD
```

Stop if the checksum fails. The file is 91,149,282 bytes. A short text file is
an LFS pointer. The engine is still named `go2-v80.plan` in V8.3.
Build it on the new Jetson using the runtime's TensorRT version. A validated
plan for this same target, model and runtime can be reused.

```bash
export REPO="$PWD"
export VIEW_RUNTIME="$HOME/go2-v82-runtime"
mkdir -p "$VIEW_RUNTIME"
python3 -c 'import tensorrt as trt; print(trt.__version__)'
(cd "$VIEW_RUNTIME" && python3 "$REPO/scripts/go2_view/build_plan.py")
g++ -std=c++17 -O3 -shared -fPIC scripts/go2_view/project.cpp -o "$VIEW_RUNTIME/project.so"
ls -lh "$VIEW_RUNTIME"/{go2-v80.plan,project.so}
python3 scripts/go2_view/test_finish82.py
python3 scripts/go2_view/test_finish83.py
```

The display tests need NumPy and OpenCV. The C++ library exports project,
depthwarp, detail and grid81. Do not substitute an older project.so.

## 3. Attach to the existing graph

Set the private IPv4 address of **the new board** and the actual IMU topic.
The example uses a separate viewer container. It does not run the lab launcher.
The existing camera and SLAM must already be publishing. A separate container
cannot see the original perception process's private /tmp/go2_depth81. The
observer can compute stereo from synchronized pairs, with a different CPU
cost. Check speed again on the new target.

```bash
ip -br -4 address
read -rp 'Private IPv4 of this Jetson: ' VIEW_BIND
export VIEW_BIND
export IMU_TOPIC=/camera/camera/imu
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export IMAGE=uniflexai/tinynav:latest
docker image inspect "$IMAGE" --format '{{.Id}}'
test -d /usr/lib/python3.10/dist-packages/tensorrt
export VIEW_LIB="$VIEW_RUNTIME/jet"
(
  set -e
  mkdir -p "$VIEW_LIB"
  for name in libcudart.so.12 libcudla.so.1 libnvinfer.so.10 libnvinfer_plugin.so.10 \
              libnvinfer_dispatch.so.10 libnvinfer_lean.so.10 libnvonnxparser.so.10; do
    src=$(ldconfig -p | awk -v k="$name" '$1==k {print $NF; exit}')
    test -r "$src" || { echo "Missing $name"; exit 1; }
    cp -L "$src" "$VIEW_LIB/$name"
  done
)
```

The image tag can change. The tested local image ID was
`sha256:928bf7af85792ef8bd3e8fb18bce5f490e16c8c616854788f101bfe442ada0da`.
Use a compatible image with ROS Humble, CUDA runtime, OpenCV, NumPy,
FastAPI, Uvicorn with WebSockets, psutil and Pillow. The mount below uses the
host's Python 3.10 TensorRT binding and a private copy of its matching
native libraries. Stop if any library is missing. Mounting only the Python
binding can pass import checks but fail plan deserialization. If using a
different, fully matched image, omit both host library mounts and their
search paths. Ensure the bind address is present on this host.

```bash
docker run -d --name tinynav-view82 --init --runtime nvidia \
  --network host --ipc host -w /opt/go2 --entrypoint bash \
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e VIEW_BIND -e IMU_TOPIC -e ROS_DOMAIN_ID \
  -e TINYNAV_APP_ORIGIN="http://${VIEW_BIND}:8781" \
  -e TINYNAV_DB_PATH=/data -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
  -v "$REPO:/opt/go2:ro" -v "$VIEW_RUNTIME:/unified:ro" \
  -v "$REPO/app/frontend/web/go2:/web:ro" \
  -v "$VIEW_LIB:/jet:ro" \
  -v /usr/lib/python3.10/dist-packages/tensorrt:/python/tensorrt:ro \
  "$IMAGE" -ec '
    source /opt/ros/humble/setup.bash
    export LD_LIBRARY_PATH=/jet:$LD_LIBRARY_PATH
    export PYTHONPATH=/opt/go2:/opt/go2/scripts/go2_view:/python:$PYTHONPATH
    python3 -B -c "import observer, app.backend.monitor"
    python3 -B -m uvicorn app.backend.monitor:application --host "$VIEW_BIND" --port 8000 &
    nice -n 6 python3 -Bu scripts/go2_view/observer.py --ros-args \
      -r "/go2_v77_dryrun/imu:=$IMU_TOPIC" &
    wait -n
  '
docker logs --tail 30 tinynav-view82
```

For an existing global map, add `-v "$DB_ROOT:/data:ro"` before `"$IMAGE"`
where DB_ROOT contains `map/occupancy_grid.npy` and `map/occupancy_meta.npy`.
Use the exact browser origin in TINYNAV_APP_ORIGIN. Opening the UI by another
hostname, HTTPS proxy or localhost also requires matching the observer CORS
policy in [server.py](../scripts/go2_view/server.py).

## 4. Build and serve TinyNav App

Use a Flutter SDK with Web support. Build on the Jetson or on a development
machine with the same checkout. On a separate build machine run the commands
inside the parentheses from its repository root, then copy the **contents** of
`app/frontend/build/web/` into that same directory on the Jetson. Run the HTTP
server on the Jetson in the shell with VIEW_BIND set.

```bash
(
  cd app/frontend &&
  flutter pub get &&
  flutter test &&
  flutter build web --release --dart-define=TINYNAV_MONITOR=true
)
python3 -m http.server 8781 --bind "$VIEW_BIND" --directory "$REPO/app/frontend/build/web"
```

Keep the server running. Open `http://JETSON_IP:8781/` and select **Operate**.
The monitor build uses the page host automatically. For just the viewer open
`http://JETSON_IP:8781/?view=full&v=83`. The page at port 8777 under
`/go2/` is the older viewer. Check for **V8.3** in the lower left of Full View.

- Use the top-right menu to switch between Full View, 3D and 2D.
- Drag horizontally to orbit up to 15 degrees either way. Drag vertically in
  Fill mode to reveal cropped content. Fit shows the entire frame. Double-click
  to reset. The original camera is above the view and the risk map is at right.
- The Style slider defaults to 80%. Set it to 0% for V8.2 shading or
  100% for full stylization. Each client requests its own blend. The strength
  resets when you reopen Full View. The older /frame82 endpoint remains available.
- Orange figures represent tracked people. Leg motion is illustrative.
  Wall contacts are smoothed using prior depth and poses. Distances, inferred
  tile lines and foot positions are approximate. Dots and fog mark uncertain areas.
  Neither the overlay nor the animated robot is a motion or clearance signal.

## 5. Verify and troubleshoot

From another terminal on the Jetson, enter the same address. Polling /frame83
starts inference. It idles about four seconds after the last request.

```bash
read -rp 'Private IPv4 of this Jetson: ' VIEW_BIND
export VIEW_BIND
curl -fsS "http://$VIEW_BIND:8000/device/info"
curl -fsS "http://$VIEW_BIND:8000/device/status"
python3 - <<'PY'
import json, os, time, urllib.request
url = 'http://' + os.environ['VIEW_BIND'] + ':8777/frame83?style=80&id='
start = time.monotonic()
last = 0
samples = []
while time.monotonic() - start < 30:
    with urllib.request.urlopen(url + str(last), timeout=4) as response:
        packet = json.load(response)
    frame = packet.get('frame')
    if not frame:
        print(packet.get('state'))
        continue
    assert frame['style'] == 80
    if frame['id'] != last:
        assert frame['shaded'] and frame['risk'] and frame['orbit']
        last = frame['id']
        samples.append(time.monotonic())
if len(samples) < 2:
    raise SystemExit('No continuous V8.3 frames')
print(len(samples), 'frames, %.2f received fps' % ((len(samples)-1)/(samples[-1]-samples[0])))
PY
```

Expect `readOnly: true`, `capabilities: ["monitor"]`, online status and
changing frame IDs. Check the browser's five-second FPS display as well.
The V8.3 MAXN_SUPER run at 80% received 337 distinct frames in 60.44 s
(5.56 fps). Camera preview and local OCC were active. The observer reported
median/P95 callback-to-JPEG times of 197/244 ms, excluding network and browser
time. The robot was stationary. People were evaluated separately on replay.
Verify performance again when walking or changing hardware or depth input.
Repeat with the camera preview open before evaluating the result.

| Symptom | First check |
| --- | --- |
| Page opens, device offline or DioException | Check port 8000, monitor logs and the exact browser origin. |
| /frame83 returns 404 or no shaded JPEG | Deploy the V8.3 observer together with the V8.3 Web build, then hard-refresh. |
| No camera, pose, IMU or depth | Check packet state, ROS domain, timestamps, camera calibration and IMU remap. Use `docker logs --tail 60 tinynav-view82`. |
| Not Localized | Global map alignment is unavailable. Local OCC and Full View can still work. |
| Module not found | Run from /opt/go2 with this branch first on PYTHONPATH. An older /tinynav checkout can shadow app.backend.monitor. |
| TensorRT or symbol error | Check the mounted plan, /jet libraries and project.so. Rebuild against the target runtime. |

Stop the Web server with Ctrl+C. For the dedicated container above, run
`docker stop tinynav-view82` and `docker rm tinynav-view82` before replacing it.
These commands leave the existing navigation stack alone.

## Reference lab only

The original machine instead uses [nano.sh](../scripts/go2_view/nano.sh)
inside a dedicated lab setup. That script starts perception, planning and
remapped control along with the observer. It expects `~/workspaces/tn-jet-lab`
with SDK libraries, gdbm, models107, cache and a map, a compatible sibling
`tinynav-native` checkout and external `imu.py`, `status.py` and
`map-limited.sh` under `~/.local/share/tinynav-native/live/`. These assets
are not supplied by this branch. Do not run that launcher beside a live stack.
See the [observer notes](../scripts/go2_view/README.md) and
[monitor profile](../app/backend/MONITOR.md) for the original setup.

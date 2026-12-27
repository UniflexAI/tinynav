# TinyNav Backend

FastAPI server that exposes the TinyNav robot stack over HTTP and WebSocket.
It wraps `Ros2NodeManager` (a ROS 2 node) and runs `rclpy` in a background
thread alongside the async FastAPI/uvicorn event loop.

## Requirements

In addition to the project's existing dependencies, the backend needs:

```
fastapi
uvicorn[standard]
pillow
```

Install them with:

```bash
uv add fastapi "uvicorn[standard]" pillow
```

## Running

```bash
TINYNAV_DB_PATH=/tinynav/tinynav_db uv run uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
```

The interactive API docs are available at `http://<host>:8000/docs`.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `TINYNAV_DB_PATH` | `/tinynav/tinynav_db` | Root path for bag, map, and nav output data |

## REST endpoints

### Device

| Method | Path | Description |
|---|---|---|
| `GET` | `/device/info` | Device ID, firmware version, capabilities |
| `GET` | `/device/status` | Online flag, bag / map / nav status, mapping percent |

### Bag recording

| Method | Path | Description |
|---|---|---|
| `POST` | `/bag/start` | Start RealSense bag recording |
| `POST` | `/bag/stop` | Stop bag recording |
| `GET` | `/bag/status` | Recording status and whether a bag file exists |

### Map

| Method | Path | Description |
|---|---|---|
| `POST` | `/map/build` | Trigger map build from the recorded bag |
| `GET` | `/map/current` | Map metadata (image URL, resolution, origin, size) |
| `GET` | `/map/image` | Occupancy grid rendered as a PNG image |

### Points of interest (POI)

| Method | Path | Description |
|---|---|---|
| `GET` | `/map/pois` | List all POIs |
| `POST` | `/map/pois` | Create a POI `{"name": "…", "position": [x, y, z]}` |
| `DELETE` | `/poi/{id}` | Delete a POI by integer ID |

### Navigation

| Method | Path | Description |
|---|---|---|
| `POST` | `/nav/go-to-poi` | Start navigation `{"poi_id": 0}` |
| `POST` | `/nav/cancel` | Cancel active navigation |
| `GET` | `/nav/status` | Navigation status |

## WebSocket endpoints

| Path | Push rate | Payload |
|---|---|---|
| `/ws/status` | ~1 s | Full device status JSON |
| `/ws/pose` | On every odometry message | `{x, y, z, yaw, timestamp, source}` |
| `/ws/map-update` | On map file change | `{event: "map_updated", timestamp}` |
| `/ws/preview?topic=<topic>&quality=<default\|high>` | Up to 20 fps | Raw JPEG bytes for the selected camera topic; default is 320px/JPEG 50, high is 640px/JPEG 80 |
| `/ws/planning` | ~5 fps | `{localized, odom_pose, map_pose, esdf_image, obstacle_image, trajectory, grid_info}` |

### Sensor / camera

| Method | Path | Description |
|---|---|---|
| `GET` | `/sensor/mode` | Detected sensor mode: `looper`, `realsense`, or `unknown` |
| `GET` | `/sensor/image-topics` | List of available camera topics |

### Bag diagnostics

| Method | Path | Description |
|---|---|---|
| `POST` | `/files/bags/{bag_name}/check` | Read-only check of a recorded bag against what map building needs. Returns `{report, text}` |

The check detects the sensor from the topics (`/camera/camera/vio_image` means
Looper; stereo infrared + IMU without it means RealSense), then checks what that
sensor's map build reads: the required topics including colour and camera info,
stream gaps, the frames the source node synchronizes (exact stamps for Looper,
20 ms for RealSense), colour within 20 ms of infra1 (what `build_map_node.py`
matches to keyframes), and `/tf_static` or `/tf`.

It runs `tool/check_camera_bag.py --skip-usb` in its own process group,
one at a time (409 while another runs). Closing the request cancels it; it times
out after 15 minutes. A 23 GB bag takes about a minute. On the robot,
`python3 tool/check_camera_bag.py <bag_name>` gives the same report
(`--mode looper|realsense` overrides the detection) and can also line up
stream gaps with kernel USB events from `journalctl`.

## File structure

```
app/backend/
├── main.py           # FastAPI application + lifespan
├── state.py          # NodeRunner singleton
├── node_manager.py   # BackendNode (extends Ros2NodeManager) + NodeRunner
├── map_renderer.py   # occupancy_grid.npy → PNG
├── ws.py             # WebSocket handlers
└── routers/
    ├── device.py
    ├── bag.py
    ├── bag_check.py
    ├── map.py
    ├── poi.py
    └── nav.py
```

## Architecture notes

- **ROS 2 integration**: `BackendNode` inherits `Ros2NodeManager` and adds
  subscriptions for `/mapping/percent`, `/slam/odometry`, and
  `/mapping/current_pose_in_map`. `NodeRunner` spins the node in a daemon
  thread so the asyncio event loop is never blocked.
- **Thread safety**: pose callbacks use `loop.call_soon_threadsafe` to hand
  data from the rclpy spin thread to the asyncio event loop.
- **Map rendering**: the occupancy grid (3-D numpy array, values 0/1/2) is
  projected along the Z axis and saved as a grayscale PNG. Free space is light
  gray, occupied cells are dark, unknown cells are medium gray.
- **POI storage**: POIs are read from and written to `{map_path}/pois.json`,
  which is the same format used by `tool/poi_editor.py`.

## MCAP Support

The `check_camera_bag.py` utility now supports MCAP recordings in addition to SQLite .db3 recordings. This allows for more flexible data validation and synchronization checks.

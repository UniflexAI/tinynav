# Go2 EGO Planner trial

This branch enables EGO Planner when the TinyNav backend starts with
`TINYNAV_PLANNER=ego` and `ROBOT_TYPE=go2`. DWA is the default and can be
selected explicitly with `TINYNAV_PLANNER=dwa`. Both modes use the existing
robot motion driver and POI interface.

Build the bridge on the target inside its TinyNav runtime container:

```bash
cd /tinynav
bash scripts/build_ego_bridge.sh
```

The build needs Git, a C++17 compiler, and Eigen headers (on Ubuntu,
`g++` and `libeigen3-dev`). The script pins the EGO Planner develop revision
and writes `/tinynav/build/ego_bridge`. TensorRT and trained weights are
unnecessary for this planner.

Start the backend, then start navigation in Pilot as usual:

```bash
cd /tinynav
export ROBOT_TYPE=go2 TINYNAV_PLANNER=ego
bash scripts/start_app.sh
```

Restart the existing backend before switching planners so the map, planner,
and control processes inherit the same mode. Use `TINYNAV_PLANNER=dwa` with
the same startup script to return to native DWA.

EGO uses a 0.60 × 0.30 m Go2 footprint, a 0.55 m/s forward cap, and a 10 cm
clearance check against the selected occupancy grid. Its controller checks
both proposed motion and stopping sweeps. Ordinary planning uses 10 cm
occupancy cells and switches to a 5 cm local grid for detected narrow
doorways. The side preference is maintained while the same-side bypass is
usable. EGO does not command automatic reverse with the front-depth-only
setup. This is a supervised trial branch.

# EGO Planner on Spark

This branch adds the opt-in `TINYNAV_PLANNER=ego` mode for Spark Go2 simulation.
The native solver follows Ego-Planner-2D-ROS2 `develop` at
`7f5be6d4cee34871e85aa1f15285cfaf17b23877`. The build script fetches the pinned
MIT-licensed source and applies the small solver-input patch kept in this repo.
EGO uses 20 cm native inflation and receives the measured starting speed.

TinyNav keeps the usual 10 cm rolling OCC for ordinary EGO planning. It checks
both bypass sides and retains the chosen side while it remains feasible. Four
consecutive failures can release that choice once the other side is feasible.
Two consistent narrow-door observations enable a local 5 cm OCC guard and a
centerline tracker. The observed walls determine the alignment. The controller
returns to the ordinary tracker once the robot clears the opening. Set
`TINYNAV_EGO_SIDE_MEMORY=0` to isolate the effect of side memory.

The controller requires current odometry and a command paired with the matching
raw OCC snapshot. The swept 0.60 x 0.30 m footprint checks the existing command
horizon and a reaction-and-braking sweep of the previous and proposed commands,
with 10 cm clearance. The 5 cm OCC is only a local guard while crossing. This
version is scoped to the simulator.

## Spark commands

Use a checkout beneath the Spark scene bind mount. Inside the
`metacam-pilot-spark` container:

```bash
bash /scene/tinynav-ego-spark/scripts/run_spark_ego.sh --nodes
```

The isolated node pair defaults to ROS domain 176. The depth, odometry, camera
info, target and navigation activation publishers must use the same domain.
For a Pilot deployment, use the following as the nav server entrypoint in
place of the current nav server. The other Pilot services supply localization
and goals.

```bash
bash /scene/tinynav-ego-spark/scripts/run_spark_ego.sh --pilot-server
```

The commands build the EGO worker on first run. Build requirements are Git, a
C++17 compiler and Eigen headers. The planner publishes the chosen trajectory on
`/planning/trajectory_path` and the guard map on `/planning/ego_guard_grid`.

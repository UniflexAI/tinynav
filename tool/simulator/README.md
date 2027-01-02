### Optional in-place turn MPC

With the ROS planning Web simulator environment set up, run from the repository root:

```sh
TINYNAV_WEB_TURN_MPC=1 bash scripts/run_ros_planning_web.sh
```

Use a built-in robot preset. The Web control child pairs each world path
with its exact-stamp obstacle mask. During an in-place turn it checks the
swept rectangle against occupied cells and selects the first yaw rate of a
four-step plan at 8 Hz. Translation and arcs keep the usual velocity formula.

In this mode only, the Web loop uses `/tinynav_sim/step_cmd` (TwistStamped)
instead of `/cmd_vel`. Each observation permits one command on the next tick.
Missing pairs, resets and delays over 200 ms can stop even a translating robot.
At a fixed control center, one rolling grid retains observed static obstacles
through mask decay, stops and changes of turn direction. Moving the center
clears that memory. A scene reset, map or object change, or preset switch
restarts active planning and control children to clear both grids. A false
positive can block turning indefinitely at the same spot. Reset the scene
to clear it. This check does not cover unseen obstacles, moving obstacles,
translation, Gazebo or hardware.

Offline regression: `python -m pytest -q tests/test_turn_mpc.py`.

# Forward speed feedback

Use the optional speed PID when a steady straight command consistently
moves a simulated robot faster or slower than planned. For example, a
drive with gain 0.7 settles at 0.35 m/s on a 0.5 m/s command. The PID can
raise the command to 0.62 m/s, which brings that drive to 0.434 m/s.
It deliberately leaves some of the error uncorrected.

## Try it

Start with the ROS 2 Jazzy environment and a separate domain for simulation.
Keep hardware drivers off that domain. Replace the controller in the test
setup with the following process. Use the same domain in the simulator and
planner, and subscribe the simulator to the remapped output topic.

```bash
export ROBOT_TYPE=go2
export ROS_DOMAIN_ID=93
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python -m tinynav.platforms.cmd_vel_control --ros-args \
    -r /cmd_vel:=/sim/feedback_cmd_vel -p forward_speed_pid:=true
```

The node still needs `/nav/active`, `/nav/paused`, `/slam/odometry` and
`/planning/trajectory_path`. To compare against the existing feedforward
command, restart with the parameter omitted (the default is false).
Repeated unpaused messages no longer restart the acceleration ramp in
either mode. A real pause and resume still starts from zero.

## When feedback applies

The node estimates forward speed from motion of the control centre. It
removes the camera offset from the optical pose and projects displacement
onto the mean horizontal forward direction. It accumulates at least 80 ms
of sensor time per sample and filters speed with a 120 ms time constant.
It does not require an odometry twist.

On a steady forward segment the normal acceleration ramp runs first.
After 0.6 s at the requested command, proportional and integral terms
use the speed error. The derivative uses measured acceleration. The
correction is limited to 25% of the requested speed or 0.12 m/s,
whichever is smaller, and the usual speed and acceleration limits apply.
An integral update needs a new sample.

Turns, reverse, pause, deactivation and stale paths clear the correction.
Missing or stale measurements (>0.3 s since receipt or more than 0.3 s
apart from the path stamp), invalid poses, jumps and movement
below a quarter of the request also drop feedback. This leaves the
existing command and planner timeout logic in charge. The PID is designed
for steady speed bias. Short paths, rapidly changing commands and long
odometry delays can leave it inactive.

Clearing the integral alone cannot undo extra speed on the last tick.
At 12 Hz the 0.6 m/s^2 ramp can remove only 0.05 m/s per tick. If a new
path is late, the timer limits positive feedback to the speed it can
shed before stale-path slowdown, reserving one nominal tick. This keeps
the existing acceleration limit. Irregular timer intervals can still
change the exact stopping time.

## Reproduce the comparison

```bash
ROBOT_TYPE=go2 python -m pytest -q -s tests/test_forward_speed_pid.py
```

The test advances the real node's timer with a manual clock and captures
commands in memory. A first-order drive with a 180 ms lag tracks a
0.5 m/s request for six seconds on Go2. The test prints mean absolute speed error
over the last four seconds, with feedback off and on. The noise case adds
5 mm of position noise (standard deviation) to an otherwise unbiased drive.
Feedback can increase the error in this case, since it also responds to
odometry noise. The response model does not cover slip on uneven terrain
or pose drift. The gains are for simulation and have not been tuned on
hardware.

The tracking and positive feedback tests reserve room to raise the command
by 25%. They use the smaller of 0.5 m/s and 80% of the preset's maximum.
For example, a 0.5 m/s limit gives a 0.4 m/s test target. A separate test
requests the full limit with drive gain 0.7. The output must stay within
the limit, the drive must settle at 70% of it and the integral must not
accumulate a positive correction.

Two timing checks cover the cases in issues #302 and #304. The first
delays alternate odometry callbacks by up to 59 ms on a 60 ms sensor
interval. The speed estimate should stay at 0.6 m/s. The second starts
with a steady turn and stops refreshing the path. At the sixth 12 Hz
tick, Go2 publishes 0.45 m/s and 0.2 rad/s with feedback either on or
off. Yaw changes immediately while the linear speed ramps down, so the
commanded turn radius can increase during slowdown.

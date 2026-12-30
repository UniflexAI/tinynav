# Experimental rate feedback for stationary turns

The lattice publishes identical positions while turning on the spot. Its first two
orientations specify a yaw rate. A robot that tracks 75% of that rate gets the
same feedforward command as a robot that tracks 100%. This optional loop uses the
rotation of the odometry camera between successive samples to measure the difference.
It does not use odometry position, a global heading origin, or reported twist.

The node parameter `use_turn_rate_pid` defaults to false. With it enabled, feedback
is confined to exactly coincident plan positions. Moving segments retain the usual
control law. Pause clears the current command and requires a fresh plan. The turn
loop stops at the stale-plan slowdown threshold or after 250 ms without a new
odometry sample. Repeated or regressing timestamps, jumps above twice the configured
yaw limit and malformed orientations interrupt feedback. The timer never integrates
the same sample twice. Changing speed in the same direction clears the previous
feedback correction while preserving the odometry interval and its original expiry.
The loop ignores setpoint jitter within 1e-6 rad/s. Stopping or switching direction
requires a new interval. Two recent observations during active navigation before
the first plan can establish readiness without accumulating any control error.

After two valid samples, the first 0.4 s use feedforward to avoid learning startup
lag. Proportional, integral and derivative gains default to 0.35, 0.8 and 0.015
(`turn_rate_kp`, `turn_rate_ki`, `turn_rate_kd`). The derivative acts on filtered
measurement. Conditional integration and a correction cap of the smaller of
0.2 rad/s and half the reference magnitude bound the adjustment. The commanded
rate retains the requested direction, minimum and maximum speed thresholds.

## Reproduce on CPU

From the repository root with Python 3.12 and NumPy, run
`python -m unittest discover -s tests -p test_turn_rate_pid.py -v`.

The synthetic trial uses a 0.14 s first-order lag, plans at 10 Hz, odometry at
30 Hz and commands at 12 Hz. For a six-second +0.45 rad/s turn, mean absolute
yaw-rate errors (rad/s) were:

| Actuator gain | Feedforward | Feedback |
|---:|---:|---:|
| 0.75 | 0.119916 | 0.045003 |
| 1.00 | 0.009887 | 0.017403 |
| 1.25 | 0.111475 | 0.029754 |

A matched actuator pays a startup penalty while the controller waits for the
first measurement interval. In a cold start, some short turns can finish before
an interval is available. Frequent same-direction changes use feedforward until
the target stabilizes for 0.4 s. This experiment assumes timely, low-noise odometry. Only local CPU
tests have been run. ROS 2, wheel slip, transport delay, and hardware performance
remain unverified. Keep disabled outside simulation pending validation.

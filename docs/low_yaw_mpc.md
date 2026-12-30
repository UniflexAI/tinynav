# Replaying a gentle turn on G1

The planner samples 15 yaw rates between -0.75 and 0.75 rad/s. On G1 four
nonzero samples fall below the configured minimum of 0.30 rad/s. A continuous
request for 0.75 / 7 rad/s becomes straight travel at every publish tick.
After 12 seconds the difference between requested and commanded heading
reaches 1.286 rad.

The startup parameter `use_low_yaw_mpc` defaults to false. In an isolated
simulation set it to true to test those turns. Keep a record of both the
turn rate and the time each command was held. An average alone hides the
switches between zero and the configured minimum.

## Which commands can change?

Only fresh forward commands where both target and output reach the minimum
linear speed, and the yaw clamp would otherwise produce zero. The requested
magnitude must be at least a quarter of the minimum yaw rate and strictly
below it. This bounds the instantaneous rate to at most four times the
request. Linear speed stays on the existing path.

A turn starts with zero yaw for three nominal timer periods (250 ms at 12 Hz).
Two distinct plan updates must be observed within that window. A sign
change, a timer gap over two periods or a departure from the eligible range
discards the residual. Pause, handoff, reverse and stale paths also interrupt
the sequence immediately. In particular a stale slowdown cannot arm a turn.

## How the choice is made

The state integrates requested minus published yaw using elapsed monotonic
time and the previous request. Normalize yaw by the minimum rate and time
by one dwell. At each unlocked tick, hold the current request constant over
three future blocks and compare all eight zero/minimum sequences. A block
with normalized heading errors `a` and `b` at its endpoints costs
`(a*a + a*b + b*b) / 3`, the integral of squared error. A switch adds 0.2
to discourage chatter. Apply only the first decision. An actual change
starts another dwell. The next eligible decision uses the updated error.

## Checks

From the repository root run `python -m unittest -v tests.test_low_yaw_mpc`.
The helper needs only Python. With ROS 2 Jazzy, NumPy and SciPy available,
run `python -m unittest -v tests.test_low_yaw_control` in an isolated
environment. The second suite constructs ROS messages, remaps the command
topic and captures output in memory. It does not spin an executor.

The tests measure integrated **command** error. They cannot establish how a
real platform responds to pulses. Motor lag, filtering, friction, motion
comfort and actual clearance all need separate validation. The minimum
speeds in `robot_specs.py` are placeholders.

"""The Python node and the C++ control law, fed the same inputs, must agree.

Generates cases (a robot walking on a chassis with its own yaw, a planner switching
between straight, turning, turn-in-place, reverse and sideways segments, pauses,
deactivations, stale stretches and odometry gaps), drives CmdVelControlNode's own
callbacks with the clock patched, and replays the same events through
cmd_vel_control_replay. Every published Twist and the state after every event are
compared. Needs rclpy and a colcon build of this package:

    python3 test/parity.py [cases] [seed]
"""
import math
import os
import random
import subprocess
import sys
import tempfile
import types

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Bool

from tinynav.platforms import cmd_vel_control as cvc

HERE = os.path.dirname(os.path.abspath(__file__))
REPLAY = os.path.join(HERE, '..', 'build', 'cmd_vel_control', 'cmd_vel_control_replay')
TOL = 1e-9
FIELDS = ('vx', 'vy', 'wz', 'due', 'latest_vx', 'latest_wz', 'prev_vx', 'prev_wz',
          'yaw_bias', 'path_period_ema', 'bias_settle', 'bias_heading', 'last_path_update_time')
#: The robot frame in the camera's (cmd_vel_control.T_robot_to_camera).
C = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)
LIMITS = (  # max_linear_acc, max_linear_vel, max_angular_vel, min_linear_vel, min_angular_vel, min_spin_vel
    (0.6, 1.0, 0.75, 0.1, 0.1, 0.0),
    (0.6, 1.0, 0.75, 0.25, 0.1, 0.45),
    (0.3, 0.8, 0.6, 0.2, 0.2, 0.0),
)


class Clock:
    t = 0.0


def camera_quat(heading, rng, tilt=0.0, scale=1.0):
    """The camera orientation of a robot at `heading` (z-up), tilted and unnormalized."""
    rot = R.from_euler('z', heading).as_matrix() @ C.T
    if tilt:
        rot = R.from_rotvec(rng.normal(0, tilt, 3)).as_matrix() @ rot
    return R.from_matrix(rot).as_quat() * scale


def random_quat(rng):
    q = rng.normal(0, 1, 4)
    return q / np.linalg.norm(q) * rng.uniform(0.5, 2.0)


def gen_path(rng, mode, pos, heading):
    """Poses from near the robot along one segment kind, in the camera convention."""
    n = int(rng.choice([0, 1, 2, 2, 3, 5]))
    tilt = rng.choice([0.0, 0.0, 0.02, 0.3])
    p0 = np.array([pos[0], pos[1], 0.0]) + rng.normal(0, 0.02, 3)
    h0 = heading + rng.normal(0, 0.05)
    if mode == 'straight':
        fwd, left, dyaw = rng.uniform(0.2, 1.2), rng.normal(0, 0.03), rng.normal(0, 0.03)
    elif mode == 'turn':
        fwd, left, dyaw = rng.uniform(0.1, 1.0), rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)
    elif mode == 'spin':
        fwd, left, dyaw = rng.choice([-1e-9, 1e-9, 0.0]), 0.0, rng.uniform(-1.0, 1.0)
    elif mode == 'reverse':
        fwd, left, dyaw = -rng.uniform(0.0, 0.6), rng.normal(0, 0.02), rng.normal(0, 0.05)
    elif mode == 'sideways':
        fwd, left, dyaw = rng.uniform(-0.2, 0.2), rng.choice([-1, 1]) * rng.uniform(0.3, 1.5), rng.normal(0, 0.3)
    else:  # anything
        poses = [(rng.normal(0, 3, 3), random_quat(rng)) for _ in range(n)]
        return poses
    poses = []
    for k in range(n):
        h = h0 + k * dyaw
        d = np.array([fwd * math.cos(h0) - left * math.sin(h0), fwd * math.sin(h0) + left * math.cos(h0), 0])
        poses.append((p0 + k * d + rng.normal(0, 1e-3, 3) * (mode != 'spin'),
                      camera_quat(h, rng, tilt, rng.choice([1.0, 1.0, 0.7]))))
    return poses


def py_state(node, sent, saves, n_saves):
    out = sent[-1] if sent else None
    bh = node._bias_heading
    lp = node.last_path_update_time
    return [out.linear.x if out else None, out.linear.y if out else None, out.angular.z if out else None,
            int(len(saves) > n_saves), node.latest_cmd.linear.x, node.latest_cmd.angular.z,
            node.prev_cmd.linear.x, node.prev_cmd.angular.z, node._yaw_bias, node.path_period_ema,
            node._bias_settle, bh, lp]


def cpp_state(line):
    v = line.split()
    return [None if x == '-' else float(x) for x in v]


def run_case(rng, clock, saves):
    limits = LIMITS[int(rng.integers(len(LIMITS)))] if rng.random() < 0.7 else (
        rng.uniform(0.2, 1.0), rng.uniform(0.5, 1.2), rng.uniform(0.4, 1.0),
        rng.uniform(0.05, 0.3), rng.uniform(0.05, 0.3), rng.choice([0.0, rng.uniform(0.0, 0.6)]))
    bias0 = rng.choice([0.0, rng.normal(0, 0.03)])
    chassis_yaw = rng.choice([0.0, rng.normal(0, 0.06)])        # rad per metre
    clock.t = 1000.0 + rng.uniform(0, 100)

    node = cvc.CmdVelControlNode()
    (node.max_linear_acc, node.max_forward_speed, node.max_angular_speed,
     node.min_effective_linear_speed, node.min_effective_angular_speed, spin) = limits
    node.min_effective_spin_speed = max(limits[4], spin)
    node._yaw_bias = float(bias0)
    sent = []
    node.cmd_pub.publish = sent.append
    events = ['L ' + ' '.join(repr(float(x)) for x in (*limits, bias0, clock.t))]
    states = []

    def apply(ev, fn):
        n_sent, n_saves = len(sent), len(saves)
        fn()
        events.append(ev)
        states.append(py_state(node, sent[n_sent:], saves, n_saves))

    pos, heading = np.zeros(2), rng.uniform(-math.pi, math.pi)
    mode = 'straight'
    odom_from = rng.choice([0.0, rng.uniform(0, 3)])            # no odometry at first
    planner_period = rng.uniform(0.08, 0.2)
    next_path = clock.t
    stale_until = 0.0
    end = clock.t + rng.uniform(5, 60)
    start = clock.t
    while clock.t < end:
        r = rng.random()
        if r < 0.03:
            v = bool(rng.random() < 0.85)
            apply(f'A {int(v)}', lambda: node._on_nav_active(Bool(data=v)))
        elif r < 0.05:
            v = bool(rng.random() < 0.4)
            apply(f'S {int(v)}', lambda: node._on_paused(Bool(data=v)))
        if rng.random() < 0.02:
            stale_until = clock.t + rng.uniform(0.2, 2.0)
        if rng.random() < 0.05:
            mode = rng.choice(['straight', 'straight', 'turn', 'spin', 'reverse', 'sideways', 'any'])

        if clock.t - start >= odom_from and rng.random() < 0.9:
            q = camera_quat(heading, rng, rng.choice([0.0, 0.01]), rng.choice([1.0, 1.0, 1.3]))
            msg = Odometry()
            o = msg.pose.pose.orientation
            o.x, o.y, o.z, o.w = (float(x) for x in q)
            apply('O ' + ' '.join(repr(float(x)) for x in q), lambda: node.pose_callback(msg))

        if clock.t >= next_path and clock.t >= stale_until:
            next_path = clock.t + planner_period * rng.uniform(0.5, 1.5)
            poses = gen_path(rng, mode, pos, heading)
            msg = Path()
            for p, q in poses:
                ps = PoseStamped()
                ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(x) for x in p)
                o = ps.pose.orientation
                o.x, o.y, o.z, o.w = (float(x) for x in q)
                msg.poses.append(ps)
            flat = ' '.join(repr(float(x)) for p, q in poses for x in (*p, *q))
            apply(f'P {clock.t!r} {len(poses)} {flat}', lambda: node.path_callback(msg))

        dt = 1.0 / 12.0 + rng.normal(0, 0.005) if rng.random() > 0.01 else rng.uniform(0.3, 2.0)
        if rng.random() < 0.005:
            dt = rng.uniform(0, 5e-4)                            # below the 1 ms floor
        clock.t += max(dt, 0.0)
        apply(f'T {clock.t!r}', node.cmd_timer_callback)
        cmd = node.prev_cmd
        heading += (chassis_yaw * cmd.linear.x + cmd.angular.z) * dt
        pos += cmd.linear.x * dt * np.array([math.cos(heading), math.sin(heading)])
        if rng.random() < 0.003:
            heading += rng.uniform(-2, 2)                        # an odometry restart

    node.destroy_node()
    return events, states


def main():
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = np.random.default_rng(seed)
    clock = Clock()
    cvc.time = types.SimpleNamespace(monotonic=lambda: clock.t)
    saves = []
    cvc.write_yaw_bias = lambda path, v: saves.append(v)
    cvc.YAW_BIAS_PATH = os.path.join(tempfile.mkdtemp(), 'none.json')
    rclpy.init()

    worst = dict.fromkeys(FIELDS, 0.0)
    counts = dict(events=0, published=0, saves=0, moved=0, reverse=0, spin=0, stop=0)
    mismatches = 0
    for case in range(cases):
        events, states = run_case(rng, clock, saves)
        res = subprocess.run([REPLAY], input='\n'.join(events) + '\n', capture_output=True, text=True, check=True)
        lines = res.stdout.splitlines()
        assert len(lines) == len(events), (len(lines), len(events))
        for ev, py, line in zip(events[1:], states, lines[1:]):
            cpp = cpp_state(line)
            counts['events'] += 1
            if py[0] is not None:
                counts['published'] += 1
                counts['moved'] += py[0] > 0
                counts['reverse'] += py[0] < 0
                counts['spin'] += py[0] == 0 and py[2] != 0
                counts['stop'] += py[0] == 0 and py[2] == 0
            counts['saves'] += py[3]
            for name, a, b in zip(FIELDS, py, cpp):
                if (a is None) != (b is None) or (a is not None and not abs(a - b) <= TOL):
                    mismatches += 1
                    if mismatches <= 10:
                        print(f'case {case} {ev[:60]}: {name} py={a!r} cpp={b!r}')
                elif a is not None:
                    worst[name] = max(worst[name], abs(a - b))
    rclpy.shutdown()
    print(f'{cases} cases, {counts}')
    print('max |py - cpp|: ' + ', '.join(f'{k}={v:.3g}' for k, v in worst.items()))
    print(f'mismatches (> {TOL} or a different publish/None): {mismatches}')
    sys.exit(1 if mismatches else 0)


if __name__ == '__main__':
    main()

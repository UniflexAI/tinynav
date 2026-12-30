"""Exercise the speed loop with ROS messages, a manual clock and no hardware."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool

from tinynav.core.robot_specs import GO2_CONFIG
from tinynav.platforms import cmd_vel_control as control
from tinynav.platforms.forward_speed_pid import ForwardSpeedPID


def pose_at(pose, x, yaw=0.0, robot=None):
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    axes = np.column_stack(([forward[1], -forward[0], 0], [0, 0, -1], forward))
    position = np.array([x, 0.0, 0.45])
    if robot is not None:
        position += axes @ robot.cam_offset_3d
    pose.position.x, pose.position.y, pose.position.z = map(float, position)
    q = pose.orientation
    q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(axes).as_quat())


def odom(t, x, robot=GO2_CONFIG, yaw=0.0):
    msg = Odometry()
    msg.header.frame_id, msg.child_frame_id = 'world', 'camera'
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(round(t * 1e9), 10**9)
    pose_at(msg.pose.pose, x, yaw, robot)
    return msg


def path(x, speed, turn=0.0):
    msg = Path()
    for dt in (0.1, 1.1):
        p = PoseStamped()
        pose_at(p.pose, x + dt * speed, dt * turn)
        msg.poses.append(p)
    return msg


@pytest.fixture
def controller(monkeypatch, request):
    # Use a real node, but isolate discovery, remap its output and capture all
    # commands in memory. Only the controller's monotonic clock is advanced.
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'OFF')
    args = ['--ros-args', '-r', '/cmd_vel:=/test_forward_speed/cmd_vel']
    enabled = getattr(request, 'param', True)
    if enabled:
        args.extend(['-p', 'forward_speed_pid:=true'])
    clock = SimpleNamespace(t=20.0)
    monkeypatch.setattr(control, 'time', SimpleNamespace(monotonic=lambda: clock.t))
    rclpy.init(args=args, domain_id=93)
    node = control.CmdVelControlNode()
    sent = []
    node.cmd_pub = SimpleNamespace(publish=sent.append)
    node._on_nav_active(Bool(data=True))
    try:
        assert (node.speed_pid is not None) == enabled
        yield node, clock, sent
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def cruise_target(node):
    # Leave room for up to 25% positive feedback, even on slower presets.
    return min(0.5, node.max_forward_speed / 1.25)


def drive(controller, gain, repeat_resume=False, position_noise=0.0, target=0.5):
    """Six seconds with a 12 Hz timer, a 6 Hz planner and a 180 ms lag."""
    node, clock, sent = controller
    x = speed = 0.0
    dt = 1 / 12
    lag = 0.18
    rng = np.random.default_rng(42)
    speeds = []
    for i in range(72):
        clock.t += dt
        if repeat_resume:
            node._on_paused(Bool(data=False))
        measured = x + rng.normal(0, position_noise)
        node.pose_callback(odom(clock.t, measured, node.robot))
        if i % 2 == 0:
            plan = path(measured, target)
            plan.header.stamp = node.pose.header.stamp
            node.path_callback(plan)
        node.cmd_timer_callback()
        # Integrate dv/dt = (gain * command - v) / lag exactly for one tick.
        terminal = gain * sent[-1].linear.x
        decay = math.exp(-dt / lag)
        x += terminal * dt + (speed - terminal) * lag * (1 - decay)
        speed = terminal + (speed - terminal) * decay
        speeds.append(speed)
    return np.array(speeds)


@pytest.mark.parametrize('controller', [False, True], indirect=True, ids=['default', 'feedback'])
@pytest.mark.parametrize('gain', [0.7, 1.0, 1.25])
def test_speed_tracking(controller, gain):
    node, _, sent = controller
    target = cruise_target(node)
    speeds = drive(controller, gain, target=target)
    mae = np.mean(np.abs(speeds[24:] - target))
    print(f'target={target} gain={gain} pid={node.speed_pid is not None} cruise_mae={mae:.5f}')
    if node.speed_pid:
        assert mae < target * {0.7: 0.16, 1.0: 0.02, 1.25: 0.08}[gain]
    else:
        assert mae == pytest.approx(abs(gain - 1) * target, abs=0.001)
    commands = np.array([m.linear.x for m in sent])
    ceiling = min(node.max_forward_speed, target + 0.12, 1.25 * target)
    assert np.all((commands >= 0) & (commands <= ceiling + 1e-8))
    assert np.max(np.diff(commands)) <= node.max_linear_acc / 12 + 1e-8


def test_drive_at_speed_limit_cannot_accumulate_positive_feedback(controller):
    node, _, sent = controller
    limit = node.max_forward_speed
    speeds = drive(controller, 0.7, target=limit)
    assert speeds[-1] == pytest.approx(0.7 * limit, abs=1e-5)
    assert max(msg.linear.x for msg in sent) == pytest.approx(limit)
    assert node.speed_pid.reference == pytest.approx(limit)
    assert node.speed_pid.integral == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize('controller', [False, True], indirect=True)
def test_repeated_running_state_does_not_restart_ramp(controller):
    assert drive(controller, 1.0, repeat_resume=True)[-1] == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize('controller', [False, True], indirect=True)
def test_noise_on_unbiased_drive(controller):
    node, _, _ = controller
    speeds = drive(controller, 1.0, position_noise=0.005)
    mae = np.abs(speeds[24:] - 0.5).mean()
    print(f'noise=5mm pid={node.speed_pid is not None} cruise_mae={mae:.5f}')
    assert mae < 0.02


def test_command_guards(controller):
    node, clock, sent = controller
    target = cruise_target(node)
    drive(controller, 0.7, target=target)
    assert sent[-1].linear.x > target + 0.05
    node._on_paused(Bool(data=True))
    node.cmd_timer_callback()
    assert sent[-1].linear.x == 0 and node.speed_pid.speed is None
    node._on_paused(Bool(data=False))
    node.path_callback(path(0, -0.3))
    node.cmd_timer_callback()
    assert sent[-1].linear.x == -node.fixed_reverse_speed and sent[-1].angular.z == 0
    node.path_callback(path(0, 0.5, 0.4))
    node.cmd_timer_callback()
    assert sent[-1].angular.z == pytest.approx(0.4) and node.speed_pid.reference is None
    clock.t += 3
    node.cmd_timer_callback()
    assert sent[-1].linear.x == sent[-1].angular.z == 0
    node._on_nav_active(Bool(data=False))
    assert sent[-1].linear.x == 0
    count = len(sent)
    node.cmd_timer_callback()
    assert len(sent) == count


def test_camera_offset_and_high_rate_samples():
    robot = replace(GO2_CONFIG, camera_y=0.15)
    pid = ForwardSpeedPID(robot)
    for i in range(101):
        t = i / 100
        pid.observe(odom(t, 0, robot, yaw=t), t)
    assert pid.speed == pytest.approx(0.0, abs=1e-7)
    assert pid.correct(0.5, 0.5, t, odom(t, 0).header.stamp) == 0.5


@pytest.mark.parametrize('delay', [0.0, 0.040, 0.059])
def test_speed_uses_sensor_time_when_callbacks_arrive_in_pairs(delay):
    pid = ForwardSpeedPID(GO2_CONFIG)
    for i in range(41):
        t = i * 0.060
        msg = odom(t, 0.6 * t)
        msg.header.stamp.sec += 1_700_000_000
        pid.observe(msg, 20 + t + (i % 2) * delay)
        if i >= 21:
            assert pid.speed == pytest.approx(0.6, abs=1e-7)


def test_duplicate_stale_and_discontinuous_odometry():
    pid = ForwardSpeedPID(GO2_CONFIG)
    for i in range(21):
        t = i / 10
        sample = odom(t, 0.35 * t)
        pid.observe(sample, t)
        cmd = pid.correct(0.5, 0.5, t, sample.header.stamp)
    assert cmd > 0.55
    integral = pid.integral
    pid.observe(sample, t + 0.1)
    assert pid.correct(0.5, cmd, t + 0.1, sample.header.stamp) == cmd and pid.integral == integral
    assert pid.correct(0.5, cmd, t + 0.31, sample.header.stamp) == 0.5
    pid.observe(odom(t + 0.4, 10), t + 0.4)
    assert pid.speed is None
    pid.observe(odom(t + 0.5, 20), t + 0.5)
    assert pid.speed is None
    pid.observe(odom(t + 0.6, float('nan')), t + 0.6)
    assert pid.anchor is None


@pytest.mark.parametrize('target,gain', [(0.95, 0.7), (0.11, 1.25)])
def test_robot_speed_limits(target, gain):
    pid = ForwardSpeedPID(GO2_CONFIG)
    cmd = target
    for i in range(31):
        t = i / 10
        sample = odom(t, target * gain * t)
        pid.observe(sample, t)
        cmd = pid.correct(target, cmd, t, sample.header.stamp)
        assert GO2_CONFIG.min_linear_vel <= cmd <= GO2_CONFIG.max_linear_vel
    assert cmd == pytest.approx(1.0 if gain < 1 else 0.1)


def test_delayed_measurements_cannot_boost_a_new_plan(controller):
    node, clock, sent = controller
    target = cruise_target(node)
    drive(controller, 0.7, target=target)
    assert node.speed_pid.integral > 1e-6
    plan = path(0, target)
    plan.header.stamp = odom(clock.t + 1.0, 0).header.stamp
    node.path_callback(plan)
    node.cmd_timer_callback()
    assert node.speed_pid.integral == 0
    assert sent[-1].linear.x < sent[-2].linear.x


def test_stall_and_stale_path_clear_positive_correction(controller):
    node, clock, sent = controller
    target = cruise_target(node)
    drive(controller, 0.7, target=target)
    assert node.speed_pid.integral > 1e-6
    clock.t += 0.1
    stationary = node.pose
    stationary.header.stamp.nanosec += 100_000_000
    node.pose_callback(stationary)
    node.cmd_timer_callback()
    assert node.speed_pid.integral == 0 and sent[-1].linear.x <= target + 0.06 + 1e-8
    clock.t += 0.6
    node.cmd_timer_callback()
    assert node.speed_pid.reference is None and sent[-1].linear.x < 0.3


@pytest.mark.parametrize('period, slow_tick', [(0.10, 5), (0.12, 6)])
def test_late_path_starts_slowdown_without_residual_boost(controller, period, slow_tick):
    node, clock, sent = controller
    target = cruise_target(node)
    drive(controller, 0.7, target=target)
    assert sent[-1].linear.x > 1.2 * target
    x = node.pose.pose.pose.position.x - node.robot.camera_x
    plan = path(x, target)
    plan.header.stamp = node.pose.header.stamp
    node.path_callback(plan)
    node.path_period_ema = period

    # Odometry keeps arriving, but there is no replacement path.
    dt = 1 / node.cmd_rate_hz
    speeds = [sent[-1].linear.x]
    for tick in range(1, slow_tick + 1):
        clock.t += dt
        node.pose_callback(odom(clock.t, x + 0.8 * target * tick * dt, node.robot))
        node.cmd_timer_callback()
        speeds.append(sent[-1].linear.x)
    step = node.max_linear_acc * dt
    assert np.max(np.abs(np.diff(speeds))) <= step + 1e-8
    assert speeds[-2:] == pytest.approx([target, target - step])
    assert node.speed_pid.reference is None


@pytest.mark.parametrize('controller', [False, True], indirect=True)
def test_late_turn_uses_existing_timer_limits(controller):
    # Start from a settled turning command, then withhold further paths.
    node, clock, sent = controller
    node.latest_cmd.linear.x = node.prev_cmd.linear.x = 0.5
    node.latest_cmd.angular.z = node.prev_cmd.angular.z = 0.4
    node.last_path_update_time = clock.t
    node.path_period_ema = 0.12
    for _ in range(10):
        clock.t += 1 / node.cmd_rate_hz
        node.cmd_timer_callback()
    # At 0.5 s yaw halves immediately while linear speed ramps down.
    # G1's minimum yaw rate also suppresses the 0.2 rad/s command.
    slow_yaw = 0.2 if node.min_effective_angular_speed <= 0.2 else 0.0
    for tick, vx, wz in [(5, 0.5, 0.4), (6, 0.45, slow_yaw), (10, 0.25, 0.0)]:
        cmd = sent[tick - 1]
        assert (cmd.linear.x, cmd.angular.z) == pytest.approx((vx, wz))

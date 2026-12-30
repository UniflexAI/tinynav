"""Compare controller outputs on a synthetic plant. No robot or GPU required."""
from math import cos, exp, hypot, sin, sqrt
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, Header

from tests.test_arc_rate_pid import CAMERA, odometry
from tinynav.core.planning_node import PlanningNode, generate_trajectory_library_3d
from tinynav.platforms.arc_rate_pid import ArcRatePID
from tinynav.platforms.cmd_vel_control import CmdVelControlNode


def simulate(node, clock, path, radius, mode, plant):
    """Return RMS distance to the planned circle over the first three seconds."""
    gain_v, gain_w, tau_v, tau_w, noise = plant
    node.arc_pid = None if mode == 'default' else ArcRatePID()
    if mode == 'geometry':
        node.arc_pid.kp = node.arc_pid.ki = node.arc_pid.kd = 0.0
    node.prev_cmd = Twist()
    node.last_cmd_pub_time = clock.seconds
    node.last_path_update_time = None
    dt = 1 / node.cmd_rate_hz
    h = dt / 5
    alpha_v, alpha_w = 1 - exp(-h / tau_v), 1 - exp(-h / tau_w)
    x = y = heading = speed = yaw = 0.0
    errors = []
    for tick in range(1, round(3 / dt) + 1):
        clock.seconds += dt
        # Rotate the world axes with the robot. The measured velocity is
        # expressed in that frame, so its forward projection is still speed.
        msg = odometry(clock.now().nanoseconds, speed + noise * cos(2.7 * tick), yaw + noise * sin(1.33 * tick))
        node.pose_callback(msg)
        node.path_callback(path)
        node.cmd_timer_callback()
        cmd = node.prev_cmd
        for _ in range(5):
            speed += alpha_v * (gain_v * cmd.linear.x - speed)
            yaw += alpha_w * (gain_w * cmd.angular.z - yaw)
            x += speed * h * cos(heading + yaw * h / 2)
            y += speed * h * sin(heading + yaw * h / 2)
            heading += yaw * h
        errors.append((hypot(x, y - radius) - abs(radius)) ** 2)
    return sqrt(sum(errors) / len(errors))


def benchmark(node):
    robot = node.robot
    trajectories, params = generate_trajectory_library_3d(
        init_q=CAMERA.as_quat(), max_linear_vel=robot.max_linear_vel, max_angular_vel=robot.max_angular_vel,
    )
    paths = []
    sink = SimpleNamespace(path_pub=SimpleNamespace(publish=paths.append))
    radii = []
    for index, (v, w) in enumerate(params):
        if v < robot.min_linear_vel or abs(w) < robot.min_angular_vel:
            continue
        PlanningNode.publish_selected_path(sink, trajectories, [index], Header())
        radii.append(-v / w)

    node.cmd_pub = SimpleNamespace(publish=lambda cmd: None)
    node._on_nav_active(Bool(data=True))
    clock = SimpleNamespace(seconds=100.0)
    clock.now = lambda: rclpy.time.Time(nanoseconds=round(clock.seconds * 1e9))
    modes = ('default', 'geometry', 'pid')
    print(f'{robot.name}: mean radial RMS (m), {len(paths)} arcs', *modes)
    with patch('tinynav.platforms.cmd_vel_control.time', monotonic=lambda: clock.seconds), \
            patch.object(node, 'get_clock', return_value=clock):
        for name, plant in {
            # Forward/yaw gains, forward/yaw time constants, sensor noise amplitude.
            'matched': (1.0, 1.0, 0.15, 0.15, 0.0),
            'slow forward': (0.78, 1.10, 0.18, 0.09, 0.01),
            'slow yaw': (1.0, 0.8, 0.10, 0.30, 0.01),
            'lagged forward': (1.0, 1.0, 0.35, 0.10, 0.01),
        }.items():
            results = [[simulate(node, clock, path, r, mode, plant)
                        for path, r in zip(paths, radii)] for mode in modes]
            print(name, *np.mean(results, axis=1).round(4), flush=True)


if __name__ == '__main__':
    rclpy.init(args=[])
    controller = CmdVelControlNode()
    try:
        benchmark(controller)
    finally:
        controller.destroy_node()
        rclpy.shutdown()

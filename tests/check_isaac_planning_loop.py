"""Run the ROS side of the Isaac example with an ideal planar drive, without Kit."""

import math
import os
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor

from tinynav.core.planning_node import PlanningNode
from tinynav.core.robot_specs import ROBOT_CONFIG
from tinynav.platforms.simulator_control import SimulatorControlNode
from tool.simulator.isaac_unitree import Navigation


def check_loop(goal, via=()):
    topic = f"/isaac/{ROBOT_CONFIG.name}/cmd_vel"
    rclpy.init(args=["--ros-args", "-r", f"/cmd_vel:={topic}"])
    executor = SingleThreadedExecutor()
    planner = PlanningNode()
    controller = SimulatorControlNode()
    source = rclpy.create_node("check_isaac_planning")
    nav = Navigation(source, ROBOT_CONFIG, goal, via)
    nodes = (planner, controller, source)
    for node in nodes:
        executor.add_node(node)

    x = y = yaw = 0.0
    dt = 0.12
    nav.advance(1.0)
    turned = False
    try:
        for _ in range(350):
            nav.observe([x, y, 0.5], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
            if nav.result:
                break
            # A frame can be missed during discovery or initial JIT compilation.
            before = nav.commands_received
            deadline = time.monotonic() + 0.25
            while nav.commands_received == before and time.monotonic() < deadline:
                executor.spin_once(timeout_sec=0.01)
            vx, _, wz = map(float, nav.advance(dt))
            x += vx * math.cos(yaw) * dt
            y += vx * math.sin(yaw) * dt
            yaw += wz * dt
            turned |= abs(wz) > 0.05

        print(
            f"{ROBOT_CONFIG.name} goal={goal} final=({x:.3f}, {y:.3f}) "
            f"commands={nav.commands_received} result={nav.result or 'timeout'}"
        )
        assert nav.result == "reached" and not nav.command.any()
        assert controller.last_path is not None and nav.commands_received > 0
        assert math.isclose(planner.baseline, 0.06, abs_tol=1e-6)
        if goal[1]:
            assert turned
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    if (
        not int(os.environ.get("ROS_DOMAIN_ID", 0))
        or os.getenv("ROS_AUTOMATIC_DISCOVERY_RANGE") != "LOCALHOST"
    ):
        raise SystemExit("Use a dedicated nonzero ROS_DOMAIN_ID and ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST")
    check_loop([2.0, 0.0])
    check_loop([3.9, 4.4], via=[[4.3, 0.0]])

#!/usr/bin/env python3
"""NVIDIA Isaac Sim scene + ROS 2 bridge for Unitree robots (go2, go2w, b2, b2w, g1) in TinyNav.

Spawns the selected Unitree robot in an Isaac Sim USD world, attaches a rectified
RealSense D435i-compatible stereo camera pair + 200 Hz IMU, bridges the exact ROS 2
topics consumed by TinyNav's perception/planning/control nodes, and drives the robot
from /cmd_vel and /service/command ("play stand" / "play sit").

Run inside NVIDIA Isaac Sim's Python environment (Isaac Sim 4.2 or 4.5+):
    ROBOT_TYPE=go2 /isaac-sim/python.sh tool/simulator/isaac_sim_unitree_scene.py
"""

import argparse
import math
import sys
import numpy as np

from tool.simulator.isaac_sim_unitree_config import (
    DEFAULT_WORLD_USD_REL_PATH,
    ROS2_TOPICS,
    StereoCameraConfig,
    UnitreeSimControllerState,
    flu_to_optical_imu,
    get_unitree_isaac_spec,
)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run Unitree robot in NVIDIA Isaac Sim for TinyNav")
    parser.add_argument("--robot-type", default=None, help="Unitree model: go2, go2w, b2, b2w, g1 (default: ROBOT_TYPE env or go2)")
    parser.add_argument("--robot-usd", default=None, help="Override Unitree robot USD path or URL")
    parser.add_argument("--world-usd", default=None, help="Override environment USD path or URL (default: Isaac Simple Warehouse)")
    parser.add_argument("--controller", choices=("kinematic", "policy"), default="kinematic",
                        help="kinematic works across all 5 Unitree models; policy uses Isaac Sim Go2 flat-terrain RL policy")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless without GUI window")
    parser.add_argument("--spawn-xyz", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="Initial robot spawn position x y z (m)")
    parser.add_argument("--spawn-yaw", type=float, default=0.0, help="Initial robot spawn yaw (rad)")
    parser.add_argument("--imu-frame", choices=("optical", "flu"), default="optical",
                        help="Frame for published /camera/camera/imu (default: optical to match D435i)")
    return parser.parse_args(argv)


def _import_simulation_app():
    # Isaac Sim 4.5+ moved SimulationApp to isaacsim; fall back cleanly to 4.0-4.2 omni.isaac.kit.
    try:
        from isaacsim import SimulationApp
        return SimulationApp
    except ImportError:
        from omni.isaac.kit import SimulationApp
        return SimulationApp


def _enable_ros2_bridge(extension_manager):
    for ext in ("isaacsim.ros2.bridge", "omni.isaac.ros2_bridge"):
        if extension_manager.set_extension_enabled_immediate(ext, True):
            return ext
    raise RuntimeError("Could not enable Isaac Sim ROS 2 bridge extension (isaacsim.ros2.bridge / omni.isaac.ros2_bridge).")


def _resolve_assets_root() -> str:
    try:
        from isaacsim.storage.native import get_assets_root_path
    except ImportError:
        from omni.isaac.core.utils.nucleus import get_assets_root_path
    root = get_assets_root_path()
    if not root:
        raise RuntimeError("Isaac Sim Nucleus assets root not found. Pass --robot-usd and --world-usd explicitly.")
    return root.rstrip("/")


def _create_stereo_cameras(stage, parent_prim_path: str, spec, stereo: StereoCameraConfig):
    from pxr import Gf, UsdGeom

    left_xyz, right_xyz = stereo.stereo_offsets_flu(
        spec.robot_config.camera_x,
        spec.robot_config.camera_y,
        spec.camera_mount_z - spec.stand_height,
    )
    cam_paths = {}
    for name, xyz in (("infra1", left_xyz), ("infra2", right_xyz)):
        prim_path = f"{parent_prim_path}/{name}_camera"
        cam = UsdGeom.Camera.Define(stage, prim_path)
        cam.GetFocalLengthAttr().Set(stereo.focal_length_mm)
        cam.GetHorizontalApertureAttr().Set(stereo.horizontal_aperture_mm)
        cam.GetVerticalApertureAttr().Set(stereo.vertical_aperture_mm)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 100.0))

        xform = UsdGeom.XformCommonAPI(cam)
        xform.SetTranslate(Gf.Vec3d(*xyz))
        # USD camera looks down -Z with +Y up; rotating (90, 0, -90) aligns optical look with robot +X forward.
        xform.SetRotate(Gf.Vec3f(90.0, 0.0, -90.0), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        cam_paths[name] = prim_path
    return cam_paths["infra1"], cam_paths["infra2"]


def _build_omnigraph_camera_bridge(left_cam_path: str, right_cam_path: str, stereo: StereoCameraConfig):
    import omni.graph.core as og

    keys = og.Controller.Keys
    # Use version-appropriate OmniGraph node namespace (Isaac Sim 4.5+ vs 4.2).
    bridge_ns = "isaacsim.ros2.bridge"
    try:
        og.get_node_type(f"{bridge_ns}.ROS2CameraHelper")
    except Exception:
        bridge_ns = "omni.isaac.ros2_bridge"

    og.Controller.edit(
        {"graph_path": "/TinyNavROS2Graph", "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime" if bridge_ns.startswith("isaacsim") else "omni.isaac.core_nodes.IsaacReadSimulationTime"),
                ("PublishClock", f"{bridge_ns}.ROS2PublishClock"),
                ("CreateRP_Left", "isaacsim.core.nodes.IsaacCreateRenderProduct" if bridge_ns.startswith("isaacsim") else "omni.isaac.core_nodes.IsaacCreateRenderProduct"),
                ("CreateRP_Right", "isaacsim.core.nodes.IsaacCreateRenderProduct" if bridge_ns.startswith("isaacsim") else "omni.isaac.core_nodes.IsaacCreateRenderProduct"),
                ("PubInfra1", f"{bridge_ns}.ROS2CameraHelper"),
                ("PubInfra2", f"{bridge_ns}.ROS2CameraHelper"),
            ],
            keys.SET_VALUES: [
                ("CreateRP_Left.inputs:cameraPrim", left_cam_path),
                ("CreateRP_Left.inputs:width", stereo.width),
                ("CreateRP_Left.inputs:height", stereo.height),
                ("CreateRP_Right.inputs:cameraPrim", right_cam_path),
                ("CreateRP_Right.inputs:width", stereo.width),
                ("CreateRP_Right.inputs:height", stereo.height),
                ("PublishClock.inputs:topicName", ROS2_TOPICS["clock"]),
                ("PubInfra1.inputs:topicName", ROS2_TOPICS["infra1_image"]),
                ("PubInfra1.inputs:frameId", "camera_infra1_optical_frame"),
                ("PubInfra1.inputs:type", "rgb"),
                ("PubInfra2.inputs:topicName", ROS2_TOPICS["infra2_image"]),
                ("PubInfra2.inputs:frameId", "camera_infra2_optical_frame"),
                ("PubInfra2.inputs:type", "rgb"),
            ],
            keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
                ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
                ("OnPlaybackTick.outputs:tick", "CreateRP_Left.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "CreateRP_Right.inputs:execIn"),
                ("CreateRP_Left.outputs:execOut", "PubInfra1.inputs:execIn"),
                ("CreateRP_Left.outputs:renderProductPath", "PubInfra1.inputs:renderProductPath"),
                ("CreateRP_Right.outputs:execOut", "PubInfra2.inputs:execIn"),
                ("CreateRP_Right.outputs:renderProductPath", "PubInfra2.inputs:renderProductPath"),
            ],
        },
    )


def _create_ros2_sensor_and_cmd_node(spec, stereo: StereoCameraConfig, controller_state: UnitreeSimControllerState):
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Imu
    from std_msgs.msg import Float32, String

    class IsaacSimUnitreeRosBridge(Node):
        def __init__(self):
            super().__init__("isaac_sim_unitree_bridge")
            self.spec = spec
            self.stereo = stereo
            self.state = controller_state
            self.sim_time_s = 0.0

            imu_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=200)
            self.imu_pub = self.create_publisher(Imu, ROS2_TOPICS["imu"], imu_qos)
            self.left_info_pub = self.create_publisher(CameraInfo, ROS2_TOPICS["infra1_info"], 10)
            self.right_info_pub = self.create_publisher(CameraInfo, ROS2_TOPICS["infra2_info"], 10)
            self.status_pub = self.create_publisher(String, ROS2_TOPICS["robot_status"], 10)
            self.battery_pub = self.create_publisher(
                Float32,
                ROS2_TOPICS["battery"],
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )

            self.create_subscription(Twist, ROS2_TOPICS["cmd_vel"], self._on_cmd_vel, 10)
            self.create_subscription(String, ROS2_TOPICS["service_command"], self._on_service_cmd, 10)

            if self.state.battery_pct is not None:
                self.battery_pub.publish(Float32(data=float(self.state.battery_pct)))

        def _on_cmd_vel(self, msg: Twist):
            self.state.set_cmd_vel(msg.linear.x, msg.linear.y, msg.angular.z, self.sim_time_s)

        def _on_service_cmd(self, msg: String):
            new_status = self.state.handle_service_command(msg.data)
            self.get_logger().info(f"Unitree Isaac Sim stance updated: {new_status}")

        def _stamp_from_sim_time(self, sim_time_s: float):
            sec = int(sim_time_s)
            nanosec = int(round((sim_time_s - sec) * 1e9))
            msg_stamp = self.get_clock().now().to_msg()
            msg_stamp.sec = sec
            msg_stamp.nanosec = min(nanosec, 999_999_999)
            return msg_stamp

        def publish_camera_info(self, sim_time_s: float):
            stamp = self._stamp_from_sim_time(sim_time_s)
            for is_right, pub, frame in (
                (False, self.left_info_pub, "camera_infra1_optical_frame"),
                (True, self.right_info_pub, "camera_infra2_optical_frame"),
            ):
                k, r, p, d = self.stereo.camera_info_arrays(is_right=is_right)
                msg = CameraInfo()
                msg.header.stamp = stamp
                msg.header.frame_id = frame
                msg.width = self.stereo.width
                msg.height = self.stereo.height
                msg.distortion_model = "plumb_bob"
                msg.d = d
                msg.k = k
                msg.r = r
                msg.p = p
                pub.publish(msg)

        def publish_imu(self, sim_time_s: float, linear_accel, angular_vel):
            msg = Imu()
            msg.header.stamp = self._stamp_from_sim_time(sim_time_s)
            msg.header.frame_id = "camera_imu_optical_frame"
            msg.linear_acceleration.x = float(linear_accel[0])
            msg.linear_acceleration.y = float(linear_accel[1])
            msg.linear_acceleration.z = float(linear_accel[2])
            msg.angular_velocity.x = float(angular_vel[0])
            msg.angular_velocity.y = float(angular_vel[1])
            msg.angular_velocity.z = float(angular_vel[2])
            self.imu_pub.publish(msg)

        def publish_status(self):
            self.status_pub.publish(String(data=self.state.status))

    if not rclpy.ok():
        rclpy.init()
    return IsaacSimUnitreeRosBridge()


def main(argv=None):
    args = _parse_args(argv)
    spec = get_unitree_isaac_spec(args.robot_type)
    stereo = StereoCameraConfig()

    SimulationApp = _import_simulation_app()
    sim_app = SimulationApp({"headless": bool(args.headless)})

    import omni.kit.app
    import omni.usd
    import rclpy
    from pxr import Gf, UsdGeom

    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    _enable_ros2_bridge(ext_mgr)

    try:
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.sensors.physics import IMUSensor
    except ImportError:
        from omni.isaac.core import World
        from omni.isaac.core.utils.stage import add_reference_to_stage
        from omni.isaac.sensor import IMUSensor

    assets_root = None if (args.robot_usd and args.world_usd) else _resolve_assets_root()
    world_usd = args.world_usd or f"{assets_root}{DEFAULT_WORLD_USD_REL_PATH}"
    robot_usd = args.robot_usd or f"{assets_root}{spec.usd_rel_path}"

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / spec.imu_rate_hz, rendering_dt=1.0 / stereo.fps)
    add_reference_to_stage(usd_path=world_usd, prim_path="/World/Environment")

    robot_prim = f"/World/Unitree_{spec.robot_type}"
    add_reference_to_stage(usd_path=robot_usd, prim_path=robot_prim)
    stage = omni.usd.get_context().get_stage()

    base_prim = f"{robot_prim}/{spec.base_link_rel_path}"
    if not stage.GetPrimAtPath(base_prim).IsValid():
        base_prim = robot_prim

    left_cam_path, right_cam_path = _create_stereo_cameras(stage, base_prim, spec, stereo)
    imu_sensor = IMUSensor(
        prim_path=f"{base_prim}/tinynav_imu",
        name="tinynav_imu",
        frequency=int(spec.imu_rate_hz),
        translation=np.array([spec.robot_config.camera_x, spec.robot_config.camera_y, spec.camera_mount_z - spec.stand_height]),
    )
    _build_omnigraph_camera_bridge(left_cam_path, right_cam_path, stereo)

    policy_robot = None
    if args.controller == "policy":
        if not spec.policy_supported:
            raise ValueError(f"--controller policy currently supports go2 only; use --controller kinematic for {spec.robot_type!r}.")
        from isaacsim.robot.policy.examples.robots import Go2FlatTerrainPolicy
        policy_robot = Go2FlatTerrainPolicy(
            prim_path=robot_prim,
            name=f"unitree_{spec.robot_type}",
            position=np.array([args.spawn_xyz[0], args.spawn_xyz[1], spec.stand_height]),
        )

    controller_state = UnitreeSimControllerState(spec=spec)
    ros_node = _create_ros2_sensor_and_cmd_node(spec, stereo, controller_state)

    world.reset()
    if policy_robot is not None:
        policy_robot.initialize()

    x, y, z0 = args.spawn_xyz
    yaw = float(args.spawn_yaw)
    robot_xform = UsdGeom.XformCommonAPI(stage.GetPrimAtPath(robot_prim))
    physics_dt = 1.0 / spec.imu_rate_hz
    steps_per_render = max(1, int(round(spec.imu_rate_hz / stereo.fps)))
    step_count = 0

    try:
        while sim_app.is_running():
            sim_time = world.current_time
            ros_node.sim_time_s = sim_time
            rclpy.spin_once(ros_node, timeout_sec=0.0)

            if policy_robot is not None:
                vx, vy, vyaw = controller_state.step_velocity(physics_dt, sim_time)
                policy_robot.forward(physics_dt, np.array([vx, vy, vyaw], dtype=np.float32))
            else:
                x, y, yaw, stand_z = controller_state.integrate_planar_pose(x, y, yaw, physics_dt, sim_time)
                robot_xform.SetTranslate(Gf.Vec3d(x, y, z0 + stand_z))
                robot_xform.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(yaw)), UsdGeom.XformCommonAPI.RotationOrderXYZ)

            render_now = (step_count % steps_per_render) == 0
            world.step(render=render_now)

            imu_frame = imu_sensor.get_current_frame()
            if imu_frame and "lin_acc" in imu_frame and "ang_vel" in imu_frame:
                accel = np.asarray(imu_frame["lin_acc"], dtype=np.float64)
                gyro = np.asarray(imu_frame["ang_vel"], dtype=np.float64)
                if args.imu_frame == "optical":
                    accel, gyro = flu_to_optical_imu(accel, gyro)
                ros_node.publish_imu(world.current_time, accel, gyro)

            if render_now:
                ros_node.publish_camera_info(world.current_time)
            if step_count % int(spec.imu_rate_hz) == 0:
                ros_node.publish_status()
            step_count += 1
    except KeyboardInterrupt:
        pass
    finally:
        ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        sim_app.close()


if __name__ == "__main__":
    main(sys.argv[1:])

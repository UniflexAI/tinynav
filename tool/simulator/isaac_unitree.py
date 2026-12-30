"""Drive an Isaac Sim 6.3 Unitree policy from TinyNav's planning loop.

Use the bundled Python launcher. See docs/isaac_unitree.md. Importing this
module does not start Kit, create a ROS participant or load any policy.
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

COMMAND_TTL = 0.5


def build_corridor(stage, walls):
    from pxr import Gf, UsdGeom, UsdPhysics

    for wall in walls:
        cube = UsdGeom.Cube.Define(stage, "/World/Corridor/" + wall.name)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*wall.center))
        cube.AddScaleOp().Set(Gf.Vec3f(*wall.size))
        cube.CreateDisplayColorAttr([(0.26, 0.43, 0.61)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


class Navigation:
    """Use actual root motion, with a level virtual camera as in the web sim."""

    def __init__(self, node, robot, goal, via=()):
        import numpy as np
        from geometry_msgs.msg import Twist

        from tool.simulator.planning_inputs import PlanningInputs
        from tool.simulator.planning_scene import CAMERA_DEFAULTS, SimObject, l_corridor_objects

        self.inputs = PlanningInputs(node)
        self.robot = robot
        self.walls = [SimObject(**obj) for obj in l_corridor_objects()]
        self.config = {"camera": dict(CAMERA_DEFAULTS)}
        self.route = iter([*via, goal])
        self.goal = next(self.route)
        self.command = np.zeros(3, dtype=np.float32)
        self.last_command = -math.inf
        self.last_drive = -math.inf
        self.commands_received = 0
        self.elapsed = 0.0
        self.last_frame = -math.inf
        self.result = None
        self.idle_speed = 0.0
        self.command_topic = f"/isaac/{robot.name}/cmd_vel"
        node.create_subscription(Twist, self.command_topic, self.receive, 1)

    def receive(self, msg):
        vx, wz = msg.linear.x, msg.angular.z
        if not math.isfinite(vx) or not math.isfinite(wz) or self.result:
            self.command.fill(0)
            return
        vmax, wmax = self.robot.max_linear_vel, self.robot.max_angular_vel
        vx = max(-vmax if self.robot.supports_reverse else 0.0, min(vmax, vx) - self.idle_speed)
        self.command[:] = (vx, 0, max(-wmax, min(wmax, wz)))
        self.last_command = self.elapsed
        if abs(vx) > 1e-5:
            self.last_drive = self.elapsed
        self.commands_received += 1

    def advance(self, dt):
        self.elapsed += dt
        if self.elapsed - self.last_command > COMMAND_TTL or self.result:
            self.command.fill(0)
        return self.command

    def observe(self, position, orientation):
        from builtin_interfaces.msg import Time

        from tool.simulator.planning_scene import make_camera_pose_from_config, render_depth, robot_hits_objects

        x, y, z = map(float, position)
        w, i, j, k = map(float, orientation)  # Isaac articulation reports wxyz
        if not all(map(math.isfinite, (x, y, z, w, i, j, k))) or not math.isclose(
            w * w + i * i + j * j + k * k, 1.0, abs_tol=1e-3
        ):
            raise RuntimeError("Invalid articulation pose")
        if 1 - 2 * (i * i + j * j) < 0.5:
            raise RuntimeError("Robot has fallen")
        if (
            self.robot.name == "h1"
            and self.last_frame == -math.inf
            and not self.commands_received
            and self.elapsed >= 1
        ):
            # H1 starts at the origin facing +X. Estimate creep during the
            # zero-command settling period, before any turn or waypoint.
            self.idle_speed = max(0.0, min(self.robot.max_linear_vel, x / self.elapsed))
        yaw = math.degrees(math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))
        if robot_hits_objects([x, y], yaw, vars(self.robot), self.walls):
            self.result = "footprint touched a wall"
        elif math.dist((x, y), self.goal) < 0.5:  # XY radius used by map_node.poi_reached
            # The H1 policy can drift even at zero requested velocity.
            if self.elapsed - self.last_drive > COMMAND_TTL:
                self.result = "entered goal without a recent drive command"
            else:
                waypoint = next(self.route, None)
                if waypoint is None:
                    self.result = "reached"
                else:
                    self.goal = waypoint
                    self.last_drive = -math.inf
        if self.result:
            self.command.fill(0)

        cam = self.config["camera"]
        self.config["target"] = [*self.goal, cam["mount_height"]]
        pose = make_camera_pose_from_config([x, y], yaw, vars(self.robot), cam)
        depth = render_depth(self.walls, pose, cam)
        sec, ns = divmod(round(self.elapsed * 1e9), 10**9)
        self.inputs.publish(Time(sec=sec, nanosec=ns), self.config, pose, depth, active=self.result is None)
        self.last_frame = self.elapsed


def wait_for_graph(app, node, command_topic, timeout):
    """Let slow ROS processes start before playing the physics timeline."""
    import rclpy

    deadline = time.monotonic() + timeout
    while app.is_running() and rclpy.ok():
        if (
            node.count_publishers("/planning/trajectory_path")
            and node.count_subscribers("/planning/trajectory_path")
            and node.count_publishers(command_topic)
        ):
            return True
        if time.monotonic() >= deadline:
            raise RuntimeError(f"ROS planner or controller missing. Check the ROS domain and {command_topic}")
        app.update()
        time.sleep(0.1)
    return False


def wait_for_planner(app, timeline, node, nav, remaining=4.0):
    """Hold physics during startup but pump Kit and ROS. Retry with a fresh frame."""
    import rclpy

    timeline.pause()
    retry = time.monotonic() + min(4.0, remaining)
    while not nav.commands_received and time.monotonic() < retry:
        if not app.is_running() or not rclpy.ok():
            return
        app.update()
        rclpy.spin_once(node, timeout_sec=0.04)
    timeline.play()


def run(app, args):
    import isaacsim.core.experimental.utils.app as app_utils
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.utils.stage import define_prim, set_stage_units, set_stage_up_axis
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
    from isaacsim.robot.policy.examples import RobotPolicyRunner, get_go2_spec, get_h1_spec
    from isaacsim.storage.native import get_assets_root_path

    app_utils.enable_extension("isaacsim.ros2.bridge")
    app.update()
    import rclpy

    from tinynav.core.robot_specs import ROBOT_CONFIG

    assets = get_assets_root_path()
    if not assets:
        raise RuntimeError("Cannot resolve the Isaac Sim asset root")
    set_stage_up_axis("Z")
    set_stage_units(meters_per_unit=1.0)
    ground = define_prim("/World/Ground", "Xform")
    ground.GetReferences().AddReference(assets + "/Isaac/Environments/Grid/default_environment.usd")
    define_prim("/World/PhysicsScene", "PhysicsScene")
    SimulationManager.set_physics_sim_device("cpu")
    go2 = ROBOT_CONFIG.name == "go2"
    policy = RobotPolicyRunner(
        get_go2_spec() if go2 else get_h1_spec(),
        prim_path="/World/Unitree",
        position=[0, 0, 0.5 if go2 else 1.05],
    )
    policy.spawn()
    SimulationManager.set_physics_dt(policy.physics_dt)
    RenderingManager.set_dt(policy.env_config.timing.render_interval * policy.physics_dt)

    rclpy.init(args=[])
    node = rclpy.create_node("isaac_unitree_planning")
    nav = Navigation(node, ROBOT_CONFIG, args.goal, args.via)
    build_corridor(omni.usd.get_context().get_stage(), nav.walls)
    timeline = omni.timeline.get_timeline_interface()
    initialized = False
    failure = None

    def physics_step(dt, context):
        nonlocal initialized, failure
        if failure is not None:
            return
        try:
            if not initialized:
                policy.restart_from_default_state(nav.command)
                initialized = True
            else:
                policy.step(dt, nav.advance(dt))
        except Exception as exc:
            # Never unwind across a native PhysX callback.
            failure = exc

    handle = SimulationManager.register_callback(physics_step, IsaacEvents.POST_PHYSICS_STEP)
    try:
        print(f"Waiting for the planner and {nav.command_topic}", flush=True)
        if not wait_for_graph(app, node, nav.command_topic, args.startup_timeout):
            return 1
        timeline.play()
        start = time.monotonic()
        waiting_since = None
        report_at = 1.0
        while app.is_running() and rclpy.ok():
            app.update()
            if failure is not None:
                raise failure
            if not initialized:
                if time.monotonic() - start > 60:
                    raise RuntimeError("No physics steps received")
                continue
            if not SimulationManager.is_simulating():
                break
            rclpy.spin_once(node, timeout_sec=0.0)
            # While waiting for the first plan, advance just one Kit update
            # per retry. The planner requires a fresh, increasing stamp.
            frame_period = 0.12 if nav.commands_received else policy.physics_dt
            if nav.elapsed >= 1.0 and nav.elapsed - nav.last_frame >= frame_period - 1e-8:
                p, q = policy.articulation.get_world_poses()
                position = p.numpy().reshape(3)
                nav.observe(position, q.numpy().reshape(4))
                done = nav.result is not None or nav.elapsed >= args.timeout
                if nav.elapsed >= report_at or done:
                    status = nav.result or ("timeout" if done else "running")
                    print(
                        f"{ROBOT_CONFIG.name} {status} t={nav.elapsed:.2f}s "
                        f"xy={position[:2]} goal_distance={math.dist(position[:2], nav.goal):.3f}m "
                        f"commands={nav.commands_received}",
                        flush=True,
                    )
                    report_at = nav.elapsed + 5
                if done:
                    return 0 if nav.result == "reached" else 1
                if not nav.commands_received:
                    if waiting_since is None:
                        waiting_since = time.monotonic()
                        print(
                            f"Waiting for the first controller command (idle speed {nav.idle_speed:.3f} m/s)",
                            flush=True,
                        )
                    remaining = args.startup_timeout - (time.monotonic() - waiting_since)
                    if remaining <= 0:
                        raise RuntimeError(f"No controller command received in {args.startup_timeout:g} s")
                    wait_for_planner(app, timeline, node, nav, remaining)
                    # Do not catch up all the wall time spent compiling the planner.
                    start = time.monotonic() - nav.elapsed
            # Give external ROS processes wall time even on a fast GPU.
            time.sleep(max(0.0, nav.elapsed - (time.monotonic() - start)))
        return 1
    finally:
        timeline.stop()
        SimulationManager.deregister_callback(handle)
        policy.close()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", type=float, nargs=2, default=[2.0, 0.0], metavar=("X", "Y"))
    parser.add_argument(
        "--via",
        type=float,
        nargs=2,
        action="append",
        default=[],
        metavar=("X", "Y"),
        help="intermediate world XY, repeat in travel order",
    )
    parser.add_argument("--timeout", type=float, default=90.0, help="simulation seconds")
    parser.add_argument(
        "--startup-timeout", type=float, default=300.0, help="wall seconds each for discovery and first plan"
    )
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    coords = [v for pt in [*args.via, args.goal] for v in pt]
    if not all(map(math.isfinite, [*coords, args.timeout])) or args.timeout <= 1:
        parser.error("Use finite goal coordinates and a timeout greater than one second")
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error("Use a finite positive startup timeout")
    if os.getenv("ROBOT_TYPE", "go2") not in ("go2", "h1"):
        parser.error("Set ROBOT_TYPE to go2 or h1")
    if not os.getenv("ROS_DOMAIN_ID", "").isdigit() or int(os.environ["ROS_DOMAIN_ID"]) == 0:
        parser.error("Select a dedicated nonzero ROS_DOMAIN_ID for simulation")

    # SimulationApp forwards unconsumed sys.argv entries to Kit.
    del sys.argv[1:]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from isaacsim import SimulationApp

    config = {
        "headless": args.headless,
        "extra_args": ["--/exts/isaacsim.core.simulation_manager/default_engine=physx"],
    }
    if args.headless:
        config.update(renderer="MinimalRendering", minimal_shading_mode=4, disable_viewport_updates=True)
    app = SimulationApp(config)
    try:
        result = run(app, args)
    except RuntimeError as exc:
        print(f"Simulation stopped: {exc}", file=sys.stderr, flush=True)
        result = 1
    # Kit's fast shutdown can terminate Python inside close().
    app.close(exit_code=result)
    return result


if __name__ == "__main__":
    sys.exit(main())

"""Run with Isaac Sim 6.3 Python from the repository root. See docs/isaac_go2.md."""

import argparse
import math
import os
import sys
import time


def run(app, args):
    # Import Kit extensions and the ROS Python runtime only after SimulationApp starts.
    import isaacsim.core.experimental.utils.app as kit
    import isaacsim.core.experimental.utils.stage as stages
    import isaacsim.core.experimental.utils.transform as transforms
    import numpy as np
    import omni.replicator.core as rep
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager as physics

    for name in ("isaacsim.robot.policy.examples", "isaacsim.sensors.experimental.rtx", "isaacsim.ros2.bridge"):
        if not kit.is_extension_enabled(name) and not kit.enable_extension(name):
            raise RuntimeError(f"Missing Isaac Sim extension: {name}")
    app.update()

    import rclpy
    from isaacsim.robot.policy.examples.bundled.go2 import get_go2_spec
    from isaacsim.robot.policy.examples.bundled.h1 import get_h1_spec
    from isaacsim.robot.policy.examples.runtime import RobotPolicyRunner
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    from tool.simulator.isaac_go2_bridge import FRAME_STEPS, HEIGHT, STEP_NS, WIDTH, IsaacBridge, policy_input
    from tool.simulator.isaac_go2_scene import Rig, aisle

    stages.create_new_stage()
    stage = stages.get_current_stage()
    aisle(stage)
    stages.define_prim("/World/PhysicsScene", "PhysicsScene")
    physics.set_physics_sim_device("cpu")
    dt = STEP_NS * 1e-9
    physics.set_physics_dt(dt)
    h1 = args.robot == "isaac_h1"
    name = "H1" if h1 else "Go2"
    spec = get_h1_spec() if h1 else get_go2_spec()
    runner = RobotPolicyRunner(spec, prim_path=f"/World/{name}", position=[0., 0., 1.05 if h1 else .47])
    bridge = None
    cameras = []
    rclpy.init(args=[])
    try:
        bridge = IsaacBridge(args.robot, goal=args.goal)
        runner.spawn()
        rig = Rig(stage)
        for path in rig.paths:
            lens = RtxCamera(path, reset_xform_op_properties=False)
            cameras.append(CameraSensor(lens, resolution=(HEIGHT, WIDTH), annotators=["rgb"]))
        while stages.is_stage_loading():
            if not app.is_running():
                raise RuntimeError("Simulator closed during stage loading")
            app.update()
        physics.enable_fabric(True)
        kit.play()
        app.update()
        if not np.isclose(physics.get_physics_dt(), dt):
            raise RuntimeError(f"{name} expects a 5 ms physics step")
        rest = policy_input(np.zeros(3, dtype=np.float32), args.robot)
        runner.restart_from_default_state(rest)

        def pose():
            xyz, quat = runner.articulation.get_world_poses()
            rot = transforms.quaternion_to_rotation_matrix(quat.numpy()[0]).numpy()
            return xyz.numpy()[0].astype(float), np.asarray(rot).reshape(3, 3)

        # TinyNav uses its first ten accelerometer samples to estimate gravity.
        # Let the robot land and settle before emitting any sensor timestamps.
        # H1 keeps stepping. Start near a low lateral acceleration phase.
        settle = 3.4 if h1 else 2.
        for _ in range(round(settle / dt)):
            physics.step(update_fabric=True)
            runner.step(dt, rest)
        start, _ = pose()
        paired = frames = 0
        min_up = min_z = float("inf")
        reference = None
        changed = [False, False]
        next_step = time.monotonic()
        while app.is_running() and rclpy.ok() and (not args.frames or frames < args.frames):
            if not kit.is_playing():
                RenderingManager.render()
                continue
            for _ in range(FRAME_STEPS):
                if not args.unpaced:
                    # Do not replay a long backlog at full speed after a rendering stall.
                    now = time.monotonic()
                    next_step = max(now - .05, next_step + dt)
                    time.sleep(max(0., next_step - now))
                physics.step(update_fabric=True)
                position, rotation = pose()
                if args.smoke:
                    min_up = min(min_up, rotation[2, 2])
                    min_z = min(min_z, position[2])
                    if not (rotation[2, 2] > .9 and position[2] > (.65 if h1 else .11)):
                        raise RuntimeError(f"Lost upright posture at tick {bridge.tick}")
                bridge.step(position, rotation)
                rclpy.spin_once(bridge, timeout_sec=0.)
                command = bridge.command()
                if args.smoke:
                    # Direct simulation input only. Never publish a velocity command.
                    command[:] = (.4 if 20 <= frames < 70 else 0., 0., 0.)
                runner.step(dt, policy_input(command, args.robot))
            if args.smoke and frames == 19:
                # End of the zero-command phase, before the first forward input.
                drift = np.linalg.norm(position[:2] - start[:2])
                if not (position[2] > (.75 if h1 else .2) and drift < (.12 if h1 else .5)):
                    raise RuntimeError(f"Unexpected standing pose: z={position[2]:.3f}, drift={drift:.3f}")
                standing = position.copy()
            if args.smoke and frames == 79:
                braking = position.copy()
            rig.move(position, rotation)
            # Drain pending frames before reading RGB. Advancing the timeline here
            # would introduce physics ticks missing from the IMU stream.
            rep.orchestrator.step(delta_time=0., pause_timeline=False, wait_for_render=True)
            frames += 1
            rgb = [sensor.get_data("rgb")[0] for sensor in cameras]
            if all(x is not None for x in rgb):
                pixels = [x.numpy() for x in rgb]
                images = bridge.stereo(*pixels)
                paired += 1
                if args.smoke and frames >= 20:
                    # Check the mono8 data seen by TinyNav. An opaque alpha channel can
                    # make an all-black RGBA render look nonuniform.
                    if any(np.ptp(np.frombuffer(data, np.uint8)) == 0 for data in images):
                        raise RuntimeError("Uniform camera image after warm-up")
                    if images[0] == images[1]:
                        raise RuntimeError("Left and right images are identical")
                    if reference is None:
                        reference = images
                    for i in range(2):
                        changed[i] |= images[i] != reference[i]
            elif frames >= 20:
                raise RuntimeError("Missing stereo output after warm-up")
            if frames % 20 == 0:
                print(f"{name} t={bridge.tick * dt:.2f}s  pairs={paired}  base={position.round(3)} upright={rotation[2, 2]:.4f}", flush=True)
        if args.frames and frames != args.frames:
            raise RuntimeError("Simulator closed before the requested frame count")
        if args.smoke:
            if paired < frames - 19:
                raise RuntimeError("Smoke test stopped before receiving enough camera pairs")
            if not all(changed):
                raise RuntimeError("Frozen camera during the motion check")
            dx = position[0] - standing[0]
            if not .45 < dx < 2.:
                raise RuntimeError(f"Unexpected forward displacement: {dx:.3f} m")
            tail = np.linalg.norm(position[:2] - braking[:2])
            if h1 and not tail < .12:
                raise RuntimeError(f"H1 still moving after stop: {tail:.3f} m in the last second")
            print(f"{name} smoke passed: {paired} pairs, dx={dx:.3f} m, tail={tail:.3f} m, min_z={min_z:.3f} m, min_up={min_up:.4f}")
    finally:
        if bridge is not None:
            bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        runner.close()
        kit.stop()
        cameras.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N render steps (default: run until closed)")
    parser.add_argument("--unpaced", action="store_true", help="Run as fast as possible instead of limiting to 1x")
    parser.add_argument("--smoke", action="store_true", help="Isolated 5 s motion and stereo check")
    parser.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"),
                        help="Send one goal in TinyNav world coordinates and clear it on approach")
    args, _ = parser.parse_known_args()
    if args.goal is not None and (args.smoke or not all(map(math.isfinite, args.goal))):
        parser.error("--goal needs finite coordinates and cannot be combined with --smoke")
    args.robot = os.environ.get("ROBOT_TYPE", "go2").strip().lower()
    if args.robot not in ("go2", "isaac_h1"):
        parser.error("Set ROBOT_TYPE to go2 or isaac_h1 in both environments")
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    os.environ.setdefault("ROS_DOMAIN_ID", "47")
    os.environ.setdefault("ROS_DISTRO", "jazzy")
    if args.smoke:
        args.frames = 100
        os.environ.pop("ROS_LOCALHOST_ONLY", None)
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "OFF"
    elif "ROS_LOCALHOST_ONLY" not in os.environ:
        os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")

    from isaacsim import SimulationApp

    # Wait for the current pose to render before stamping its stereo pair.
    kit_file = os.path.join(os.environ["EXP_PATH"], "isaacsim.exp.base.zero_delay.kit")
    app = SimulationApp({"headless": args.headless, "anti_aliasing": 0}, experience=kit_file)
    try:
        run(app, args)
    finally:
        # The fast Kit shutdown terminates Python, including on a failed smoke test.
        if sys.exc_info()[0] is not None:
            import traceback
            traceback.print_exc()
            app.close(exit_code=1)
        else:
            app.close()


if __name__ == "__main__":
    main()

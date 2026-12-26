"""Run with Isaac Sim 6.3 Python from the repository root. See docs/isaac_go2.md."""

import argparse
import os
import time


def run(app, args):
    # Import Kit extensions and the ROS Python runtime only after SimulationApp starts.
    import isaacsim.core.experimental.utils.app as kit
    import isaacsim.core.experimental.utils.stage as stages
    import isaacsim.core.experimental.utils.transform as transforms
    import numpy as np
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager as physics

    for name in ("isaacsim.robot.policy.examples", "isaacsim.sensors.experimental.rtx", "isaacsim.ros2.bridge"):
        if not kit.is_extension_enabled(name) and not kit.enable_extension(name):
            raise RuntimeError(f"Missing Isaac Sim extension: {name}")
    app.update()

    import rclpy
    from isaacsim.robot.policy.examples.bundled.go2 import get_go2_spec
    from isaacsim.robot.policy.examples.runtime import RobotPolicyRunner
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
    from tool.simulator.isaac_go2_bridge import FRAME_STEPS, HEIGHT, STEP_NS, WIDTH, Go2Bridge
    from tool.simulator.isaac_go2_scene import Rig, aisle

    stages.create_new_stage()
    stage = stages.get_current_stage()
    aisle(stage)
    physics.set_physics_sim_device("cpu")
    dt = STEP_NS * 1e-9
    physics.set_physics_dt(dt)
    runner = RobotPolicyRunner(get_go2_spec(), prim_path="/World/Go2", position=[0., 0., .47])
    bridge = None
    cameras = []
    rclpy.init(args=[])
    try:
        bridge = Go2Bridge()
        runner.spawn()
        rig = Rig(stage)
        for path in rig.paths:
            lens = RtxCamera(path, reset_xform_op_properties=False)
            cameras.append(CameraSensor(lens, resolution=(HEIGHT, WIDTH), annotators=["rgb"]))
        while stages.is_stage_loading():
            if not app.is_running():
                raise RuntimeError("Simulator closed during stage loading")
            app.update()
        kit.play()
        app.update()
        if not np.isclose(physics.get_physics_dt(), dt):
            raise RuntimeError("Go2 expects a 5 ms physics step")
        runner.restart_from_default_state(np.zeros(3, dtype=np.float32))

        def pose():
            xyz, quat = runner.articulation.get_world_poses()
            rot = transforms.quaternion_to_rotation_matrix(quat.numpy()[0]).numpy()
            return xyz.numpy()[0].astype(float), np.asarray(rot).reshape(3, 3)

        start, _ = pose()
        paired = frames = 0
        reference = None
        changed = [False, False]
        next_step = time.monotonic()
        while app.is_running() and rclpy.ok() and (not args.frames or frames < args.frames):
            if not kit.is_playing():
                RenderingManager.render()
                continue
            for j in range(FRAME_STEPS):
                if not args.unpaced:
                    # Do not replay a long backlog at full speed after a rendering stall.
                    now = time.monotonic()
                    next_step = max(now - .05, next_step + dt)
                    time.sleep(max(0., next_step - now))
                physics.step(update_fabric=j == FRAME_STEPS - 1)
                position, rotation = pose()
                bridge.step(position, rotation)
                rclpy.spin_once(bridge, timeout_sec=0.)
                command = bridge.command()
                if args.smoke:
                    # Direct simulation input only. Never publish a velocity command.
                    command[:] = (.4 if 20 <= frames < 70 else 0., 0., 0.)
                runner.step(dt, command)
            rig.move(position, rotation)
            RenderingManager.render()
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
                print(f"Go2 t={bridge.tick * dt:.2f}s  pairs={paired}  base={position.round(3)}", flush=True)
        if args.frames and frames != args.frames:
            raise RuntimeError("Simulator closed before the requested frame count")
        if args.smoke:
            if paired < frames - 19:
                raise RuntimeError("Smoke test stopped before receiving enough camera pairs")
            if not all(changed):
                raise RuntimeError("Frozen camera during the motion check")
            if position[0] - start[0] < .2 or position[2] < .2:
                raise RuntimeError("Expected upright Go2 and forward travel of at least 0.2 m")
            print(f"Go2 smoke passed: {paired} image pairs, dx={position[0] - start[0]:.3f} m")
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
    args, _ = parser.parse_known_args()
    if args.frames < 0:
        parser.error("--frames must be nonnegative")
    os.environ.setdefault("ROS_DOMAIN_ID", "47")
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
        app.close()


if __name__ == "__main__":
    main()

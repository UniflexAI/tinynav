"""Kinematic checks for vehicle_blue. No ROS, camera or drive required."""

from dataclasses import asdict
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from tinynav.core.robot_specs import GO2_CONFIG, VEHICLE_BLUE_CONFIG
from tinynav.platforms.axle_mpc import HALF_TRACK, axle_command
from tool.simulator.planning_scene import make_camera_pose_from_config


def command(poses):
    return axle_command(poses, 0.1, 10, 1., 0.75)


def lattice(v, w):
    # The first published pose is AFTER one step. Work relative to that pose.
    heading = w * np.arange(31) * 0.1
    poses = np.tile(np.eye(4), (31, 1, 1))
    poses[:, :3, :3] = Rotation.from_euler('z', heading[:, None]).as_matrix()
    poses[1:, :2, 3] = np.cumsum(v * 0.1 * poses[1:, :2, 0], axis=0)
    return poses[::10]


def test_axle_matches_scene_and_camera():
    sdf = Path(__file__).resolve().parents[1] / 'tool/simulator/robot_scene.sdf'
    model = ET.parse(sdf).find(".//model[@name='vehicle_blue']")

    def xy(link):
        pose = model.find(f"link[@name='{link}']/pose")
        assert pose.get('relative_to') == 'chassis'
        return np.fromstring(pose.text, sep=' ')[:2]

    config = VEHICLE_BLUE_CONFIG
    np.testing.assert_allclose(xy("infra1_link"), [config.camera_x, config.camera_y])
    axle = (xy("left_wheel") + xy("right_wheel")) / 2
    np.testing.assert_allclose(axle, [config.control_x, config.control_y])
    assert float(model.findtext('plugin/wheel_separation')) == 2 * HALF_TRACK
    body = model.findtext("link[@name='chassis']/collision/geometry/box/size")
    half_length = float(body.split()[0]) / 2
    tire = model.findtext("link[@name='left_wheel']/collision/geometry/cylinder/length")
    np.testing.assert_allclose(config.footprint_from_control(), [
        half_length - axle[0], half_length + axle[0], HALF_TRACK + float(tire) / 2,
    ])
    for yaw in (0., 90., 179., -135.):
        camera = make_camera_pose_from_config([4., 5.], yaw, asdict(config), {})
        center = camera[:3, 3] - camera[:3, :3] @ config.cam_offset_3d
        np.testing.assert_allclose(center[:2], [4., 5.], atol=1e-8)
    np.testing.assert_allclose(GO2_CONFIG.cam_offset_3d, [0., 0., 0.2])


def test_pivot_keeps_the_planned_origin_on_the_axle():
    estimates = []
    for yaw in (0., np.degrees(0.75)):
        camera = make_camera_pose_from_config([0., 0.], yaw, asdict(VEHICLE_BLUE_CONFIG), {})
        estimates.append([
            camera[:3, 3] - camera[:3, :3] @ config.cam_offset_3d
            for config in (GO2_CONFIG, VEHICLE_BLUE_CONFIG)
        ])
    old, corrected = np.linalg.norm(np.subtract(*estimates), axis=1)
    assert old > 0.95 and corrected < 1e-7


def test_straight_pivot_reverse_and_limits():
    for v, w in [(0., 0.), (0., -0.5), (-0.3, 0.), (1., 0.)]:
        np.testing.assert_allclose(command(lattice(v, w)), [v, w], atol=1e-9)
    v, w = command(lattice(2., 0.95))
    assert 0 <= v <= 1 and 0 < w <= 0.75


def test_missing_and_nonfinite_inputs_stop():
    poses = lattice(1., 0.4)
    assert command(poses[:1]) == (0., 0.)
    poses[3, 2, 3] = np.nan
    assert command(poses) == (0., 0.)


def test_world_frame_and_turn_symmetry():
    poses = lattice(0.8, 0.5)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler('z', 3.1).as_matrix()
    transform[:3, 3] = [4., -30., 2.]
    v, w = command(poses)
    np.testing.assert_allclose(command(transform @ poses), [v, w])
    np.testing.assert_allclose(command(lattice(0.8, -0.5)), [v, -w])
    assert 0 < w <= 0.75 and 0 < v <= 1


def test_preview_changes_command_with_the_same_first_interval():
    poses = lattice(.8, .4)
    first = command(poses)
    poses[2:, 0, 3] *= .9
    assert command(poses)[0] < first[0]


def wheel_error(poses, v, w):
    # Independent continuous differential-drive solution, sampled at 1, 2, 3 s.
    t = np.arange(1, 4)
    yaw = w * t
    axis = v / w * np.column_stack((np.sin(yaw), 1. - np.cos(yaw)))
    left = np.column_stack((-np.sin(yaw), np.cos(yaw)))
    errors = []
    for y in (-HALF_TRACK, HALF_TRACK):
        target = poses[1:, :2, 3] + y * poses[1:, :2, 1]
        errors.extend(np.linalg.norm(axis + y * left - target, axis=1))
    return np.square(errors)


def test_wheel_tracking_on_all_84_forward_turns():
    errors = []
    for v in np.linspace(0., 1., 7)[1:]:
        for w in np.linspace(-0.75, 0.75, 15):
            if abs(w) < 1e-8:
                continue
            poses = lattice(v, w)
            legacy = poses[1, 0, 3], w
            mpc = command(poses)
            assert 0 <= mpc[0] <= 1 and 0 < mpc[1] * np.sign(w) <= 0.75
            errors.append([wheel_error(poses, *cmd) for cmd in (legacy, (v, w), mpc)])
    assert len(errors) == 84
    legacy, nominal, mpc = np.sqrt(np.mean(errors, axis=(0, 2)))
    print(f'wheel RMSE (m): legacy {legacy:.5f}, nominal {nominal:.5f}, MPC {mpc:.5f}')
    assert mpc < nominal < legacy

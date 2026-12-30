import math
import numpy as np

from tinynav.core.robot_specs import (
    B2_CONFIG,
    B2W_CONFIG,
    G1_CONFIG,
    GO2_CONFIG,
    GO2W_CONFIG,
)
from tool.simulator.isaac_sim_unitree_config import (
    R_FLU_TO_OPTICAL,
    ROS2_TOPICS,
    StereoCameraConfig,
    UNITREE_ISAAC_SPECS,
    UnitreeSimControllerState,
    flu_to_optical_imu,
    get_unitree_isaac_spec,
)


def test_all_unitree_models_match_robot_specs():
    expected = {
        "go2": GO2_CONFIG,
        "go2w": GO2W_CONFIG,
        "b2": B2_CONFIG,
        "b2w": B2W_CONFIG,
        "g1": G1_CONFIG,
    }
    assert set(UNITREE_ISAAC_SPECS.keys()) == set(expected.keys())
    for name, cfg in expected.items():
        spec = get_unitree_isaac_spec(name)
        assert spec.robot_config is cfg
        assert spec.camera_mount_z > 0.0
        assert spec.stand_height > spec.sit_height > 0.0
        assert spec.usd_rel_path.endswith(".usd")


def test_unsupported_robot_type_fails_fast():
    try:
        get_unitree_isaac_spec("spot")
    except ValueError as err:
        assert "spot" in str(err)
    else:
        raise AssertionError("Expected ValueError for unsupported robot type")


def test_stereo_camera_info_baseline_matches_perception_node_formula():
    stereo = StereoCameraConfig()
    k_l, r_l, p_l, d_l = stereo.camera_info_arrays(is_right=False)
    k_r, r_r, p_r, d_r = stereo.camera_info_arrays(is_right=True)

    assert k_l == k_r
    assert p_l[3] == 0.0
    assert d_l == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert d_r == [0.0, 0.0, 0.0, 0.0, 0.0]
    assert r_l == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    assert r_r == r_l

    # PerceptionNode computes baseline = -msg.p[3] / msg.k[0] from infra2/camera_info.
    recovered_baseline = -p_r[3] / k_r[0]
    assert abs(recovered_baseline - stereo.baseline_m) < 1e-9

    # USD lens focal length must satisfy fx = f_mm * width / horizontal_aperture_mm.
    recovered_fx = stereo.focal_length_mm * stereo.width / stereo.horizontal_aperture_mm
    assert abs(recovered_fx - stereo.fx) < 1e-9

    left_xyz, right_xyz = stereo.stereo_offsets_flu(0.2, 0.0, 0.38)
    assert abs((left_xyz[1] - right_xyz[1]) - stereo.baseline_m) < 1e-9


def test_flu_to_optical_imu_transform_is_proper_rotation():
    assert abs(np.linalg.det(R_FLU_TO_OPTICAL) - 1.0) < 1e-12
    assert np.allclose(R_FLU_TO_OPTICAL.T @ R_FLU_TO_OPTICAL, np.eye(3), atol=1e-12)

    # At rest in FLU (+z up), gravity reaction is [0, 0, +9.81] -> optical [0, -9.81, 0].
    accel_opt, gyro_opt = flu_to_optical_imu([0.0, 0.0, 9.81], [0.1, 0.2, 0.3])
    assert np.allclose(accel_opt, [0.0, -9.81, 0.0], atol=1e-9)
    assert np.allclose(gyro_opt, [-0.2, -0.3, 0.1], atol=1e-9)


def test_controller_clamping_watchdog_and_stance_gating():
    spec = get_unitree_isaac_spec("go2")
    ctrl = UnitreeSimControllerState(spec=spec, cmd_timeout_s=0.5, max_linear_acc=10.0, max_angular_acc=10.0)

    # Excessive command must clamp to GO2_CONFIG bounds.
    ctrl.set_cmd_vel(5.0, -5.0, 3.0, now_s=1.0)
    vx, vy, vyaw = ctrl.step_velocity(dt=0.5, now_s=1.1)
    assert abs(vx - GO2_CONFIG.max_linear_vel) < 1e-9
    assert abs(vy + GO2_CONFIG.max_linear_vel * 0.5) < 1e-9
    assert abs(vyaw - GO2_CONFIG.max_angular_vel) < 1e-9

    # Watchdog must stop the robot once cmd_vel goes stale (> 0.5 s).
    vx, vy, vyaw = ctrl.step_velocity(dt=1.0, now_s=2.0)
    assert vx == 0.0 and vy == 0.0 and vyaw == 0.0

    # Sitting stance must zero velocity even with a fresh /cmd_vel.
    assert ctrl.handle_service_command("play sit") == "sitting"
    assert abs(ctrl.target_height - spec.sit_height) < 1e-9
    ctrl.set_cmd_vel(0.8, 0.0, 0.4, now_s=2.1)
    vx, vy, vyaw = ctrl.step_velocity(dt=0.5, now_s=2.2)
    assert vx == 0.0 and vy == 0.0 and vyaw == 0.0

    # Standing restores locomotion and planar integration advances pose cleanly.
    assert ctrl.handle_service_command("play stand") == "standup"
    ctrl.set_cmd_vel(1.0, 0.0, 0.0, now_s=2.3)
    x, y, yaw, z = ctrl.integrate_planar_pose(0.0, 0.0, math.pi / 2.0, dt=0.5, now_s=2.4)
    assert abs(x) < 1e-9
    assert abs(y - 0.5) < 1e-9
    assert abs(yaw - math.pi / 2.0) < 1e-9
    assert abs(z - spec.stand_height) < 1e-9


def test_canonical_tinynav_topics_preserved():
    assert ROS2_TOPICS["infra1_image"] == "/camera/camera/infra1/image_rect_raw"
    assert ROS2_TOPICS["infra2_image"] == "/camera/camera/infra2/image_rect_raw"
    assert ROS2_TOPICS["infra2_info"] == "/camera/camera/infra2/camera_info"
    assert ROS2_TOPICS["imu"] == "/camera/camera/imu"
    assert ROS2_TOPICS["cmd_vel"] == "/cmd_vel"
    assert ROS2_TOPICS["robot_status"] == "/robot_status"
    assert ROS2_TOPICS["battery"] == "/battery"


if __name__ == "__main__":
    test_all_unitree_models_match_robot_specs()
    test_unsupported_robot_type_fails_fast()
    test_stereo_camera_info_baseline_matches_perception_node_formula()
    test_flu_to_optical_imu_transform_is_proper_rotation()
    test_controller_clamping_watchdog_and_stance_gating()
    test_canonical_tinynav_topics_preserved()
    print("ok")

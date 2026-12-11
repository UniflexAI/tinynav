
import numpy as np
import time
import types
import sys
import os
from numba import njit
from scipy.ndimage import distance_transform_edt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tinynav', 'core'))
from planning_node import (
    run_raycasting_loopy,
    generate_trajectory_library_3d,
    goal_heading_error,
    score_trajectories_by_ESDF,
    PlanningNode,
)
from tinynav.core.math_utils import matrix_to_quat, obstacle_esdf
from tinynav.tinynav_cpp_bind import run_raycasting_cpp

@njit
def run_raycasting(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution):
    occupancy_grid = np.zeros(grid_shape)
    depth_height, depth_width = depth_image.shape
    for v in range(0, depth_height, step):
        for u in range(0, depth_width, step):
            d = depth_image[v, u]
            if d <= 0:
                continue
            x = (u - cx) * d / fx
            y = (v - cy) * d / fy
            z = d
            point_cam = np.array([x, y, z, 1.0])
            point_world = T_cam_to_world @ point_cam
            camera_origin = T_cam_to_world[:3, 3]
            start_voxel = np.floor((camera_origin - origin) / resolution).astype(np.int32)
            end_voxel = np.floor((point_world[:3] - origin) / resolution).astype(np.int32)
            diff = end_voxel - start_voxel
            steps = np.max(np.abs(diff))
            if steps == 0:
                continue
            for i in range(steps + 1):
                t = i / steps
                interp = np.round(start_voxel + t * diff).astype(np.int32)
                if np.any(interp < 0) or np.any(interp >= np.array(grid_shape)):
                    continue
                x, y, z = interp[0], interp[1], interp[2]
                occupancy_grid[x, y, z] -= 0.05
            if np.all(end_voxel >= 0) and np.all(end_voxel < np.array(grid_shape)):
                x, y, z = end_voxel[0], end_voxel[1], end_voxel[2]
                occupancy_grid[x, y, z] += 0.2
    #clip the occupancy grid to [-5, 10]
    occupancy_grid = np.clip(occupancy_grid, -0.1, 0.1)
    return occupancy_grid

def print_diffs(arr1, arr2, name1, name2):
    """Helper function to print differences between two arrays."""
    print(f"\nERROR: Outputs of {name1} and {name2} implementations do not match.")
    diff = np.abs(arr1 - arr2)
    
    num_diffs_to_show = 5
    num_diffs = np.count_nonzero(diff > 1e-6) # Count non-trivial differences
    if num_diffs < num_diffs_to_show:
        num_diffs_to_show = num_diffs

    if num_diffs_to_show == 0:
        print("No significant non-zero differences found, but np.allclose failed. This might be a tolerance issue or very small floating point discrepancies.")
        return

    flat_diff_indices = np.argsort(diff.flatten())[-num_diffs_to_show:][::-1]
    
    print(f"\n--- Top {num_diffs_to_show} Largest Differences ---")
    for flat_idx in flat_diff_indices:
        idx = np.unravel_index(flat_idx, diff.shape)
        print(f"Index: {idx}")
        print(f"  {name1} value: {arr1[idx]:.8f}")
        print(f"  {name2} value:    {arr2[idx]:.8f}")
        print(f"  Difference:   {diff[idx]:.8f}")
        print("-" * 20)

def test_run_raycasting_comparison():
    # Test parameters
    grid_shape = (100, 20, 100)
    resolution = 0.1
    origin = np.array(grid_shape) * resolution / -2.
    step = 10
    fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
    T_cam_to_world = np.eye(4)
    
    # Create a sample depth image
    depth_height, depth_width = 480, 640
    depth_image = 4.0 * np.ones((depth_height, depth_width), dtype=np.float32)

    # --- Python (Numba, Vectorized) version ---
    print("--- Benchmarking Python (Numba, Vectorized) ---")
    print("Warming up Numba JIT...")
    run_raycasting(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
    print("Warmup complete.")

    num_runs = 10
    py_timings = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        py_occupancy_grid = run_raycasting(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
        end_time = time.perf_counter()
        py_timings.append(end_time - start_time)

    avg_py_time_ms = (sum(py_timings) / num_runs) * 1000
    print(f"Avg execution time: {avg_py_time_ms:.2f} ms")
    print(f"Result sum: {np.sum(py_occupancy_grid)}")

    # --- Python (Numba, Loopy) version ---
    print("\n--- Benchmarking Python (Numba, Loopy) ---")
    print("Warming up Numba JIT...")
    run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
    print("Warmup complete.")

    loopy_timings = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        loopy_occupancy_grid = run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution)
        end_time = time.perf_counter()
        loopy_timings.append(end_time - start_time)
    avg_loopy_time_ms = (sum(loopy_timings) / num_runs) * 1000
    print(f"Avg execution time: {avg_loopy_time_ms:.2f} ms")
    print(f"Result sum: {np.sum(loopy_occupancy_grid)}")

    # --- C++ (pybind11) version ---
    print("\n--- Benchmarking C++ (pybind11) ---")
    cpp_timings = []
    for _ in range(num_runs):
        start_time = time.perf_counter()
        cpp_occupancy_grid_flat = run_raycasting_cpp(depth_image, T_cam_to_world, list(grid_shape), fx, fy, cx, cy, origin, step, resolution)
        end_time = time.perf_counter()
        cpp_timings.append(end_time - start_time)
    cpp_occupancy_grid = cpp_occupancy_grid_flat.reshape(grid_shape)
    avg_cpp_time_ms = (sum(cpp_timings) / num_runs) * 1000
    print(f"Avg execution time: {avg_cpp_time_ms:.2f} ms")
    print(f"Result sum: {np.sum(cpp_occupancy_grid)}")

    # --- Verification ---
    print("\n--- Verifying Results ---")
    vectorized_vs_loopy = np.allclose(py_occupancy_grid, loopy_occupancy_grid, atol=1e-5)
    vectorized_vs_cpp = np.allclose(py_occupancy_grid, cpp_occupancy_grid, atol=1e-5)

    if vectorized_vs_loopy and vectorized_vs_cpp:
        print("Success! All implementations produce consistent results.")
    else:
        if not vectorized_vs_loopy:
            print_diffs(py_occupancy_grid, loopy_occupancy_grid, "Vectorized", "Loopy")
        if not vectorized_vs_cpp:
            print_diffs(py_occupancy_grid, cpp_occupancy_grid, "Vectorized", "C++")
        assert False, "Implementations do not match."

# body +Z (forward) along world +X, body +Y (down) along world -Z: the camera convention
_FACING_X = np.array([[0.0, 0.0, 1.0],
                      [-1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0]])

# mirrors the regular-trajectory term of PlanningNode.cost_function (planning_node.py); keep
# the weights and heading fade distance (2.0) in sync by hand
_ESDF_WEIGHT = 2000.0
_DIST_WEIGHT = 1000.0
_HEADING_WEIGHT = 100.0
_HEADING_FADE_DIST = 2.0

def _trajectory_cost(traj, param, score, target_end, last_param, heading_weight=_HEADING_WEIGHT):
    dist = np.linalg.norm(np.asarray(traj[-1, :3]) - target_end)
    heading = goal_heading_error(traj[-1], target_end) * min(1.0, dist / _HEADING_FADE_DIST)
    return (
        score * _ESDF_WEIGHT
        + _DIST_WEIGHT * dist
        + heading_weight * heading
        + 10 * abs(last_param[0] - param[0])
        + 10 * abs(last_param[1] - param[1])
    )

def _pick(target, heading_weight=_HEADING_WEIGHT):
    """Lowest-cost (vx, omega) from the planner's own cost terms, with a clear ESDF
    (score=0), no reverse gating and a standing start."""
    trajectories, params = generate_trajectory_library_3d(init_p=np.zeros(3), init_q=matrix_to_quat(_FACING_X))
    last_param = np.zeros(2)
    costs = [
        _trajectory_cost(trajectories[i], params[i], 0.0, target, last_param, heading_weight=heading_weight)
        for i in range(len(trajectories))
    ]
    return params[np.argsort(costs, kind='stable')[0]]

def test_goal_heading_error():
    end = np.zeros(7)
    end[3:] = matrix_to_quat(_FACING_X)
    for target, expected in (
        ([5.0, 0.0, 0.0], 0.0),
        ([-5.0, 0.0, 0.0], np.pi),
        ([0.0, 5.0, 0.0], np.pi / 2),
        ([0.0, -5.0, 0.0], np.pi / 2),  # unsigned, so both sides score the same
        ([0.0, 0.0, 5.0], 0.0),         # no XY bearing
    ):
        got = goal_heading_error(end, np.array(target))
        assert abs(got - expected) < 1e-6, f"target {target}: {got} != {expected}"

def test_goal_behind_curves_toward_target():
    # forward-only samples can't reverse, but a tight max-rate turn still shaves a little
    # off the final distance to a target directly behind; at _DIST_WEIGHT=1000 that small
    # gain outweighs the smoothness cost of moving, so the pick curves instead of standing
    # still or rotating in place
    behind = np.array([-5.0, 0.0, 0.0])
    vx0, omega0 = _pick(behind, heading_weight=0.0)
    assert vx0 > 0.0 and abs(omega0) > 1e-6, f"target behind (no heading term) yields vx={vx0}, omega={omega0}"

    vx, omega = _pick(behind)
    assert vx > 0.0 and abs(omega) > 1e-6, f"target behind still yields vx={vx}, omega={omega}"

def test_goal_ahead_still_drives_straight():
    vx, omega = _pick(np.array([5.0, 0.0, 0.0]))
    assert vx > 0.0 and abs(omega) < 1e-6, f"target ahead yields vx={vx}, omega={omega}"

def test_goal_abeam_turns_while_driving():
    for side in (5.0, -5.0):
        vx, omega = _pick(np.array([0.0, side, 0.0]))
        assert vx > 0.0 and abs(omega) > 1e-6, f"target abeam yields vx={vx}, omega={omega}"

def test_heading_fades_within_arrival_radius():
    # inside HEADING_FADE_DIST the heading term is scaled down, so it cannot outbid distance:
    # the pick must still be the trajectory that lands closest to the goal
    trajectories, params = generate_trajectory_library_3d(init_p=np.zeros(3), init_q=matrix_to_quat(_FACING_X))
    close = np.array([0.4, 0.3, 0.0])
    assert np.linalg.norm(close) < _HEADING_FADE_DIST

    dists = [np.linalg.norm(trajectories[i][-1, :3] - close) for i in range(len(trajectories))]
    nearest = int(np.argmin(dists))
    picked = _pick(close)
    assert tuple(picked) == tuple(params[nearest]), f"close goal picked {picked}, not nearest {params[nearest]}"

def test_heading_fade_is_monotonic_in_distance():
    # same bearing error, different range: the heading penalty grows with distance and saturates
    end = np.zeros(7)
    end[3:] = matrix_to_quat(_FACING_X)
    traj = end[None, :]
    last_param = np.zeros(2)
    param = np.zeros(2)

    def heading_term(range_m):
        target = np.array([0.0, range_m, 0.0])  # 90 deg off the nose at every range
        return _trajectory_cost(traj, param, 0.0, target, last_param) - _DIST_WEIGHT * range_m

    terms = [heading_term(r) for r in (0.5, 1.0, 2.0, 4.0)]
    assert terms[0] < terms[1] < terms[2], f"heading penalty not growing with range: {terms}"
    assert abs(terms[2] - terms[3]) < 1e-9, f"heading penalty not saturated past the fade distance: {terms}"
    assert abs(terms[2] - _HEADING_WEIGHT * np.pi / 2) < 1e-9, f"saturated penalty {terms[2]} != full weight"

def test_a_grid_with_no_obstacle_reads_far_everywhere():
    """No obstacle: the grid's diagonal everywhere, flat. One obstacle anywhere: as scipy."""
    esdf = obstacle_esdf(np.zeros((110, 100), bool), 0.05)
    assert esdf.dtype == np.float32
    assert (esdf == np.float32(np.hypot(110, 100) * 0.05)).all()
    assert (obstacle_esdf(np.zeros((4, 5, 6), bool), 0.05) == np.float32(np.sqrt(4**2 + 5**2 + 6**2) * 0.05)).all()
    for i, j in ((0, 0), (40, 70), (109, 99)):
        mask = np.zeros((110, 100), bool)
        mask[i, j] = True
        np.testing.assert_array_equal(obstacle_esdf(mask, 0.05),
                                      distance_transform_edt(~mask).astype(np.float32) * 0.05)

def test_an_empty_grid_scores_a_trajectory_at_its_corner_as_clear():
    origin, res = np.array([-2.5, -2.5, -0.25]), 0.05
    pose = np.concatenate([origin + res / 2, matrix_to_quat(_FACING_X)])  # in cell (0, 0)
    esdf = obstacle_esdf(np.zeros((100, 100), bool), res)
    scores, _ = score_trajectories_by_ESDF(pose[None, None, :], esdf, origin, res, safety_radius=0.1)
    assert scores[0] == 0.0

class _Capture:
    def publish(self, msg):
        self.msg = msg

def _views_of(mask):
    """(height map BGR, occupancy grid values) the planner publishes for `mask`."""
    from cv_bridge import CvBridge
    from std_msgs.msg import Header
    node = types.SimpleNamespace(bridge=CvBridge(), height_map_pub=_Capture(), occupancy_grid_pub=_Capture())
    esdf = obstacle_esdf(mask, 0.05)
    PlanningNode.publish_height_map(node, None, esdf, Header())
    PlanningNode.publish_2d_occupancy_grid(node, esdf, (0.0, 0.0, 0.0), 0.05, Header().stamp)
    img = node.bridge.imgmsg_to_cv2(node.height_map_pub.msg)
    grid = np.frombuffer(bytes(node.occupancy_grid_pub.msg.data), np.int8).reshape(mask.shape, order='F')
    return img, grid

def test_an_empty_grid_shows_no_obstacle_at_the_corner():
    """No obstacle: the height map is the far colour all over, the occupancy grid zero all over."""
    import cv2
    img, grid = _views_of(np.zeros((100, 100), bool))
    assert (img == cv2.applyColorMap(np.full((1, 1), 255, np.uint8), cv2.COLORMAP_JET)[0, 0]).all()
    assert (grid == 0).all()

def test_one_obstacle_shows_where_it_is():
    mask = np.zeros((100, 100), bool)
    mask[40, 70] = True
    img, grid = _views_of(mask)
    assert grid[40, 70] == 100 and (grid > 0).sum() > 1 and len(np.unique(img.reshape(-1, 3), axis=0)) > 1

if __name__ == "__main__":
    test_goal_heading_error()
    test_goal_behind_curves_toward_target()
    test_goal_ahead_still_drives_straight()
    test_goal_abeam_turns_while_driving()
    test_heading_fades_within_arrival_radius()
    test_heading_fade_is_monotonic_in_distance()
    test_a_grid_with_no_obstacle_reads_far_everywhere()
    test_an_empty_grid_scores_a_trajectory_at_its_corner_as_clear()
    test_an_empty_grid_shows_no_obstacle_at_the_corner()
    test_one_obstacle_shows_where_it_is()
    test_run_raycasting_comparison()


import ast
import numpy as np
import time
import sys
import os
from numba import njit
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from std_msgs.msg import Header
from tinynav.core.math_utils import matrix_to_quat
from scipy.ndimage import distance_transform_edt, binary_dilation
from tinynav.core.planning_node import (run_raycasting_loopy, build_route_fields, score_trajectories_by_ESDF,
                           ARRIVE_M, ARRIVE_TICKS, ARRIVE_TICK_S,
                           footprint_lattice, footprint_cells, esdf_off_the_body, PlanningNode, ROBOT_CONFIG,
                           route_left_at, route_blocked_ahead, REVERSE_SEEN_STEPS)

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

def test_planning_node_is_imported_by_its_package_name():
    """numba caches a module's functions in __pycache__ under its import name: imported here as a
    top-level `planning_node`, its cache made `tinynav.core.planning_node` fail to load elsewhere."""
    assert 'planning_node' not in sys.modules
    assert 'tinynav.core.planning_node' in sys.modules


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

    # --- Verification ---
    print("\n--- Verifying Results ---")
    vectorized_vs_loopy = np.allclose(py_occupancy_grid, loopy_occupancy_grid, atol=1e-5)

    if vectorized_vs_loopy:
        print("Success! Both implementations produce consistent results.")
    else:
        print_diffs(py_occupancy_grid, loopy_occupancy_grid, "Vectorized", "Loopy")
        assert False, "Implementations do not match."


def _wall_and_one_stray_pixel(strong_hits):
    """A wall 1 m ahead filling the view, one pixel of it read 0.5 m behind it, where
    no other ray reaches to clear it."""
    depth = np.full((64, 64), 1.0, dtype=np.float32)
    depth[5, 5] = 1.5
    T = np.eye(4)
    grid = run_raycasting_loopy(depth, T, (40, 40, 40), 320.0, 320.0, 32.0, 32.0,
                                np.array([-1.0, -1.0, 0.0]), 1, 0.05, strong_hits=strong_hits, strong_clip=0.3)
    return grid[:, :, 20], grid[:, :, 21:]


def test_a_surface_seen_squarely_is_confirmed_by_one_frame():
    wall, _ = _wall_and_one_stray_pixel(strong_hits=8)
    assert wall.max() == 0.3
    # -0.2 is the grid's most-free value; one such frame takes it past occ_threshold
    assert -0.2 * 0.99 + wall.max() > 0.05


def test_but_a_stray_pixel_keeps_the_frame_clip():
    _, stray = _wall_and_one_stray_pixel(strong_hits=8)
    assert stray.max() == 0.1


def test_strong_hits_off_is_the_plain_clip():
    wall, _ = _wall_and_one_stray_pixel(strong_hits=0)
    assert wall.max() == 0.1


def test_build_route_fields_no_route():
    path_dist_map, remaining_map, _, has_route = build_route_fields(
        [], (20, 20), np.array([0.0, 0.0]), 0.1,
    )
    assert not has_route
    assert np.all(path_dist_map == 1e3)
    assert np.all(remaining_map == 1e3)

def test_build_route_fields_straight_line():
    origin = np.array([0.0, 0.0])
    resolution = 0.1
    # a straight 4m route along x, at y=2.5
    route_xy = [(0.5, 2.5), (4.5, 2.5)]
    path_dist_map, remaining_map, route_heading_map, has_route = build_route_fields(
        route_xy, (50, 50), origin, resolution,
    )
    assert has_route

    def cell(x, y):
        return int((x - origin[0]) / resolution), int((y - origin[1]) / resolution)

    start_r, start_c = cell(0.5, 2.5)
    end_r, end_c = cell(4.5, 2.5)
    on_route_r, on_route_c = cell(2.5, 2.5)
    off_route_r, off_route_c = cell(2.5, 0.5)

    assert abs(remaining_map[start_r, start_c] - 4.0) < 0.2
    assert abs(remaining_map[end_r, end_c] - 0.0) < 0.2
    assert abs(remaining_map[on_route_r, on_route_c] - 2.0) < 0.2
    # on the line: nearest route cell is itself
    assert path_dist_map[on_route_r, on_route_c] < resolution
    # 2m off the line: distance to the route should reflect that
    assert abs(path_dist_map[off_route_r, off_route_c] - 2.0) < 0.2

def test_score_trajectories_by_esdf_route_terms():
    origin = np.array([0.0, 0.0])
    resolution = 0.1
    route_xy = [(0.5, 2.5), (4.5, 2.5)]
    path_dist_map, remaining_map, route_heading_map, has_route = build_route_fields(
        route_xy, (50, 50), origin, resolution,
    )
    assert has_route

    ESDF_map = np.full((50, 50), 5.0, dtype=np.float32)  # far from every obstacle

    # a trajectory that tracks the route from start to end
    on_route_traj = np.array([[
        [x, 2.5, 0.0, 0.0, 0.0, 0.0, 1.0] for x in np.linspace(0.6, 4.4, 5)
    ]])
    scores, occ_points, path_costs, end_remainings, end_heading_errs = _score5(
        on_route_traj, ESDF_map, path_dist_map, remaining_map, route_heading_map,
        origin, resolution,
    )
    assert scores[0] == 0.0  # nothing anywhere near safety_radius
    assert path_costs[0] < resolution  # trajectory center never leaves the route
    assert abs(end_remainings[0] - 0.0) < 0.2  # ends at the route's end

    # a trajectory that runs parallel to the route, 2m off to the side
    off_route_traj = np.array([[
        [x, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0] for x in np.linspace(0.6, 4.4, 5)
    ]])
    _, _, off_path_costs, _, _ = _score5(
        off_route_traj, ESDF_map, path_dist_map, remaining_map, route_heading_map,
        origin, resolution,
    )
    assert abs(off_path_costs[0] - 2.0) < 0.2


def _score5(*args):
    """The scorer's first five columns: what these tests are about."""
    return score_trajectories_by_ESDF(*args)[:5]


def _pose_facing(x, y, heading):
    """A pose7 [x, y, z, qx, qy, qz, qw] whose BODY +Z (this planner's forward) points
    along `heading` in world XY -- the camera convention every heading in
    planning_node uses. The rotation's columns are (right, down, forward), so the
    scoring's own heading_of_pose7 reads `heading` back."""
    c, s = np.cos(heading), np.sin(heading)
    R = np.array([[s, 0.0, c],
                  [-c, 0.0, s],
                  [0.0, -1.0, 0.0]])
    return [x, y, 0.0, *matrix_to_quat(R)]


def test_route_heading_is_the_route_direction_not_the_bearing_to_the_goal():
    """At a corner, the route's own direction -- not the bearing to the goal -- is
    what a candidate is measured against, and carrying straight on reads as wrong.

    Both candidates end within centimetres of the route, so `path_dist` and
    `remaining` cannot tell them apart; the heading is the only thing that can, which
    is why the robot drove straight through a right turn on 118 (2026-08-31) while
    nothing measured it.
    """
    origin = np.array([0.0, 0.0])
    resolution = 0.1
    # the route runs +x for 2 m, then turns and runs +y for 2 m
    route_xy = [(0.5, 0.5), (2.5, 0.5), (2.5, 2.5)]
    path_dist_map, remaining_map, route_heading_map, has_route = build_route_fields(
        route_xy, (50, 50), origin, resolution,
    )
    assert has_route

    def heading_at(x, y):
        return route_heading_map[int(x / resolution), int(y / resolution)]

    assert abs(heading_at(1.5, 0.5) - 0.0) < 0.2                 # along +x before it
    assert abs(heading_at(2.5, 1.5) - np.pi / 2) < 0.2           # along +y after it

    ESDF_map = np.full((50, 50), 5.0, dtype=np.float32)
    # from just before the corner: one candidate carries straight on, one turns into it
    straight = np.array([[_pose_facing(x, 0.5, 0.0) for x in np.linspace(2.0, 3.0, 5)]])
    turning = np.array([[_pose_facing(2.5, y, np.pi / 2) for y in np.linspace(0.5, 1.5, 5)]])

    _, _, _, _, straight_err = _score5(
        straight, ESDF_map, path_dist_map, remaining_map, route_heading_map,
        origin, resolution,
    )
    _, _, _, _, turning_err = _score5(
        turning, ESDF_map, path_dist_map, remaining_map, route_heading_map,
        origin, resolution,
    )
    assert turning_err[0] < np.deg2rad(20), turning_err[0]
    assert straight_err[0] > np.deg2rad(60), straight_err[0]

if __name__ == "__main__":
    # Upstream's goal-heading tests are deliberately absent: they exercise
    # `goal_heading_error` and a Python `cost_function` closure, and this fork scores
    # the end heading inside `score_trajectories_by_ESDF` off the route heading field
    # instead. What replaces them are the route-heading tests below.
    test_run_raycasting_comparison()
    test_build_route_fields_no_route()
    test_route_heading_is_the_route_direction_not_the_bearing_to_the_goal()
    test_build_route_fields_straight_line()
    test_score_trajectories_by_esdf_route_terms()
    print("Route field tests passed.")


# --- climb region: per-cell relaxation of the obstacle span filter -----------

def _riser_grid(height_m, config, resolution=0.05):
    """3x3 cells; the centre one holds occupancy from the ground up to height_m."""
    z_layers = int(round((config.robot_z_top - config.robot_z_bottom) / resolution))
    grid = np.zeros((3, 3, z_layers))
    grid[1, 1, :int(round(height_m / resolution))] = 0.2
    return grid, np.array([0.0, 0.0, config.robot_z_bottom])


def _span_map(config, relaxed_cell, relaxed=0.3):
    m = np.full((3, 3), config.min_wall_span_m)
    m[relaxed_cell] = relaxed
    return m


def test_min_span_map_relaxes_only_the_cells_it_covers():
    from tinynav.core.planning_node import build_obstacle_map
    from tinynav.core.robot_specs import ObstacleConfig
    config = ObstacleConfig()
    grid, origin = _riser_grid(0.15, config)
    args = (grid, origin, 0.05)
    assert build_obstacle_map(*args, robot_z=0.0, config=config)[1, 1]
    assert not build_obstacle_map(*args, robot_z=0.0, config=config,
                                  min_span_map=_span_map(config, (1, 1)))[1, 1]
    # relaxing somewhere else must not relax this cell -- the whole point of going
    # per-cell instead of switching the threshold globally
    assert build_obstacle_map(*args, robot_z=0.0, config=config,
                              min_span_map=_span_map(config, (0, 0)))[1, 1]


def test_min_span_map_still_blocks_taller_verticals():
    from tinynav.core.planning_node import build_obstacle_map
    from tinynav.core.robot_specs import ObstacleConfig
    config = ObstacleConfig()
    grid, origin = _riser_grid(0.35, config)   # above the relaxed threshold
    assert build_obstacle_map(grid, origin, 0.05, robot_z=0.0, config=config,
                              min_span_map=_span_map(config, (1, 1)))[1, 1]


def test_min_span_map_relaxes_steps_above_the_ground_band():
    """Mid-climb the next riser starts above robot_z_bottom + ground_band_m; a relaxed
    cell must still read it as a step, not as a floating obstacle."""
    from tinynav.core.planning_node import build_obstacle_map
    from tinynav.core.robot_specs import ObstacleConfig
    config = ObstacleConfig()
    resolution = 0.05
    grid, origin = _riser_grid(0.0, config, resolution)
    base = config.ground_band_m + resolution        # above the ground band
    lo = int(round(base / resolution))
    hi = int(round((base + 0.15) / resolution))     # 0.15m riser, below the relaxed threshold
    grid[1, 1, lo:hi] = 0.2
    args = (grid, origin, resolution)
    assert build_obstacle_map(*args, robot_z=0.0, config=config)[1, 1]
    assert not build_obstacle_map(*args, robot_z=0.0, config=config,
                                  min_span_map=_span_map(config, (1, 1)))[1, 1]


def test_no_min_span_map_is_the_strict_default():
    from tinynav.core.planning_node import build_obstacle_map
    from tinynav.core.robot_specs import ObstacleConfig
    config = ObstacleConfig()
    grid, origin = _riser_grid(0.15, config)
    assert np.array_equal(
        build_obstacle_map(grid, origin, 0.05, robot_z=0.0, config=config),
        build_obstacle_map(grid, origin, 0.05, robot_z=0.0, config=config,
                           min_span_map=None))


# --- published Path: the stride cmd_vel_control's dt assumption rests on -----

def _publish_path_recorder():
    """A PlanningNode with only what publish_selected_path touches, via __new__ so none of
    __init__'s model/map loading runs."""
    from tinynav.core.planning_node import PlanningNode
    node = PlanningNode.__new__(PlanningNode)
    sent = []
    node.path_pub = type('P', (), {'publish': lambda _s, m: sent.append(m)})()
    return node, sent


def _straight_traj(n, dx=0.1):
    traj = np.zeros((n, 7))
    traj[:, 0] = np.arange(n) * dx
    traj[:, 6] = 1.0
    return np.array([traj])


def test_published_path_keeps_every_tenth_pose():
    # cmd_vel_control derives speed and turn rate from this Path as
    # planner_dt * path_pose_stride * step_idx; publishing at another stride scales
    # both by that ratio, so the number is part of the interface, not a display choice.
    from tinynav.core.planning_node import PlanningNode
    node, sent = _publish_path_recorder()
    trajs = _straight_traj(31)
    node.publish_selected_path(trajs, [0], Header())
    assert len(sent) == 1
    assert PlanningNode.PATH_POSE_STRIDE == 10
    assert len(sent[0].poses) == 4  # 0, 10, 20, 30
    xs = [p.pose.position.x for p in sent[0].poses]
    assert np.allclose(xs, [0.0, 1.0, 2.0, 3.0])


def test_published_path_preserves_direction_of_travel():
    # What the all-trajectories-collide fallback relies on: cmd_vel_control reads
    # reverse off the path pointing backwards, so the sign has to survive publishing.
    node, sent = _publish_path_recorder()
    node.publish_selected_path(_straight_traj(21, dx=-0.1), [0], Header())
    xs = [p.pose.position.x for p in sent[0].poses]
    assert xs[1] < xs[0]


def _planning_source():
    path = os.path.join(os.path.dirname(__file__), '..', 'tinynav', 'core',
                        'planning_node.py')
    with open(path) as fh:
        return ast.parse(fh.read())


def test_no_statement_sits_after_a_return():
    """Nothing in this file may be unreachable.

    Not style: a hand-merge once landed PlanningNode's route setup -- the TF buffer,
    the /mapping/global_plan subscription and `_global_route_map_xy` -- after the
    `return` in `_open_target_speed`. It parsed, it imported, the node started, and
    then the first sync_callback died with AttributeError because the attribute had
    never been created. The planner was gone and nothing published a trajectory.
    """
    offenders = []
    for node in ast.walk(_planning_source()):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for i, stmt in enumerate(node.body[:-1]):
            if isinstance(stmt, (ast.Return, ast.Raise)):
                offenders.append(f'{node.name}: line {node.body[i + 1].lineno} is '
                                 f'unreachable after {type(stmt).__name__} on line '
                                 f'{stmt.lineno}')
    assert not offenders, offenders


def test_every_attribute_the_route_reads_is_built_in_init():
    """`_route_in_world` runs from `sync_callback`, which fires as soon as images
    arrive -- long before anything else has had a chance to create its state. So
    what it reads has to exist from construction, not from whichever method
    happened to be edited alongside it.
    """
    tree = _planning_source()
    cls = next(n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == 'PlanningNode')
    fns = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    def self_attrs_read(fn):
        return {n.attr for n in ast.walk(fn)
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load)
                and isinstance(n.value, ast.Name) and n.value.id == 'self'}

    def self_attrs_set(fn):
        return {t.attr for n in ast.walk(fn)
                if isinstance(n, ast.Assign)
                for t in n.targets
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                and t.value.id == 'self'}

    built = self_attrs_set(fns['__init__'])
    methods = set(fns)
    missing = sorted(a for a in self_attrs_read(fns['_route_in_world'])
                     if a not in built and a not in methods)
    assert not missing, f'_route_in_world reads what __init__ never builds: {missing}'


# --- footprint sampling ---------------------------------------------------------
# A b2 as the planner sees it: 0.80 x 0.30 m about the control centre.
_B2 = dict(front_len=0.4, rear_len=0.4, half_w=0.15, safety_radius=0.1)


def _flat_fields(shape):
    """Route maps that rank nothing, so only the clearance score moves."""
    return (np.zeros(shape), np.zeros(shape), np.zeros(shape))


def _esdf_with_obstacle(shape, resolution, origin, obst_xy):
    """A true Euclidean distance field to a single obstacle cell."""
    xs = origin[0] + resolution * np.arange(shape[0])
    ys = origin[1] + resolution * np.arange(shape[1])
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    return np.sqrt((gx - obst_xy[0]) ** 2 + (gy - obst_xy[1]) ** 2)


def _score_standing_at(pose_xy, obst_xy):
    """Clearance score for a robot standing still at `pose_xy`, facing +x."""
    shape, resolution, origin = (120, 120), 0.05, np.array([-1.0, -1.0])
    ESDF = _esdf_with_obstacle(shape, resolution, origin, obst_xy)
    path_dist, remaining, route_heading = _flat_fields(shape)
    # facing +x with the body-+z-forward convention this file uses
    q = matrix_to_quat(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    traj = np.array([[[pose_xy[0], pose_xy[1], 0.0, q[0], q[1], q[2], q[3]]] * 4])
    scores, _, _, _, _ = _score5(
        traj, ESDF, path_dist, remaining, route_heading, origin, resolution,
        _B2['safety_radius'], _B2['front_len'], _B2['rear_len'], _B2['half_w'])
    return scores[0]


def test_an_obstacle_against_the_nose_is_not_open_space():
    """The bug: the middle of the front edge sat 0.15 m from either front corner,
    so with only centre+corners sampled an obstacle touching the robot's nose read
    min ESDF 0.15 m -- above safety_radius, scored 0.0, ranked as open space."""
    nose = _score_standing_at((0.0, 0.0), (0.4, 0.0))
    assert nose > 0.0, 'an obstacle at the front-edge midpoint scored as open space'

    side = _score_standing_at((0.0, 0.0), (0.0, 0.15))
    assert side > 0.0, 'an obstacle at the side-edge midpoint scored as open space'


def test_open_space_still_scores_zero():
    """The other half of the same claim: a denser lattice must not start finding
    obstacles where there are none, or every trajectory pays and the robot stops."""
    assert _score_standing_at((0.0, 0.0), (5.0, 5.0)) == 0.0


def _clearance_sweep():
    """Clearance score against the gap between the robot's nose and one obstacle cell,
    from grazing out to open space. Read off the sweep rather than a single gap: which
    lattice sample is nearest the nose sets the offset between `gap` and the min ESDF,
    so only the shape of the curve is a claim about the scoring."""
    gaps = [0.005 * i for i in range(30)]
    return [_score_standing_at((0.0, 0.0), (_B2['front_len'] + g, 0.0)) for g in gaps]


def test_the_clearance_term_has_no_step_at_safety_radius():
    """Among turn-in-place rows every positional term is identical by construction --
    same end cell, zero arc -- so the selection is decided by this term at w_clearance
    200 against a smoothness term whose whole range is 15. A step from 0 to
    1/safety_radius here is one grid cell at the margin choosing the turn direction."""
    scores = _clearance_sweep()
    nonzero = [s for s in scores if s > 0.0]
    assert nonzero, 'the sweep never entered the band -- the test would prove nothing'
    assert scores[-1] == 0.0, 'the sweep never left the band'
    assert min(nonzero) < 1.0, f'still a step at safety_radius: {min(nonzero)}'


def test_the_clearance_term_still_bites_near_collision():
    """The other half: continuity must not flatten the ramp. Closer stays worse, and
    the near end stays far above every other term -- 5 here is ~1000 cost units at
    w_clearance, against a smoothness range of 15."""
    scores = _clearance_sweep()
    assert scores == sorted(scores, reverse=True), 'closer is not monotonically worse'
    assert scores[0] > 5.0, f'grazing barely costs anything: {scores[0]}'


def test_no_point_of_the_footprint_is_further_than_safety_radius_from_a_sample():
    """The property the pitch is derived from, asserted against the lattice the
    scorer actually uses: every point of the footprint must sit within
    safety_radius of some sample, or an obstacle can hide between them and read
    as clearance."""
    fl, rl, hw = _B2['front_len'], _B2['rear_len'], _B2['half_w']
    off_fwd, off_lat = footprint_lattice(fl, rl, hw, _B2['safety_radius'])
    samples = list(zip(off_fwd, off_lat))
    assert (0.0, 0.0) in samples, 'the centre must stay sample 0 -- the route reads it'

    n = 121
    worst = 0.0
    for i in range(n):
        for j in range(n):
            x = -rl + (fl + rl) * i / (n - 1)
            y = -hw + 2 * hw * j / (n - 1)
            worst = max(worst, min(np.hypot(x - sx, y - sy) for sx, sy in samples))
    assert worst <= _B2['safety_radius'] + 1e-9, (
        f'a point of the footprint sits {worst:.3f} m from the nearest sample, '
        f'further than safety_radius {_B2["safety_radius"]} m -- an obstacle can '
        'hide there and read as clearance')


def test_the_lattice_covers_every_robot_the_repo_ships():
    """The pitch is derived, so this must hold for any footprint, not just a b2."""
    for fl, rl, hw in ((0.4, 0.4, 0.15), (0.25, 0.35, 0.15), (0.3, 0.3, 0.3)):
        off_fwd, off_lat = footprint_lattice(fl, rl, hw, 0.1)
        samples = list(zip(off_fwd, off_lat))
        worst = 0.0
        for i in range(61):
            for j in range(61):
                x = -rl + (fl + rl) * i / 60
                y = -hw + 2 * hw * j / 60
                worst = max(worst, min(np.hypot(x - sx, y - sy) for sx, sy in samples))
        assert worst <= 0.1 + 1e-9, (
            f'footprint {fl+rl:.2f}x{2*hw:.2f} leaves a {worst:.3f} m gap')


class _Grid:
    """Just the attributes `score_trajectories` reads off the node."""

    score_trajectories = PlanningNode.score_trajectories

    def __init__(self, origin, resolution):
        self.origin, self.resolution = origin, resolution
        self._traj_dt, self.route_terminal_band = 0.1, 0.5


_SHAPE, _RES, _ORIGIN = (160, 160), 0.05, np.array([-3.0, -3.0])


def _cell(xy):
    """The cell a world point falls in, by the arithmetic the scorer itself uses."""
    return (int((xy[0] - _ORIGIN[0]) / _RES), int((xy[1] - _ORIGIN[1]) / _RES))


def _esdf_of_cell(cell):
    """A distance field around one occupied cell, built the way the node builds it."""
    mask = np.zeros(_SHAPE, dtype=bool)
    mask[cell] = True
    return distance_transform_edt(~mask).astype(np.float32) * _RES


def _score_rows(obst_xy, back_step):
    """Score a standing-still row and a reverse row, both starting at the origin
    facing +x, against one obstacle cell. Returns (standing, reverse)."""
    ESDF = _esdf_of_cell(_cell(obst_xy))
    path_dist, remaining, route_heading = _flat_fields(_SHAPE)
    q = matrix_to_quat(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    here = [0.0, 0.0, 0.0, q[0], q[1], q[2], q[3]]
    standing = [list(here) for _ in range(4)]
    reverse = [[-back_step * k] + here[1:] for k in range(4)]
    scores = _Grid(_ORIGIN, _RES).score_trajectories(
        np.array([standing, reverse]), np.array([[0.0, 0.0], [-0.3, 0.0]]),
        ESDF, path_dist, remaining, route_heading, np.zeros(3), False)[0]
    return scores[0], scores[1]


def _edge_samples():
    """The frontmost and rearmost footprint samples, on one side."""
    fl, rl, hw = ROBOT_CONFIG.footprint_from_control()
    off_fwd, _ = footprint_lattice(fl, rl, hw, ROBOT_CONFIG.safety_radius)
    return (float(max(off_fwd)), -hw), (float(min(off_fwd)), -hw)


def test_the_pose_it_starts_from_does_not_veto_backing_out_of_it():
    """An obstacle against the nose is on a footprint sample at step 0, and step 0
    is every candidate\'s -- so it used to make the reverse row inf as well, and the
    scores carried no direction at the one moment they had to."""
    nose, _ = _edge_samples()
    # Two cells: a sample on a cell boundary can stay in its cell for one cell.
    standing, reverse = _score_rows(nose, back_step=2 * _RES)
    assert standing == float('inf'), 'standing on the obstacle is still a collision'
    assert reverse < float('inf'), 'backing off it was refused for the pose it backs off'


def test_a_reverse_row_is_held_to_where_the_camera_has_been():
    """ESDF_back marks the cells behind as unknown: standing still is scored on the
    map, which is clear, and only the reverse row is refused."""
    path_dist, remaining, route_heading = _flat_fields(_SHAPE)
    q = matrix_to_quat(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    here = [0.0, 0.0, 0.0, q[0], q[1], q[2], q[3]]
    rows = np.array([[list(here) for _ in range(31)],
                     [[-0.03 * k] + here[1:] for k in range(31)]])  # the reverse vocabulary
    params = np.array([[0.0, 0.0], [-0.3, 0.0]])
    rear_held = -(0.03 * REVERSE_SEEN_STEPS + ROBOT_CONFIG.rear_len)
    clear = np.full(_SHAPE, 3.0, dtype=np.float32)
    unknown = np.zeros(_SHAPE, dtype=bool)
    unknown[:_cell((rear_held + 0.1, 0.0))[0], :] = True   # unseen where the rear gets to
    back = distance_transform_edt(~unknown).astype(np.float32) * _RES
    grid = _Grid(_ORIGIN, _RES)
    args = (rows, params, clear, path_dist, remaining, route_heading, np.zeros(3), False)
    scores = grid.score_trajectories(*args)[0]
    assert scores[1] < float('inf'), 'on the map alone the reverse row is clear'
    scores = grid.score_trajectories(*args, ESDF_back=back)[0]
    assert scores[0] < float('inf') and scores[1] == float('inf'), scores
    # Only the row's first REVERSE_SEEN_STEPS are held to it; the next plan asks again.
    unknown[:] = False
    unknown[:_cell((rear_held - 0.2, 0.0))[0], :] = True   # ... and only past it
    back = distance_transform_edt(~unknown).astype(np.float32) * _RES
    scores = grid.score_trajectories(*args, ESDF_back=back)[0]
    assert scores[1] < float('inf'), 'the unseen cells are past what is held to it'


def test_but_a_blocked_rear_still_refuses_the_reverse_row():
    """The other half: only the starting pose is excused. Steps 1.. are checked as
    ever, so reverse into something really there is still inf."""
    _, tail = _edge_samples()
    behind = (tail[0] - 2 * _RES, tail[1])
    standing, reverse = _score_rows(behind, back_step=_RES)
    assert standing < float('inf'), 'nothing is touching the robot where it stands'
    assert reverse == float('inf'), 'reverse drove into the obstacle behind it'


def test_footprint_cells_cover_the_body_along_its_heading():
    """Rotated 90 deg: the body lies along +y, so a cell 0.25 m up is under it and
    one 0.25 m to the side is not."""
    origin, res = np.array([-2.5, -2.5]), 0.05
    under = footprint_cells((100, 100), origin, res, (0.0, 0.0), (0.0, 1.0), 0.3, 0.3, 0.15)
    cell = lambda x, y: (int((x - origin[0]) / res), int((y - origin[1]) / res))
    assert under[cell(0.0, 0.25)] and under[cell(0.0, -0.25)]
    assert not under[cell(0.25, 0.0)] and not under[cell(0.0, 0.4)]
    assert under.sum() == 12 * 6


# --- arrival, as map_node fires it -----------------------------------------------

def test_the_time_cost_arrives_where_map_node_does():
    src = open(os.path.join(os.path.dirname(__file__), '..', 'tinynav', 'core', 'map_node.py')).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], 'id', None) == '_ARRIVE_M')
    assert ast.unparse(node.value) == 'ROBOT_CONFIG.arrival_radius'
    assert ARRIVE_M == ROBOT_CONFIG.planned_arrival_radius < ROBOT_CONFIG.arrival_radius
    assert "os.environ.get('TINYNAV_ARRIVE_TICKS', '%d')" % ARRIVE_TICKS in src
    assert 'create_timer(%s, self.nav_target_timer_callback)' % ARRIVE_TICK_S in src


def test_the_time_cost_arrives_on_the_tick_map_node_does():
    """Closing on a target, the scorer's arrival lands on the first sample whose
    camera pose is inside map_node's circles (RobotConfig.arrival_distance) at ARRIVE_M: nose
    first, where the camera's circle leads, and tail first, where the control
    centre's does."""
    origin, resolution, dt = np.array([0.0, 0.0]), 0.1, 0.1
    zeros = np.zeros((50, 50))
    target = np.array([3.0, 2.5])
    centres = np.linspace(1.0, 3.0, 41)
    cam = ROBOT_CONFIG.cam_offset_3d
    for heading in (0.0, np.pi):
        traj = np.array([[_pose_facing(x, 2.5, heading) for x in centres]])
        arrive_t = score_trajectories_by_ESDF(
            traj, np.full((50, 50), 5.0, dtype=np.float32), zeros, zeros, zeros, origin,
            resolution, 0.1, *ROBOT_CONFIG.footprint_from_control(), target[0], target[1],
            float(cam[0]), float(cam[1]), float(cam[2]), ARRIVE_M, 1, 1, 0.5, False, dt)[5][0]
        c, s = np.cos(heading), np.sin(heading)
        R = np.array([[s, 0.0, c], [-c, 0.0, s], [0.0, -1.0, 0.0]])
        first = None
        for i, x in enumerate(centres[1:], start=1):
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = np.array([x, 2.5, 0.0]) + R @ cam
            if ROBOT_CONFIG.arrival_distance(T, target) < ARRIVE_M:
                first = i
                break
        assert first is not None and abs(arrive_t - first * dt) < 1e-9, heading


def test_the_route_left_at_a_point_is_from_its_nearest_route_point():
    route = np.c_[np.arange(0.0, 8.0, 0.05), np.zeros(160)]
    assert abs(route_left_at(route, [3.01, 0.2]) - 4.95) < 1e-6


def _blocked_with_box_at(x, y):
    """A 4m route along x at y=2.5, the robot at x=1 and the stop pose at x=3, and one
    obstacle cell at (x, y)."""
    origin, res = np.array([0.0, 0.0]), 0.1
    path_dist, remaining, _, _ = build_route_fields([(0.5, 2.5), (4.5, 2.5)], (50, 50), origin, res)
    obstacle = np.zeros((50, 50), dtype=bool)
    obstacle[int(x / res), int(y / res)] = True
    esdf = distance_transform_edt(~obstacle) * res
    return route_blocked_ahead(esdf, path_dist, remaining, rem_here=3.5, stop_rem=1.5, half_w=0.25)


def test_an_obstacle_on_the_route_before_the_stop_pose_blocks_it():
    assert _blocked_with_box_at(2.0, 2.5)
    assert _blocked_with_box_at(2.0, 2.7)             # within half a body of the line


def test_an_obstacle_beside_behind_or_past_the_stop_pose_does_not():
    assert not _blocked_with_box_at(2.0, 3.0)         # clears the body
    assert not _blocked_with_box_at(0.6, 2.5)         # behind the robot
    assert not _blocked_with_box_at(4.0, 2.5)         # past the stop pose


def test_what_the_body_stands_on_does_not_veto_moving_off_it():
    """An obstacle under the rear corner: every row starts on it, so every row was inf
    and the robot could not leave. Off the body, a row moving away is clear, and one
    carrying the corner further into the obstacle still collides."""
    fl, rl, hw = 0.55, 0.55, 0.225
    mask = np.zeros(_SHAPE, dtype=bool)
    for x in np.arange(-0.9, -0.45, _RES):           # a block behind the rear-right corner
        for y in np.arange(-0.6, -0.15, _RES):
            mask[_cell((x, y))] = True
    esdf = distance_transform_edt(~mask).astype(np.float32) * _RES
    off = esdf_off_the_body(mask, esdf, np.append(_ORIGIN, 0.0), _RES, (0.0, 0.0), (1.0, 0.0),
                            fl, rl, hw)
    q = matrix_to_quat(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    def row(dx):
        return [[dx * k, 0.0, 0.0, *q] for k in range(6)]
    path_dist, remaining, route_heading = _flat_fields(_SHAPE)

    def scores(e):
        return score_trajectories_by_ESDF(np.array([row(0.0), row(0.1), row(-0.1)]), e,
                                          path_dist, remaining, route_heading,
                                          np.append(_ORIGIN, 0.0), _RES, 0.05, fl, rl, hw)[0]
    assert all(s == float('inf') for s in scores(esdf)), 'the corner is on the obstacle'
    still, away, deeper = scores(off)
    assert still < float('inf') and away < float('inf')
    assert deeper == float('inf'), 'backing further into it is still a collision'


def test_the_body_off_nothing_leaves_the_map_as_it_is():
    mask = np.zeros(_SHAPE, dtype=bool)
    mask[_cell((1.5, 0.0))] = True
    esdf = distance_transform_edt(~mask).astype(np.float32) * _RES
    assert esdf_off_the_body(mask, esdf, np.append(_ORIGIN, 0.0), _RES, (0.0, 0.0), (1.0, 0.0),
                             0.55, 0.55, 0.225) is esdf


# --- the obstacle map by column: ScanGrid.columns against the 3D grid it reduces ------

def _obstacles_3d(occupancy_grid, origin, resolution, robot_z, config, min_span_map=None):
    """build_obstacle_map as it reads the 3D grid directly: the reference the column
    path has to match cell for cell."""
    h, w, z_dim = occupancy_grid.shape
    z_world = origin[2] + (np.arange(z_dim) + 0.5) * resolution
    z_rel = z_world - robot_z
    z_mask = (z_rel >= config.robot_z_bottom) & (z_rel <= config.robot_z_top)
    obstacle = np.zeros((h, w), dtype=bool)
    if np.any(z_mask):
        band_occ = occupancy_grid[:, :, z_mask] > config.occ_threshold
        has_occ = np.any(band_occ, axis=2)
        n_z = band_occ.shape[2]
        z_rel_band = z_rel[z_mask]
        z_idx = np.arange(n_z, dtype=np.float32)
        occ_high = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], -1).max(axis=2)
        occ_low = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], n_z).min(axis=2)
        z_span = (occ_high - occ_low) * resolution
        low_z_rel = z_rel_band[np.clip(occ_low, 0, n_z - 1).astype(np.int64)]
        near_ground = low_z_rel <= config.robot_z_bottom + config.ground_band_m
        min_span = config.min_wall_span_m if min_span_map is None else min_span_map
        relaxed = False if min_span_map is None else min_span_map > config.min_wall_span_m
        span_ok = np.where(near_ground | relaxed, z_span >= min_span, z_span >= resolution)
        obstacle = has_occ & span_ok
    if config.dilation_cells > 0 and np.any(obstacle):
        obstacle = binary_dilation(obstacle, iterations=config.dilation_cells)
    return obstacle


def _random_scan_grids(shape, frames, seed):
    """A ScanGrid after each of `frames` random frames: walls hit again and again, people
    on the dynamic layer, stray hits and passes, rolls, the body's columns cleared, and
    jumps in travel and time that fire the backstop and lapse the dynamic voxels."""
    import copy
    from tinynav.core.scan_grid import ScanGrid, Touched
    from tinynav.core.occupancy_layers import MOVER, PARKABLE
    rng = np.random.default_rng(seed)
    G = ScanGrid(shape, 0.05)
    nx, ny, nz = shape
    walls = [(rng.integers(nx), rng.integers(ny), rng.integers(nz), rng.integers(1, nz))
             for _ in range(12)]
    T = np.eye(4)
    T[:3, 3] = [-1.0, -1.0, 0.5]
    K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]])
    depth = np.full((48, 64), np.nan, np.float32)
    now, travel = 100.0, 0.0
    for _ in range(frames):
        rows = {}
        for (i, j, k0, n) in walls:
            if rng.random() < 0.7:
                for k in range(k0, min(nz, k0 + n)):
                    rows[(i, j, k)] = (rng.integers(1, 4), rng.integers(0, 3), 0, 0)
        for _ in range(rng.integers(0, 80)):
            v = (rng.integers(nx), rng.integers(ny), rng.integers(nz))
            h = rng.integers(0, 3)
            group = rng.choice([0, MOVER, PARKABLE])
            rows[v] = (h, h + rng.integers(0, 3), h if group == MOVER else 0,
                       h if group == PARKABLE else 0)
        rows = {v: r for v, r in rows.items() if r[0] + r[1] > 0}
        idx = np.array(list(rows), np.int32).reshape(-1, 3)
        cols = np.array(list(rows.values()), np.int32).reshape(-1, 4)
        touched = Touched(idx, cols[:, 0], np.maximum(cols[:, 0], cols[:, 1]), cols[:, 2], cols[:, 3])
        now += rng.choice([0.1, 0.1, 0.1, 2.0, 4.0])
        travel += rng.choice([0.0, 0.05, 0.3, 8.0])
        G.update(touched, depth, T, K, np.zeros(3), now, rng.random(nz) < 0.15,
                 have_mask=bool(rng.random() < 0.6), travel=travel)
        if rng.random() < 0.2:
            G.roll(rng.integers(-3, 4, size=3))
        if rng.random() < 0.2:
            under = np.zeros(shape[:2], bool)
            i, j = rng.integers(nx - 3), rng.integers(ny - 3)
            under[i:i + 3, j:j + 3] = True
            G.clear_under(under)
        yield copy.deepcopy(G)


def test_the_column_path_matches_the_3d_grid_cell_for_cell():
    import copy
    from dataclasses import replace
    from tinynav.core.planning_node import build_obstacle_map, obstacle_band, obstacles_from_columns
    from tinynav.core.robot_specs import ObstacleConfig
    shape, res = (24, 20, 16), 0.05
    origin = np.array([0.3, -0.4, -0.25])
    rng = np.random.default_rng(7)
    configs = [ObstacleConfig(), ObstacleConfig(robot_z_bottom=-0.6, robot_z_top=0.6, dilation_cells=3),
               ObstacleConfig(min_wall_span_m=0.15, ground_band_m=0.1),
               ObstacleConfig(occ_threshold=-0.1)]                  # unknown reads occupied
    seen = {'obstacle': 0, 'unknown': 0, 'dynamic': 0, 'backstop': 0}
    for n, G in enumerate(_random_scan_grids(shape, 160, seed=3)):
        # Each on its own copy, so the column pass applies the backstop on its own.
        F = copy.deepcopy(G)
        fused = F.fused()
        for robot_z in (0.25, 0.0, -0.4, 0.61, 1.5, rng.uniform(-0.5, 0.8)):
            for config in configs:
                min_span_map = None
                if n % 3 == 1:
                    min_span_map = np.where(rng.random(shape[:2]) < 0.3, 0.3, config.min_wall_span_m)
                band = obstacle_band(shape[2], origin, res, robot_z, config)
                C = copy.deepcopy(G)
                cols = C.columns(*band, config.occ_threshold)
                for name in ('L', 'known', 'settled'):
                    np.testing.assert_array_equal(getattr(C, name), getattr(F, name))
                seen['backstop'] += int((C.known != G.known).any())
                want = _obstacles_3d(fused, origin, res, robot_z, config, min_span_map)
                got = obstacles_from_columns(cols.low, cols.high, cols.z_lo, cols.z_hi, origin, res,
                                             robot_z, config, min_span_map)
                np.testing.assert_array_equal(got, want)
                np.testing.assert_array_equal(
                    build_obstacle_map(fused, origin, res, robot_z, config, min_span_map), want)
                undilated = replace(config, dilation_cells=0)
                np.testing.assert_array_equal(
                    obstacles_from_columns(cols.low, cols.high, cols.z_lo, cols.z_hi, origin, res,
                                           robot_z, undilated, min_span_map),
                    _obstacles_3d(fused, origin, res, robot_z, undilated, min_span_map))
                unknown = ~np.any(fused != 0.0, axis=2)        # fused is tri-state
                np.testing.assert_array_equal(~cols.known, unknown)
                np.testing.assert_array_equal(cols.dynamic, F.dynamic().any(axis=2))
                seen['obstacle'] += int(want.any())
                seen['unknown'] += int(unknown.any() and not unknown.all())
                seen['dynamic'] += int(cols.dynamic.any())
    assert all(v > 0 for v in seen.values()), seen


def test_build_obstacle_map_on_a_float_grid_is_the_3d_rule():
    """A raycast grid (run_raycasting_loopy's, which tools build on) holds any value in
    [-0.2, 0.2], not three."""
    from tinynav.core.planning_node import build_obstacle_map
    from tinynav.core.robot_specs import ObstacleConfig
    rng = np.random.default_rng(11)
    origin = np.array([0.0, 0.0, -0.3])
    for k in range(60):
        grid = np.clip(rng.normal(0.0, 0.08, (30, 26, 20)), -0.2, 0.2)
        grid[rng.random(grid.shape) < 0.5] *= 0.1
        config = ObstacleConfig(dilation_cells=k % 3, occ_threshold=rng.choice([0.05, 0.1, -0.01]))
        min_span_map = None if k % 2 else np.where(rng.random((30, 26)) < 0.3, 0.3, config.min_wall_span_m)
        robot_z = rng.uniform(-0.5, 1.5)
        np.testing.assert_array_equal(
            build_obstacle_map(grid, origin, 0.05, robot_z, config, min_span_map),
            _obstacles_3d(grid, origin, 0.05, robot_z, config, min_span_map))


# --- edt: OpenCV's exact transform in scipy's place -----------------------------------

def test_edt_is_scipys_to_float32_rounding():
    from tinynav.core.planning_node import edt
    rng = np.random.default_rng(5)
    masks = [np.ones((110, 110), bool), np.zeros((110, 110), bool), np.ones((1, 7), bool),
             np.ones((9, 4), bool), np.ones((120, 80), bool), np.zeros((3, 3), bool)]
    for shape in ((110, 110), (200, 120), (100, 80), (1, 9), (9, 1)):
        for p in (0.5, 0.02, 0.001):
            masks.append(rng.random(shape) > p)
        one = np.ones(shape, bool)
        one[rng.integers(shape[0]), rng.integers(shape[1])] = False
        masks.append(one)
    for mask in masks:
        got = edt(mask)
        assert got.dtype == np.float32 and got.shape == mask.shape
        want = distance_transform_edt(mask).astype(np.float32)
        if mask.all():
            np.testing.assert_array_equal(got, want)       # no False cell: scipy's own answer
        else:
            np.testing.assert_array_max_ulp(got, want, maxulp=1)


# --- which depth frame is planned: the newest ready one ------------------------

def _inputs(masks=None):
    """A PlanningNode with only what the input callbacks and _take_ready touch."""
    import threading
    from types import SimpleNamespace
    node = PlanningNode.__new__(PlanningNode)
    node._inputs = threading.Condition()
    node._pending, node._poses, node._masks = {}, {}, masks

    def msg(ns):
        return SimpleNamespace(ns=ns, header=SimpleNamespace(
            stamp=SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)))

    def take():
        with node._inputs:
            got = node._take_ready()
        return None if got is None else (got[0].ns, got[1].ns)
    return node, msg, take


def test_the_newest_ready_frame_is_taken_and_older_ones_dropped():
    node, msg, take = _inputs()
    for ns in (100, 200):
        node._on_pose(msg(ns))
        node._on_depth(msg(ns))
    assert take() == (200, 200)
    assert node._pending == {}


def test_a_frame_waits_for_its_pose_instead_of_being_replaced():
    # A frame whose pose is still on its way must not be pushed out by the next frame,
    # or every frame can be pushed out the same way.
    node, msg, take = _inputs()
    node._on_depth(msg(100))
    node._on_depth(msg(200))
    assert take() is None
    node._on_pose(msg(100))
    assert take() == (100, 100)
    node._on_pose(msg(200))
    assert take() == (200, 200)


def test_a_frame_waits_for_its_mask_while_the_detector_runs():
    from tinynav.core.occupancy_layers import DetectionMasks
    from tinynav.core.planning_node import MASK_WAIT_NS
    masks = DetectionMasks(['person'], [])
    mask = np.zeros((4, 4), np.uint8)
    masks.add_classes(0, {})
    masks.add_mask(0, mask)                                    # the detector is running
    node, msg, take = _inputs(masks)
    s = 400_000_000                                            # well past MASK_MATCH_NS
    node._on_pose(msg(s))
    node._on_depth(msg(s))
    assert take() is None                                      # its mask is not here yet
    masks.add_classes(s, {})
    masks.add_mask(s, mask)
    assert take() == (s, s)
    # A mask that never comes is waited for MASK_WAIT_NS of pose stamps, no longer.
    t = s + 80_000_000
    node._on_pose(msg(t))
    node._on_depth(msg(t))
    assert take() is None
    node._on_pose(msg(t + MASK_WAIT_NS + 1))
    assert take() == (t, t)


def test_a_silent_detector_is_not_waited_for():
    from tinynav.core.occupancy_layers import DetectionMasks
    node, msg, take = _inputs(DetectionMasks(['person'], []))
    node._on_pose(msg(100))
    node._on_depth(msg(100))
    assert take() == (100, 100)


def test_the_planning_thread_plans_what_the_callbacks_file():
    import threading
    node, msg, _ = _inputs()
    planned = threading.Event()
    node.sync_callback = lambda d, o: planned.set()
    threading.Thread(target=node.plan_forever, daemon=True).start()
    node._on_pose(msg(100))
    node._on_depth(msg(100))
    assert planned.wait(5.0)

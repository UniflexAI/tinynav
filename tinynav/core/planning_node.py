"""Occupancy-grid + ESDF + trajectory-library planner.

The planner builds a rolling 3D occupancy grid from depth, derives a 2D
obstacle map + ESDF, samples a trajectory library, and selects the trajectory
that minimizes a cost of clearance + route adherence/progress (+ smoothness,
+ goal heading for turn-in-place candidates), subject to a hard collision filter
and a reverse gate. With no route available it falls back to distance-to-goal.
"""


import heapq
from collections import deque
import json
import time
import array
from functools import partial
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.experimental.events_executor import EventsExecutor
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from cv_bridge import CvBridge
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation
from dataclasses import replace
from numba import njit
import rclpy
import message_filters
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, HistoryPolicy, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, PointCloud
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, Header, Float32, String
from cv_bridge import CvBridge
from codetiming import Timer
from tinynav.core.learned import read_number, write_number
from tinynav.core.math_utils import quat_to_matrix, matrix_to_quat, msg2np, wrap_angle
from tinynav.core.robot_specs import (ROBOT_CONFIG, ObstacleConfig, FLOOR_CLEARANCE_M,
                                      footprint_scale_label, footprint_scale_valid,
                                      rig_footprint, FOOTPRINT_SCALE_DIRECTIONS,
                                      FOOTPRINT_SCALE_TOPIC, FOOTPRINT_SCALE_IN_USE_TOPIC,
                                      FOOTPRINT_TOPIC, SAFETY_RADIUS_TOPIC,
                                      SAFETY_RADIUS_IN_USE_TOPIC, safety_radius_in_use)

# === Helper functions ===
@njit(cache=True)
def run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution, filter_ground = False):
    """
    A "C-style" version of run_raycasting that uses explicit loops instead of
    NumPy vector operations, designed for optimal Numba performance.
    Reference: https://numba.readthedocs.io/en/stable/user/performance-tips.html#loops
    """
    occupancy_grid = np.zeros(grid_shape)
    depth_height, depth_width = depth_image.shape

    grid_shape_x, grid_shape_y, grid_shape_z = grid_shape
    origin_x, origin_y, origin_z = origin

    cam_orig_x = T_cam_to_world[0, 3]
    cam_orig_y = T_cam_to_world[1, 3]
    cam_orig_z = T_cam_to_world[2, 3]

    start_voxel_x = int(np.floor((cam_orig_x - origin_x) / resolution))
    start_voxel_y = int(np.floor((cam_orig_y - origin_y) / resolution))
    start_voxel_z = int(np.floor((cam_orig_z - origin_z) / resolution))

    for v in range(0, depth_height, step):
        for u in range(0, depth_width, step):
            d = depth_image[v, u]
            if (not np.isfinite(d)) or d <= 0:
                continue

            # Project to camera coordinates
            px = (u - cx) * d / fx
            py = (v - cy) * d / fy
            pz = d
            is_ground = py > 0

            # Transform to world coordinates (manual matrix multiplication)
            pw_x = T_cam_to_world[0, 0] * px + T_cam_to_world[0, 1] * py + T_cam_to_world[0, 2] * pz + T_cam_to_world[0, 3]
            pw_y = T_cam_to_world[1, 0] * px + T_cam_to_world[1, 1] * py + T_cam_to_world[1, 2] * pz + T_cam_to_world[1, 3]
            pw_z = T_cam_to_world[2, 0] * px + T_cam_to_world[2, 1] * py + T_cam_to_world[2, 2] * pz + T_cam_to_world[2, 3]

            # Calculate end voxel
            end_voxel_x = int(np.floor((pw_x - origin_x) / resolution))
            end_voxel_y = int(np.floor((pw_y - origin_y) / resolution))
            end_voxel_z = int(np.floor((pw_z - origin_z) / resolution))

            # Bresenham's line algorithm (simplified)
            diff_x = end_voxel_x - start_voxel_x
            diff_y = end_voxel_y - start_voxel_y
            diff_z = end_voxel_z - start_voxel_z

            steps = max(abs(diff_x), abs(diff_y), abs(diff_z))
            if steps == 0:
                continue

            # Each voxel coordinate is monotone along the ray and the grid is a box, so a
            # ray that has left the grid never re-enters: stop there. A far point (open
            # ground, outdoors) would otherwise walk hundreds of voxels outside it.
            inside = False
            for i in range(steps + 1):
                t = i / steps
                interp_x = int(round(start_voxel_x + t * diff_x))
                interp_y = int(round(start_voxel_y + t * diff_y))
                interp_z = int(round(start_voxel_z + t * diff_z))

                if (0 <= interp_x < grid_shape_x and
                    0 <= interp_y < grid_shape_y and
                    0 <= interp_z < grid_shape_z):
                    occupancy_grid[interp_x, interp_y, interp_z] -= 0.05
                    inside = True
                elif inside:
                    break

            if (0 <= end_voxel_x < grid_shape_x and
                0 <= end_voxel_y < grid_shape_y and
                0 <= end_voxel_z < grid_shape_z):
                if filter_ground and is_ground:
                    pass
                else:
                    occupancy_grid[end_voxel_x, end_voxel_y, end_voxel_z] += 0.2

    # Explicit clipping loop
    for i in range(grid_shape_x):
        for j in range(grid_shape_y):
            for k in range(grid_shape_z):
                if occupancy_grid[i, j, k] < -0.1:
                    occupancy_grid[i, j, k] = -0.1
                elif occupancy_grid[i, j, k] > 0.1:
                    occupancy_grid[i, j, k] = 0.1

    return occupancy_grid


#: What one frame adds to a voxel it finds a point in, and takes from one it sees through.
FRAME_SAYS = 0.1


@njit(cache=True)
def _any_beyond(depth, v0, v1, u0, u1, d):
    for v in range(v0, v1 + 1):
        for u in range(u0, u1 + 1):
            if depth[v, u] > d:
                return True
    return False


@njit(cache=True)
def observe_voxels(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution,
                   ground_plane=None):
    """What one depth image says of each voxel, read at every `step`-th pixel: FRAME_SAYS where
    a point is, minus it where a ray through the voxel ends beyond it, else 0.

    **A point wins over the rays beside it.** A rail does not fill its voxel, and most of the
    rays through that voxel pass the rail (docs/planner-dwa.md in pilot).

    It looks up the rays of each voxel, the pixels within half of it of its centre, where
    `run_raycasting_loopy` walks each ray through the voxels: a third of the time.

    `ground_plane`: (nx, ny, nz, d, clearance), the frame's floor in camera axes with n
    toward the camera, so n.p + d is a point's height over it. A point within `clearance`
    of it, above or below, is not marked: below too, for a low platform taken as the floor
    still has the foot of its face.
    """
    grid = np.zeros(grid_shape)
    n_x, n_y, n_z = grid_shape
    origin_x, origin_y, origin_z = origin
    r = T_cam_to_world[:3, :3]
    cam_x, cam_y, cam_z = T_cam_to_world[0, 3], T_cam_to_world[1, 3], T_cam_to_world[2, 3]
    depth = depth_image[::step, ::step].copy()
    rows, cols = depth.shape
    fx, fy, cx, cy = fx / step, fy / step, cx / step, cy / step

    for v in range(rows):
        for u in range(cols):
            d = depth[v, u]
            if not np.isfinite(d) or d <= 0:
                depth[v, u] = 0.0
                continue
            px, py = (u - cx) * d / fx, (v - cy) * d / fy
            if ground_plane is not None and abs(
                    ground_plane[0] * px + ground_plane[1] * py + ground_plane[2] * d
                    + ground_plane[3]) < ground_plane[4]:
                continue
            i = int(np.floor((r[0, 0] * px + r[0, 1] * py + r[0, 2] * d + cam_x - origin_x) / resolution))
            j = int(np.floor((r[1, 0] * px + r[1, 1] * py + r[1, 2] * d + cam_y - origin_y) / resolution))
            k = int(np.floor((r[2, 0] * px + r[2, 1] * py + r[2, 2] * d + cam_z - origin_z) / resolution))
            if 0 <= i < n_x and 0 <= j < n_y and 0 <= k < n_z:
                grid[i, j, k] = FRAME_SAYS

    half = 0.5 * resolution
    for i in range(n_x):
        x = origin_x + (i + 0.5) * resolution - cam_x
        for j in range(n_y):
            y = origin_y + (j + 0.5) * resolution - cam_y
            for k in range(n_z):
                z = origin_z + (k + 0.5) * resolution - cam_z
                pz = r[0, 2] * x + r[1, 2] * y + r[2, 2] * z
                if pz <= half or grid[i, j, k] > 0.0:
                    continue
                # The voxel's half in samples: one half at least, so a far voxel still has the
                # ray nearest its centre.
                per_m = 1.0 / pz
                u = fx * per_m * (r[0, 0] * x + r[1, 0] * y + r[2, 0] * z) + cx
                wide = max(fx * per_m * half, 0.5)
                u0, u1 = max(int(np.ceil(u - wide)), 0), min(int(np.floor(u + wide)), cols - 1)
                if u0 > u1:
                    continue
                v = fy * per_m * (r[0, 1] * x + r[1, 1] * y + r[2, 1] * z) + cy
                high = max(fy * per_m * half, 0.5)
                v0, v1 = max(int(np.ceil(v - high)), 0), min(int(np.floor(v + high)), rows - 1)
                if _any_beyond(depth, v0, v1, u0, u1, pz + half):
                    grid[i, j, k] = -FRAME_SAYS
    return grid


def build_obstacle_map(occupancy_grid, origin, resolution, robot_z, config=None,
                       climb_region=None, step_m=0.3):
    """Obstacle = cells where occupied voxels span >= min_wall_span_m in z.
    The span filter only applies to cells whose lowest occupied voxel sits near
    the ground (within ground_band_m of robot_z_bottom): walls have large z-span
    while stair risers / ground bumps have small span. Cells whose occupancy
    starts above that ground band (floating / mid-height obstacles) use a
    single-voxel span threshold (resolution) just to reject single-voxel
    noise, so real low-profile obstacles are still kept.

    `climb_region`: optional (h,w) bool of cells on stairs or a ramp, where an obstacle is
    occupancy `step_m` above the ground the cell itself shows (docs/gotchas.md in pilot)."""
    config = config or ObstacleConfig()
    h, w, z_dim = occupancy_grid.shape
    z_world = origin[2] + (np.arange(z_dim) + 0.5) * resolution
    z_rel = z_world - robot_z
    z_mask = (z_rel >= config.robot_z_bottom) & (z_rel <= config.robot_z_top)

    obstacle = np.zeros((h, w), dtype=bool)
    if np.any(z_mask):
        band = occupancy_grid[:, :, z_mask]
        band_occ = band > config.occ_threshold
        has_occ = np.any(band_occ, axis=2)
        n_z = band_occ.shape[2]
        z_rel_band = z_rel[z_mask]
        z_idx = np.arange(n_z, dtype=np.float32)
        occ_high = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], -1).max(axis=2)
        occ_low = np.where(band_occ, z_idx[np.newaxis, np.newaxis, :], n_z).min(axis=2)
        z_span = (occ_high - occ_low) * resolution
        # relative height of the lowest occupied voxel in each cell
        low_z_rel = z_rel_band[np.clip(occ_low, 0, n_z - 1).astype(np.int64)]
        near_ground = low_z_rel <= config.robot_z_bottom + config.ground_band_m
        # ground-anchored cells: full span filter (wall vs stair/bump); floating
        # cells: single-voxel span filter just to reject noise
        span_ok = np.where(near_ground,
                           z_span >= config.min_wall_span_m,
                           z_span >= resolution)
        obstacle = stands = has_occ & span_ok
        if config.step_height_m > 0:
            # What tops out under the step height is floor the robot walks over.
            top_over_floor = (z_rel_band[np.clip(occ_high, 0, n_z - 1).astype(np.int64)]
                              - config.robot_z_bottom + FLOOR_CLEARANCE_M)
            obstacle = obstacle & (top_over_floor >= config.step_height_m)
        if climb_region is not None:
            # The ground is under everything seen in the cell, empty space too: nothing is
            # seen under a tread, the floor is seen under a railing's board. Where that
            # reaches the band's bottom it is the floor's.
            low = (np.abs(band) > config.occ_threshold).argmax(axis=2)
            top = z_rel_band[np.clip(occ_high, 0, n_z - 1).astype(np.int64)]
            rise = np.where(low == 0, top - config.robot_z_bottom + FLOOR_CLEARANCE_M,
                            (occ_high - low) * resolution)
            obstacle = np.where(climb_region, stands & (rise >= step_m), obstacle)

    if config.dilation_cells > 0 and np.any(obstacle):
        obstacle = binary_dilation(obstacle, iterations=config.dilation_cells)
    return obstacle


def mask_self(depth, config):
    """`depth` with the robot's own body (ObstacleConfig's self mask) set to 0, no
    return; `depth` itself when the mask is off."""
    corner = config.self_mask_left_frac < 1.0 and config.self_mask_top_frac < 1.0
    if not corner and config.min_depth_m <= 0.0:
        return depth
    depth = depth.copy()
    depth[depth < config.min_depth_m] = 0.0
    if corner:
        h, w = depth.shape[:2]
        depth[int(h * config.self_mask_top_frac):, int(w * config.self_mask_left_frac):] = 0.0
    return depth


#: The floor is fitted to the depth's lower FLOOR_FIT_ROWS of the image, 0.3-3 m away,
#: every FLOOR_FIT_STRIDE-th pixel: points within FLOOR_FIT_TOL_M of a plane are on it,
#: and it is the floor when FLOOR_FIT_MIN_SHARE of the points are and its normal is
#: within acos(FLOOR_FIT_MIN_UP) of the camera's down axis. FLOOR_FIT_ITERS planes are
#: tried, each scored on the same FLOOR_FIT_SCORED points.
FLOOR_FIT_ROWS, FLOOR_FIT_STRIDE, FLOOR_FIT_TOL_M = 0.4, 4, 0.03
FLOOR_FIT_MIN_SHARE, FLOOR_FIT_MIN_UP, FLOOR_FIT_ITERS, FLOOR_FIT_SCORED = 0.3, 0.8, 100, 1000


@njit(cache=True)
def _floor_points(depth, fx, fy, cx, cy):
    h, w = depth.shape
    out = np.empty((((h - 1) // FLOOR_FIT_STRIDE + 1) * ((w - 1) // FLOOR_FIT_STRIDE + 1), 3))
    n = 0
    for v in range(int(h * (1 - FLOOR_FIT_ROWS)), h, FLOOR_FIT_STRIDE):
        for u in range(0, w, FLOOR_FIT_STRIDE):
            z = depth[v, u]
            if 0.3 < z < 3.0:
                out[n, 0] = (u - cx) / fx * z
                out[n, 1] = (v - cy) / fy * z
                out[n, 2] = z
                n += 1
    return out[:n]


@njit(cache=True)
def _most_held_plane(p, threes, scored):
    """The plane through three of the points `p`, of the `threes` (3, k), that holds the most
    of the `scored` ones, fitted to every point on it: (its share of them, n, d)."""
    x, y, z = p[scored, 0].copy(), p[scored, 1].copy(), p[scored, 2].copy()
    most, normal, dist = 0, np.zeros(3), 0.0
    for k in range(threes.shape[1]):
        a, b, c = p[threes[0, k]], p[threes[1, k]], p[threes[2, k]]
        n = np.cross(b - a, c - a)
        norm = np.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
        if norm <= 1e-9:
            continue
        n /= norm
        d = -(n[0] * a[0] + n[1] * a[1] + n[2] * a[2])
        held = 0
        for i in range(len(x)):
            held += abs(n[0] * x[i] + n[1] * y[i] + n[2] * z[i] + d) < FLOOR_FIT_TOL_M
        if held > most:
            most, normal, dist = held, n, d
    if most == 0:
        return 0.0, normal, dist
    on = p[np.abs(normal[0] * p[:, 0] + normal[1] * p[:, 1] + normal[2] * p[:, 2] + dist) < FLOOR_FIT_TOL_M]
    middle = np.array([on[:, 0].mean(), on[:, 1].mean(), on[:, 2].mean()])
    on = on - middle
    normal = np.linalg.eigh(on.T @ on)[1][:, 0].copy()
    return most / len(x), normal, -(normal[0] * middle[0] + normal[1] * middle[1] + normal[2] * middle[2])


def fit_floor(depth, fx, fy, cx, cy, rng):
    """(n, d) of the floor the camera sees in this frame, in camera axes, n toward the
    camera (n.p + d is a point's height over it); None when no plane under the camera
    holds enough of the lower image (a wall close ahead, stairs, too few depth points)."""
    p = _floor_points(depth, fx, fy, cx, cy)
    if len(p) < 300:
        return None
    share, n, d = _most_held_plane(p, rng.integers(0, len(p), (3, FLOOR_FIT_ITERS)),
                                   rng.integers(0, len(p), min(len(p), FLOOR_FIT_SCORED)))
    if share < FLOOR_FIT_MIN_SHARE:
        return None
    if d < 0:
        n, d = -n, -d
    if -n[1] < FLOOR_FIT_MIN_UP:                       # camera y is down: the floor's normal points up, -y
        return None
    return n, d


@njit(cache=True)
def advance(pose7, turn, metres, travel):
    """`pose7` moved on in place: the body turns `turn` rad left about the camera's own
    vertical, then goes `metres` the way it travels, `travel` rad left of the way it
    points. The height stays."""
    s, c = np.sin(-0.5 * turn), np.cos(0.5 * turn)
    x, y, z, w = pose7[3], pose7[4], pose7[5], pose7[6]
    x, y, z, w = x * c - z * s, y * c + w * s, z * c + x * s, w * c - y * s
    pose7[3], pose7[4], pose7[5], pose7[6] = x, y, z, w
    right, ahead = -np.sin(travel) * metres, np.cos(travel) * metres
    pose7[0] += right * (1.0 - 2.0 * (y * y + z * z)) + ahead * 2.0 * (x * z + w * y)
    pose7[1] += right * 2.0 * (x * y + w * z) + ahead * 2.0 * (y * z - w * x)


@njit(cache=True)
def pose7_of(p, q):
    """The trajectory row entry of a position and a quaternion."""
    pose7 = np.empty(7)
    pose7[:3], pose7[3:] = p, q
    return pose7


@njit(cache=True)
def generate_trajectory_library_3d(
    num_samples=15, duration=3.0, dt=0.1,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1]),
    max_linear_vel=0.5, max_angular_vel=np.pi / 3,
    min_linear_vel=0.0, min_angular_vel=0.0, travel=0.0, reach=1e9,
):
    """Regular sampled lattice (forward-only), plus one standstill row.

    No turn-in-place rows: turning is generate_rotate_then_go's, which only offers a
    turn that ends in a way forward. No row turns slower than `min_angular_vel`
    either, the least the chassis executes: cmd_vel_control raises any slower turn
    to it, so such a row would be scored as a curve the robot does not drive.

    `travel` is the way the body goes off the way it points (Travel), `reach` the
    metres a row drives before it holds.
    """
    num_steps = int(duration / dt) + 1

    vx_max = max_linear_vel
    n_vx = max(3, int(num_samples / 2))
    n_omega = num_samples
    # Forward speeds the robot will actually hold, plus the standstill rows.
    # Sampling from 0 offered a creep band under the floor -- at vx_max 0.20 the
    # speeds were 0, 0.033, 0.067, ... and the cost minimum sat on 0.033, which
    # cmd_vel_control reads as a stop while `n_fwd_ok` counted it a way forward.
    # vx=0 stays for the standstill row.
    vx_lo = min_linear_vel if min_linear_vel < vx_max else vx_max
    vx_samples = np.empty(n_vx)
    vx_samples[0] = 0.0
    vx_samples[1:] = np.linspace(vx_lo, vx_max, n_vx - 1)
    omega_y_samples = np.linspace(-max_angular_vel, max_angular_vel, n_omega)

    num_samples = n_vx * n_omega

    trajectories = np.empty((num_samples, num_steps, 7))
    params = np.empty((num_samples, 2))

    k = -1
    for i_vx in range(n_vx):
        vx = vx_samples[i_vx]
        for i_omega in range(n_omega):
            omega_y = omega_y_samples[i_omega]
            if abs(omega_y) > 1e-9 and (vx < 1e-6 or abs(omega_y) < min_angular_vel):
                continue
            k += 1
            pose = pose7_of(init_p, init_q)
            for i in range(num_steps):
                if (i + 1) * vx * dt <= reach + 1e-9:
                    advance(pose, -omega_y * dt, vx * dt, travel)
                trajectories[k, i] = pose
            params[k, 0] = vx
            params[k, 1] = omega_y
    return trajectories[:k + 1], params[:k + 1]


#: Turns rotate-then-go offers: every 15 deg either way, 180 once.
ROTATE_DEG = np.array([d for d in range(-165, 181, 15) if d != 0], dtype=np.float64)
#: How far apart they are (rad).
ROTATE_STEP = float(np.deg2rad(np.diff(ROTATE_DEG).min()))
#: How far a turn in place has to be able to drive afterwards for it to be offered, timed at
#: turn_go_speeds' in strict follow, at the slowest speed else.
ROTATE_THEN_GO_M = 0.5


def turn_go_speeds(deltas, under_way, off_route, v_min, v_allow):
    """Strict follow: what each turn in place drives on at (m/s). `v_allow` for the one
    `under_way` (the last of `deltas`), and for all while the robot faces over 90 deg
    `off_route` (rad): slower, a robot that turns back drives off before it faces its route.
    `v_min` for the rest: at `v_allow` a turn is as quick as steering the same way while
    driving on, and the robot stops to turn all the time."""
    go = np.full(len(deltas), max(v_allow, v_min) if abs(off_route) > np.pi / 2 else v_min)
    if under_way:
        go[-1] = max(v_allow, v_min)
    return go


@njit(cache=True)
def generate_rotate_then_go(init_p, init_q, deltas_rad, turn_rate, go_speeds, go_m, dt, num_steps,
                            travel=0.0):
    """Per delta: turn in place by it at `turn_rate`, then straight ahead `go_m` at
    its own of `go_speeds`, then hold. Returns (trajectories, params, durations); params are
    (go speed, signed turn_rate) in the lattice's omega convention, durations the
    seconds the motion takes before the hold."""
    n = len(deltas_rad)
    trajectories = np.empty((n, num_steps, 7))
    params = np.empty((n, 2))
    durations = np.empty(n)
    for k in range(n):
        d = deltas_rad[k]
        sign = 1.0 if d > 0.0 else -1.0
        pose = pose7_of(init_p, init_q)
        turned, gone = 0.0, 0.0
        for i in range(num_steps):
            step = min(turn_rate * dt, abs(d) - turned)
            if step > 1e-9:
                advance(pose, -sign * step, 0.0, travel)
                turned += step
            elif gone < go_m:
                ds = min(go_speeds[k] * dt, go_m - gone)
                advance(pose, 0.0, ds, travel)
                gone += ds
            trajectories[k, i] = pose
        params[k, 0] = go_speeds[k]
        params[k, 1] = sign * turn_rate
        durations[k] = abs(d) / turn_rate + go_m / go_speeds[k]
    return trajectories, params, durations


#: The rows along the route: how far to its side each runs (m, left positive). They end
#: where the nav driver leads the robot back onto it (pilot's REPLAN_OFF_M).
_BESIDE = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
ROUTE_OFFSETS = np.concatenate([-_BESIDE[::-1], [0.0], _BESIDE])
#: They steer for a point this far ahead on it (s), and no nearer than this (m). Shorter
#: chases the gait's sway: at 1.5 s the robot started twice the turns.
ROUTE_AIM_S = 2.5
ROUTE_AIM_MIN_M = 0.4
#: The spacing of the line they follow.
ROUTE_STEP_M = 0.05


def route_ahead(route_xy, xy, target_xy, reach):
    """The route from abreast of `xy` on, `reach` metres at most, as points every
    ROUTE_STEP_M and the way it runs at each. Of a route that passes here twice it is the
    pass that leads to `target_xy`, a point of the route ahead of the robot."""
    route = np.asarray(route_xy, dtype=float)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(route, axis=0).T))])
    off = np.hypot(*(route - np.asarray(xy, dtype=float)).T)
    to_target = np.hypot(*(route - np.asarray(target_xy, dtype=float)).T)
    k = int(np.argmin(off))
    for j in np.flatnonzero(to_target <= to_target.min() + ROUTE_STEP_M):
        i0 = int(np.searchsorted(arc, arc[j] - 2 * reach))
        i = i0 + int(np.argmin(off[i0:j + 1]))
        if off[i] <= off[k] + ROUTE_STEP_M:
            k = i
            break
    s = np.arange(0.0, min(reach, arc[-1] - arc[k]) + ROUTE_STEP_M, ROUTE_STEP_M) + arc[k]
    at = lambda d: np.stack([np.interp(d, arc, route[:, c]) for c in (0, 1)], axis=1)
    # The way it runs over 0.3 m: a capture's points carry the gait's sway.
    run = at(s + 0.15) - at(s - 0.15)
    return at(s), np.arctan2(run[:, 1], run[:, 0])


@njit(cache=True)
def generate_route_rows(init_p, init_q, line, heads, offsets, speeds, turn_max, dt, num_steps,
                        travel, reach, cam_x, cam_y, cam_z):
    """Per speed, per offset: drive so that the camera runs along `line` (route_ahead's)
    that far to its left, turning at `turn_max` at most, holding at its end or after
    `reach` metres. Returns (trajectories, params), offsets the fastest index; params are
    (speed, mean turn rate over the first half second) in the lattice's omega convention,
    speed 0 where the line is already at its end."""
    n, m = len(speeds) * len(offsets), len(line)
    trajectories = np.empty((n, num_steps, 7))
    params = np.empty((n, 2))
    half = min(int(round(0.5 / dt)), num_steps - 1)
    r = 0
    for v in speeds:
        aim = max(v * ROUTE_AIM_S, ROUTE_AIM_MIN_M)
        for off in offsets:
            pose, k, moves = pose7_of(init_p, init_q), 0, False
            for i in range(num_steps):
                x, y = camera_of(pose, cam_x, cam_y, cam_z)
                near = (line[k, 0] - x) ** 2 + (line[k, 1] - y) ** 2
                for j in range(k + 1, min(m, k + 1 + int(1.0 / ROUTE_STEP_M))):
                    d = (line[j, 0] - x) ** 2 + (line[j, 1] - y) ** 2
                    if d < near:
                        near, k = d, j
                if k < m - 1 and (i + 1) * v * dt <= reach + 1e-9:
                    j = min(k + int(aim / ROUTE_STEP_M), m - 1)
                    dx = line[j, 0] - np.sin(heads[j]) * off - x
                    dy = line[j, 1] + np.cos(heads[j]) * off - y
                    away, w = (dx * dx + dy * dy) ** 0.5, 0.0
                    if away > 0.1:                      # nearer, its bearing is noise
                        err = wrapped(np.arctan2(dy, dx) - heading_of_pose7(pose) - travel)
                        w = (2.0 * v * np.sin(min(max(err, -np.pi / 2), np.pi / 2))
                             / max(away, aim))
                        w = min(max(w, -turn_max), turn_max)
                    advance(pose, w * dt, v * dt, travel)
                    moves = True
                trajectories[r, i] = pose
            turned = heading_of_pose7(trajectories[r, half]) - heading_of_pose7(trajectories[r, 0])
            params[r, 0] = v if moves else 0.0
            params[r, 1] = -wrapped(turned) / (half * dt)
            r += 1
    return trajectories, params


def _hold_to(trajectories, num_steps):
    """Pad each trajectory to `num_steps` by holding its last pose."""
    extra = num_steps - trajectories.shape[1]
    if extra <= 0:
        return trajectories
    return np.concatenate([trajectories, np.repeat(trajectories[:, -1:], extra, axis=1)], axis=1)


#: The reverse rows: straight back at REVERSE_SPEED for the rollout, and, for when that
#: is in collision, straight back at REVERSE_CAREFUL_SPEED for REVERSE_CAREFUL_M and
#: then holding. cmd_vel_control drives a reverse at the planned speed, capped at its
#: max_reverse_speed.
REVERSE_SPEED = 0.3
REVERSE_CAREFUL_SPEED = 0.15
REVERSE_CAREFUL_M = 0.3


def _straight_back(init_p, init_q, speed, length_m, dt, num_steps):
    q = quat_to_matrix(init_q)
    back = q @ np.array([0.0, 0.0, -1.0])
    gone = np.minimum(speed * dt * np.arange(1, num_steps + 1), length_m)
    traj = np.empty((num_steps, 7), dtype=np.float64)
    traj[:, :3] = init_p + gone[:, None] * back
    traj[:, 2] = init_p[2]
    traj[:, 3:] = matrix_to_quat(q)
    return traj


def generate_predefined_trajectory_vocabularies(
    duration=3.0, dt=0.1,
    init_p=np.zeros(3), init_q=np.array([0, 0, 0, 1])
):
    """The reverse rows (REVERSE_SPEED, REVERSE_CAREFUL_SPEED): (trajectories, params)."""
    num_steps = int(duration / dt) + 1
    trajectories = np.stack([
        _straight_back(init_p, init_q, REVERSE_SPEED, REVERSE_SPEED * duration, dt, num_steps),
        _straight_back(init_p, init_q, REVERSE_CAREFUL_SPEED, REVERSE_CAREFUL_M, dt, num_steps),
    ])
    params = np.array([[-REVERSE_SPEED, 0.0], [-REVERSE_CAREFUL_SPEED, 0.0]])
    return trajectories, params


def admit_reverse(scores, params, should_reverse, checked=False):
    """`scores` with exactly one reverse row open while the gate is armed, and none
    while it is not: the full reverse when it is clear, else the careful one, which
    is open whatever it hits -- a robot armed to back off with its nose on an obstacle
    cell otherwise has every row in collision and stands there (122, 2026-10-12).
    `checked` keeps the careful row's own score instead: a back-off with the front
    clear (the no-progress one) does not back into what is behind."""
    scores = np.array(scores, dtype=float)
    full = np.flatnonzero(np.isclose(params[:, 0], -REVERSE_SPEED))
    careful = np.flatnonzero(np.isclose(params[:, 0], -REVERSE_CAREFUL_SPEED))
    if not should_reverse or np.isfinite(scores[full]).all():
        scores[careful] = np.inf
    elif not checked:
        scores[careful] = 0.0
    return scores


#: The occupancy grid's per-frame rule: decay, then the hits, clipped. Free floors at
#: -0.2, not -0.1: a voxel seen free is occupied on its third hit, and a moving person's
#: trail peaks at half the value, so it fades twice as fast where no ray clears it.
GRID_DECAY, GRID_FREE_FLOOR, GRID_CEIL = 0.99, -0.2, 0.2


@njit(cache=True)
def add_frame(grid, seen, under, under_decay):
    """`seen` (observe_voxels') into the occupancy grid, in place. The columns `under` the body
    fade by `under_decay` besides.

    A point in a voxel nothing was known of (0) counts as in one seen free once: it is an
    obstacle when the next frame finds it too. The grid itself must not start below 0, which
    `build_obstacle_map` would read as seen."""
    n_x, n_y, n_z = grid.shape
    for i in range(n_x):
        for j in range(n_y):
            for k in range(n_z):
                v, says = grid[i, j, k], seen[i, j, k]
                if v == 0.0 and says > 0.0:
                    v = -FRAME_SAYS
                v *= GRID_DECAY
                if under[i, j]:
                    v *= under_decay
                grid[i, j, k] = min(max(v + says, GRID_FREE_FLOOR), GRID_CEIL)


@njit(cache=True)
def lengths(trajectories):
    """How far each row goes (m)."""
    out = np.zeros(len(trajectories))
    for r in range(len(trajectories)):
        for i in range(1, trajectories.shape[1]):
            dx = trajectories[r, i, 0] - trajectories[r, i - 1, 0]
            dy = trajectories[r, i, 1] - trajectories[r, i - 1, 1]
            out[r] += (dx * dx + dy * dy) ** 0.5
    return out


@njit(cache=True)
def heading_of_pose7(pose7):
    """World heading (rad) of a trajectory pose: its body +Z axis -- this stack's
    forward -- projected onto world XY.

    `math_utils.heading_of` is the same convention off a rotation matrix and says why
    it may only live in one place; this is its njit-able form for the pose7 rows the
    lattice carries, and the callback below calls it too so there is one copy.
    """
    qx, qy, qz, qw = pose7[3], pose7[4], pose7[5], pose7[6]
    return np.arctan2(2.0 * (qy * qz - qw * qx), 2.0 * (qx * qz + qw * qy))


@njit(cache=True)
def wrapped(a):
    """`math_utils.wrap_angle` in njit form."""
    return np.arctan2(np.sin(a), np.cos(a))


@njit(cache=True)
def angle_between(a, b):
    """|a - b| folded into [0, pi]."""
    return abs(wrapped(a - b))


#: How short the way forward has to be for the reverse family to be armed, and how
#: far it has to open back up before it disengages -- the model's (RobotConfig
#: reverse_enter_m / reverse_exit_m). Upstream's pair is 0.30/0.45; the default entry
#: is 0.10, and the exit keeps upstream's 1.5x so the band is a band.
REVERSE_ENTER_M = ROBOT_CONFIG.reverse_enter_m
REVERSE_EXIT_M = ROBOT_CONFIG.reverse_exit_m


def reverse_armed(front_clearance, resolution, engaged=False):
    """The reverse family is armed by the wall being close enough to back off.

    Never on "no forward row is clear": with turn-in-place rows clear the robot turns
    out instead of backing out.

    Half a cell of slack because `front_clearance` counts grid steps: it lands on
    multiples of `resolution` and so never exactly on a threshold in metres. 6 * 0.05
    is 0.30000000000000004, above 0.30, which shut this gate at its own number -- 720
    frames of `front_clr=0.30 should_reverse=False` on 122 on 2026-09-16, the robot
    stationary in front of something 0.30 m away for five minutes. The slack is under
    one step, so it admits the step nearest the threshold and no further one.
    """
    threshold = REVERSE_EXIT_M if engaged else REVERSE_ENTER_M
    return front_clearance <= threshold + resolution / 2


#: No progress: driving to a goal and moved less than STALL_M in STALL_S. The first
#: time at a spot it backs off REVERSE_CAREFUL_M the way it came (or STALL_S if it
#: cannot get that far); the next stall within REVERSE_CAREFUL_M of that spot pushes
#: straight on at PUSH_SPEED for PUSH_S instead, then the two alternate there. It
#: catches what the reverse gate cannot: a leg on an obstacle the grid has decayed out
#: of the blind spot under the camera, a foot slipping, every row blocked by cells
#: under the body while the front reads clear. A back-off alone does not get a slipping
#: B2 up a slope: it walks back into the same slip, where an operator's push does.
STALL_S = 5.0
STALL_M = 0.10
PUSH_SPEED = 0.5
PUSH_S = 1.5
#: The way back keeps a recorded pose only if it is this much farther from where the
#: back-off starts than the last one kept: slip jitter and the way the robot folded
#: back on itself are not retraced.
TRACK_STEP_M = 0.02
#: Frames of the robot's own poses kept for the way back.
TRACK_N = 300

STALL_BACK, STALL_PUSH = 'back', 'push'

#: This rig's learned travel angle, `rad` (left positive), carried from one nav goal's
#: process to the next.
TRAVEL_PATH = '/tinynav/tinynav_db/calib/travel_angle.json'


class Travel:
    """The way the body goes off the way the camera points, learned from odometry while
    it drives forward: a camera mounted a few degrees round, or a gait that walks to one
    side. Without it every row ends to one side of where the robot does -- 3.9 deg on one
    b2 is 7 cm at 2 s, always the same way (pilot's docs/planner-dwa.md)."""
    #: Metres of driving the angle is the average of, the later the heavier.
    METRES = 5.0
    #: Driven between two samples: about a gait cycle, whose sway is not the direction.
    STEP_M = 0.3
    #: Slower than this (m/s), or turning faster than this (rad/s), is not a sample.
    MIN_SPEED, MAX_TURN = 0.2, 0.1
    #: Further off its heading than this it is backing, pushed, or its odometry jumped.
    MAX_RAD = np.deg2rad(10.0)
    SAVE_S = 5.0

    def __init__(self, path=TRAVEL_PATH):
        self._path = path
        saved = read_number(path, 'rad')
        known = saved is not None and abs(saved) <= self.MAX_RAD
        self.angle = saved if known else 0.0
        self._driven = self.METRES if known else 0.0    # what `angle` averages
        self._from = None     # (t, xy, heading) the next sample is measured from
        self._saved = (0.0, self.angle)

    def update(self, t, xy, heading, forward):
        """One planning frame: the control centre's `xy` and the camera's `heading` in the
        odometry frame at `t` (s); `forward` is whether a forward row is being driven."""
        if not forward:
            self._from = None
            return
        if self._from is None:
            self._from = (t, xy, heading)
            return
        t0, xy0, heading0 = self._from
        d, dt = xy - xy0, t - t0
        far = float(np.hypot(*d))
        if far < self.STEP_M and dt * self.MIN_SPEED < self.STEP_M:
            return
        self._from = (t, xy, heading)
        turned = wrap_angle(heading - heading0)
        if not (0.0 < dt and self.MIN_SPEED <= far / dt <= 2.0 * ROBOT_CONFIG.max_linear_vel
                and abs(turned) <= self.MAX_TURN * dt):
            return
        off = wrap_angle(np.arctan2(d[1], d[0]) - heading0 - turned / 2.0)
        if abs(off) > self.MAX_RAD:
            return
        self._driven = min(self._driven + far, self.METRES)
        self.angle += float(off - self.angle) * min(1.0, far / self._driven)
        if t - self._saved[0] >= self.SAVE_S and abs(self.angle - self._saved[1]) > 1e-3:
            self._saved = (t, self.angle)
            write_number(self._path, 'rad', self.angle)


def along_poses(init_p, init_q, xy, quats, speed, dt, num_steps):
    """A row through `xy` (k, 2) from `init_p` at `speed`, holding the last point; each
    pose takes the orientation of the nearest of `init_q` and `quats`."""
    pts = np.vstack([np.asarray(init_p, dtype=float)[:2], np.asarray(xy, dtype=float).reshape(-1, 2)])
    qs = np.vstack([np.asarray(init_q, dtype=float), np.asarray(quats, dtype=float).reshape(-1, 4)])
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    s = np.minimum(speed * dt * np.arange(1, num_steps + 1), cum[-1])
    traj = np.empty((num_steps, 7), dtype=np.float64)
    traj[:, 0] = np.interp(s, cum, pts[:, 0])
    traj[:, 1] = np.interp(s, cum, pts[:, 1])
    traj[:, 2] = init_p[2]
    traj[:, 3:] = qs[np.abs(cum[None, :] - s[:, None]).argmin(axis=1)]
    return traj


def straight_ahead(init_p, init_q, speed, length_m, dt, num_steps):
    """Straight forward at `speed` for `length_m`, then holding."""
    q = quat_to_matrix(init_q)
    gone = np.minimum(speed * dt * np.arange(1, num_steps + 1), length_m)
    traj = np.empty((num_steps, 7), dtype=np.float64)
    traj[:, :3] = init_p + gone[:, None] * (q @ np.array([0.0, 0.0, 1.0]))
    traj[:, 2] = init_p[2]
    traj[:, 3:] = matrix_to_quat(q)
    return traj


class Stall:
    """The no-progress state. `update` once a planning frame, every frame."""

    def __init__(self):
        self._start = None    # xy where the goal went live, until it has moved STALL_M
        self._armed = False
        self._anchor = None   # (t, xy): where progress was last measured from
        self._backing = None  # (t, xy): where the back-off started
        self._pushing = None  # t the push started
        self._last = None     # (xy, kind): the last stall here and what it did
        self._way = None      # (xy (k, 2), quats (k, 4)): the way back, farthest last
        self._track = deque(maxlen=TRACK_N)  # (xy, quat) of the robot centre, newest last

    def update(self, t, p, q, live, counting):
        """'' to plan as usual, STALL_BACK or STALL_PUSH. `t` in seconds, `p` the robot
        centre and `q` the camera orientation in the odometry frame (a relocalization
        does not move it).

        `live`: the plan is being driven to a goal -- nav on, not paused, not arrived,
        not strict follow's stop. Off ends a back-off or a push, and on again the robot
        has to move STALL_M before a stall counts: the chassis takes seconds to start
        walking. `counting`: live and not turning in place, which does not move `p`."""
        xy = np.asarray(p, dtype=float)[:2]
        self._track.append((xy, np.asarray(q, dtype=float)))
        if self._last is not None and np.hypot(*(xy - self._last[0])) > 2 * REVERSE_CAREFUL_M:
            self._last = None                 # moved on: a stall from here is a new spot
        if not live:
            self._start = self._anchor = self._backing = self._pushing = None
            self._armed = False
            return ''
        if self._backing is not None:
            t0, xy0 = self._backing
            far = np.hypot(*(self._way[0][-1] - xy0))
            if counting and np.hypot(*(xy - xy0)) < far - TRACK_STEP_M and t - t0 < STALL_S:
                return STALL_BACK
            self._backing = None
            self._anchor = (t, xy)
        if self._pushing is not None:
            if counting and t - self._pushing < PUSH_S:
                return STALL_PUSH
            self._pushing = None
            self._anchor = (t, xy)
        if not self._armed:
            if self._start is None:
                self._start = xy
            if np.hypot(*(xy - self._start)) < STALL_M:
                return ''
            self._armed, self._start = True, None
        if not counting:
            self._anchor = None
            return ''
        if self._anchor is None or np.hypot(*(xy - self._anchor[1])) >= STALL_M:
            self._anchor = (t, xy)
            return ''
        if t - self._anchor[0] < STALL_S:
            return ''
        self._anchor = None
        again = (self._last is not None and self._last[1] == STALL_BACK
                 and np.hypot(*(xy - self._last[0])) < REVERSE_CAREFUL_M)
        kind = STALL_PUSH if again else STALL_BACK
        self._last = (xy, kind)
        if kind == STALL_PUSH:
            self._pushing = t
        else:
            self._backing = (t, xy)
            self._way = self._way_back(xy, q)
        return kind

    def _way_back(self, xy0, q):
        """The recorded poses back from `xy0`, REVERSE_CAREFUL_M of them at most, each
        farther out than the last; straight back when there is no such track."""
        pts, quats, far, arc, prev = [], [], 0.0, 0.0, xy0
        for xy, qq in reversed(self._track):
            d = np.hypot(*(xy - xy0))
            if d < far + TRACK_STEP_M:
                continue
            arc += np.hypot(*(xy - prev))
            if arc > REVERSE_CAREFUL_M:
                break
            pts.append(xy)
            quats.append(qq)
            far, prev = d, xy
        if not pts:
            back = (quat_to_matrix(q) @ np.array([0.0, 0.0, -1.0]))[:2]
            back = back / max(np.hypot(*back), 1e-9)
            pts, quats = [xy0 + REVERSE_CAREFUL_M * back], [np.asarray(q, dtype=float)]
        return np.array(pts), np.array(quats)

    def way_back(self, p):
        """What is left of the way back from `p`: (xy, quats), possibly empty."""
        if self._backing is None:
            return np.zeros((0, 2)), np.zeros((0, 4))
        xy0 = self._backing[1]
        here = np.hypot(*(np.asarray(p, dtype=float)[:2] - xy0))
        keep = np.hypot(*(self._way[0] - xy0).T) > here
        return self._way[0][keep], self._way[1][keep]


@njit(cache=True)
def footprint_lattice(front_len, rear_len, half_w, radius):
    """Body-frame (forward, left) offsets covering the footprint, centre first.

    **Five points -- centre plus corners -- left a hole where it hurts most.** On a
    b2 (0.80 x 0.30 m) the middle of the front edge sat 0.15 m from either front
    corner, so an obstacle touching the robot's nose read min ESDF 0.15 m: above
    safety_radius, scored 0.0, ranked as open space. `_front_obstacle_dist` samples
    that midpoint and did see it, so the two halves of the planner disagreed by
    construction.

    A lattice of pitch (dx, dy) leaves every footprint point within
    sqrt((dx/2)^2 + (dy/2)^2) of a sample, so pitch <= radius*sqrt(2) makes "every
    sample clears radius" a proof that the whole footprint does. `radius` is
    RobotConfig.sample_radius, at most safety_radius.
    """
    pitch = radius * np.sqrt(2.0)
    n_long = int(np.ceil((front_len + rear_len) / pitch)) + 1
    n_lat = int(np.ceil((2.0 * half_w) / pitch)) + 1
    if n_long < 2:
        n_long = 2
    if n_lat < 2:
        n_lat = 2
    fwd = np.empty(n_long * n_lat + 1, dtype=np.float64)
    lat = np.empty(n_long * n_lat + 1, dtype=np.float64)
    # Index 0 is the centre and stays the centre: the route lookups read it.
    fwd[0] = 0.0
    lat[0] = 0.0
    n = 1
    for a in range(n_long):
        f = -rear_len + (front_len + rear_len) * a / (n_long - 1)
        for b in range(n_lat):
            l = -half_w + (2.0 * half_w) * b / (n_lat - 1)
            if f == 0.0 and l == 0.0:
                continue                      # already sample 0
            fwd[n] = f
            lat[n] = l
            n += 1
    return fwd[:n], lat[:n]


@njit(cache=True)
def camera_of(pose7, cam_x, cam_y, cam_z):
    """The camera's world xy at a trajectory pose, which is the control centre's: `cam_*`
    is the body offset of camera_to_robot_center."""
    qx, qy, qz, qw = pose7[3], pose7[4], pose7[5], pose7[6]
    return (pose7[0] + (1.0 - 2.0 * (qy * qy + qz * qz)) * cam_x
            + 2.0 * (qx * qy - qz * qw) * cam_y + 2.0 * (qx * qz + qy * qw) * cam_z,
            pose7[1] + 2.0 * (qx * qy + qz * qw) * cam_x
            + (1.0 - 2.0 * (qx * qx + qz * qz)) * cam_y + 2.0 * (qy * qz - qx * qw) * cam_z)


#: Where a row runs d m from an obstacle it is driven at d / ROOM_S: the faster, the
#: farther. The way a b2 drives on before it answers what it sees (just under 0.5 s, at
#: 0.78 of the speed it is asked; pilot's docs/planner-dwa.md).
ROOM_S = 0.37
#: The spacing of what follows a row (m).
ON_STEP_M = 0.1


@njit(cache=True)
def run_on(ends, metres, line, heads, travel, cam_x, cam_y, cam_z):
    """What follows each row: from its end `metres` on along `line` (route_ahead's), the
    camera as far beside it as the row left it. A pose every ON_STEP_M, the end itself
    first, then holding."""
    every = int(round(ON_STEP_M / ROUTE_STEP_M))
    n = int(np.ceil(metres.max() / ON_STEP_M)) + 1
    out = np.empty((len(ends), n, 7))
    for r in range(len(ends)):
        pose = ends[r].copy()
        x, y = camera_of(pose, cam_x, cam_y, cam_z)
        k = int(np.argmin((line[:, 0] - x) ** 2 + (line[:, 1] - y) ** 2))
        off = np.cos(heads[k]) * (y - line[k, 1]) - np.sin(heads[k]) * (x - line[k, 0])
        for i in range(n):
            if 0 < i <= metres[r] / ON_STEP_M + 1e-9 and k + every < len(line):
                k += every
                advance(pose, wrapped(heads[k] - travel - heading_of_pose7(pose)), 0.0, travel)
                x, y = camera_of(pose, cam_x, cam_y, cam_z)
                pose[0] += line[k, 0] - np.sin(heads[k]) * off - x
                pose[1] += line[k, 1] + np.cos(heads[k]) * off - y
            out[r, i] = pose
    return out


@njit(cache=True)
def pose_times(trajectories, rooms, asked, onward_rooms, dt, room_s, v_min, v_max, brake):
    """When the robot is at each pose of each row (s), and how much later than built each
    row is done. One that asks for `asked` m/s forward is driven at its `rooms` (m to the
    nearest obstacle at each pose) / `room_s` at most, braking in time for what comes, and
    so is what follows it (run_on's, `onward_rooms`), up to `v_max`: a slow row that ends in
    front of a narrow place is not through it."""
    n_rows, n = rooms.shape
    times = np.zeros((n_rows, n))
    late = np.zeros(n_rows)
    took = np.empty(n)
    for r in range(n_rows):
        took[:] = dt
        after = np.inf
        for i in range(onward_rooms.shape[1] - 1, 0, -1):
            if onward_rooms[r, i] == np.inf:                    # held: not on its way
                continue
            room = min(onward_rooms[r, i - 1], onward_rooms[r, i])
            v = min(max(room / room_s, v_min), v_max, after)
            after = (v * v + 2.0 * brake * ON_STEP_M) ** 0.5
            late[r] += ON_STEP_M / v - ON_STEP_M / v_max
        for i in range(n - 1, 0, -1):
            dx = trajectories[r, i, 0] - trajectories[r, i - 1, 0]
            dy = trajectories[r, i, 1] - trajectories[r, i - 1, 1]
            stride = (dx * dx + dy * dy) ** 0.5
            if asked[r] <= 0.0 or stride == 0.0:
                continue
            v = min(max(min(rooms[r, i - 1], rooms[r, i]) / room_s, v_min), asked[r], after)
            after = (v * v + 2.0 * brake * stride) ** 0.5
            took[i] = max(stride / v, dt)
        for i in range(1, n):
            times[r, i] = times[r, i - 1] + took[i]
        late[r] += times[r, n - 1] - (n - 1) * dt
    return times, late


def at_times(traj, times, dt):
    """`traj` with a pose every `dt`, from one whose poses are at `times`."""
    at = np.interp(np.arange(len(traj)) * dt, times, np.arange(len(traj)))
    i = np.minimum(at.astype(int), len(traj) - 2)
    f = (at - i)[:, None]
    out = traj[i] * (1.0 - f) + traj[i + 1] * f
    out[:, 3:] /= np.linalg.norm(out[:, 3:], axis=1, keepdims=True)
    return out


@njit(cache=True)
def held_from(traj, i):
    """Whether pose `i` of `traj` is the one before it, held."""
    if i == 0:
        return False
    for c in range(7):
        if traj[i, c] != traj[i - 1, c]:
            return False
    return True


@njit(cache=True)
def body_room(pose7, off_fwd, off_lat, ESDF_map, origin, resolution):
    """How far the body's samples (footprint_lattice's) at `pose7` are from an obstacle (m):
    0 with one of them on it, inf with none on the grid."""
    qx, qy, qz, qw = pose7[3], pose7[4], pose7[5], pose7[6]
    # world XY forward from quaternion (body +Z forward)
    fwd_x = 2.0 * (qx * qz + qw * qy)
    fwd_y = 2.0 * (qy * qz - qw * qx)
    n = (fwd_x * fwd_x + fwd_y * fwd_y) ** 0.5
    if n > 1e-6:
        fwd_x /= n
        fwd_y /= n
    else:
        fwd_x, fwd_y = 1.0, 0.0
    left_x = -fwd_y
    left_y = fwd_x
    rows, cols = ESDF_map.shape
    room = np.inf
    for k in range(len(off_fwd)):
        cx = pose7[0] + fwd_x * off_fwd[k] + left_x * off_lat[k]
        cy = pose7[1] + fwd_y * off_fwd[k] + left_y * off_lat[k]
        x_img = int((cx - origin[0]) / resolution)
        y_img = int((cy - origin[1]) / resolution)
        if 0 <= x_img < rows and 0 <= y_img < cols:
            room = min(room, ESDF_map[x_img, y_img])
            if room == 0.0:
                break
    return room


@njit(cache=True)
def rooms_along(trajectories, ESDF_map, origin, resolution, front_len, rear_len, half_w, sample_radius):
    """body_room at each pose of each row, inf at one that is held."""
    off_fwd, off_lat = footprint_lattice(front_len, rear_len, half_w, sample_radius)
    rooms = np.full(trajectories.shape[:2], np.inf)
    for t in range(len(trajectories)):
        for i in range(trajectories.shape[1]):
            if not held_from(trajectories[t], i):
                rooms[t, i] = body_room(trajectories[t, i], off_fwd, off_lat, ESDF_map, origin, resolution)
    return rooms


@njit(cache=True)
def score_trajectories_by_ESDF(trajectories, ESDF_map, path_dist_map, remaining_map,
                                route_heading_map, origin, resolution, safety_radius=0.1,
                                front_len=0.35, rear_len=0.35, half_w=0.15,
                                target_x=0.0, target_y=0.0, cam_x=0.0, cam_y=0.0, cam_z=0.0,
                                arrive_m=0.0, arrive_ticks=2, tick_steps=5, band=0.5,
                                has_route=True, dt=0.1, sample_radius=0.0, travel=0.0):
    """
    Score trajectories by ESDF clearance over the footprint, sampled on a lattice fine
    enough that no obstacle can hide between the samples (see below), plus two lookups
    against the global route (path_dist_map, remaining_map -- see build_route_fields),
    which share ESDF_map's shape, origin and resolution. The route and the target are
    where the camera went at the capture, so it is the camera (`cam_*`, the body offset of
    camera_to_robot_center) that is measured against them, and the way the body travels
    (`travel` off the way it points) that is compared with theirs.
    :return: per trajectory, the obstacle score (inf on collision), the step index of the
             minimum clearance, the worst (max) distance from the route over the whole
             trajectory, the route arc length still ahead of its end, and how far its end
             travels from the route's own direction there;
             then for the time cost: when map_node's arrival would fire (inf if it does
             not), and at the end the distance from the route, the way it travels off the
             bearing to the target, and the xy distance to it. Arrival is the target inside
             `arrive_m` of the camera or of the control centre, where the route has run
             out, for `arrive_ticks` samples `tick_steps` apart. Last, the clearance at
             each pose, (n_rows, n_poses), inf at one that is held and at those after the
             row's first collision, which are not looked at.
    """
    scores = []
    occ_points = []
    path_costs = []
    end_heading_errs = []
    end_remainings = []
    arrive_ts = []
    end_devs = []
    end_goal_errs = []
    end_goal_dxys = []
    rooms = np.full(trajectories.shape[:2], np.inf)
    ESDF_rows, ESDF_cols = ESDF_map.shape

    off_fwd, off_lat = footprint_lattice(front_len, rear_len, half_w,
                                         sample_radius if sample_radius > 0.0 else safety_radius)

    for t in range(len(trajectories)):
        traj = trajectories[t]
        min_dist_for_traj = float('inf')
        closest_step_for_traj = -1
        path_cost_max = 0.0
        path_cost_n = 0
        traveled_arc = 0.0
        start_remaining = 1e3
        cam_wx, cam_wy = camera_of(traj[0], cam_x, cam_y, cam_z)
        start_x_img = int((cam_wx - origin[0]) / resolution)
        start_y_img = int((cam_wy - origin[1]) / resolution)
        if 0 <= start_x_img < ESDF_rows and 0 <= start_y_img < ESDF_cols:
            start_remaining = float(remaining_map[start_x_img, start_y_img])
        arrive_t = np.inf
        inside_n = 0

        for i in range(len(traj)):
            x_world, y_world = traj[i, 0], traj[i, 1]
            if i > 0:
                dx = x_world - traj[i - 1, 0]
                dy = y_world - traj[i - 1, 1]
                traveled_arc += (dx * dx + dy * dy) ** 0.5
            cam_wx, cam_wy = camera_of(traj[i], cam_x, cam_y, cam_z)

            cam_i, cam_j = (int((cam_wx - origin[0]) / resolution),
                            int((cam_wy - origin[1]) / resolution))
            on_grid = 0 <= cam_i < ESDF_rows and 0 <= cam_j < ESDF_cols
            if on_grid:
                path_cost_max = max(path_cost_max, float(path_dist_map[cam_i, cam_j]))
                path_cost_n += 1

            # A held pose stands where its first sample was checked.
            if min_dist_for_traj > 0.0 and not held_from(traj, i):
                rooms[t, i] = body_room(traj[i], off_fwd, off_lat, ESDF_map, origin, resolution)
                if rooms[t, i] < min_dist_for_traj:
                    min_dist_for_traj = rooms[t, i]
                    closest_step_for_traj = i

            if arrive_m > 0.0 and i > 0 and i % tick_steps == 0 and arrive_t == np.inf:
                rem = float(remaining_map[cam_i, cam_j]) if on_grid else 1e3
                if start_remaining < 1e3:
                    rem = max(rem, start_remaining - traveled_arc)
                r2 = arrive_m * arrive_m
                if (((cam_wx - target_x) ** 2 + (cam_wy - target_y) ** 2 < r2
                     or (x_world - target_x) ** 2 + (y_world - target_y) ** 2 < r2)
                        and (not has_route or rem <= band)):
                    inside_n += 1
                    if inside_n >= arrive_ticks:
                        arrive_t = i * dt
                else:
                    inside_n = 0

        if path_cost_n > 0:
            path_costs.append(path_cost_max)
        else:
            path_costs.append(1e3)  # the whole trajectory left the grid

        cam_wx, cam_wy = camera_of(traj[-1], cam_x, cam_y, cam_z)
        end_x_img = int((cam_wx - origin[0]) / resolution)
        end_y_img = int((cam_wy - origin[1]) / resolution)
        end_way = heading_of_pose7(traj[-1]) + travel
        if 0 <= end_x_img < ESDF_rows and 0 <= end_y_img < ESDF_cols:
            end_remaining = float(remaining_map[end_x_img, end_y_img])
        else:
            end_remaining = 1e3

        # How far the trajectory ends up travelling from the way the route runs there.
        # Measured at the end cell, on the same body-+z-forward convention the rest of
        # this file uses. 0 when the end left the grid: an off-grid end is already
        # punished through path_cost/remaining, and a heading against a route we cannot
        # look up would be a number invented from nothing.
        end_heading_err = 0.0
        if 0 <= end_x_img < ESDF_rows and 0 <= end_y_img < ESDF_cols:
            end_heading_err = angle_between(end_way, route_heading_map[end_x_img, end_y_img])
        end_heading_errs.append(end_heading_err)
        if start_remaining < 1e3:
            end_remaining = max(end_remaining, start_remaining - traveled_arc)
        end_remainings.append(end_remaining)
        arrive_ts.append(arrive_t)
        end_dev = 1e3
        if 0 <= end_x_img < ESDF_rows and 0 <= end_y_img < ESDF_cols:
            end_dev = float(path_dist_map[end_x_img, end_y_img])
        end_devs.append(end_dev)
        to_x = target_x - cam_wx
        to_y = target_y - cam_wy
        end_goal_errs.append(angle_between(np.arctan2(to_y, to_x), end_way))
        end_goal_dxys.append((to_x * to_x + to_y * to_y) ** 0.5)

        if min_dist_for_traj < 1e-3:  # collision
            scores.append(float('inf'))
        elif min_dist_for_traj != float('inf'):
            if min_dist_for_traj > safety_radius:
                scores.append(0.0)
            else:
                max_steps = len(traj)
                decay_factor = (max_steps - closest_step_for_traj) / max_steps
                # Zeroed at safety_radius so the term is CONTINUOUS across the margin.
                # A bare 1/d steps from 0 to ~1/safety_radius there, and that step outweighs
                # every other term -- a cell flickering at the margin decides the pick.
                base_score = (1.0 / (min_dist_for_traj + 1e-3)
                              - 1.0 / (safety_radius + 1e-3))
                scores.append(decay_factor * base_score)
        else:
            scores.append(0.0)
        occ_points.append(closest_step_for_traj)
    return (scores, occ_points, path_costs, end_remainings, end_heading_errs,
            arrive_ts, end_devs, end_goal_errs, end_goal_dxys, rooms)


def roll_occupancy_grid(occupancy_grid, old_origin, new_origin, resolution):
    shift_m = new_origin - old_origin
    shift_voxels = np.round(shift_m / resolution).astype(int)
    if np.all(shift_voxels == 0):
        return occupancy_grid, old_origin
    rolled = np.roll(occupancy_grid, shift=tuple(-shift_voxels), axis=(0, 1, 2))
    x, y, z = occupancy_grid.shape
    if shift_voxels[0] > 0:
        rolled[-shift_voxels[0]:, :, :] = 0
    elif shift_voxels[0] < 0:
        rolled[:-shift_voxels[0], :, :] = 0
    if shift_voxels[1] > 0:
        rolled[:, -shift_voxels[1]:, :] = 0
    elif shift_voxels[1] < 0:
        rolled[:, :-shift_voxels[1], :] = 0
    if shift_voxels[2] > 0:
        rolled[:, :, -shift_voxels[2]:] = 0
    elif shift_voxels[2] < 0:
        rolled[:, :, :-shift_voxels[2]] = 0
    updated_origin = old_origin + shift_voxels * resolution
    return rolled, updated_origin


def footprint_cells(grid_xy_shape, origin, resolution, center_xy, fwd_xy, front_len, rear_len, half_w):
    """(x, y) bool mask of the grid cells whose centre lies inside the body rectangle."""
    xs = origin[0] + (np.arange(grid_xy_shape[0]) + 0.5) * resolution - center_xy[0]
    ys = origin[1] + (np.arange(grid_xy_shape[1]) + 0.5) * resolution - center_xy[1]
    dx, dy = np.meshgrid(xs, ys, indexing='ij')
    along = dx * fwd_xy[0] + dy * fwd_xy[1]
    across = -dx * fwd_xy[1] + dy * fwd_xy[0]
    return (along >= -rear_len) & (along <= front_len) & (np.abs(across) <= half_w)


#: A map's footprint_scale factor outlives its last message by this long, in each
#: direction on its own. The pilot plugin `footprint` sends the loaded map's every
#: second, so a dead sender cannot leave a map's scale on.
MAP_FOOTPRINT_SCALE_TTL_S = 3.0


def footprint_scale_in_use(map_scale, map_fresh, rig_scale):
    """One direction's footprint_scale factor collision checking uses: the map's while
    it is fresh and a factor (footprint_scale_valid), else the rig's in that
    direction -- ROBOT_CONFIG.footprint_scale, from the rig's calibration file. The
    map's arrives as a Float32, so it is rounded back to the 0.05 steps it was set in
    rather than carrying float32's tail into the outline and the logs."""
    if map_fresh and footprint_scale_valid(map_scale):
        return round(float(map_scale), 4)
    return float(rig_scale)


#: The nav node's arrival (tinynav-pilot's nav_node; its test_arrival_contract holds
#: these to it) at a tighter radius, its ticks at its 0.1 s nav tick: a row counts as
#: arriving only well inside where the nav node ends the leg. The body's half-width,
#: not the collision footprint's: footprint_scale must not move where a POI is reached.
ARRIVE_M = ROBOT_CONFIG.planned_arrival_radius
ARRIVE_TICKS = 1
ARRIVE_TICK_S = 0.1
#: Route metres one unit of clearance score is worth.
CLEARANCE_M = 2.0
#: Rows this close to the fastest count as equally fast; the least motion among them wins.
TIE_S = 0.15


def select_by_time(vx, yaw, scores, arrive_t, end_rem, end_dev, end_rerr, end_gerr,
                   end_gdxy, here_arrived, has_route, should_reverse, v, w, carrot_rem, t_end,
                   carry=-1, last_yaw=0.0, stand_still=False):
    """Index of the row with the least time to go: when map_node's arrival fires, or the
    row's own duration `t_end` plus the distance left to the carrot at `v`, `end_dev` off
    the route included, and the heading left at `w` (a row past the carrot along the route
    gains what it went beyond it), plus, for a row that does not arrive, its clearance
    score as CLEARANCE_M of route each. An arriving row is not charged it: a POI stands by
    a wall more often than not, the turn into it swings the body a few cm nearer, and 1/d
    makes those cm outweigh the whole approach, so a straight row past the POI won.
    Collision still excludes a row. The reverse gate filters, and so does standing still
    while another row is open, unless the robot is already inside the arrival radius.
    Arrays are per row; `scores` inf is a collision.

    Among the rows within TIE_S of the fastest, the `carry` row (last frame's choice
    carried forward, -1 for none) wins outright; otherwise the least motion, then a
    yaw that does not reverse `last_yaw`, then the time.

    `stand_still` (strict follow, the route is blocked) overrides all of it: the
    standstill row, which the lattice always carries."""
    still = (np.abs(vx) <= 1e-3) & (np.abs(yaw) < 1e-3)
    if stand_still:
        return int(np.flatnonzero(still)[0])
    free = np.isfinite(scores)
    ok = free & ((vx < 0.0) == should_reverse)
    if (ok & ~still).any() and not here_arrived:
        ok &= ~still
    if not ok.any():
        ok = free
    if has_route:
        # Time to the carrot: to it and facing it, until a row has gone past it
        # along the route -- then what it has gained beyond it, along the route and
        # facing the way the route runs. `carrot_rem` is the route left at the carrot.
        past = end_rem < carrot_rem
        d = np.where(past, end_rem - carrot_rem, end_gdxy) + end_dev
        h = np.where(past, end_rerr, end_gerr)
    else:
        d, h = end_gdxy, end_gerr
    arrives = np.isfinite(arrive_t)
    t = np.where(arrives, arrive_t, t_end + d / v + h / w)
    t = np.where(ok, t + np.where(free & ~arrives, CLEARANCE_M * scores / v, 0.0), np.inf)
    tied = np.flatnonzero(t <= t.min() + TIE_S)
    if carry in tied and np.isfinite(t[carry]):
        return carry
    motion = np.abs(vx[tied]) / v + np.abs(yaw[tied]) / w
    flips = yaw[tied] * last_yaw < 0.0
    return int(tied[np.lexsort((t[tied], flips, motion))[0]])


def on_route_only(scores, offsets, arcs, stand):
    """Strict follow: `scores` with the `arcs` (the lattice's moving rows) closed while a
    row along the route is open, so what is on the route is passed at the least offset
    that clears it; with none open they are what goes round it. A robot that is to `stand`
    for it goes neither way: it comes up to it on the route itself. `offsets` is how far
    beside the route each row runs, nan for one that does not run along it."""
    if stand:
        return np.where(arcs | (np.abs(offsets) > 0.0), np.inf, scores)
    if np.isfinite(scores[np.isfinite(offsets)]).any():
        return np.where(arcs, np.inf, scores)
    return scores


def faces_route(scores, ends, start, offsets, arcs, is_turn, line, heads, travel, stand):
    """Strict follow: `scores` with the forward rows closed that face over 90 deg off the
    way the route runs (a turn in place against the route here, another row where it ends).
    With no row along the route open, or while the robot is to `stand` for what is on it, a
    turn in place may not face further off it than the robot does either: turned away, the
    camera no longer sees what is on the route, and noise there is never cleared. A robot
    that is further off already may turn back.
    `ends` (n, 3) x, y of the camera and heading, `start` the robot's own heading; `offsets`,
    `arcs` and `stand` as on_route_only's, `line` and `heads` route_ahead's."""
    k = np.argmin(np.hypot(ends[:, None, 0] - line[:, 0], ends[:, None, 1] - line[:, 1]), axis=1)
    off = np.abs(wrap_angle(ends[:, 2] + travel - heads[np.where(is_turn, 0, k)]))
    here = abs(wrap_angle(start + travel - heads[0]))
    along = np.isfinite(offsets)
    away = (arcs | is_turn | along) & (off > max(here, np.pi / 2) + 1e-3)
    scores = np.where(away, np.inf, scores)
    if stand or not np.isfinite(scores[along]).any():
        scores = np.where(is_turn & (off > here + 1e-3), np.inf, scores)
    return scores


def finish_turn_back(scores, carry, to, heads):
    """Strict follow, turning back: `scores` with every row closed but `carry`, what is left
    of the turn, while it is clear. Driving on before it ends, the robot swings to the far
    side of the route, as wide as speed / turn rate. `to` is the way it will travel then:
    not kept once the route ahead (`heads`) runs nowhere within ROTATE_STEP of it."""
    if not np.isfinite(scores[carry]) or np.abs(wrap_angle(to - heads)).min() >= ROTATE_STEP:
        return scores
    return np.where(np.arange(len(scores)) == carry, scores, np.inf)


@njit(cache=True)
def swings_past(trajectories, rows, line, limit, cam_x, cam_y, cam_z):
    """Per row, whether the camera comes further than `limit` from every point of `line`;
    False for those not in `rows`, which are not looked at."""
    past = np.zeros(len(trajectories), dtype=np.bool_)
    for r in range(len(trajectories)):
        if not rows[r]:
            continue
        for i in range(trajectories.shape[1]):
            x, y = camera_of(trajectories[r, i], cam_x, cam_y, cam_z)
            near = False
            for j in range(len(line)):
                if (x - line[j, 0]) ** 2 + (y - line[j, 1]) ** 2 <= limit * limit:
                    near = True
                    break
            if not near:
                past[r] = True
                break
    return past


def within_route(scores, trajectories, offsets, arcs, is_turn, line, head, cam, travel):
    """Strict follow: `scores` with the rows closed that swing further off the route than its
    outermost row runs, or than the robot is already. A row along the route is named for where
    it steers to: turning onto the route at speed it swings as wide as speed / turn rate.
    The lattice's rows (`arcs`) go round what is on the route, so theirs are closed only while
    the robot faces over 90 deg off it. Nothing is closed unless a turn in place that ends
    along the route is clear: with no room for one, the wide way round is the way."""
    ends = np.abs(wrap_angle(heading_of_pose7(trajectories[:, -1].T) + travel - head))
    if not np.isfinite(scores[is_turn & (ends < ROTATE_STEP / 2 + 1e-3)]).any():
        return scores
    cx, cy = camera_of(trajectories[:, 0].T, *cam)
    off = np.hypot(cx[:, None] - line[:, 0], cy[:, None] - line[:, 1]).min()
    here = abs(wrap_angle(float(heading_of_pose7(trajectories[0, 0])) + travel - head))
    rows = (np.isfinite(offsets) | (arcs & (here > np.pi / 2))) & np.isfinite(scores)
    wide = swings_past(trajectories, rows, line, max(off, ROUTE_OFFSETS[-1]) + ROUTE_STEP_M, *cam)
    return np.where(wide, np.inf, scores)


def carried_row(params, not_constant, vx, omega):
    """Index of this frame's lattice or reverse row that is last frame's (vx, omega)
    choice, or -1. A constant (vx, omega) row is the same motion from any pose, so
    it is matched, not rebuilt: same direction of travel and of turn, then the
    nearest omega, then the nearest vx (the speed cap moves the vx samples).
    `not_constant` marks the rows that are not (turns in place, rows along the route)."""
    same = (~not_constant & (np.sign(params[:, 0]) == np.sign(vx))
            & (np.sign(params[:, 1]) == np.sign(omega)))
    idx = np.flatnonzero(same)
    if not len(idx):
        return -1
    order = np.lexsort((np.abs(params[idx, 0] - vx), np.abs(params[idx, 1] - omega)))
    return int(idx[order[0]])


def turn_remainder(init_q, heading, step):
    """The turn still left from `init_q` to the world `heading` a turn row was turning
    to, as a generate_rotate_then_go delta; None once within `step` of it. A delta
    turns about camera +y, which is world yaw the other way, hence the sign."""
    rem = wrap_angle(heading - heading_of_pose7(np.concatenate([np.zeros(3), init_q])))
    return None if abs(rem) <= step else -rem


def route_left_at(route_xy, xy):
    """Route arc length left from the route point nearest `xy` to the route's end."""
    route_xy = np.asarray(route_xy, dtype=float)
    k = int(np.argmin(np.linalg.norm(route_xy - np.asarray(xy, dtype=float), axis=1)))
    return float(np.linalg.norm(np.diff(route_xy[k:], axis=0), axis=1).sum())


def route_blocked_ahead(ESDF_map, path_dist_map, remaining_map, rem_here, stop_rem, half_w):
    """Whether an obstacle is on the route between the robot and `stop_rem` metres before
    the route's end: a route cell in between has ESDF under `half_w`, so the body would
    not fit driving the route itself. `half_w`, not plus the safety radius: the
    route is where the capture drove, often closer to a wall than that. Route cells are
    the zeros of `path_dist_map` (build_route_fields); cells off the grid are not seen."""
    ahead = ((path_dist_map == 0.0) & (remaining_map <= rem_here)
             & (remaining_map >= stop_rem))
    return bool((ESDF_map[ahead] < half_w).any())


@njit(cache=True)
def _grid_dijkstra(free, seed_i, seed_j, seed_m, need_i, need_j, resolution):
    """Metres from the seeds (cells, each at its own starting distance) to each cell
    through `free` cells, 8-connected. Stops once every `need` cell is settled: only
    those are exact, the rest may be inf."""
    H, W = free.shape
    dist = np.full((H, W), np.inf)
    want = np.zeros((H, W), dtype=np.bool_)
    left = 0
    for k in range(len(need_i)):
        if not want[need_i[k], need_j[k]]:
            want[need_i[k], need_j[k]] = True
            left += 1
    heap = [(0.0, 0, 0)]                # numba types the list from its first item
    heap.pop()
    for k in range(len(seed_i)):
        dist[seed_i[k], seed_j[k]] = seed_m[k]
        heapq.heappush(heap, (seed_m[k], seed_i[k], seed_j[k]))
    diag = resolution * 2.0 ** 0.5
    while len(heap) > 0 and left > 0:
        d, i, j = heapq.heappop(heap)
        if d > dist[i, j]:
            continue
        if want[i, j]:
            want[i, j] = False
            left -= 1
        for di in range(-1, 2):
            for dj in range(-1, 2):
                if di == 0 and dj == 0:
                    continue
                a, b = i + di, j + dj
                if a < 0 or a >= H or b < 0 or b >= W or not free[a, b]:
                    continue
                nd = d + (diag if di != 0 and dj != 0 else resolution)
                if nd < dist[a, b]:
                    dist[a, b] = nd
                    heapq.heappush(heap, (nd, a, b))
    return dist


@njit(cache=True)
def _first_leg(dist, free, i, j, resolution):
    """The farthest cell down `dist`'s steepest descent from (i, j) that (i, j) still
    sees in a straight line over `free` cells: where the way round first turns. (i, j)
    itself when it is where the descent ends."""
    H, W = free.shape
    diag = resolution * 2.0 ** 0.5
    li, lj = i, j
    ci, cj = i, j
    while True:
        bi, bj, best = -1, -1, dist[ci, cj]
        for di in range(-1, 2):
            for dj in range(-1, 2):
                a, b = ci + di, cj + dj
                if (di == 0 and dj == 0) or a < 0 or a >= H or b < 0 or b >= W:
                    continue
                nd = dist[a, b] + (diag if di != 0 and dj != 0 else resolution)
                if dist[a, b] < dist[ci, cj] and nd <= best + 1e-9:
                    bi, bj, best = a, b, nd
        if bi < 0:
            return li, lj
        ci, cj = bi, bj
        n = 2 * max(abs(ci - i), abs(cj - j))
        for k in range(1, n):
            a = int(i + 0.5 + (ci - i) * k / n)
            b = int(j + 0.5 + (cj - j) * k / n)
            if not free[a, b]:
                return li, lj
        li, lj = ci, cj


def distance_to_target(free, origin, resolution, target_xy, nearest, need_i, need_j):
    """A grid of metres to `target_xy` through `free` cells, 8-connected, exact at the
    `need` cells (inf where they cannot reach it; other cells may be inf). A target off the grid is
    reached through the grid's free edge cells, each seeded with its straight distance to
    it; a target on a cell that is not free, through the free cell nearest it --
    `nearest`, the (rows, cols) index arrays `distance_transform_edt(~free,
    return_indices=True)` gives."""
    H, W = free.shape
    ti, tj = int((target_xy[0] - origin[0]) / resolution), int((target_xy[1] - origin[1]) / resolution)
    if 0 <= ti < H and 0 <= tj < W:
        fi, fj = nearest[0][ti, tj], nearest[1][ti, tj]
        seeds = np.array([[fi, fj]])
        seed_m = np.array([np.hypot(fi - ti, fj - tj) * resolution])
    else:
        edge = np.zeros_like(free)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        seeds = np.argwhere(edge & free)
        xy = np.asarray(origin[:2]) + (seeds + 0.5) * resolution
        seed_m = np.linalg.norm(xy - np.asarray(target_xy[:2]), axis=1)
    return _grid_dijkstra(np.ascontiguousarray(free), seeds[:, 0].astype(np.int64),
                          seeds[:, 1].astype(np.int64), seed_m.astype(np.float64),
                          np.asarray(need_i, dtype=np.int64), np.asarray(need_j, dtype=np.int64),
                          float(resolution))


@njit(cache=True)
def sees_target(ends_xy, target_xy, free, origin, resolution, band):
    """Per row, whether the straight line from its end to the target stays on `free`
    cells but for its last `band` (a target beside an obstacle sits in that band).
    Off-grid stretches of the line count as clear."""
    H, W = free.shape
    ox, oy, tx, ty = origin[0], origin[1], target_xy[0], target_xy[1]
    reach = 0.0
    for e in ends_xy:
        reach = max(reach, np.sqrt((tx - e[0]) ** 2 + (ty - e[1]) ** 2))
    n = max(2, int(np.ceil(reach / (resolution / 2))) + 1)
    step = 1.0 / (n - 1)
    sees = np.ones(len(ends_xy), dtype=np.bool_)
    for r in range(len(ends_xy)):
        ex, ey = ends_xy[r, 0], ends_xy[r, 1]
        for k in range(n):
            t = 1.0 if k == n - 1 else k * step
            x, y = ex + t * (tx - ex), ey + t * (ty - ey)
            if not (ox <= x < ox + H * resolution and oy <= y < oy + W * resolution):
                continue
            i, j = min(int((x - ox) / resolution), H - 1), min(int((y - oy) / resolution), W - 1)
            if not free[i, j] and np.sqrt((x - tx) ** 2 + (y - ty) ** 2) > band:
                sees[r] = False
                break
    return sees


def around_obstacles(ends_xy, end_headings, straight, bearing_err, scores, target_xy, free,
                     origin, resolution, band):
    """Per row, the distance from its end to the target through `free` cells -- those the
    body fits by its narrowest (`band` clear of an obstacle), so turning room is left to
    the rows' own footprint check -- and the heading error to the way there. A row that
    sees the target (`sees_target`) keeps `straight` and `bearing_err`; one that does not
    reads the field, never under `straight`, and is measured against the bearing to where
    that way first turns (`_first_leg`). The field is
    built only when a collision-free row is out of sight. A field that reaches no
    collision-free row leaves every row `straight`: a target walled off on this grid is
    more often noise or a way round off it than a dead end; otherwise a row the field
    does not reach gets 1e3."""
    ends_xy = np.asarray(ends_xy, dtype=float)
    straight = np.asarray(straight, dtype=float)
    target = np.asarray(target_xy[:2], dtype=float)
    ok = np.isfinite(scores)
    sight = sees_target(ends_xy, target, free, np.asarray(origin, dtype=float), resolution, band)
    blind = ok & ~sight
    if not blind.any():
        return straight, bearing_err
    _, (ni, nj) = distance_transform_edt(~free, return_indices=True)
    e = np.clip(((ends_xy - np.asarray(origin[:2])) / resolution).astype(int), 0,
                np.array(free.shape) - 1)
    fi, fj = ni[e[:, 0], e[:, 1]], nj[e[:, 0], e[:, 1]]
    field = distance_to_target(free, origin, resolution, target, (ni, nj), fi[blind], fj[blind])
    out = straight.copy()
    out[blind] = np.maximum(field[fi[blind], fj[blind]]
                            + np.hypot(fi - e[:, 0], fj - e[:, 1])[blind] * resolution,
                            straight[blind])
    if not np.isfinite(out[ok]).any():
        return straight, bearing_err
    err = np.array(bearing_err, dtype=float)
    org = np.asarray(origin[:2], dtype=float)
    for k in np.flatnonzero(blind & np.isfinite(out)):
        li, lj = _first_leg(field, free, fi[k], fj[k], resolution)
        if (li, lj) != (fi[k], fj[k]):
            to = org + (np.array([li, lj]) + 0.5) * resolution - ends_xy[k]
            err[k] = angle_between(np.arctan2(to[1], to[0]), end_headings[k])
    return np.where(np.isfinite(out), out, 1e3), err


def build_route_fields(route_xy, shape, origin, resolution):
    """
    Rasterize a route into the lookup maps read by the DWA scoring, so scoring costs
    one array lookup per trajectory point instead of a search over route points.
    :param route_xy: (N, 2) route in world xy, e.g. map_node's global plan transformed
                     into this node's world/odom frame -- the path is already clean of
                     static obstacles by construction, this just makes it queryable.
    :return: (path_dist_map, remaining_map, route_heading_map, has_route). path_dist_map
             is the distance in m from each cell to the nearest route cell, remaining_map
             is the route arc length still ahead, and route_heading_map is the direction
             the route runs there -- all three with off-route cells inheriting the value
             of their nearest route cell, from one EDT. The heading is what lets the
             scoring ask "is this trajectory pointing along the route": the bearing to
             the goal cannot answer that at a corner, where pointing at the goal IS
             cutting the corner.
    """
    path_dist_map = np.full(shape, 1e3, dtype=np.float32)
    remaining_map = np.full(shape, 1e3, dtype=np.float32)
    route_heading_map = np.zeros(shape, dtype=np.float32)
    if len(route_xy) < 2:
        return path_dist_map, remaining_map, route_heading_map, False

    rows, cols = shape
    route = np.asarray(route_xy, dtype=float)
    node_arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))))
    arc = float(node_arc[-1])
    if arc < 1e-9:
        return path_dist_map, remaining_map, route_heading_map, False

    # resample at half-cell steps so the rasterized line has no gaps for the EDT
    sample_arc = np.linspace(0.0, arc, int(np.ceil(arc / (0.5 * resolution))) + 1)
    sx = np.interp(sample_arc, node_arc, route[:, 0])
    sy = np.interp(sample_arc, node_arc, route[:, 1])
    r = ((sx - origin[0]) / resolution).astype(np.int64)
    c = ((sy - origin[1]) / resolution).astype(np.int64)
    inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
    if not np.any(inside):
        return path_dist_map, remaining_map, route_heading_map, False

    # Which way the route RUNS at each sample. Taken as the direction of the SEGMENT
    # the sample sits on, not as a gradient of the resampled points: the route is
    # piecewise linear, so the segment is the exact answer, and a gradient would smear
    # the two directions together across the corner cell -- the one place this field
    # exists to be sharp.
    seg = np.diff(route, axis=0)
    seg_of = np.clip(np.searchsorted(node_arc, sample_arc, side='right') - 1,
                     0, len(seg) - 1)
    tang = np.arctan2(seg[seg_of, 1], seg[seg_of, 0])

    route_mask = np.zeros(shape, dtype=bool)
    arc_map = np.zeros(shape, dtype=np.float32)
    heading_map = np.zeros(shape, dtype=np.float32)
    route_mask[r[inside], c[inside]] = True
    arc_map[r[inside], c[inside]] = sample_arc[inside]  # a cell crossed twice keeps the later arc
    heading_map[r[inside], c[inside]] = tang[inside]

    # One EDT, three fields: each off-route cell takes the arc and the direction of its
    # nearest route cell. A gather, not an average -- so the headings need no cos/sin
    # decomposition to survive the wrap at +/-pi.
    dist_cells, (near_r, near_c) = distance_transform_edt(~route_mask, return_indices=True)
    path_dist_map = (dist_cells * resolution).astype(np.float32)
    remaining_map = (arc - arc_map[near_r, near_c]).astype(np.float32)
    route_heading_map = heading_map[near_r, near_c]
    return path_dist_map, remaining_map, route_heading_map, True


def floor_pose(floor, R):
    """(pitch_deg, height_m) of a fitted floor `(n, d)` seen from a camera with world
    rotation `R`: its slope along the camera's heading, + rising ahead, and the camera's
    height over it. None without a floor."""
    if floor is None:
        return None
    n = R @ floor[0]
    fwd = R @ np.array([0.0, 0.0, 1.0])
    h = np.hypot(fwd[0], fwd[1])
    if h < 1e-6 or n[2] <= 0:
        return None
    slope = -(n[0] * fwd[0] + n[1] * fwd[1]) / h / n[2]
    return float(np.degrees(np.arctan(slope))), float(floor[1])


# === PlanningNode class ===
class PlanningNode(Node):
    """Occupancy-grid + ESDF + trajectory-library planner.

    Cost = clearance + distance-to-goal + smoothness + goal heading (stationary
    candidates only), subject to a hard collision filter and a reverse gate.
    """

    def __init__(self, node_name='planning_node'):
        super().__init__(node_name)
        cf, cr, ch = ROBOT_CONFIG.collision_footprint()
        self.get_logger().info(
            f"Robot: {ROBOT_CONFIG.name} (footprint fwd/rear/half-w "
            f"{ROBOT_CONFIG.front_len}/{ROBOT_CONFIG.rear_len}/{ROBOT_CONFIG.half_width}m, "
            f"collision x{footprint_scale_label(ROBOT_CONFIG.footprint_scale)} (front/rear/width) "
            f"{cf:.3f}/{cr:.3f}/{ch:.3f}m, "
            f"cam=({ROBOT_CONFIG.camera_fwd},{ROBOT_CONFIG.camera_left}), "
            f"safety_r={ROBOT_CONFIG.safety_radius}m, "
            f"z_band=[{ROBOT_CONFIG.obstacle.robot_z_bottom}, {ROBOT_CONFIG.obstacle.robot_z_top}]m, "
            f"step={ROBOT_CONFIG.obstacle.step_height_m}m)"
        )
        # The outline collision is checked over, from the rig's scale until a map sends
        # its own (footprint_scale_callback). Every check reads _collision_fp, so a
        # change of scale takes effect from the next planning cycle, in this process.
        self._use_footprint_scale(ROBOT_CONFIG.footprint_scale)
        self.bridge = CvBridge()
        self.path_pub = self.create_publisher(Path, '/planning/trajectory_path', 10)
        # Instantaneous (vx, omega) feedforward of the selected trajectory. cmd_vel_control
        # consumes this directly instead of reverse-engineering it from path poses.
        # angular.x is a backward-segment flag (the reverse vocabulary).
        # Open-space forward-speed target (capture-speed prior or vx_max fallback), so
        # cmd_vel_control caps to the same prior-driven ceiling instead of a static one.
        self.obstacle_mask_pub = self.create_publisher(OccupancyGrid, '/planning/obstacle_mask', 10)
        # the raw grid, for planning_vis_node's views
        self.occupancy_3d_pub = self.create_publisher(Image, '/planning/occupancy_3d', 10)
        # What the reverse gate decided, and what it cost. Published rather than only
        # logged so a tracer can keep it: container logs do not survive the round.
        self.gate_pub = self.create_publisher(String, '/planning/gate', 10)
        #: Upstream's hysteresis state: once reverse engages it stays engaged until the
        #: corridor opens past REVERSE_EXIT_M. It was lost in merge `3a69dbc`, whose
        #: subject says it brings in #247's reverse gate.
        self.reverse_engaged = False
        self._stall = Stall()
        self._travel = Travel()
        self._last_turn = False   # last frame chose a turn in place
        # The no-progress back-off counts only while cmd_vel_control drives the plan.
        self._nav_paused, self._nav_active = False, False
        _latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, '/nav/paused',
                                 lambda m: setattr(self, '_nav_paused', bool(m.data)), _latched)
        self.create_subscription(Bool, '/nav/active',
                                 lambda m: setattr(self, '_nav_active', bool(m.data)), _latched)
        self._last_hits = None   # what this frame said (observe_voxels), for the predicted clearance
        # One: planning takes the newest depth frame. It measured no shorter wait than two
        # (pilot's docs/obstacle-latency.md); kept by the operator's choice.
        latest_depth_only = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE
        )
        self._frame_end = None
        poses_covering_one_depth_frame = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE
        )
        self.depth_sub = message_filters.Subscriber(self, Image, '/slam/depth',
                                                    qos_profile=latest_depth_only)
        self.pose_sub = message_filters.Subscriber(self, Odometry, '/slam/odometry_visual',
                                                   qos_profile=poses_covering_one_depth_frame)

        self.ts = message_filters.TimeSynchronizer([self.depth_sub, self.pose_sub], queue_size=10)
        self.ts.registerCallback(self.sync_callback)
        self.camerainfo_sub = self.create_subscription(CameraInfo, '/camera/camera/infra2/camera_info', self.info_callback, 10)

        self.resolution = 0.05
        # Ground-anchored span filter (walls/bumps vs stair risers): it applies everywhere
        # outside a climb region, so its default is the same single-voxel noise floor as
        # the floating-obstacle check, to avoid filtering out real low/thin obstacles.
        # A ROS parameter, like the climb knobs below, so a site can retune from the
        # launch without a code edit.
        # Per robot, from robot_specs, with the site's override on top: upstream made
        # the config per-robot and this keeps that plumbing rather than building a
        # fresh one from class defaults.
        self.declare_parameter('min_wall_span_m',
                               ROBOT_CONFIG.obstacle.min_wall_span_m)
        self.obstacle_config = replace(
            ROBOT_CONFIG.obstacle,
            min_wall_span_m=float(self.get_parameter('min_wall_span_m').value))
        # Derive the grid's z extent and vertical offset from the obstacle band so
        # the grid covers exactly [robot_z_bottom, robot_z_top] relative to the camera.
        z_layers = int(round((self.obstacle_config.robot_z_top - self.obstacle_config.robot_z_bottom) / self.resolution))
        self.grid_shape = (100, 100, z_layers)
        self.z_grid_drop = -(self.obstacle_config.robot_z_top + self.obstacle_config.robot_z_bottom) / 2

        self.origin = np.array(self.grid_shape) * self.resolution / -2.
        # How far a row drives: the camera stands in the middle of the grid, and past its
        # edge a row's end is on neither the route nor the obstacles.
        self._reach_m = (min(self.grid_shape[:2]) / 2 - 2) * self.resolution
        self.step = 4
        self._floor_rng = np.random.default_rng(0)
        self._floor = None    # floor_pose of the last frame, for /planning/gate
        self._traj_dt = 0.1  # matches generate_trajectory_library_3d / vocab dt

        # --- Speed scaling by forward clearance (with reaction-latency compensation) ---
        # An obstacle ahead that is seen but not on the grid yet (_predicted_front_clearance)
        # lowers every row's peak speed, down to vx_min close to it. One on the grid does
        # not: a row that would touch it is not driven at all.
        # The open target itself is the capture-speed prior (see _open_target_speed) when
        # available, else vx_max -- so vx_max is the no-capture fallback, NOT the ceiling;
        # the prior may raise the target above it, up to vx_hard_max (hardware absolute).
        # Depth latency (~100ms) + raycast makes the effective clearance smaller than
        # measured, so the schedule discounts it by v*t_react (see _speed_from_clearance).
        self.declare_parameter('vx_max', ROBOT_CONFIG.open_linear_vel)  # open-space target when NO capture prior (fallback), per model
        self.declare_parameter('vx_hard_max', 1.0)   # absolute forward-speed ceiling (hardware)
        self.declare_parameter('vx_min', 0.2)        # creep speed in tight space (m/s)
        self.declare_parameter('clear_c0_m', 0.35)   # net clearance <= this -> only vx_min
        # Long enough to slow down at 0.6 m/s^2 for what comes into range far ahead: from
        # 1.0 m/s down to vx_min the linear schedule needs clear_open_m >= ~1.7.
        self.declare_parameter('clear_open_m', 1.8)  # net clearance >= this -> full open target
        # The front face sits ~2.5 m behind the grid's forward edge.
        self.declare_parameter('clear_scan_m', 2.4)  # forward clearance scan cap (m)
        self.declare_parameter('t_react_s', 0.2)     # perception+plan latency (s)
        # Extra per-frame decay on cells under the footprint, on top of the global 0.99.
        self.declare_parameter('footprint_decay', 0.9)
        self._vx_max = float(self.get_parameter('vx_max').value)
        self._vx_hard_max = float(self.get_parameter('vx_hard_max').value)
        self._vx_min = float(self.get_parameter('vx_min').value)
        self._clear_c0_m = float(self.get_parameter('clear_c0_m').value)
        self._clear_open_m = float(self.get_parameter('clear_open_m').value)
        self._clear_scan_m = float(self.get_parameter('clear_scan_m').value)
        self._t_react_s = float(self.get_parameter('t_react_s').value)
        self._footprint_decay = float(self.get_parameter('footprint_decay').value)

        # Collision is checked over the WHOLE 3 s rollout, as upstream does. A
        # receding-horizon "commit" window was tried here -- checking only ~0.8 m ahead
        # so a distant wall could not veto a trajectory whose near segment is clear --
        # but it let the planner commit to trajectories it had not fully vetted, and the
        # freeze it was meant to prevent turned out to have other causes.

        self.occupancy_grid = np.zeros(self.grid_shape)
        self.K = None
        self.baseline = None
        self.last_param = (0.0, 0.0)  # (vx, omega) of the last selected trajectory
        self._last_vx = 0.0           # and the speed it was driven at
        self._last_yaw = 0.0  # its first step's world yaw rate
        self._turn_heading = None  # world heading the last choice turns to, if a turn row
        self._turning_back = False  # that turn began over 90 deg off the route, in strict follow
        self._last_offset = None  # how far beside the route, if it was a row along it

        self.create_subscription(Odometry, '/control/target_pose', self.target_pose_callback, 10)
        self.target_pose = None

        self.poi_change_sub = self.create_subscription(Odometry, "/mapping/poi_change", self.poi_change_callback, 10)

        # map_node's global plan already avoids static obstacles by construction --
        # DWA scoring below just needs it as two queryable maps (build_route_fields).
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self.global_route_sub = self.create_subscription(
            Path, '/mapping/global_plan', self._on_global_route, 1
        )
        self._global_route_map_xy = None
        # The last metres of route, where the target is the goal rather than a carrot.
        self.route_terminal_band = 0.5

        # Climb region: where the map says the path climbed (tinynav-pilot's path_prior),
        # as xy; no message, or a stale stream, means none. Small: a cell in it cannot
        # see an obstacle lower than the step. A ROS parameter, retuned from the launch.
        self.declare_parameter('climb_region_radius_m', 0.75)
        self._climb_region_cells = int(round(
            float(self.get_parameter('climb_region_radius_m').value) / self.resolution))
        self.declare_parameter('climb_region_ttl_s', 3.0)
        self._climb_region_ttl_ns = int(float(self.get_parameter('climb_region_ttl_s').value) * 1e9)
        # Above its own ground, what a cell may hold and still be a step: a cell on
        # the edge of a step sees both treads. A riser is measured from the floor, so a
        # step the robot climbs reads above its height.
        self.declare_parameter('climb_step_m', 0.3)
        self._climb_step_m = float(self.get_parameter('climb_step_m').value)
        self._climb_points = np.empty((0, 2))
        self._climb_stamp_ns = None
        self.create_subscription(PointCloud, '/planning/climb_region',
                                 self.climb_region_callback, 10)

        # Capture-speed prior on /planning/speed_cap (tinynav-pilot's path_prior plugin):
        # the operator's local speed (m/s) near the robot, already times the capture-speed
        # gain. It IS the open-space target speed, clamped to [vx_min,
        # vx_hard_max] -- so it may raise the target above vx_max where the operator
        # went fast, never past the hardware ceiling. NaN (off-path / unknown) or a
        # stale stream -> fall back to vx_max.
        self.declare_parameter('speed_cap_ttl_s', 2.0)
        self._speed_cap_ttl_ns = int(float(self.get_parameter('speed_cap_ttl_s').value) * 1e9)
        self._speed_cap = None
        self._speed_cap_stamp_ns = None
        self.create_subscription(Float32, '/planning/speed_cap', self.speed_cap_callback, 10)

        # Strict follow, a per-map flag the agent side sends (tinynav-pilot sends it at
        # 1 Hz for the loaded map): the robot keeps to the route, beside it only as far as
        # what is on it needs (on_route_only). Off when the stream is stale.
        self.declare_parameter('strict_follow_ttl_s', 3.0)
        self._strict_follow_ttl_ns = int(float(self.get_parameter('strict_follow_ttl_s').value) * 1e9)
        self._strict_follow = False
        self._strict_follow_stamp_ns = None
        self.create_subscription(Bool, '/planning/strict_follow', self.strict_follow_callback, 10)
        # Whether strict follow waits for what is on the route instead of going round it.
        # Stale or never sent means it does.
        self._strict_stand = True
        self._strict_stand_stamp_ns = None
        self.create_subscription(Bool, '/planning/strict_stand', self.strict_stand_callback, 10)
        # map_node's stop pose: the robot stands once what it waits for is before it.
        self._stop_xy = None
        self._stop_stamp_ns = None
        self.create_subscription(Odometry, '/control/stop_pose', self.stop_pose_callback, 10)

        # The loaded map's footprint_scale, a factor per direction (the pilot plugin
        # `footprint`, which pilot-nav.json's planner.footprint_scale capability gates),
        # each sent at 1 Hz on its own topic: NaN, out of range or stale is the rig's
        # factor in that direction. The factors in use go out every second and on each
        # change, one topic each, for the outline planning_vis draws and the operator's
        # notice that collision is checked over a smaller outline.
        self.declare_parameter('footprint_scale_ttl_s', MAP_FOOTPRINT_SCALE_TTL_S)
        self._map_footprint_scale_ttl_ns = int(
            float(self.get_parameter('footprint_scale_ttl_s').value) * 1e9)
        self._map_footprint_scale = {d: float('nan') for d in FOOTPRINT_SCALE_DIRECTIONS}
        self._map_footprint_scale_stamp_ns = {d: None for d in FOOTPRINT_SCALE_DIRECTIONS}
        self.footprint_scale_in_use_pubs = {
            d: self.create_publisher(Float32, FOOTPRINT_SCALE_IN_USE_TOPIC.format(d), 10)
            for d in FOOTPRINT_SCALE_DIRECTIONS}
        for d in FOOTPRINT_SCALE_DIRECTIONS:
            self.create_subscription(Float32, FOOTPRINT_SCALE_TOPIC.format(d),
                                     partial(self.footprint_scale_callback, d), 10)
        self.create_timer(1.0, self._footprint_scale_tick)
        # The body and the rig's scale this process read at start, latched for the
        # plugin's page: what a footprint saved since is compared against.
        self._footprint_pub = self.create_publisher(
            String, FOOTPRINT_TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._footprint_pub.publish(String(data=json.dumps(rig_footprint(ROBOT_CONFIG))))

        # The operator's safety margin (`planner.safety_radius`), sent each second by the
        # plugin `footprint`, the way a map's scale is: NaN, out of range or stale is
        # the type's. It feeds the sample lattice, the scorer's margin and the
        # strict-follow band, so a change lands on the next planning cycle.
        self.declare_parameter('safety_radius_ttl_s', MAP_FOOTPRINT_SCALE_TTL_S)
        self._safety_radius_ttl_ns = int(
            float(self.get_parameter('safety_radius_ttl_s').value) * 1e9)
        self._safety_radius_sent = float('nan')
        self._safety_radius_stamp_ns = None
        self._safety_radius = float(ROBOT_CONFIG.safety_radius)
        self._safety_radius_in_use_pub = self.create_publisher(
            Float32, SAFETY_RADIUS_IN_USE_TOPIC, 10)
        self.create_subscription(Float32, SAFETY_RADIUS_TOPIC, self.safety_radius_callback, 10)
        self.create_timer(1.0, self._safety_radius_tick)

    # --- callbacks ---------------------------------------------------------
    def climb_region_callback(self, msg):
        # An empty cloud is a real answer ("no region here"), not a missed message:
        # only the stamp decides freshness.
        self._climb_points = np.array(
            [[p.x, p.y] for p in msg.points], dtype=np.float64).reshape(-1, 2)
        self._climb_stamp_ns = self.get_clock().now().nanoseconds

    def _climb_region(self, origin, resolution, shape):
        """The cells within climb_region_radius_m of a climb point, or None when there is
        no fresh region at all."""
        if not self._signal_fresh(self._climb_stamp_ns, self._climb_region_ttl_ns):
            return None
        pts = self._climb_points
        if not len(pts):
            return None
        seeds = np.zeros(shape, dtype=bool)
        idx = np.floor((pts - origin[:2]) / resolution).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
        if not inside.any():
            return None
        seeds[idx[inside, 0], idx[inside, 1]] = True
        # At a cost independent of how many points came in.
        return distance_transform_edt(~seeds) <= self._climb_region_cells

    def speed_cap_callback(self, msg):
        self._speed_cap = float(msg.data)
        self._speed_cap_stamp_ns = self.get_clock().now().nanoseconds

    def stop_pose_callback(self, msg):
        self._stop_xy = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        self._stop_stamp_ns = self.get_clock().now().nanoseconds

    def strict_follow_callback(self, msg):
        self._strict_follow = bool(msg.data)
        self._strict_follow_stamp_ns = self.get_clock().now().nanoseconds

    def strict_stand_callback(self, msg):
        self._strict_stand = bool(msg.data)
        self._strict_stand_stamp_ns = self.get_clock().now().nanoseconds

    def footprint_scale_callback(self, direction, msg):
        self._map_footprint_scale[direction] = float(msg.data)
        self._map_footprint_scale_stamp_ns[direction] = self.get_clock().now().nanoseconds
        self._refresh_footprint_scale()

    def safety_radius_callback(self, msg):
        self._safety_radius_sent = float(msg.data)
        self._safety_radius_stamp_ns = self.get_clock().now().nanoseconds
        self._refresh_safety_radius()

    def _safety_radius_tick(self):
        """Once a second: hand a stale margin back to the type's, and say the one in use."""
        self._refresh_safety_radius()
        self._safety_radius_in_use_pub.publish(Float32(data=self._safety_radius))

    def _refresh_safety_radius(self):
        value = safety_radius_in_use(
            self._safety_radius_sent,
            self._signal_fresh(self._safety_radius_stamp_ns, self._safety_radius_ttl_ns),
            ROBOT_CONFIG.safety_radius)
        if abs(value - self._safety_radius) <= 1e-6:
            return
        self._safety_radius = value
        self.get_logger().info(f"safety radius {value:.3f} m (the type's: "
                               f"{ROBOT_CONFIG.safety_radius:.3f} m)")

    def _footprint_scale_tick(self):
        """Once a second: hand a direction whose map factor has gone stale back to the
        rig's, and say the factors in use."""
        self._refresh_footprint_scale()
        self._say_footprint_scale()

    def _say_footprint_scale(self):
        for d, factor in zip(FOOTPRINT_SCALE_DIRECTIONS, self._footprint_scale_in_use):
            self.footprint_scale_in_use_pubs[d].publish(Float32(data=factor))

    def _refresh_footprint_scale(self):
        """Switch to the factors footprint_scale_in_use picks now, direction by
        direction, if any is another one. Callbacks run one at a time on this node's
        executor, so a switch lands between planning cycles, never inside one."""
        rig = ROBOT_CONFIG.footprint_scale
        scale, from_map = [], []
        for i, d in enumerate(FOOTPRINT_SCALE_DIRECTIONS):
            value = self._map_footprint_scale[d]
            fresh = self._signal_fresh(self._map_footprint_scale_stamp_ns[d],
                                       self._map_footprint_scale_ttl_ns)
            scale.append(footprint_scale_in_use(value, fresh, rig[i]))
            if fresh and footprint_scale_valid(value):
                from_map.append(d)
        scale = tuple(scale)
        if all(abs(a - b) <= 1e-6 for a, b in zip(scale, self._footprint_scale_in_use)):
            return
        was = self._footprint_scale_in_use
        self._use_footprint_scale(scale)
        fl, rl, hw = self._collision_fp
        self.get_logger().info(
            f"footprint_scale front/rear/width x{footprint_scale_label(was)} -> "
            f"x{footprint_scale_label(scale)} (map: {', '.join(from_map) or 'none'}): "
            f"collision fwd/rear/half-w {fl:.3f}/{rl:.3f}/{hw:.3f}m")
        self._say_footprint_scale()

    def _use_footprint_scale(self, scale):
        """Check collision over the body times `scale` (front, rear, width). The outline
        is computed here, once per change: the lattice, the body hits, the front
        clearance, the half-width band and the decay under the body all read
        _collision_fp each cycle, and the njit scorer takes it as arguments, so nothing
        is rebuilt or recompiled."""
        self._footprint_scale_in_use = tuple(float(f) for f in scale)
        self._collision_fp = replace(ROBOT_CONFIG, footprint_scale=self._footprint_scale_in_use
                                     ).collision_footprint()

    def _open_target_speed(self):
        """Open-space target forward speed: the gained capture-speed prior when a
        fresh, finite value is available, else vx_max
        (the no-capture fallback). Clamped to [vx_min, vx_hard_max] -- the prior may
        raise the target above vx_max but never past the hardware ceiling."""
        # _signal_fresh short-circuits on a never-received (None) stamp, so a fresh
        # stamp implies _speed_cap was set -> the isfinite guard is safe.
        if (self._signal_fresh(self._speed_cap_stamp_ns, self._speed_cap_ttl_ns)
                and np.isfinite(self._speed_cap)):
            return float(np.clip(self._speed_cap,
                                 self._vx_min, self._vx_hard_max))
        return self._vx_max

    def poi_change_callback(self, msg):
        self.target_pose = None
        self._global_route_map_xy = None  # the cached route led to the old target

    def target_pose_callback(self, msg):
        self.target_pose = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z])

    def _signal_fresh(self, stamp_ns, window_ns):
        """True if a signal last stamped at stamp_ns is still within window_ns of
        now. Never-received (stamp_ns None) -> stale, the safe default."""
        if stamp_ns is None:
            return False
        return self.get_clock().now().nanoseconds - stamp_ns <= window_ns

    def _speed_from_clearance(self, clearance_m, v_prev, v_open):
        """Linear peak-speed schedule from forward clearance, discounted for reaction
        latency (the robot travels ~v_prev*t_react before a new command takes effect).
        net clearance <= clear_c0_m -> vx_min; >= clear_open_m -> v_open; linear between.
        v_open is the open-space target (capture-speed prior or vx_max fallback)."""
        c_eff = max(0.0, clearance_m - v_prev * self._t_react_s)
        # np.interp saturates to the endpoints outside [clear_c0_m, clear_open_m].
        return float(np.interp(c_eff, [self._clear_c0_m, self._clear_open_m],
                               [self._vx_min, v_open]))

    def _on_global_route(self, msg: Path):
        self._global_route_map_xy = (
            np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
            if len(msg.poses) >= 2 else None
        )

    # Decimation is load-bearing: cmd_vel_control reads speed and turn rate off this
    # Path, and its dt is planner_dt * path_pose_stride * step_idx -- publishing at a
    # different stride would scale both by that ratio.
    PATH_POSE_STRIDE = 5

    def publish_selected_path(self, trajectories, indices, header):
        path = Path()
        path.header = header
        path.header.frame_id = "world"
        for i in indices:
            for j in range(0, len(trajectories[i]), self.PATH_POSE_STRIDE):
                x, y, z, qx, qy, qz, qw = trajectories[i][j]
                pose = PoseStamped()
                pose.header = header
                pose.pose.position.x = x
                pose.pose.position.y = y
                pose.pose.position.z = z
                pose.pose.orientation.x = qx
                pose.pose.orientation.y = qy
                pose.pose.orientation.z = qz
                pose.pose.orientation.w = qw
                path.poses.append(pose)
        self.path_pub.publish(path)

    def _route_in_world(self):
        """The cached global route (map frame) transformed into this node's world/odom
        frame via TF, or None if there is no route yet or the transform isn't up."""
        if self._global_route_map_xy is None:
            return None
        try:
            t = self._tf_buffer.lookup_transform('world', 'map', rclpy.time.Time())
        except Exception:
            return None
        tr = t.transform.translation
        rot = t.transform.rotation
        R = quat_to_matrix([rot.x, rot.y, rot.z, rot.w])
        return self._global_route_map_xy @ R[:2, :2].T + np.array([tr.x, tr.y])

    def info_callback(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            # P[0,3] = -fx * baseline
            fx = self.K[0, 0]
            Tx = msg.p[3] # From the right camera's projection matrix
            self.baseline = -Tx / fx
            self.get_logger().info(f"Camera intrinsics and baseline received. Baseline: {self.baseline:.4f}m")
            self.destroy_subscription(self.camerainfo_sub)

    def camera_to_robot_center(self, T):
        """World control-center position derived from camera pose T_cam->world."""
        return T[:3, 3] - T[:3, :3] @ ROBOT_CONFIG.cam_offset_3d

    def _forward_frame(self, T):
        """(control centre xy, unit forward, unit left) on the floor: body +z projected."""
        center = self.camera_to_robot_center(T)
        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = np.hypot(fwd[0], fwd[1])
        f = fwd[:2] / n if n > 1e-6 else np.array([1.0, 0.0])
        return center[:2], f, np.array([-f[1], f[0]])

    def _footprint_hits(self, T, obstacle_mask):
        """Which footprint samples are standing on obstacle cells, as body-frame
        (forward, left) offsets. Sampled on the same lattice
        `score_trajectories_by_ESDF` scores with, so the decision below and the
        scores it is reacting to cannot disagree about where the robot is.

        **This is what tells a wedged robot from an uninformative score.** When a
        cell under the body is an obstacle, EVERY trajectory is inf -- forward,
        reverse and standing still alike -- so the scores say nothing about which
        way is out. When the body is clear, "everything collides" really does mean
        the blockage is ahead along the rollouts.
        """
        center = self.camera_to_robot_center(T)
        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = (fwd[0] ** 2 + fwd[1] ** 2) ** 0.5
        fx, fy = (fwd[0] / n, fwd[1] / n) if n > 1e-6 else (1.0, 0.0)
        lx, ly = -fy, fx
        fl, rl, hw = self._collision_fp
        off_fwd, off_lat = footprint_lattice(fl, rl, hw, ROBOT_CONFIG.sample_radius)
        rows, cols = obstacle_mask.shape
        hits = []
        for k in range(len(off_fwd)):
            x = center[0] + fx * off_fwd[k] + lx * off_lat[k]
            y = center[1] + fy * off_fwd[k] + ly * off_lat[k]
            xi = int((x - self.origin[0]) / self.resolution)
            yi = int((y - self.origin[1]) / self.resolution)
            if 0 <= xi < rows and 0 <= yi < cols and obstacle_mask[xi, yi]:
                hits.append((float(off_fwd[k]), float(off_lat[k])))
        return hits, len(off_fwd)

    @staticmethod
    def _hits_report(hits, n_samples):
        """The hits as a log fragment. A real obstacle is a blob against one part
        of the body; the phantom cells odometry drift smears in are scattered
        singles, so where they are is the reading that matters."""
        if not hits:
            return f'body_hits=0/{n_samples}'
        where = ' '.join(f'({f:+.2f},{l:+.2f})' for f, l in hits[:8])
        return (f'body_hits={len(hits)}/{n_samples} at {where}'
                + (' ...' if len(hits) > 8 else ''))

    def _front_obstacle_dist(self, T, obstacle_mask, max_dist=0.5, offset=(0, 0)):
        """Distance from the robot's front face to the nearest obstacle in the forward corridor.
        Scans start at the front face so the returned value matches physical clearance.
        The face and the corridor are the collision footprint's: the speed schedule and
        the reverse gate read this, and both have to agree with what the rows are
        checked against."""
        center, f, left = self._forward_frame(T)
        # Plain floats: numpy scalars are several times slower in this loop.
        (cx, cy), (fx, fy), (lx, ly) = center.tolist(), f.tolist(), left.tolist()
        ox, oy = float(self.origin[0]), float(self.origin[1])
        fl, _, hw = self._collision_fp
        rows, cols = obstacle_mask.shape
        steps = int(max_dist / self.resolution) + 1
        for step in range(steps):
            d_from_face = step * self.resolution
            d_from_center = fl + d_from_face
            for w in (-hw, 0.0, hw):
                xi = int((cx + fx * d_from_center + lx * w - ox) / self.resolution) - offset[0]
                yi = int((cy + fy * d_from_center + ly * w - oy) / self.resolution) - offset[1]
                if 0 <= xi < rows and 0 <= yi < cols and obstacle_mask[xi, yi]:
                    return d_from_face
        return max_dist + 1.0

    def _predicted_front_clearance(self, T, climb_region, front_clearance):
        """Forward clearance on the grid as it will be if this frame's hits repeat once:
        a voxel seen free reads occupied on its third hit, and this lets the speed
        schedule slow on the second. Only the scanned corridor is rebuilt; with no voxel
        there crossing the threshold it is `front_clearance` itself."""
        hits = self._last_hits
        if hits is None:
            return front_clearance
        center, f, left = self._forward_frame(T)
        fl, _, hw = self._collision_fp
        ends = [center + f * (fl + d) + left * w
                for d in (0.0, self._clear_scan_m) for w in (-hw, hw)]
        pad = self.obstacle_config.dilation_cells + 1
        lo = np.floor((np.min(ends, axis=0) - self.origin[:2]) / self.resolution).astype(int) - pad
        hi = np.ceil((np.max(ends, axis=0) - self.origin[:2]) / self.resolution).astype(int) + pad + 1
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, self.occupancy_grid.shape[:2])
        if np.any(hi <= lo):
            return front_clearance
        window = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        now = self.occupancy_grid[window]
        then = np.clip(now * GRID_DECAY + hits[window], GRID_FREE_FLOOR, GRID_CEIL)
        thr = self.obstacle_config.occ_threshold
        if not np.any((now <= thr) & (then > thr)):
            return front_clearance
        origin = self.origin + np.array([lo[0], lo[1], 0]) * self.resolution
        mask = build_obstacle_map(
            then, origin, self.resolution, robot_z=T[2, 3], config=self.obstacle_config,
            climb_region=None if climb_region is None else climb_region[window],
            step_m=self._climb_step_m)
        return self._front_obstacle_dist(T, mask, max_dist=self._clear_scan_m,
                                         offset=(int(lo[0]), int(lo[1])))

    def publish_obstacle_mask(self, mask, stamp):
        msg = OccupancyGrid()
        msg.header = Header()
        msg.header.stamp = stamp
        msg.header.frame_id = "world"
        msg.info.resolution = self.resolution
        msg.info.width = mask.shape[1]
        msg.info.height = mask.shape[0]
        msg.info.origin.position.x = self.origin[0]
        msg.info.origin.position.y = self.origin[1]
        msg.info.origin.position.z = self.origin[2] + self.grid_shape[2] * self.resolution / 2
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', np.where(mask, 100, 0).astype(np.int8).ravel(order="F").tobytes())
        self.obstacle_mask_pub.publish(msg)


    def update_occupancy_grid(self, depth, T, fx, fy, cx, cy):
        center = self.origin + np.array(self.grid_shape) * self.resolution / 2
        robot_pos = T[:3, 3]
        target_center = robot_pos - np.array([0.0, 0.0, self.z_grid_drop])
        delta = target_center - center
        if np.linalg.norm(delta) > .1:
            new_center = target_center
            new_origin = new_center - np.array(self.grid_shape) * self.resolution / 2
            self.occupancy_grid, self.origin = roll_occupancy_grid(self.occupancy_grid, self.origin, new_origin, self.resolution)
        # Floor hits are judged on the floor this frame's depth shows, not the one the
        # camera's height assumes: a depth that reads the floor tilted lifts it into the band.
        floor = fit_floor(depth, fx, fy, cx, cy, self._floor_rng)
        self._floor = floor_pose(floor, T[:3, :3])
        plane = None if floor is None else np.array([*floor[0], floor[1], FLOOR_CLEARANCE_M])
        new_occ = observe_voxels(depth, T, self.grid_shape, fx, fy, cx, cy, self.origin, self.step,
                                 self.resolution, plane)
        # The camera cannot see under the body, so no ray ever clears those cells;
        # decay them faster, but not to zero at once, so a real obstacle there still reads.
        # "Under the body" is the collision footprint: with footprint_scale < 1 the robot
        # is let closer to an obstacle than its outline, and decaying the whole outline
        # would fade a door frame it is squeezing past while it is still beside it.
        under = np.zeros(self.grid_shape[:2], dtype=bool)
        center = self.camera_to_robot_center(T)
        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = np.hypot(fwd[0], fwd[1])
        if n > 1e-6:
            under = footprint_cells(self.grid_shape[:2], self.origin, self.resolution, center[:2],
                                    fwd[:2] / n, *self._collision_fp)
        add_frame(self.occupancy_grid, new_occ, under, self._footprint_decay)
        self._last_hits = new_occ

    def build_obstacle_and_esdf(self, T):
        climb_region = self._climb_region(self.origin, self.resolution,
                                          self.occupancy_grid.shape[:2])
        obstacle_mask = build_obstacle_map(
            self.occupancy_grid, self.origin, self.resolution,
            robot_z=T[2, 3], config=self.obstacle_config, climb_region=climb_region,
            step_m=self._climb_step_m,
        )
        ESDF_map = distance_transform_edt(~obstacle_mask).astype(np.float32) * self.resolution
        return climb_region, obstacle_mask, ESDF_map

    def generate_trajectories(self, init_p, init_q, v_allow, line, heads, extra_turn=None,
                              strict=False):
        """(trajectories, params, durations, is_turn, offsets): the lattice, the rows
        along the route (`line`, `heads`: route_ahead's), rotate-then-go and the reverse
        vocabulary, all held to the longest so they stack. `extra_turn` (rad) is one more
        rotate-then-go delta, what is left of the turn under way, the last of the turn rows.
        `offsets` is how far beside the route each row runs, nan for one that does not run
        along it."""
        dt, w, travel = self._traj_dt, ROBOT_CONFIG.max_angular_vel, self._travel.angle
        lattice, lattice_params = generate_trajectory_library_3d(
            init_p=init_p, init_q=init_q,
            max_linear_vel=v_allow,
            max_angular_vel=w,
            min_linear_vel=self._vx_min,
            min_angular_vel=ROBOT_CONFIG.min_angular_vel,
            travel=travel, reach=self._reach_m,
        )
        straight = np.abs(lattice_params[:, 1]) < 1e-9      # one row a speed
        speeds = lattice_params[straight & (lattice_params[:, 0] > 0.0), 0]
        cam = ROBOT_CONFIG.cam_offset_3d.astype(float)
        along, along_params = generate_route_rows(
            init_p, init_q, line, heads, ROUTE_OFFSETS, speeds, w, dt, lattice.shape[1],
            travel, self._reach_m, *cam)
        deltas = np.append(np.deg2rad(ROTATE_DEG), [] if extra_turn is None else [extra_turn])
        go = np.full(len(deltas), self._vx_min)
        if strict:
            here = float(heading_of_pose7(np.concatenate([init_p, init_q])))
            go = turn_go_speeds(deltas, extra_turn is not None,
                                wrap_angle(here + travel - heads[0]), self._vx_min, v_allow)
        longest = np.pi / w + ROTATE_THEN_GO_M / self._vx_min
        turns, turn_params, turn_durations = generate_rotate_then_go(
            init_p, init_q, deltas, w, go, ROTATE_THEN_GO_M, dt,
            int(np.ceil(longest / dt)) + 1, travel)
        vocab, vocab_params = generate_predefined_trajectory_vocabularies(init_p=init_p, init_q=init_q)
        rollout = (lattice.shape[1] - 1) * dt
        n = turns.shape[1]
        trajectories = np.concatenate([_hold_to(lattice, n), _hold_to(along, n), turns,
                                       _hold_to(vocab, n)])
        params = np.concatenate([lattice_params, along_params, turn_params, vocab_params])
        # A row that ends at the grid's edge ends as soon as it is there.
        durations = np.minimum(rollout, self._reach_m / np.maximum(np.abs(params[:, 0]), 1e-6))
        first_turn = len(lattice) + len(along)
        is_turn = np.zeros(len(trajectories), dtype=bool)
        is_turn[first_turn:first_turn + len(turns)] = True
        durations[is_turn] = turn_durations
        offsets = np.full(len(trajectories), np.nan)
        offsets[len(lattice):first_turn] = np.where(along_params[:, 0] > 0.0,
                                                    np.tile(ROUTE_OFFSETS, len(speeds)), np.nan)
        return trajectories, params, durations, is_turn, offsets

    def score_trajectories(self, trajectories, params, ESDF_map, path_dist_map, remaining_map,
                           route_heading_map, target, has_route):
        """score_trajectories_by_ESDF's columns, as arrays."""
        front_len, rear_len, half_w = self._collision_fp
        cam = ROBOT_CONFIG.cam_offset_3d.astype(float)

        def score(trajs):
            return score_trajectories_by_ESDF(
                np.ascontiguousarray(trajs), ESDF_map, path_dist_map, remaining_map,
                route_heading_map, self.origin, self.resolution, self._safety_radius,
                front_len, rear_len, half_w, float(target[0]), float(target[1]),
                *cam, ARRIVE_M, ARRIVE_TICKS,
                int(round(ARRIVE_TICK_S / self._traj_dt)), self.route_terminal_band,
                bool(has_route), self._traj_dt, ROBOT_CONFIG.sample_radius, self._travel.angle,
            )

        cols = [np.array(c, dtype=float) for c in score(trajectories)]
        # **The pose every candidate starts from is not a choice any of them made.** One
        # footprint sample on an obstacle cell there makes every row inf, reverse included,
        # so the scores stop saying which way is out exactly when that is the question. The
        # reverse rows are scored on the trajectory minus that first pose; steps 1.. are
        # checked as ever, so a rear that really is blocked is still inf and still refused.
        back = np.flatnonzero(params[:, 0] < 0.0)
        if len(back) and trajectories.shape[1] > 1:
            for col, moved in zip(cols[:-1], score(trajectories[back][:, 1:])):
                col[back] = moved
        return cols

    def _timed(self, name):
        """Timer that also keeps its milliseconds in this frame's `_step_ms`."""
        def text(seconds):
            self._step_ms[name] = round(seconds * 1e3, 1)
            return f"[{name}] Elapsed time: {seconds * 1e3:.0f} ms"
        return Timer(name=name, text=text)

    def sync_callback(self, depth_msg, odom_msg):
        start = time.perf_counter()
        # idle: since the previous frame's callback ended; ~0 means planning runs flat out.
        idle = None if self._frame_end is None else round((start - self._frame_end) * 1e3, 1)
        try:
            self._plan_frame(depth_msg, odom_msg, start, idle)
        finally:
            self._frame_end = time.perf_counter()

    @Timer(name="Planning Loop", text="\n\n[{name}] Elapsed time: {milliseconds:.0f} ms")
    def _plan_frame(self, depth_msg, odom_msg, start, idle):
        if self.K is None:
            return
        # wait: the frame's camera stamp to this callback, transport and queue included.
        stamp = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec * 1e-9
        self._step_ms = {'wait': round((time.time() - stamp) * 1e3, 1)}
        if idle is not None:
            self._step_ms['idle'] = idle
        cpu = time.thread_time()
        with self._timed('preprocess'):
            depth = mask_self(self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1'),
                              self.obstacle_config)
            T,_ = msg2np(odom_msg)
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]

        with self._timed('raycasting'):
            self.update_occupancy_grid(depth, T, fx, fy, cx, cy)

        with self._timed('obstacle map'):
            climb_region, obstacle_mask, ESDF_map = self.build_obstacle_and_esdf(T)

        gate = self._send_path(depth_msg, odom_msg, stamp, T, climb_region, obstacle_mask,
                               ESDF_map, start, cpu)

        # After the path: nothing that drives reads the grid.
        with self._timed('vis'):
            self.publish_obstacle_mask(obstacle_mask, depth_msg.header.stamp)
            if self.occupancy_3d_pub.get_subscription_count() > 0:
                # float32 halves the ~1 MB a frame; its readers only threshold it at 0.1.
                self.occupancy_3d_pub.publish(self.bridge.cv2_to_imgmsg(
                    self.occupancy_grid.astype(np.float32), header=depth_msg.header))

        # Last, so that `ms` has every step.
        if gate is not None:
            self.gate_pub.publish(String(data=json.dumps({**gate, 'ms': {
                **self._step_ms, 'step': round((time.perf_counter() - start) * 1e3, 1)}})))

    def _send_path(self, depth_msg, odom_msg, stamp, T, climb_region, obstacle_mask, ESDF_map,
                   start, cpu):
        """Choose the frame's path on its grid and publish it. Returns what /planning/gate
        says of the choice, None when nothing was published. `start` and `cpu`: the frame's
        beginning on the wall clock and on this thread's own."""
        with self._timed('front'):
            init_p = self.camera_to_robot_center(T)
            init_q = np.array([odom_msg.pose.pose.orientation.x, odom_msg.pose.pose.orientation.y, odom_msg.pose.pose.orientation.z, odom_msg.pose.pose.orientation.w])
            _, forward, _ = self._forward_frame(T)
            self._travel.update(stamp, init_p[:2], float(np.arctan2(forward[1], forward[0])),
                                self._nav_active and not self._nav_paused
                                and self.last_param[0] > 0.0)
            front_clearance = self._front_obstacle_dist(T, obstacle_mask, max_dist=self._clear_scan_m)
            front_pred = self._predicted_front_clearance(T, climb_region, front_clearance)
            # What is on the grid slows a row by the row's own collision check, along the
            # way it drives. What only the prediction sees yet slows them all.
            v_seen = self._open_target_speed()
            v_allow = (v_seen if front_pred >= front_clearance else
                       self._speed_from_clearance(front_pred, abs(self._last_vx), v_seen))
            # The library exists only to pick a trajectory toward a goal, so without
            # one there is nothing to generate or score. The occupancy grid, the ESDF
            # and the speed cap above are maintained either way.
            if self.target_pose is None:
                self._stall.update(stamp, init_p, init_q, False, False)
                return

        with self._timed('route fields'):
            route_xy = self._route_in_world()
            path_dist_map, remaining_map, route_heading_map, has_route = build_route_fields(
                route_xy if route_xy is not None else [], ESDF_map.shape, self.origin, self.resolution,
            )
            target, cam_xy = self.target_pose, T[:2, 3]
            carrot_rem = route_left_at(route_xy, target[:2]) if has_route else 0.0
            line, heads = route_ahead(
                route_xy if has_route else np.stack([cam_xy, target[:2]]), cam_xy, target[:2],
                self._reach_m + max(v_allow * ROUTE_AIM_S, ROUTE_AIM_MIN_M))
            xi, yi = ((cam_xy - self.origin[:2]) / self.resolution).astype(int)
            rem_here = (remaining_map[xi, yi] if 0 <= xi < remaining_map.shape[0]
                        and 0 <= yi < remaining_map.shape[1] else 1e3)
            # The width the body needs to fit, for strict follow below and the
            # around-obstacles band: the collision footprint's, as the rows are checked.
            front_len, rear_len, half_w = self._collision_fp
            # Strict follow keeps to the route (on_route_only); with strict stand it waits
            # for what is on the route as far as map_node's stop pose. Off when its stream
            # is stale.
            strict = (self._strict_follow and has_route
                      and self._signal_fresh(self._strict_follow_stamp_ns, self._strict_follow_ttl_ns))
            blocked = strict and route_blocked_ahead(ESDF_map, path_dist_map, remaining_map,
                                                     rem_here, carrot_rem, half_w)
            stand = blocked and (self._strict_stand
                                 or not self._signal_fresh(self._strict_stand_stamp_ns,
                                                           self._strict_follow_ttl_ns))
            stands = (stand and self._signal_fresh(self._stop_stamp_ns, self._strict_follow_ttl_ns)
                      and route_blocked_ahead(ESDF_map, path_dist_map, remaining_map, rem_here,
                                              route_left_at(route_xy, self._stop_xy), half_w))
            # One value for the log and the gate topic: 1 strict follow has something on
            # the route up to the carrot, 2 it stands for it.
            follow = 2 if stands else int(blocked)

        with self._timed('traj gen'):
            # Last frame's choice is offered again, rebuilt from here: a turn in place by
            # what is left of it (the 15 deg grid has no row for a half-done turn), a row
            # along the route at its offset, a lattice row as itself, and a finished turn
            # as its straight go.
            rem = None if self._turn_heading is None else turn_remainder(
                init_q, self._turn_heading, ROBOT_CONFIG.max_angular_vel * self._traj_dt)
            trajectories, params, durations, is_turn, offsets = self.generate_trajectories(
                init_p, init_q, v_allow, line, heads, rem, strict)
            along = np.isfinite(offsets)
            arcs = (params[:, 0] > 0.0) & ~is_turn & ~along
            if rem is not None:
                carry = int(np.flatnonzero(is_turn)[-1])
            elif self._last_offset is not None and along.any():
                carry = int(np.nanargmin(np.abs(offsets - self._last_offset)
                                         + np.abs(params[:, 0] - self.last_param[0])))
            else:
                row = self.last_param if self._turn_heading is None else (self._vx_min, 0.0)
                carry = carried_row(params, is_turn | along, row[0], row[1])

        # map_node's arrival circles, from the camera pose. No progress is decided before
        # scoring: a back-off the way the robot came, or a push, is one more row,
        # checked like the rest.
        here_arrived = (ROBOT_CONFIG.arrival_distance(T, target) < ARRIVE_M
                        and (not has_route or rem_here <= self.route_terminal_band))
        live = (self._nav_active and not self._nav_paused and follow != 2
                and not here_arrived)
        stall = self._stall.update(stamp, init_p, init_q, live, live and not self._last_turn)
        extra = None
        if stall == STALL_BACK:
            way_xy, way_q = self._stall.way_back(init_p)
            if len(way_xy):
                extra = (along_poses(init_p, init_q, way_xy, way_q, REVERSE_SPEED,
                                     self._traj_dt, trajectories.shape[1]), -REVERSE_SPEED)
        elif stall == STALL_PUSH:
            speed = min(PUSH_SPEED, ROBOT_CONFIG.max_linear_vel)
            extra = (straight_ahead(init_p, init_q, speed, speed * PUSH_S, self._traj_dt,
                                    trajectories.shape[1]), speed)
        if extra is not None:
            trajectories = np.concatenate([trajectories, extra[0][None]])
            params = np.vstack([params, [extra[1], 0.0]])
            durations = np.append(durations, durations[-1])
            is_turn, arcs = np.append(is_turn, False), np.append(arcs, False)
            offsets = np.append(offsets, np.nan)

        with self._timed('traj score'):
            (scores, occ_points, path_costs, end_remainings, end_heading_errs, arrive_ts,
             end_devs, end_goal_errs, end_goal_dxys, rooms) = self.score_trajectories(
                trajectories, params, ESDF_map, path_dist_map, remaining_map, route_heading_map,
                target, has_route)
            asked = params[:, 0].copy()
            params[is_turn, 0] = self._vx_min    # what a tie goes by: a turn hardly moves
            if extra is not None:
                asked[-1] = 0.0                      # the stall's own row runs as built
            cam = ROBOT_CONFIG.cam_offset_3d.astype(float)
            onward = run_on(trajectories[:, -1], np.where(
                (asked > 0.0) & np.isfinite(scores),
                np.clip(self._reach_m - lengths(trajectories), 0.0, end_goal_dxys), 0.0),
                line, heads, self._travel.angle, *cam)
            onward_rooms = rooms_along(onward, ESDF_map, self.origin, self.resolution, front_len,
                                       rear_len, half_w, ROBOT_CONFIG.sample_radius)
            times, late = pose_times(
                trajectories, rooms, asked, onward_rooms, self._traj_dt, ROOM_S, self._vx_min,
                max(float(v_allow), self._vx_min), ROBOT_CONFIG.max_linear_acc)
            durations = durations + late
            arrives = np.flatnonzero(np.isfinite(arrive_ts))
            arrive_ts[arrives] = times[arrives, np.rint(arrive_ts[arrives] / self._traj_dt).astype(int)]

        with self._timed('pick'):
            n_fwd_ok = sum(1 for i in range(len(trajectories))
                           if params[i][0] > 1e-3 and scores[i] != float('inf'))
            armed = reverse_armed(front_clearance, self.resolution, self.reverse_engaged)
            self.reverse_engaged = armed
            # The stall's own row when it is clear and the reverse gate is not armed:
            # then it is the only row. Not clear, a push backs off straight instead and a
            # back-off takes the straight reverse rows, its rear still checked.
            n0 = len(scores) - (extra is not None)
            own = extra is not None and not armed and np.isfinite(scores[-1])
            if own:
                scores = np.where(np.arange(len(scores)) == n0, scores, np.inf)
            if stall and not armed:
                self.get_logger().warn(
                    'No progress: pushing straight on' if stall == STALL_PUSH and own
                    else 'No progress: backing off' + (' the way it came' if own else ''))
            should_reverse = armed or (bool(stall) and not (own and stall == STALL_PUSH))
            if not own:
                scores = np.append(admit_reverse(scores[:n0], params[:n0], should_reverse,
                                                 checked=not armed),
                                   [np.inf] * (len(scores) - n0))

            if strict:
                scores = within_route(scores, trajectories, offsets, arcs, is_turn, line,
                                      heads[0], cam, self._travel.angle)
                ends = trajectories[:, -1].T
                scores = faces_route(
                    scores, np.stack([*camera_of(ends, *cam), heading_of_pose7(ends)], axis=1),
                    float(heading_of_pose7(trajectories[0, 0])), offsets, arcs, is_turn,
                    line, heads, self._travel.angle, stand)
                scores = on_route_only(scores, offsets, arcs, stand)
                if self._turning_back and rem is not None and extra is None:
                    scores = finish_turn_back(scores, carry, self._turn_heading + self._travel.angle, heads)

            def _end_heading_error(pose7, goal):
                """|wrapped angle| between the pose's heading and the bearing from that
                pose to the goal."""
                return angle_between(
                    np.arctan2(goal[1] - pose7[1], goal[0] - pose7[0]),
                    heading_of_pose7(pose7))

            if all(s == float('inf') for s in scores):
                center = self.camera_to_robot_center(T)
                cxi = int((center[0] - self.origin[0]) / self.resolution)
                cyi = int((center[1] - self.origin[1]) / self.resolution)
                rows, cols = obstacle_mask.shape
                hits, n_samples = self._footprint_hits(T, obstacle_mask)
                self.get_logger().warn(
                    f'All trajectories in collision. obst_cells={int(obstacle_mask.sum())} '
                    f'front_clearance={front_clearance:.2f} '
                    f'ESDF@center={ESDF_map[cxi, cyi] if (0<=cxi<rows and 0<=cyi<cols) else -1:.2f} '
                    f'should_reverse={should_reverse} '
                    f'{self._hits_report(hits, n_samples)}'
                )
                # **Nothing is published, and that is the honest answer here.**
                # Only with the reverse gate closed: armed, the careful reverse is
                # always open (admit_reverse). So the front is not close enough to back
                # off and every forward and turning row is blocked. The report above
                # names which part of the body is on an obstacle cell.
                #
                # It is also where odometry drift lands: a stationary pose churning
                # metres of phantom path smears the occupancy grid into cells under
                # the robot (measured on 122: 3.28 m of odom path for 0.05 m of
                # relocalized motion). The fix for that is upstream of here.
                return

            # Over what cmd_vel_control reads it off: the published path's first step.
            n = self.PATH_POSE_STRIDE
            yaws = wrap_angle(heading_of_pose7(trajectories[:, n].T)
                              - heading_of_pose7(trajectories[:, 0].T)) / (n * self._traj_dt)
            v_nom = max(float(v_allow), self._vx_min, 0.1)
            # A row's way to the target, and the heading it is judged by, go around what
            # is in it: a target past a corner otherwise draws the rows into its inside.
            band = half_w + self._safety_radius
            ends = trajectories[:, -1].T
            end_goal_dxys, end_goal_errs = around_obstacles(
                np.stack(camera_of(ends, *cam), axis=1),
                heading_of_pose7(ends) + self._travel.angle,
                end_goal_dxys, end_goal_errs, scores, target, ESDF_map >= band, self.origin,
                self.resolution, band)
            # Strict follow keeps to the route: a row that ends off it has that far to come
            # back. Free, only the way to the carrot counts.
            if not strict:
                end_devs = np.where(end_devs < 1e3, 0.0, end_devs)
            # A blocked route publishes the standstill row rather than nothing, so
            # cmd_vel_control stops at once instead of waiting out a stale path.
            sel = select_by_time(
                params[:, 0], yaws, scores, arrive_ts, end_remainings, end_devs,
                end_heading_errs, end_goal_errs, end_goal_dxys, here_arrived, has_route,
                should_reverse, v_nom, float(ROBOT_CONFIG.max_angular_vel),
                carrot_rem, durations, carry, self._last_yaw, stand_still=stands)

        with self._timed('pub'):
            self.last_param = params[sel]
            self._last_yaw = float(yaws[sel])
            self._turn_heading = float(heading_of_pose7(trajectories[sel][-1])) if is_turn[sel] else None
            self._last_turn = bool(is_turn[sel])
            facing = float(heading_of_pose7(trajectories[0, 0])) + self._travel.angle
            self._turning_back = bool(strict and is_turn[sel] and (
                self._turning_back or abs(wrap_angle(facing - heads[0])) > np.pi / 2))
            self._last_offset = float(offsets[sel]) if np.isfinite(offsets[sel]) else None
            sel_vx, sel_omega = float(params[sel][0]), float(yaws[sel])
            if times[sel, -1] > (len(times[sel]) - 1) * self._traj_dt + 1e-6:
                # Driven slower than built: what cmd_vel_control reads off the path.
                row = trajectories[sel] = at_times(trajectories[sel], times[sel], self._traj_dt)
                sel_vx = float(np.hypot(*(row[n, :2] - row[0, :2]))) / (n * self._traj_dt)
                sel_omega = float(wrap_angle(heading_of_pose7(row[n]) - heading_of_pose7(row[0]))
                                  / (n * self._traj_dt))
            self._last_vx = sel_vx
            self.publish_selected_path(trajectories, [sel], depth_msg.header)
            # path_cpu short of path is what the frame waited for a processor.
            self._step_ms['path'] = round((time.perf_counter() - start) * 1e3, 1)
            self._step_ms['path_cpu'] = round((time.thread_time() - cpu) * 1e3, 1)

            # `fwd_ok` is what tells the two standstills apart: 0 means blocked,
            # anything else means stuck by cost with somewhere to go.
            self.get_logger().info(
                f'sel vx={sel_vx:.2f} omega={sel_omega:.2f} '
                f'fwd_ok={n_fwd_ok} carried={int(sel == carry)} '
                f'goal_err={np.rad2deg(_end_heading_error(trajectories[sel][0], target)):.0f}deg '
                f'route_err={np.rad2deg(end_heading_errs[sel]):.0f}deg '
                f'v_allow={v_allow:.2f} front_clr={front_clearance:.2f} '
                f'should_reverse={should_reverse} follow={follow} '
                f'offset={self._last_offset} '
                f'travel={np.rad2deg(self._travel.angle):+.1f}deg '
                f'climb_cells={0 if climb_region is None else int(climb_region.sum())}'
            )

            # `turn_ok` is the one the log line could not answer: how many vx=0 rows
            # were collision-free when the gate banned every non-reverse row.
            _finite = [i for i in range(len(trajectories)) if scores[i] != float('inf')]
            return {
                'should_reverse': bool(should_reverse),
                'stalled': bool(stall),
                'stall': stall,
                'front_clr': round(float(front_clearance), 3),
                'front_pred': round(float(front_pred), 3),
                'v_allow': round(v_allow, 3),
                'v_seen': round(v_seen, 3),
                'fwd_ok': int(n_fwd_ok),
                'turn_ok': int(sum(1 for i in _finite if abs(params[i][0]) <= 1e-3)),
                'rev_ok': int(sum(1 for i in _finite if params[i][0] < 0.0)),
                'n_traj': int(len(trajectories)),
                'sel_vx': round(sel_vx, 3),
                'sel_omega': round(sel_omega, 3),
                'follow': follow,
                'offset': self._last_offset,
                'travel': round(float(np.rad2deg(self._travel.angle)), 2),
                'floor_pitch': None if self._floor is None else round(self._floor[0], 1),
                'floor_h': None if self._floor is None else round(self._floor[1], 3),
            }


def main(args=None):
    rclpy.init(args=args)
    node = PlanningNode()

    executor = EventsExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

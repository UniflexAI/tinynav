"""Occupancy grid + ESDF + SCAN-Planner local trajectory.

Each depth frame is cast into a rolling 3D grid (scan_grid's per-voxel vote plus a dynamic
layer fed by the detector masks), reduced per column to a 2D obstacle map and its ESDF.
SCAN-Planner's B-spline (tinynav_scan_bind) is planned toward a local target along
map_node's global route -- toward the target itself without one -- and held to the
footprint on the ESDF, backing to cells the camera has seen, and the tracked movers'
forecasts before it is published.
"""


import array
import os
import sys
import copy
import threading
import time
import traceback
import json
from functools import partial
import rclpy
import message_filters
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from cv_bridge import CvBridge
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_dilation, label
from dataclasses import replace
from numba import njit
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, HistoryPolicy, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo, PointCloud
from sensor_msgs_py import point_cloud2
from nav_msgs.msg import Path, Odometry, OccupancyGrid
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, Float32, Header, String
from cv_bridge import CvBridge
# Unnamed, always: a named codetiming Timer also keeps every timing in a class-level list
# for the life of the process -- ~200 a second here, never read.
from codetiming import Timer
from tinynav.core.math_utils import quat_to_matrix, matrix_to_quat, msg2np
from tinynav.core.mover_classes import mover_class_names, parkable_class_names, spec as class_spec
from tinynav.core.mover_tracker import forecast
from tinynav.core.movers_msg import MOVERS_TOPIC, decode as decode_movers
from tinynav.core.occupancy_layers import (DETECTOR_SILENT_NS, FLOOR_SLAB_M, LOST_HOLD_S, MASK_WAIT_NS,
                                           DetectionMasks)
from tinynav.core.brake import Brake, depth_points, off_the_climb, path_gap
from tinynav.core.scan_grid import ScanGrid
from tinynav.core.robot_specs import (ROBOT_CONFIG, ObstacleConfig, FLOOR_CLEARANCE_M,
                                      circles_over, footprint_scale_label, footprint_scale_valid,
                                      rig_footprint, FOOTPRINT_SCALE_DIRECTIONS,
                                      FOOTPRINT_SCALE_TOPIC, FOOTPRINT_SCALE_IN_USE_TOPIC,
                                      FOOTPRINT_TOPIC)
from tinynav.platforms.cmd_vel_control import (SCAN_HEADING_THRESHOLD, SCAN_KP_POS, SCAN_KP_YAW,
                                               SCAN_MAX_LINEAR_ACC, SCAN_MAX_VEL_TOPIC, SCAN_MAX_VYAW,
                                               SCAN_SPIN_ACC)

# === Helper functions ===
@njit(cache=True, nogil=True)
def run_raycasting_loopy(depth_image, T_cam_to_world, grid_shape, fx, fy, cx, cy, origin, step, resolution, filter_ground = False,
                         strong_hits=0, strong_clip=0.1):
    """
    A "C-style" version of run_raycasting that uses explicit loops instead of
    NumPy vector operations, designed for optimal Numba performance.
    Reference: https://numba.readthedocs.io/en/stable/user/performance-tips.html#loops

    Each voxel's value is clipped to +-0.1, except that one at least `strong_hits`
    rays end in (0 = never) is clipped to `strong_clip` above: a surface seen squarely
    rather than a stray pixel. The count is of sampled pixels, so it scales with
    1 / step**2.
    """
    occupancy_grid = np.zeros(grid_shape)
    hits = np.zeros(grid_shape, dtype=np.int32)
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
                    hits[end_voxel_x, end_voxel_y, end_voxel_z] += 1

    # Explicit clipping loop
    for i in range(grid_shape_x):
        for j in range(grid_shape_y):
            for k in range(grid_shape_z):
                upper = strong_clip if strong_hits > 0 and hits[i, j, k] >= strong_hits else 0.1
                if occupancy_grid[i, j, k] < -0.1:
                    occupancy_grid[i, j, k] = -0.1
                elif occupancy_grid[i, j, k] > upper:
                    occupancy_grid[i, j, k] = upper

    return occupancy_grid


@njit(cache=True)

def build_obstacle_map(occupancy_grid, origin, resolution, robot_z, config=None,
                       climb_region=None, step_m=0.3):
    """obstacles_from_columns on a 3D occupancy grid: its band about robot_z
    (obstacle_band) reduced to columns (occupied_columns) first."""
    config = config or ObstacleConfig()
    z_lo, z_hi = obstacle_band(occupancy_grid.shape[2], origin, resolution, robot_z, config)
    low, high = occupied_columns(occupancy_grid, z_lo, z_hi, config.occ_threshold)
    return obstacles_from_columns(low, high, z_lo, z_hi, origin, resolution, robot_z, config,
                                  climb_region, step_m)


def obstacle_band(z_dim, origin, resolution, robot_z, config):
    """(z_lo, z_hi): the grid z indices [z_lo, z_hi) whose voxel centres lie within
    [robot_z_bottom, robot_z_top] of robot_z, bounds inclusive; (0, 0) when none do. One
    range, since a voxel's height rises with its index."""
    z_rel = origin[2] + (np.arange(z_dim) + 0.5) * resolution - robot_z
    inside = np.flatnonzero((z_rel >= config.robot_z_bottom) & (z_rel <= config.robot_z_top))
    return (int(inside[0]), int(inside[-1]) + 1) if len(inside) else (0, 0)


def occupied_columns(occupancy_grid, z_lo, z_hi, occ_threshold):
    """(low, high) (h, w) int: each column's lowest and highest grid z index in
    [z_lo, z_hi) whose voxel reads above `occ_threshold`, z_hi and z_lo - 1 where none
    does -- the summary ScanGrid.columns gives without the 3D grid."""
    occ = occupancy_grid[:, :, z_lo:z_hi] > occ_threshold
    z = np.arange(z_lo, z_hi)
    return (np.where(occ, z, z_hi).min(axis=2, initial=z_hi),
            np.where(occ, z, z_lo - 1).max(axis=2, initial=z_lo - 1))


def obstacles_from_columns(low, high, z_lo, z_hi, origin, resolution, robot_z, config=None,
                           climb_region=None, step_m=0.3):
    """Obstacle = cells where occupied voxels span >= min_wall_span_m in z.
    `low` / `high` are each cell's lowest and highest occupied grid z index in the band
    [z_lo, z_hi) (obstacle_band), z_hi and z_lo - 1 where it has none (occupied_columns,
    ScanGrid.columns).
    The span filter only applies to cells whose lowest occupied voxel sits near
    the ground (within ground_band_m of robot_z_bottom): walls have large z-span
    while stair risers / ground bumps have small span. Cells whose occupancy
    starts above that ground band (floating / mid-height obstacles) use a
    single-voxel span threshold (resolution) just to reject single-voxel
    noise, so real low-profile obstacles are still kept.

    `climb_region`: optional (h,w) bool of cells on stairs or a ramp, where an obstacle is
    occupancy `step_m` above the ground the cell itself shows (docs/gotchas.md in pilot)."""
    config = config or ObstacleConfig()
    obstacle = np.zeros(np.shape(low), dtype=bool)
    if z_hi > z_lo:
        has_occ = high >= z_lo
        n_z = z_hi - z_lo
        z_rel_band = origin[2] + (np.arange(z_lo, z_hi) + 0.5) * resolution - robot_z
        # float32, the precision min_wall_span_m was tuned at: a span equal to it is
        # decided by the rounding.
        occ_high = (high - z_lo).astype(np.float32)
        occ_low = (low - z_lo).astype(np.float32)
        z_span = (occ_high - occ_low) * resolution
        # relative height of the lowest occupied voxel in each cell
        low_z_rel = z_rel_band[np.clip(occ_low, 0, n_z - 1).astype(np.int64)]
        near_ground = low_z_rel <= config.robot_z_bottom + config.ground_band_m
        # ground-anchored cells: full span filter (wall vs stair/bump); floating
        # cells: single-voxel span filter just to reject noise
        span_ok = np.where(near_ground,
                           z_span >= config.min_wall_span_m,
                           z_span >= resolution)
        obstacle = has_occ & span_ok
        if config.step_height_m > 0:
            # What tops out under the step height is floor the robot walks over.
            top_over_floor = (z_rel_band[np.clip(occ_high, 0, n_z - 1).astype(np.int64)]
                              - config.robot_z_bottom + FLOOR_CLEARANCE_M)
            obstacle = obstacle & (top_over_floor >= config.step_height_m)
        if climb_region is not None:
            # Above the cell's own lowest voxel, or the floor when it reaches the band's
            # bottom; an empty cell's span is negative.
            top = z_rel_band[np.clip(occ_high, 0, n_z - 1).astype(np.int64)]
            rise = np.where(occ_low == 0, top - config.robot_z_bottom + FLOOR_CLEARANCE_M, z_span)
            obstacle = np.where(climb_region, rise >= step_m, obstacle)

    if config.dilation_cells > 0 and np.any(obstacle):
        obstacle = binary_dilation(obstacle, iterations=config.dilation_cells)
    return obstacle


#: A level camera looking along world +x (z forward, x right, y down): the orientation a
#: trajectory pose at world heading 0 carries (pose7_from).
LEVEL_CAMERA = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def way_direction(p, way, goal):
    """The direction (2,) a plan from `p` (x, y) sets off in: to the first point of `way`
    ((N, 2) or None) SCAN_WAY_AHEAD_M or more off, else to its last, else to `goal`. Not unit
    length; zero when everything is at `p`."""
    p = np.asarray(p, float)
    if way is not None and len(way):
        w = np.asarray(way, float) - p
        far = np.flatnonzero(np.hypot(w[:, 0], w[:, 1]) >= SCAN_WAY_AHEAD_M)
        return w[far[0]] if far.size else w[-1]
    return np.asarray(goal, float) - p


def _hold_to(trajectories, num_steps):
    """Pad each trajectory to `num_steps` by holding its last pose."""
    extra = num_steps - trajectories.shape[1]
    if extra <= 0:
        return trajectories
    return np.concatenate([trajectories, np.repeat(trajectories[:, -1:], extra, axis=1)], axis=1)


@njit(cache=True, nogil=True)
def heading_of_pose7(pose7):
    """World heading (rad) of a trajectory pose: its body +Z axis -- this stack's
    forward -- projected onto world XY.

    `math_utils.heading_of` is the same convention off a rotation matrix and says why
    it may only live in one place; this is its njit-able form for the pose7 rows the
    trajectories carry.
    """
    qx, qy, qz, qw = pose7[3], pose7[4], pose7[5], pose7[6]
    return np.arctan2(2.0 * (qy * qz - qw * qx), 2.0 * (qx * qz + qw * qy))


_FOOTPRINT_LAST = [None, None]


def footprint_cells(grid_xy_shape, origin, resolution, center_xy, fwd_xy, front_len, rear_len, half_w):
    """(x, y) bool mask of the grid cells whose centre lies inside the body rectangle.
    Tested within the body's bounding circle only, not the whole grid. Read-only: the same
    body asked for again (a frame asks three times) gets the same array."""
    key = (tuple(grid_xy_shape), tuple(np.asarray(origin[:2], float)), float(resolution),
           tuple(np.asarray(center_xy[:2], float)), tuple(np.asarray(fwd_xy[:2], float)),
           float(front_len), float(rear_len), float(half_w))
    if _FOOTPRINT_LAST[0] == key:
        return _FOOTPRINT_LAST[1]
    out = _footprint_cells(grid_xy_shape, origin, resolution, center_xy, fwd_xy, front_len, rear_len, half_w)
    out.flags.writeable = False
    _FOOTPRINT_LAST[:] = key, out
    return out


def _footprint_cells(grid_xy_shape, origin, resolution, center_xy, fwd_xy, front_len, rear_len, half_w):
    out = np.zeros(grid_xy_shape, dtype=bool)
    if not np.isfinite(center_xy[:2]).all():
        return out                       # a body nowhere covers nothing, as before
    reach = np.hypot(max(front_len, rear_len), half_w) + resolution
    lo = np.floor((np.asarray(center_xy[:2]) - reach - origin[:2]) / resolution).astype(int)
    hi = np.ceil((np.asarray(center_xy[:2]) + reach - origin[:2]) / resolution).astype(int) + 1
    i0, j0 = max(lo[0], 0), max(lo[1], 0)
    i1, j1 = min(hi[0], grid_xy_shape[0]), min(hi[1], grid_xy_shape[1])
    if i0 >= i1 or j0 >= j1:
        return out
    xs = origin[0] + (np.arange(i0, i1) + 0.5) * resolution - center_xy[0]
    ys = origin[1] + (np.arange(j0, j1) + 0.5) * resolution - center_xy[1]
    dx, dy = np.meshgrid(xs, ys, indexing='ij')
    along = dx * fwd_xy[0] + dy * fwd_xy[1]
    across = -dx * fwd_xy[1] + dy * fwd_xy[0]
    out[i0:i1, j0:j1] = (along >= -rear_len) & (along <= front_len) & (np.abs(across) <= half_w)
    return out


def edt(free):
    """scipy's distance_transform_edt(free) on a 2D mask, as float32 cells: each True
    cell's Euclidean distance to the nearest False one, 0 on the False ones. OpenCV's
    exact transform, two to three times faster, equal to scipy's to float32 rounding.
    With no False cell scipy measures every cell from (-1, 0), just off the first row,
    where OpenCV gives 2**64; that case keeps scipy's answer."""
    free = np.asarray(free, dtype=bool)
    if free.all():
        i, j = np.indices(free.shape)
        return np.sqrt((i + 1.0) ** 2 + j ** 2).astype(np.float32)
    return cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def distance_to_unseen(unknown, resolution):
    """Distance (m, float32) from each cell to the nearest `unknown` one: far everywhere when
    there is none. What the escape (tinynav_scan_bind.escape) holds backing and sidesteps to."""
    if not unknown.any():
        return np.full(unknown.shape, 1e3, np.float32)
    return edt(~unknown) * np.float32(resolution)


def _escape_label(moves):
    """The escape's moves, runs of one summed: 'back 0.20, left 0.10, turn -90'."""
    runs = []
    for mv in moves:
        name = 'turn' if mv.startswith('turn') else mv
        amount = (45 if mv == 'turn+' else -45) if name == 'turn' else 0.1
        if runs and runs[-1][0] == name:
            runs[-1][1] += amount
        else:
            runs.append([name, amount])
    return ', '.join(f'{k} {a:+.0f}' if k == 'turn' else f'{k} {a:.2f}' for k, a in runs)


def _smooth_name(info):
    """'smooth', or 'smooth (rest)' for escape_smooth's rung at rest between translations and turns."""
    return 'smooth' if info['rung'] == 'blend' else f"smooth ({info['rung']})"


def _smooth_label(info):
    """The escape's smoothing for the log: 'smooth: ok 3.1 ms 120 it 2.4 s' or 'fallback(<why>)',
    'smooth (rest): ...' for the rung at rest."""
    how = 'ok' if info['ok'] else f"fallback({info['why']})"
    return f"{_smooth_name(info)}: {how} {info['ms']:.1f} ms {info['iters']} it {info['duration']:.1f} s"


def esdf_off_the_body(obstacle_mask, ESDF_map, origin, resolution, center_xy, fwd_xy,
                      front_len, rear_len, half_w):
    """ESDF_map, or, when the body already stands on obstacle cells, the ESDF with
    those cells taken out.

    **What the body already stands on cannot veto every way off it.** An obstacle cell
    under the pose every candidate starts from refuses every row -- standing, turning and
    backing alike -- so the planner stops exactly when it has to choose a way out, and
    stays stopped. That happens whenever the body is inside an obstacle's skirt:
    something it has just passed, or a ghost in the grid. With those cells out, a row
    that carries the body onto any other obstacle cell still collides, so it can move off
    or along what it stands on, never further in. The rectangle is grown by a cell: an
    edge of the body can fall in a cell whose centre lies outside it.
    """
    under = obstacle_mask & footprint_cells(
        obstacle_mask.shape, origin, resolution, center_xy, fwd_xy,
        front_len + resolution, rear_len + resolution, half_w + resolution)
    if not under.any():
        return ESDF_map
    return edt(~(obstacle_mask & ~under)) * resolution


def sdf_off_the_body(obstacle_mask, origin, resolution, center_xy, fwd_xy, front_len, rear_len, half_w,
                     outside=None):
    """Signed distance (m, float32, negative inside) to `obstacle_mask`'s cells, those the
    body stands on taken out as esdf_off_the_body takes them: an optimizer needs a slope
    inside an obstacle, and none under the body that every candidate starts from.
    `outside`, when given, is esdf_off_the_body's grid for the same mask and body, the
    distance outside, which is not worked out again."""
    under = obstacle_mask & footprint_cells(
        obstacle_mask.shape, origin, resolution, center_xy, fwd_xy,
        front_len + resolution, rear_len + resolution, half_w + resolution)
    occ = obstacle_mask & ~under
    if outside is None:
        outside = edt(~occ) * resolution
    return (outside - edt(occ) * resolution).astype(np.float32)


def start_relief(sdf_off, sdf_plain, origin, resolution, center_xy, points, need, cap, reach, fade):
    """(grid, raise (m)): `sdf_off` (a signed distance with the cells under the body taken
    out), or where larger `sdf_plain` (the same without) raised by how far the body's start
    `points` (P, 2) fall short of `need` (m) on it, plus SCAN_RELIEF_SLACK_M, at most `cap`
    (m) but never less than the shortfall plus SCAN_RELIEF_FLOOR_M, the raise whole within
    `reach` (m) of `center_xy` and fading to none `fade` (m) further out. (`sdf_off`, 0)
    when they fall short of nothing; an infinite `need` raises by `cap`.

    **A body pressed into its clearance may move off or along what it touches, never
    deeper.** The cells under the body are taken out (sdf_off_the_body), but its skirt is
    not: a body whose side is inside the dilation, or whose circles are short of radius +
    margin, fails every way off, so it stands where it was put. Raised by its own shortfall,
    the start passes, a way that keeps or opens the gap passes, and one that closes it does
    not. Past `reach` + `fade` the clearance is whole again, so a way has to open it. **The
    cap bounds the slack, never the start**: a body further in than it would otherwise fail
    where it stands, and with it every way off, the straight one back included."""
    i = np.floor((points[:, 0] - origin[0]) / resolution).astype(int)
    j = np.floor((points[:, 1] - origin[1]) / resolution).astype(int)
    inside = (i >= 0) & (i < sdf_plain.shape[0]) & (j >= 0) & (j < sdf_plain.shape[1])
    if not inside.any():
        return sdf_off, 0.0
    short = need - float(sdf_plain[i[inside], j[inside]].min())
    raise_m = min(short + SCAN_RELIEF_SLACK_M, cap)
    if np.isfinite(short):
        raise_m = max(raise_m, short + SCAN_RELIEF_FLOOR_M)
    if short <= 0.0 or raise_m <= 0.0:
        return sdf_off, 0.0
    gx = origin[0] + (np.arange(sdf_plain.shape[0]) + 0.5) * resolution - center_xy[0]
    gy = origin[1] + (np.arange(sdf_plain.shape[1]) + 0.5) * resolution - center_xy[1]
    w = np.clip((reach + fade - np.hypot(gx[:, None], gy[None, :])) / fade, 0.0, 1.0)
    return np.maximum(sdf_off, sdf_plain + raise_m * w).astype(np.float32), raise_m


#: The clearance (m) the body's circles keep beyond a tracked mover's forecast disc.
MOVER_MARGIN_M = 0.1
#: How often (s) the planner repeats that track_movers is on and no movers frame is coming.
MOVERS_WARN_S = 10.0


#: SCAN-Planner's B-spline local trajectory (tinynav_scan_bind.plan), its
#: launch defaults (advanced_param.xml) but for the speed and acceleration limits, the robot's: the
#: control point spacing (m), the rebound clearance dist0 (m), the costs' weights, and the
#: tolerances its feasibility checks allow. Rebound moves a control point only, while what
#: collides is the circles its yaw swings out, 0.41 m each way on a B2: the body term, not
#: SCAN's, holds the circles body_clear (m) beyond radius + margin with weight lambda_body; the
#: movers' term, FAPP's, holds them dyn_margin (m) beyond each tracked mover's forecast disc at
#: the time each control point rules, with weight lambda_dyn.
#: The body's circles keep SCAN_MARGIN_M (m) beyond their radius from the dilated obstacles.
SCAN_PARAMS = dict(max_vel=ROBOT_CONFIG.traj_max_vel, max_acc=ROBOT_CONFIG.traj_max_acc, ctrl_pt_dist=0.2, dist0=0.2, lambda_smooth=1.0,
                   lambda_collision=1.0, lambda_feasibility=0.1, lambda_fitness=1.0,
                   feasibility_tolerance=0.5, vel_tolerance=1.0, acc_tolerance=1.0, astar_max_expand=100000,
                   lambda_body=100.0, body_clear=0.05, lambda_dyn=1000.0, dyn_margin=MOVER_MARGIN_M)
SCAN_MARGIN_M = 0.05
#: With RobotConfig.scan_side_clearance set (SCAN_UNDILATED), SCAN plans on the obstacles
#: undilated, and nothing else changes: its circles keep SCAN_CIRCLE_MARGIN_M beyond their
#: radius -- the side clearance less what a circle stands proud of the body's side --, and the
#: footprint is held SCAN_FOOT_CLEARANCE_M, the side clearance, off them. Unset, the dilated
#: grid, SCAN_MARGIN_M, and the footprint off its cells.
SCAN_UNDILATED = ROBOT_CONFIG.scan_side_clearance is not None


def scan_circle_margin(circ_r, half_w):
    """SCAN_CIRCLE_MARGIN_M for circles of radius `circ_r` over a footprint `half_w` to either
    side of their axis (circles_across): the side clearance less what a circle stands proud of
    that side."""
    return ROBOT_CONFIG.scan_side_clearance - (circ_r - half_w) if SCAN_UNDILATED else SCAN_MARGIN_M


def circles_across(front, rear, half_w):
    """The outline's half-extent across its circles' axis (circles_over lays them along the
    longer side)."""
    return min(half_w, (front + rear) / 2.0)


#: The rig's, at its own footprint_scale; the node's is over the outline in use (_circle_margin).
SCAN_CIRCLE_MARGIN_M = scan_circle_margin(ROBOT_CONFIG.circles()[1],
                                          circles_across(*ROBOT_CONFIG.collision_footprint()))
SCAN_FOOT_CLEARANCE_M = ROBOT_CONFIG.scan_side_clearance if SCAN_UNDILATED else 0.0
#: A trajectory planned at a speed this far (m/s) off scan_speed's now is planned again; one
#: under way is held to the lower of the two meanwhile. The escape's smoothed forward moves go
#: no faster than scan_speed either; its other moves keep SCAN_SPOT_SPEED.
SCAN_SPEED_REPLAN_MPS = 0.1


def scan_speed(cap):
    """The speed (m/s) SCAN plans at, and cmd_vel_control holds the trajectory to
    (SCAN_MAX_VEL_TOPIC), under /planning/speed_cap `cap` (m/s; None when not fresh): SCAN_PARAMS'
    max_vel when it is not a finite number, else it held between the walking floor
    (min_linear_vel) and max_linear_vel."""
    if cap is None or not np.isfinite(cap):
        return SCAN_PARAMS['max_vel']
    return min(max(cap, ROBOT_CONFIG.min_linear_vel), ROBOT_CONFIG.max_linear_vel)


#: How the planner drives it (SCAN's FSM): planned again once the robot is SCAN_REPLAN_M (m) from
#: where the trajectory started (fsm/thresh_replan) and not within SCAN_NO_REPLAN_M (m) of its
#: end (thresh_no_replan), when it no longer passes the checks or ends, and -- this node
#: publishing it laid on the robot, open loop -- when it is SCAN_OFF_COURSE_M (m) from the robot
#: or its target moved SCAN_TARGET_MOVED_M (m). One that no longer passes is driven on while
#: replanning, as long as its first SCAN_EMERGENCY_S (s) do (fsm/emergency_time_). Its local
#: target is SCAN_HORIZON_M (m) along the route (planning_horizon), no further along it than the
#: local grid less SCAN_EDGE_M (m) reaches -- a B2's circles reach 0.73 m ahead of its centre, and
#: off the grid is occupied --; the route's end, when occupied, is moved back along it. Planned with a fixed speed
#: limit, scan_speed, as SCAN is: no stopping law. A failed plan is tried again from
#: reach's A* way as the first guess, then from random ones, SCAN_RANDOM_TRIES tries in all. It is published dense, every traj_dt
#: (/planning/trajectory_dense), for cmd_vel_control to track as SCAN's closed-loop controller
#: does, each pose facing where it will be SCAN_LOOK_S on (its estimateDesiredYaw); while
#: that controller turns the robot in place it says so (/planning/execution_frozen) and the
#: trajectory's clock stands (go2_execution_frozen). A turn to the trajectory's heading over
#: SCAN_TURN_CHECK_RAD is checked for what the body sweeps turning in place.
SCAN_REPLAN_M = 1.0
#: The depth brake (brake.py) counts points from this high over the floor (m) up, or the
#: model's step height where that is higher: the floor's own noise brakes nothing.
BRAKE_FLOOR_M = 0.15
SCAN_NO_REPLAN_M = 0.1
SCAN_OFF_COURSE_M = 0.3
SCAN_TARGET_MOVED_M = 0.5
SCAN_EMERGENCY_S = 1.0
SCAN_HORIZON_M = 3.5
SCAN_EDGE_M = 0.8
SCAN_RANDOM_TRIES = 2
#: A local target the body cannot get to on the grid is replaced (tinynav_scan_bind.reach): by
#: the end of a way past it where it is occupied, else by the grid cell where a hypothesis way
#: through a free ring round the grid leaves it -- the paper's dead-end recovery (Sec. V-C),
#: a bounded move to the grid's edge that the grid then follows. A frame's plans together get
#: SCAN_BUDGET_MS (ms); one out of it is a failure, tried again next frame.
SCAN_BUDGET_MS = 15.0
#: A local target the grid holds no way to, while the route past it has a point the robot can
#: get to on the grid -- the route blocked since the map was built --, gives way to that point
#: (_scan_detour), looked for every SCAN_DETOUR_STEP_M (m), at most SCAN_DETOUR_TRIES ways searched.
SCAN_DETOUR_STEP_M = 0.25
SCAN_DETOUR_TRIES = 2
SCAN_LOOK_S = 0.8
SCAN_TURN_CHECK_RAD = 0.2
#: A plan from rest starts along the body's heading (_scan_start_state, the model's
#: scan_start_along_heading), at its scan_start_speed and SCAN_START_ACC_SHARE of
#: traj_max_acc, where the local target is within SCAN_START_MAX_OFF_RAD of the nose and
#: SCAN_START_MIN_M away; one guess, SCAN_START_BUDGET_SHARE of the frame's budget, and
#: refused, it is planned from rest as SCAN plans it -- not tried along the nose again
#: for that target until a plan is driven.
SCAN_START_MAX_OFF_RAD = np.deg2rad(90.0)
SCAN_START_MIN_M = 0.6
SCAN_START_ACC_SHARE = 0.8
SCAN_START_BUDGET_SHARE = 0.5
#: A trajectory not planned on for this long (s) is no plan under way: the frames stop with a
#: leg pilot ends on its own arrival radius, before the planner's (`stand (arrived)`), and the
#: next leg sets off from rest -- along the nose (_scan_start_state), not "under way" from the
#: last leg's trajectory, which left its start to SCAN: 150 deg off the nose on 8038
#: (2026-11-30, step 18), turned to in place and back. Frames come every ~0.1 s while driving.
SCAN_STALE_S = 1.0
#: A plan made under way starts at the driven trajectory's velocity only where that leads
#: along the new way: the way's direction is to its first point SCAN_WAY_AHEAD_M (m) off, else
#: to its end, else to the local target (way_direction). Against it -- the way round now on the
#: other side, behind --, it is planned from rest: carried on, it was a U-turn on the spot whose
#: heading swept round the side it bulged to, and the controller turning in place after it
#: turned the long way (the g1, r7 2026-12-01 13:07:57, 190 deg left for 160 deg right).
SCAN_WAY_AHEAD_M = 0.5
#: A ghost is a suspect column (scan_grid: something came in where the floor was seen) whose
#: occupied voxels no ray has hit for GHOST_UNSEEN_S (s): a person who walked on and is out of
#: view leaves one. About to stand with no plan, or to set off on one that first turns
#: GHOST_TURN_RAD or more or that only gets near the local target (reach's fallback), with a ghost within GHOST_RANGE_M (m) out of view in the way it would
#: take were the ghosts gone (reach on the grid without them), it first turns in place to look
#: at the nearest such ghost (_ghost_look: the escape's look, its turn held to the grid without
#: the ghosts) and plans again: a ghost seen gone is cleared, one still there is hit and no
#: ghost. Not again for GHOST_AGAIN_S (s) unless it moved GHOST_AGAIN_M (m); a ghost within
#: GHOST_LOOKED_M (m) of one looked at in the last GHOST_LOOKED_S (s) is not looked at again,
#: nor any once it looked GHOST_LOOKS times in that while -- a row of people standing across
#: the way, looked at one after another, kept the robot turned from the way they would leave
#: by (band_g1).
GHOST_UNSEEN_S = 1.0
GHOST_RANGE_M = 3.0
GHOST_TURN_RAD = np.deg2rad(120.0)
GHOST_AGAIN_S = 4.0
GHOST_AGAIN_M = 0.5
GHOST_LOOKED_M = 1.0
GHOST_LOOKED_S = 13.0
GHOST_LOOKS = 2
#: The escape (tinynav_scan_bind.escape, _escape_step): ESCAPE_AFTER_S (s) into a standstill
#: -- one lasting while the robot stays within ESCAPE_EPISODE_M (m) of where it first stood and
#: no plan is driven; step 1's moves (_scan_escape) inside it do not end it, and stop being
#: made unless a search finds the start already free to go --, a few forward, back, sidestep
#: and turn moves to where SCAN drives on are searched for within max(1.5 m, 1.5 body lengths),
#: max(2.5 m, 2.5 body lengths) from the second round, and driven smoothed or at
#: SCAN_SPOT_SPEED (ESCAPE_FRAME_BUDGET_MS below). Where the search finds the start free to go,
#: step 1's move is made; with none to make, it turns in place toward the grid's way, a turn
#: over SCAN_TURN_CHECK_RAD that passes the gate, driven as its moves are; else that round
#: fails. A round fails too when the search finds nothing, nothing it finds passes the checks,
#: or the moves under way are refused more than ESCAPE_RESEARCHES times; stood again within
#: ESCAPE_AGAIN_M (m) of the last escape's start or end, that one failed too. ESCAPE_ROUNDS
#: failed, it gives up until the target moves SCAN_TARGET_MOVED_M, the robot gets
#: ESCAPE_RESET_M (m) from where it did, or ESCAPE_RETRY_S (s) pass -- the grid forgets
#: (scan_grid.OCC_FORGET_S), so what hemmed it in may be gone; that far from both ends of
#: the last escape, the rounds start over. Blocked by unseen cells, it first turns toward them where it can and
#: looks ESCAPE_LOOK_S (s), once a round. A search stops at ESCAPE_BUDGET_MS, at
#: ESCAPE_MAX_EXPAND poses, or after ESCAPE_GOAL_CHECKS ways to the target looked for.
ESCAPE_AFTER_S = 2.0
ESCAPE_EPISODE_M = 0.3
ESCAPE_RESET_M = 1.0
ESCAPE_AGAIN_M = 0.5
ESCAPE_ROUNDS = 3
ESCAPE_RETRY_S = 5.0
ESCAPE_RESEARCHES = 2
ESCAPE_LOOK_S = 1.0
ESCAPE_GOAL_CHECKS = 12
ESCAPE_MAX_EXPAND = 30000
ESCAPE_BUDGET_MS = 25.0
#: The escape's moves are driven as one smooth trajectory (tinynav_scan_bind.escape_smooth,
#: _escape_smooth_rows) kept within ESCAPE_TUBE_M (m) of the searched path; when it fails, or
#: the gate refuses it, the moves themselves are. ESCAPE_FRAME_BUDGET_MS bounds the search
#: plus the smoothing in one frame, wall time from the search's start, so it holds on the
#: Jetson as measured there: each smoothing gets what is left, none once it is spent.
ESCAPE_FRAME_BUDGET_MS = 30.0
ESCAPE_TUBE_M = 0.10
#: A body stood pressed into its clearance (_scan_relief, start_relief): SCAN's grid is raised
#: by its circles' shortfall of radius + _circle_margin(), whole within the body's reach and
#: fading to none SCAN_RELIEF_M (m) further out. The raise is SCAN_RELIEF_SLACK_M (m) more than
#: the shortfall -- room for the tail a long body swings in as it turns off a wall it lies along,
#: some 7 deg on a B2, and for the grid's cells and the optimizer's interpolation to agree on
#: the start --, never more than what the dilation and _circle_margin() add for the circles, so
#: the circles stay off the obstacles themselves -- except a body already further in, raised
#: SCAN_RELIEF_FLOOR_M past its shortfall: its start passes, and only ways that keep or open its
#: gap. SCAN plans on the grid so raised, reach and the escape's search on it raised by that
#: cap whole; the gate (_scan_refusal) reads it unrelieved. **It never grows while the body
#: stays pressed**: raised again from wherever each frame finds the body, the slack would let it
#: in a little deeper every frame, onto what it is pressed against.
SCAN_RELIEF_M = 0.3
SCAN_RELIEF_SLACK_M = 0.05
SCAN_RELIEF_FLOOR_M = 0.01
#: Step 1 (_scan_escape) runs first in a standstill; from ESCAPE_AFTER_S the escape's search runs
#: instead, and where it finds the start free to go (`start`) step 1's moves go on, the escape's
#: turn toward the way made only when step 1 makes no move. A plan refused only for the turn its
#: trajectory starts with -- in place, or lagging behind the trajectory as the controller drives
#: it --, step 1 turns where it stands when that passes, else drives straight along its heading --
#: ahead first, then back onto seen cells -- at SCAN_SPOT_SPEED (m/s), at most SCAN_SPOT_M (m), to
#: the nearest place where the body can turn about; then it plans again.
SCAN_SPOT_M = 2.0
SCAN_SPOT_SPEED = 0.3
#: Stood with no plan and no room for the turn ahead or behind, it steps sideways at the same
#: speed -- left, right, back-left, back-right, nearest first, every SCAN_SIDESTEP_M (m) --, onto
#: seen cells only, to where the turn passes; at most SCAN_SIDESTEP_CHECKS ways checked a frame,
#: and when there is no move to make, none looked for again for SCAN_ESCAPE_WAIT_S (s).
SCAN_SIDESTEP_M = (0.1, 0.2, 0.3, 0.4, 0.5)
SCAN_SIDESTEP_CHECKS = 4
SCAN_ESCAPE_WAIT_S = 0.5
#: With no plan to make it for, room is made for the turn to the target only where the body
#: cannot turn all the way round (_scan_turns_round): with room all round, no step aside makes a
#: way appear. One standstill -- from the first frame with no plan to the next plan driven, or to
#: the target moving SCAN_TARGET_MOVED_M -- makes such moves at most SCAN_AIM_MOVES times (a
#: step cut short, or short of where it was planned to end, takes another).
SCAN_AIM_MOVES = 6
#: SCAN_DUMP_AFTER_S (s) into a standstill, the planner's view is written once to the
#: stuck_dump_dir parameter's directory (empty: none) as an .npz, to replay offline.
SCAN_DUMP_AFTER_S = 3.0
#: Stood, a frame within SCAN_STOOD_MOVED_M (m) and SCAN_STOOD_TURNED_RAD of the pose last
#: planned, the target unmoved, is answered as that one was for SCAN_STOOD_REPLAN_S (s): reach
#: and the plans would find what they found, at up to tens of ms a frame on a Jetson.
SCAN_STOOD_REPLAN_S = 0.2
SCAN_STOOD_MOVED_M = 0.01
SCAN_STOOD_TURNED_RAD = 0.01


@njit(cache=True, nogil=True)
def _ramp(v, prev, step):
    """The speed `v` as one tick from `prev` gets it (cmd_vel_control._gentle's grow, no floor):
    its size grows by at most `step`, from zero on a reversal, and shrinks at once."""
    had = abs(prev) if v * prev > 0.0 else 0.0
    return np.sign(v) * min(abs(v), had + step)


@njit(cache=True, nogil=True)
def controller_drive(pos, heads, p0, theta0, v0, kp_yaw, kp_pos, threshold, w_max, vx_max, vy_max, acc, spin_acc,
                     dt):
    """(positions (M, 2), headings (M,)), M at most 3 S: the rows `pos` (S, 2) facing `heads`
    (S,), one every `dt`, as cmd_vel_control's _track_dense then _gentle drive them, a tick
    every `dt` from `p0` facing `theta0` at the body-frame speed `v0` (forward, left; m/s), not
    turning, the speeds integrated.

    Each tick the heading is P-controlled by `kp_yaw` to the row's at the clock, at most
    `w_max`; past `threshold` the body turns where it stands with the clock stood. Else the
    clock moves on and the body is asked for the row's velocity plus `kp_pos` times the
    position error, held to max(`vx_max`, `vy_max`), then each body axis to its own cap. Speeds
    grow at most `acc` / `spin_acc` a second, a reversal from zero, and shrink at once; the
    sideways one is scaled by 1 - |turn rate| / `w_max`. Not modelled: the chassis's minimum
    speeds, and the stop within scan_finish_dist of the end -- the model stops where the
    clock reaches the end."""
    S = pos.shape[0]
    M = 3 * S
    out_p = np.empty((M, 2))
    out_h = np.empty(M)
    x, y, yaw = p0[0], p0[1], theta0
    out_p[0, 0], out_p[0, 1] = x, y
    out_h[0] = yaw
    vx, vy, wz = v0[0], v0[1], 0.0
    cap = max(vx_max, vy_max)
    m, k = 1, 0
    while m < M:
        # _track_dense reads the heading at the clock's segment, the last segment's at the end.
        yaw_err = heads[min(k, max(S - 2, 0))] - yaw
        yaw_err = np.arctan2(np.sin(yaw_err), np.cos(yaw_err))
        cw = min(max(kp_yaw * yaw_err, -w_max), w_max)
        cx, cy = 0.0, 0.0
        c, s = np.cos(yaw), np.sin(yaw)
        if abs(yaw_err) <= threshold:
            if k == S - 1:
                break
            k += 1
            j = min(k, S - 2)
            ux = (pos[j + 1, 0] - pos[j, 0]) / dt + kp_pos * (pos[k, 0] - x)
            uy = (pos[j + 1, 1] - pos[j, 1]) / dt + kp_pos * (pos[k, 1] - y)
            n = np.hypot(ux, uy)
            if n > cap:
                ux, uy = ux * cap / n, uy * cap / n
            cx = min(max(c * ux + s * uy, -vx_max), vx_max)
            cy = min(max(-s * ux + c * uy, -vy_max), vy_max)
        wz = _ramp(cw, wz, spin_acc * dt)
        cy *= max(0.0, 1.0 - abs(wz) / w_max)
        vx = _ramp(cx, vx, acc * dt)
        vy = _ramp(cy, vy, acc * dt)
        x += (c * vx - s * vy) * dt
        y += (s * vx + c * vy) * dt
        yaw += wz * dt
        out_p[m, 0], out_p[m, 1] = x, y
        out_h[m] = yaw
        m += 1
    return out_p[:m], out_h[:m]


def polyline_points(path, s):
    """(points (K, 2), unit directions (K, 2)) at the arc lengths `s` (K,) (m) along the
    polyline `path` (M, 2), clamped to its ends."""
    seg = np.diff(path, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    s = np.clip(np.asarray(s, dtype=float), 0.0, cum[-1])
    k = np.clip(np.searchsorted(cum, s, side='right') - 1, 0, len(seg) - 1)
    d = seg[k] / np.maximum(lens[k], 1e-9)[:, None]
    return path[k] + d * (s - cum[k])[:, None], d


def polyline_progress(path, xy):
    """Arc length (m) along the polyline `path` (M, 2) of its point nearest `xy`; the
    first such point where several are as near."""
    seg = np.diff(path, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.r_[0.0, np.cumsum(lens)]
    ok = lens >= 1e-9
    if not ok.any():
        return 0.0
    rel = np.asarray(xy, dtype=float)[:2] - path[:-1]
    u = np.clip((rel * seg).sum(axis=1) / np.where(ok, lens, 1.0) ** 2, 0.0, 1.0)
    dist = np.hypot(*(rel - u[:, None] * seg).T)
    dist[~ok] = np.inf
    k = int(np.argmin(dist))
    return float(cum[k] + u[k] * lens[k])


def pose7_from(pos, theta, z):
    """(S, 7) poses: positions `pos` (S, 2) facing the world headings `theta` (S,); z as
    given; the camera orientation the rows carry."""
    out = np.empty((len(pos), 7))
    out[:, :2] = pos
    out[:, 2] = z
    for k, h in enumerate(theta):
        c, s = np.cos(h), np.sin(h)
        out[k, 3:] = matrix_to_quat(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ LEVEL_CAMERA)
    return out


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
#: Poses in a planned trajectory: 3 s every traj_dt (0.1 s), both ends.
PLAN_STEPS = 31
#: The tracked movers' forecasts (mover_tracker): for this long (s) a row may not bring
#: the body into one's disc as it is now, carried along its velocity, further than it
#: starts; and a row pays MOVER_S_PER_S for every second of its first MOVER_HORIZON_S the
#: body spends within MOVER_SOFT_M (m) of one's growing disc (mover_costs).
MOVER_HARD_S = 1.5
MOVER_HORIZON_S = 3.0
MOVER_SOFT_M = 0.5
MOVER_S_PER_S = 4.0


def mover_gaps(trajectories, centers, circ, circ_r):
    """(N, S, K) distance (m) from the body's circles (RobotConfig.circles: offsets (C, 2)
    and radius) at each pose of `trajectories` (N, S, 7: control centre, camera orientation)
    to each mover's forecast centre at the same step (centers (K, S, 2)), less the circles'
    radius: take a disc's radius off it for the clearance, negative where they overlap."""
    q = trajectories[..., 3:]
    fwd = np.stack([2.0 * (q[..., 0] * q[..., 2] + q[..., 3] * q[..., 1]),
                    2.0 * (q[..., 1] * q[..., 2] - q[..., 3] * q[..., 0])], axis=-1)
    fwd /= np.maximum(np.linalg.norm(fwd, axis=-1, keepdims=True), 1e-9)
    left = np.stack([-fwd[..., 1], fwd[..., 0]], axis=-1)
    body = (trajectories[..., None, :2] + fwd[..., None, :] * circ[:, :1]
            + left[..., None, :] * circ[:, 1:])                                     # N S C 2
    d = np.linalg.norm(body[:, :, :, None] - centers.transpose(1, 0, 2)[None, :, None], axis=-1)
    return d.min(axis=2) - circ_r


def route_on_grid(route_xy, shape, origin, resolution):
    """Whether the route (N, 2) has a stretch on the grid, as build_route_fields' has_route
    says: at least two points, some length, and a point on the grid -- every point, where
    it samples the route between them at half a cell (a map_node route is that dense)."""
    if route_xy is None or len(route_xy) < 2:
        return False
    route = np.asarray(route_xy, dtype=float)
    if not np.linalg.norm(np.diff(route, axis=0), axis=1).sum() > 1e-9:
        return False
    rc = ((route - np.asarray(origin[:2])) / resolution).astype(np.int64)
    return bool(((rc >= 0) & (rc < np.asarray(shape[:2]))).all(axis=1).any())


#: The lane: a cell further than LANE_HALF_M (m) from the global route is an obstacle to the
#: planner, so a detour round people or a blocked stretch goes no further aside than that,
#: and with no way within it the robot stands. Where the robot already stands further off,
#: the lane is LANE_SLACK_M wider than that, so it is never walled out of where it is.
LANE_HALF_M = 1.5
LANE_SLACK_M = 0.5


def route_offset(route_xy, xy):
    """The signed distance (m) of `xy` from the polyline `route_xy` (N, 2): left of it
    (as it runs) positive."""
    r = np.asarray(route_xy, float)
    a, seg = r[:-1], np.diff(r, axis=0)
    ll = (seg ** 2).sum(1)
    ok = ll > 1e-12
    if not ok.any():
        return float(np.hypot(*(np.asarray(xy, float) - r[0])))
    a, seg, ll = a[ok], seg[ok], ll[ok]
    p = np.asarray(xy, float)
    t = np.clip(((p - a) * seg).sum(1) / ll, 0.0, 1.0)
    d = p - (a + t[:, None] * seg)
    k = int(np.argmin(np.hypot(d[:, 0], d[:, 1])))
    cross = seg[k, 0] * d[k, 1] - seg[k, 1] * d[k, 0]
    return float(np.copysign(np.hypot(*d[k]), cross))


def lane_mask(route_xy, shape, origin, resolution, robot_xy, half_m=LANE_HALF_M):
    """The cells (bool, `shape` (nx, ny)) outside the lane round `route_xy` (N, 2, world),
    half_m wide each side or LANE_SLACK_M wider than `robot_xy` stands off it; None when the
    route has no stretch on the grid. The route is rasterised on the grid grown by the half
    width, so a cell's nearest route point may lie off the grid."""
    if not route_on_grid(route_xy, shape, origin, resolution):
        return None
    half = max(half_m, abs(route_offset(route_xy, robot_xy)) + LANE_SLACK_M)
    pad = int(np.ceil(half / resolution)) + 2
    route = np.asarray(route_xy, float)
    a, d = route[:-1], np.diff(route, axis=0)
    # Only the segments whose box meets the grown grid, each sampled at half a cell.
    lo = np.asarray(origin[:2]) - pad * resolution
    hi = lo + (np.asarray(shape[:2]) + 2 * pad) * resolution
    near = ((np.minimum(a, a + d) <= hi) & (np.maximum(a, a + d) >= lo)).all(1)
    a, d = a[near], d[near]
    n = np.maximum(np.ceil(np.hypot(d[:, 0], d[:, 1]) / (resolution / 2)).astype(int), 1)
    k = np.repeat(np.arange(len(n)), n)
    t = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
    pts = np.concatenate([a[k] + (t / n[k])[:, None] * d[k], route[-1:]])
    big = (shape[0] + 2 * pad, shape[1] + 2 * pad)
    rc = np.floor((pts - np.asarray(origin[:2])) / resolution).astype(np.int64) + pad
    rc = rc[((rc >= 0) & (rc < np.asarray(big))).all(1)]
    on = np.zeros(big, bool)
    on[rc[:, 0], rc[:, 1]] = True
    if not on.any():
        return None
    dist = edt(~on)[pad:pad + shape[0], pad:pad + shape[1]] * resolution
    return dist > half


def route_left_at(route_xy, xy):
    """Route arc length left from the route point nearest `xy` to the route's end."""
    route_xy = np.asarray(route_xy, dtype=float)
    k = int(np.argmin(np.linalg.norm(route_xy - np.asarray(xy, dtype=float), axis=1)))
    return float(np.linalg.norm(np.diff(route_xy[k:], axis=0), axis=1).sum())


def route_blocked_ahead(ESDF_map, path_dist_map, remaining_map, rem_here, stop_rem, half_w):
    """Whether an obstacle is on the route between the robot and the stop pose: a route
    cell whose remaining arc lies in [stop_rem, rem_here] has ESDF under `half_w`, so the
    body would not fit driving the route itself. `half_w`, not plus the safety radius: the
    route is where the capture drove, often closer to a wall than that. Route cells are
    the zeros of `path_dist_map` (build_route_fields); cells off the grid are not seen."""
    ahead = ((path_dist_map == 0.0) & (remaining_map <= rem_here)
             & (remaining_map >= stop_rem))
    return bool((ESDF_map[ahead] < half_w).any())



def build_route_fields(route_xy, shape, origin, resolution):
    """
    Rasterize a route into the lookup maps read by the trajectory scoring, so scoring costs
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


#: scipy's default binary structure in 2D: the four neighbours and the cell.
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def dilate_cross(mask, iterations):
    """scipy.ndimage.binary_dilation(mask, iterations=iterations) of a 2D bool mask, as
    OpenCV computes it: the same cells, several times faster."""
    return cv2.dilate(mask.astype(np.uint8), _CROSS, iterations=iterations).astype(bool)


def path_of(poses, header, reuse=None):
    """A world-frame Path of the (S, 7) `poses`, stamped as `header` (whose frame_id it
    sets). `reuse`, what this returned last time for the same topic, is refilled rather than
    built again -- rclpy's message constructors were ~1 ms a frame for the dense trajectory;
    it was serialized when published, so refilling it changes nothing sent."""
    path = reuse if reuse is not None else Path()
    header.frame_id = 'world'
    path.header = header
    msgs = path.poses
    while len(msgs) < len(poses):
        msgs.append(PoseStamped())
    del msgs[len(poses):]
    for ps, (x, y, z, qx, qy, qz, qw) in zip(msgs, np.asarray(poses, dtype=float).tolist()):
        ps.header = header
        pp, po = ps.pose.position, ps.pose.orientation
        pp.x, pp.y, pp.z = x, y, z
        po.x, po.y, po.z, po.w = qx, qy, qz, qw
    return path


def frame_log(level, text):
    """A log line of every frame, as rclpy prints one but on stdout, and not on /rosout.
    rclpy's logger finds its caller's source file on every call (inspect), ~1 ms a line on
    a loaded Jetson."""
    print(f'[{level}] [{time.time():.9f}] [planning_node]: {text}')


#: Poses kept for a depth frame to find its own by stamp: a second of the 20 Hz stream,
#: well over the time a depth frame arrives after its pose.
POSES_KEPT = 20
#: Depth frames kept waiting for their pose and mask: the newest and the one before it.
PENDING_KEPT = 2


# === PlanningNode class ===
class PlanningNode(Node):
    """The planner of the module docstring: one depth frame and its pose in, a trajectory
    out on /planning/trajectory_path and, every traj_dt, /planning/trajectory_dense."""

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
            f"z_band=[{ROBOT_CONFIG.obstacle.robot_z_bottom}, {ROBOT_CONFIG.obstacle.robot_z_top}]m rel base_link, "
            f"step={ROBOT_CONFIG.obstacle.step_height_m}m)"
        )
        # The outline collision is checked over, from the rig's scale until a map sends
        # its own (footprint_scale_callback). Every check reads _collision_fp, so a
        # change of scale takes effect from the next planning cycle, in this process.
        self._use_footprint_scale(ROBOT_CONFIG.footprint_scale)
        self.bridge = CvBridge()
        self.path_pub = self.create_publisher(Path, '/planning/trajectory_path', 10)
        self.obstacle_mask_pub = self.create_publisher(OccupancyGrid, '/planning/obstacle_mask', 10)
        # the raw grid, for planning_vis_node's views
        self.occupancy_3d_pub = self.create_publisher(Image, '/planning/occupancy_3d', 10)
        # What each frame decided (fwd_ok, follow, the first step's speed). Published rather
        # than only logged so a tracer can keep it: container logs do not survive the round.
        self.gate_pub = self.create_publisher(String, '/planning/gate', 10)
        #: Upstream's hysteresis state: once reverse engages it stays engaged until the
        #: corridor opens past REVERSE_EXIT_M. It was lost in merge `3a69dbc`, whose
        #: subject says it brings in #247's reverse gate.
        self.reverse_engaged = False
        # ---- occupancy source: the camera's depth, or the lidar's returns -----
        # Dark rooms are where the camera's depth gives out (few textured pixels
        # to match, so it drops frames or returns noise) while the lidar keeps
        # returning range. The lidar path casts the same kind of votes into the
        # same grid (cast_points), so everything past the grid update is unchanged.
        #
        # **One source, chosen at start-up** (restart-to-apply): pilot saves the
        # operator's choice to PILOT_SETTINGS_PATH and the pipeline for the OTHER
        # source is never built -- only the selected stream is subscribed and
        # deserialized. A switch applies on the next planner start; there is no
        # runtime topic for it.
        self.occupancy_source = self._read_setting(
            'occupancy_source', ('depth', 'lidar'),
            os.environ.get('TINYNAV_OCCUPANCY_SOURCE', 'depth'))
        self._lidar_topic = os.environ.get('TINYNAV_LIDAR_TOPIC', '/livox/lidar')
        self._lidar_calib = os.environ.get('TINYNAV_LIDAR_CALIB', '/looper/calib/extrinsics.yaml')
        self.lidar_step = max(1, int(os.environ.get('TINYNAV_LIDAR_STEP', '4')))
        self.lidar_min_range = float(os.environ.get('TINYNAV_LIDAR_MIN_RANGE', '0.3'))
        self.T_lidar_to_cam = self._load_lidar_calib()
        # The operator's global linear-speed ceiling: clamped onto the schedule
        # (with the map's own capture-speed prior, whichever is lower). None =
        # uncapped.
        saved_speed = self._read_setting('max_speed', None, None)
        self._user_max_speed = float(saved_speed) if saved_speed else None
        self.get_logger().info(
            f'occupancy source {self.occupancy_source} '
            f'(max speed {self._user_max_speed if self._user_max_speed else "uncapped"})')
        if self.occupancy_source == 'lidar' and self.T_lidar_to_cam is None:
            self.get_logger().error(
                'lidar occupancy requested but no calibration -- planner starts '
                'with no occupancy input; fix the calib and restart')
        # The depth brake (brake.py): the forward speed cmd_vel_control may drive at, every
        # depth frame with a goal.
        self.brake_pub = self.create_publisher(Float32, '/planning/brake_speed', 10)
        self._brake = Brake(ROBOT_CONFIG.max_linear_decel)
        self._brake_last = None     # (t, control centre xy) of the last frame braked on
        # The lane (lane_mask) this frame.
        self._lane = None
        # **The newest ready frame, never a queue of them** (_take_ready). A frame
        # that waited while the one before it was planned is planned on a world that has
        # moved on, and once the loop runs near the frame period a FIFO keeps every frame
        # waiting about two loops. One slot per stamp: what arrives during a loop replaces
        # what the middleware holds, so the next one taken is the newest.
        #
        # **Planned on its own thread (plan_forever), never in a callback.** On the
        # executor's one thread a loop holds every subscription for its length, and a
        # queue that falls behind -- the detector masks -- never catches up: each loop
        # plans whatever older frame the late inputs complete. The callbacks only file
        # their inputs, under _inputs, which also guards _masks.
        self._inputs = threading.Condition()
        self._pending = {}
        self._poses = {}
        # Two, not one: the Looper sends depth in pairs ~10ms apart, and a queue of one
        # drops the first of each pair while a frame (~70ms) is being planned.
        latest_depth_only = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.RELIABLE
        )
        poses_covering_one_depth_frame = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE
        )
        if self.occupancy_source == 'depth':
            self.depth_sub = message_filters.Subscriber(self, Image, '/slam/depth',
                                                        qos_profile=latest_depth_only)
            self.pose_sub = message_filters.Subscriber(self, Odometry, '/slam/odometry_visual',
                                                       qos_profile=poses_covering_one_depth_frame)
            # Approximate, not exact: on the camera odom line the bridge stamps the kf
            # stream with the depth frame's stamp, so pairs are bit-equal and the slop
            # never engages; on the lidar odom line odometry_visual carries lightning's
            # own stamps, and exact equality pairs nothing -- the planner sits silent.
            # Depth ~12 Hz against ~10 Hz odom: 0.06 covers the 50 ms worst-case skew.
            # The pair is filed for the plan thread (_on_paired), which plans the newest
            # ready one; it never plans inside the synchronizer's callback.
            self.ts = message_filters.ApproximateTimeSynchronizer(
                [self.depth_sub, self.pose_sub], queue_size=10, slop=0.06)
            self.ts.registerCallback(self._on_paired)
        else:
            self._build_lidar_pipeline()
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
        # Derive the grid's z extent and vertical offset from the camera-relative
        # obstacle band.
        z_layers = int(round((self.obstacle_config.robot_z_top - self.obstacle_config.robot_z_bottom) / self.resolution))
        # The local grid's side (m), and how far (m) ahead of the camera, along its heading,
        # its centre sits: 5 m and 1.0 is 3.5 m ahead and 1.5 m behind. Centred, the grid
        # holds only half the 5 m the camera sees ahead; off centre, a turn about gives up
        # what was more than 1.5 m behind. The defaults are the robot's.
        self.declare_parameter('local_grid_m', ROBOT_CONFIG.local_grid_m)
        self.declare_parameter('local_grid_ahead_m', ROBOT_CONFIG.local_grid_ahead_m)
        self._grid_ahead_m = float(self.get_parameter('local_grid_ahead_m').value)
        cells = int(round(float(self.get_parameter('local_grid_m').value) / self.resolution))
        self.grid_shape = (cells, cells, z_layers)
        self.z_grid_drop = -(self.obstacle_config.robot_z_top + self.obstacle_config.robot_z_bottom) / 2

        self.origin = np.array(self.grid_shape) * self.resolution / -2.
        self.step = 4
        self._traj_dt = 0.1
        # Detector masks feed the layers' dynamic layer.
        self.declare_parameter('dynamic_mask_topic', '/object_detection/instance_mask')
        self.declare_parameter('dynamic_detections_topic', '/object_detection/detections')
        # Classes that walk (dynamic, never settled into the static layer) and that are
        # moved and left (dynamic, settled once they stay put): mover_classes' table.
        self.declare_parameter('mover_classes', mover_class_names())
        self.declare_parameter('parkable_classes', parkable_class_names())
        # Keep trajectories off where mover_node's movers will be (SCAN's movers' term and the
        # movers' check). Off by default: pilot-nav.json starts no mover_node, and the planner
        # avoids people through the grid's dynamic layer alone.
        self.declare_parameter('track_movers', False)
        # The only planner and grid there are. Still declared, so that a launch asking for
        # another one fails here instead of quietly running these.
        self.declare_parameter('local_planner', 'scan')
        self.declare_parameter('occupancy_model', 'layers')
        for name, only in (('local_planner', 'scan'), ('occupancy_model', 'layers')):
            if str(self.get_parameter(name).value) != only:
                raise ValueError(f'{name} {self.get_parameter(name).value!r}: only {only!r}')

        # Collision is checked over the WHOLE 3 s rollout, as upstream does. A
        # receding-horizon "commit" window was tried here -- checking only ~0.8 m ahead
        # so a distant wall could not veto a trajectory whose near segment is clear --
        # but it let the planner commit to trajectories it had not fully vetted, and the
        # freeze it was meant to prevent turned out to have other causes.

        # The grid: scan_grid's per-voxel vote (SCAN-Planner's log-odds, a voxel unknown until
        # a ray touches it) plus a dynamic layer fed by the segmentation masks; an occupied voxel
        # no ray hits for scan_grid.OCC_FORGET_S is forgotten. `occupancy_grid` is a property
        # over this cache — the eager np.zeros allocation predates SCAN and died on it.
        self._occupancy_grid = None
        self._layers = ScanGrid(self.grid_shape, self.resolution)
        self._cols = None       # the layers' grid by column since the last update (_layer_columns)
        self._travel_m, self._last_cam_xyz = 0.0, None   # the layers' backstop odometer
        # mover_node's newest MoversFrame, None without one; and the frame time being planned.
        self._track_movers = bool(self.get_parameter('track_movers').value)
        self._movers, self._plan_now = None, None
        self.create_subscription(String, MOVERS_TOPIC, self._on_movers, 10)
        # SCAN-Planner's B-spline local trajectory, with rebound. Imported here, not at the
        # top: build_map_node imports this module for run_raycasting_loopy, without the bind.
        from tinynav import tinynav_scan_bind
        self._scan = tinynav_scan_bind
        # The B-spline driven (ctrl, ts, duration, its clock t, the stamp it was read at, where
        # it started, its target), a back-off under way (stamp, rows), and since when the robot
        # has stood.
        self._scan_traj, self._scan_back, self._scan_still = None, None, None
        self._scan_raised = {}      # _scan_relief's raise per grid while the body stays pressed
        # Plans failed in a row (continuous_failures_count_): the random first guess's spread.
        self._scan_fails = 0
        self._scan_along_refused = None   # the target a start along the nose was refused for
        # When a move to make room for a turn may be looked for again (_scan_escape); the
        # standstill under way (_scan_standstill) and the target of the frame planned; the
        # answer of the last frame stood (_plan_scan's reuse); where standstills are written.
        self._scan_escape_after = -np.inf
        self._scan_episode = None
        self._escape = self._escape_said = None
        self._ghost_looked = None            # (s, xy) of the last ghost look
        self._ghost_points = []              # (s, xy) of the ghosts looked at
        self._hfov_half = 0.0                # the camera's level half field of view (rad)
        self._scan_target = None
        self._scan_stood = None
        self.declare_parameter('stuck_dump_dir', '')
        self._stuck_dump_dir = str(self.get_parameter('stuck_dump_dir').value)
        # What cmd_vel_control said last about turning in place first: (frozen, monotonic s).
        self._scan_frozen = (False, 0.0)
        self._drive(None)
        self.dense_pub = self.create_publisher(Path, '/planning/trajectory_dense', 10)
        self.scan_max_vel_pub = self.create_publisher(Float32, SCAN_MAX_VEL_TOPIC, 10)
        # path_prior sends an unchanged cap again every second.
        self.declare_parameter('speed_cap_ttl_s', 2.0)
        self._speed_cap_ttl_ns = int(float(self.get_parameter('speed_cap_ttl_s').value) * 1e9)
        self._speed_cap, self._speed_cap_stamp_ns = None, None
        self.create_subscription(Float32, '/planning/speed_cap', self.speed_cap_callback, 10)
        self.create_subscription(Bool, '/planning/execution_frozen',
                                 lambda m: setattr(self, '_scan_frozen', (bool(m.data), time.monotonic())), 10)
        from vision_msgs.msg import Detection2DArray
        movers, parkables = (list(self.get_parameter(n).value) for n in ('mover_classes', 'parkable_classes'))
        self._masks = DetectionMasks(movers, parkables,
                                     min_scores={n: class_spec(n).min_score for n in movers + parkables})
        # Every mask, not the last few: a frame _take_ready is waiting on must find its
        # own, and a short queue drops it while the executor is busy. Filing one is cheap
        # (DetectionMasks builds a group image only for the frame planned).
        self.create_subscription(Image, str(self.get_parameter('dynamic_mask_topic').value),
                                 self._on_instance_mask, 10)
        self.create_subscription(Detection2DArray,
                                 str(self.get_parameter('dynamic_detections_topic').value),
                                 self._on_detections, 10)

        self.K = None
        self.baseline = None

        self.create_subscription(Odometry, '/control/target_pose', self.target_pose_callback, 10)
        self.target_pose = None

        self.poi_change_sub = self.create_subscription(Odometry, "/mapping/poi_change", self.poi_change_callback, 10)

        # map_node's global plan: SCAN's local target runs along it, and strict follow reads
        # it as queryable maps (build_route_fields).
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

        # Strict follow, a per-map flag the agent side sends (tinynav-pilot sends it at
        # 1 Hz for the loaded map): when the route to the carrot is blocked the robot
        # stands still instead of going around. Off when the stream is stale.
        self.declare_parameter('strict_follow_ttl_s', 3.0)
        self._strict_follow_ttl_ns = int(float(self.get_parameter('strict_follow_ttl_s').value) * 1e9)
        self._strict_follow = False
        self._strict_follow_stamp_ns = None
        self.create_subscription(Bool, '/planning/strict_follow', self.strict_follow_callback, 10)
        # Whether strict follow stands when the route before the stop pose is blocked.
        # Stale or never sent means it does; False keeps aiming at the stop pose.
        self._strict_stand = True
        self._strict_stand_stamp_ns = None
        self.create_subscription(Bool, '/planning/strict_stand', self.strict_stand_callback, 10)
        # map_node's stop pose: where the strict-follow check ends (route_blocked_ahead).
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

    def stop_pose_callback(self, msg):
        self._stop_xy = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        self._stop_stamp_ns = self.get_clock().now().nanoseconds

    def speed_cap_callback(self, msg):
        self._speed_cap = float(msg.data)
        self._speed_cap_stamp_ns = self.get_clock().now().nanoseconds

    def _scan_speed(self):
        fresh = self._signal_fresh(self._speed_cap_stamp_ns, self._speed_cap_ttl_ns)
        speed = scan_speed(self._speed_cap if fresh else None)
        # The operator's global ceiling (pilot's max-speed setting) rides on whatever
        # the speed_cap stream allows, the walking floor included.
        if self._user_max_speed is not None:
            speed = min(speed, max(self._user_max_speed, ROBOT_CONFIG.min_linear_vel))
        return speed

    def _drive(self, rows, max_vel=SCAN_PARAMS['max_vel']):
        """Send `rows` (1, S, 7) as the dense trajectory, held to `max_vel` (m/s), the speed
        they were planned at."""
        self._scan_dense, self._scan_dense_vel = rows, max_vel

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
        direction, if any is another one. It runs on the executor and the planning on its
        own thread (plan_forever), so a switch can land inside a frame: that one frame may
        read both outlines, and the next reads the new one throughout."""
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
        and its circles are computed here, once per change: SCAN's body, its circles and
        their margins, strict follow's half-width and the cells cleared under the body all
        read _collision_fp / _circles each frame, and SCAN takes them as arguments, so
        nothing is rebuilt."""
        self._footprint_scale_in_use = tuple(float(f) for f in scale)
        self._collision_fp = replace(ROBOT_CONFIG, footprint_scale=self._footprint_scale_in_use
                                     ).collision_footprint()
        self._circles = circles_over(*self._collision_fp, ROBOT_CONFIG.body_circles)

    def _circle_margin(self):
        """scan_circle_margin over the outline in use. Read at each use, as SCAN_UNDILATED is."""
        if not SCAN_UNDILATED:
            return SCAN_CIRCLE_MARGIN_M
        return scan_circle_margin(self._circles[1], circles_across(*self._collision_fp))

    def _gate_margin(self):
        """The margin (m) beyond their radius the gate (_scan_refusal) holds the circles to:
        _circle_margin() where the type keeps a side clearance (SCAN_UNDILATED), else none -- a
        circle may not overlap an obstacle, the planning margin being headroom for tracking."""
        return self._circle_margin() if SCAN_UNDILATED else 0.0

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

    def _on_global_route(self, msg: Path):
        self._global_route_map_xy = (
            np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])
            if len(msg.poses) >= 2 else None
        )

    # Decimation is load-bearing: cmd_vel_control reads speed and turn rate off this
    # Path, and its dt is planner_dt * path_pose_stride * step_idx -- publishing at a
    # different stride would scale both by that ratio.
    PATH_POSE_STRIDE = 10

    def publish_selected_path(self, trajectories, indices, header):
        poses = np.concatenate([trajectories[i][::self.PATH_POSE_STRIDE] for i in indices])
        self._path_msg = path_of(poses, header, getattr(self, '_path_msg', None))
        self.path_pub.publish(self._path_msg)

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
        # The bytes as they are: a list of 12 100 ints costs rclpy milliseconds a frame to convert.
        msg.data = array.array('b', np.where(mask, 100, 0).astype(np.int8).ravel(order="F").tobytes())
        self.obstacle_mask_pub.publish(msg)


    def _grid_center(self, T):
        """Where the local grid's centre belongs for the camera pose `T`: below the camera by
        z_grid_drop, local_grid_ahead_m ahead of it along its level heading."""
        c = T[:3, 3] - np.array([0.0, 0.0, self.z_grid_drop])
        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = float(np.hypot(fwd[0], fwd[1]))
        if self._grid_ahead_m and n > 1e-6:
            c[:2] += self._grid_ahead_m * fwd[:2] / n
        return c

    @property
    def occupancy_grid(self):
        """The 3D grid, float64 in grid order: ScanGrid.fused(), built on the first read after
        an update. The planner reads the columns (_layer_columns); only the 3D topic and tests
        read this."""
        if self._occupancy_grid is None:
            self._occupancy_grid = self._layers.fused()
        return self._occupancy_grid

    def _on_instance_mask(self, msg):
        mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        with self._inputs:
            self._masks.add_mask(msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
                                 mask)
            self._inputs.notify()

    def _on_detections(self, msg):
        st = msg.header.stamp
        dets = [d for d in msg.detections if d.results and d.id.isdigit()]
        classes = {int(d.id): d.results[0].hypothesis.class_id for d in dets}
        scores = {int(d.id): d.results[0].hypothesis.score for d in dets}
        with self._inputs:
            self._masks.add_classes(st.sec * 1_000_000_000 + st.nanosec, classes, scores)
            self._inputs.notify()

    def update_occupancy_grid(self, depth, T, fx, fy, cx, cy, now=None):
        """Fold one depth frame into the grid: the grid recentred, the frame cast into the
        ScanGrid and voted, the body's cells cleared, and the grid reduced to the columns
        everything downstream reads, about this frame's camera height. That reduction is
        also what applies the grid's backstops each frame. `now` (s) is the frame's stamp,
        which times the dynamic voxels and the forgetting; the node clock when None."""
        if now is None:
            now = self.get_clock().now().nanoseconds / 1e9
        center = self.origin + np.array(self.grid_shape) * self.resolution / 2
        target_center = self._grid_center(T)
        if np.linalg.norm(target_center - center) > .1:
            new_origin = target_center - np.array(self.grid_shape) * self.resolution / 2
            shift = np.round((new_origin - self.origin) / self.resolution).astype(int)
            if np.any(shift != 0):
                self._layers.roll(shift)
                self.origin = self.origin + shift * self.resolution
        with self._inputs:
            groups = self._masks.groups_at(int(round(now * 1e9)), depth.shape)
            mismatch, self._masks.shape_mismatch = self._masks.shape_mismatch, None
        if mismatch:
            self.get_logger().warning(f'instance masks are {mismatch[0]}, depth {mismatch[1]}: the dynamic '
                                      'layer gets no mask', throttle_duration_sec=MOVERS_WARN_S)
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        with Timer(text="[grid cast] Elapsed time: {milliseconds:.0f} ms"):
            touched = self._layers.cast(depth, T, K, self.origin, self.step, groups)
        z_rel = self.origin[2] + (np.arange(self.grid_shape[2]) + 0.5) * self.resolution - T[2, 3]
        slab = z_rel < self.obstacle_config.robot_z_bottom + FLOOR_SLAB_M
        # A non-finite position would make the odometer NaN for good, and the backstop with it.
        if np.isfinite(T[:3, 3]).all():
            if self._last_cam_xyz is not None:
                self._travel_m += float(np.linalg.norm(T[:3, 3] - self._last_cam_xyz))
            self._last_cam_xyz = T[:3, 3].copy()
        blind = self._blind_reach(depth.shape, T, K, z_rel)
        with Timer(text="[grid update] Elapsed time: {milliseconds:.0f} ms"):
            self._layers.update(touched, depth, T, K, self.origin, now, slab,
                                have_mask=groups is not None, travel=self._travel_m, blind_m=blind)

        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = np.hypot(fwd[0], fwd[1])
        if n > 1e-6:
            under = footprint_cells(self.grid_shape[:2], self.origin, self.resolution,
                                    self.camera_to_robot_center(T)[:2], fwd[:2] / n,
                                    *self._collision_fp)
            self._layers.clear_under(under)
        self._occupancy_grid, self._cols = None, None
        with Timer(text="[grid columns] Elapsed time: {milliseconds:.0f} ms"):
            self._layer_columns(T[2, 3])

    def update_occupancy_grid_points(self, points, T_points_to_world, T, now):
        """The lidar source's fold of one cloud: the grid recentred on the camera pose,
        the cloud's rays cast into the ScanGrid and voted, then the same reduction the
        depth fold runs. `T` is the camera pose the odom carries -- the pose the grid is
        centred, the band banded, the body cleared under and the travel odometer read
        from, all as the depth fold does; `T_points_to_world` is the lidar's, the only
        pose the cast itself needs. The depth-only parts are absent by nature: no image
        to project, so the dynamic layer gets no judgment (and, masks never reaching a
        cloud, no voxels either) and the blind reach is 0. `now` (s) is the cloud's stamp."""
        center = self.origin + np.array(self.grid_shape) * self.resolution / 2
        target_center = self._grid_center(T)
        if np.linalg.norm(target_center - center) > .1:
            new_origin = target_center - np.array(self.grid_shape) * self.resolution / 2
            shift = np.round((new_origin - self.origin) / self.resolution).astype(int)
            if np.any(shift != 0):
                self._layers.roll(shift)
                self.origin = self.origin + shift * self.resolution
        touched = self._layers.cast_points(points, T_points_to_world, self.origin)
        z_rel = self.origin[2] + (np.arange(self.grid_shape[2]) + 0.5) * self.resolution - T[2, 3]
        slab = z_rel < self.obstacle_config.robot_z_bottom + FLOOR_SLAB_M
        # A non-finite position would make the odometer NaN for good, and the backstop with it.
        if np.isfinite(T[:3, 3]).all():
            if self._last_cam_xyz is not None:
                self._travel_m += float(np.linalg.norm(T[:3, 3] - self._last_cam_xyz))
            self._last_cam_xyz = T[:3, 3].copy()
        with Timer(text="[grid update] Elapsed time: {milliseconds:.0f} ms"):
            self._layers.update(touched, None, T, None, self.origin, now, slab,
                                have_mask=False, travel=self._travel_m, blind_m=0.0)
        fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
        n = np.hypot(fwd[0], fwd[1])
        if n > 1e-6:
            under = footprint_cells(self.grid_shape[:2], self.origin, self.resolution,
                                    self.camera_to_robot_center(T)[:2], fwd[:2] / n,
                                    *self._collision_fp)
            self._layers.clear_under(under)
        self._occupancy_grid, self._cols = None, None
        with Timer(text="[grid columns] Elapsed time: {milliseconds:.0f} ms"):
            self._layer_columns(T[2, 3])

    def _blind_reach(self, image_shape, T, K, z_rel):
        """How near the camera (m, level) the obstacle band's bottom is out of its lowest ray --
        the bottom row's middle pixel --, whichever way the robot turns (scan_grid's suspect
        forgetting); 0 when the band is not below the camera or the ray is not down. Also
        keeps the camera's level half field of view for _ghost_look."""
        h, w = image_shape[:2]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        self._hfov_half = float(np.arctan2(min(cx, w - 1 - cx), fx))
        z_lo, z_hi = obstacle_band(self._layers.shape[2], self.origin, self.resolution, T[2, 3],
                                   self.obstacle_config)
        if z_hi <= z_lo:
            return 0.0
        drop = -float(z_rel[z_lo])                    # the band's bottom, below the camera (m)
        ray = np.asarray(T, float)[:3, :3] @ np.array([0.0, (h - 1 - cy) / fy, 1.0])
        down = -ray[2] / max(float(np.hypot(ray[0], ray[1])), 1e-9)
        if drop <= 0.0 or down <= 0.0:
            return 0.0
        return drop / down

    def stale_ghosts(self, now):
        """(x, y) cells of ghosts (GHOST_UNSEEN_S) at `now` (s): suspect columns occupied in
        the band whose voxels there no ray has hit for that long."""
        cols = self._layer_columns()
        return cols.suspect & (cols.low <= cols.high) & (now - cols.last_hit > GHOST_UNSEEN_S)

    def _layer_columns(self, robot_z=None):
        """The layers' grid reduced per column (ScanGrid.columns), once per update: the
        obstacle band about `robot_z`, or, when None, whichever band this update's was
        reduced for -- known and dynamic do not depend on it."""
        band = None if robot_z is None else obstacle_band(
            self._layers.shape[2], self.origin, self.resolution, robot_z, self.obstacle_config)
        cols = self._cols
        if cols is None or (band is not None and band != (cols.z_lo, cols.z_hi)):
            self._cols = self._layers.columns(*(band or (0, 0)), self.obstacle_config.occ_threshold)
        return self._cols

    def _scan_frame(self, header, T, init_p, obstacle_mask, body, target, route_blocked, rem_here, has_route,
                    follow, esdf):
        """The frame once the maps are built: the trajectory to drive (_plan_scan), or standing
        still -- the route blocked, or arrived -- published, logged, and sent to the gate topic."""
        now = header.stamp.sec + header.stamp.nanosec * 1e-9
        theta0 = float(np.arctan2(body[3][1], body[3][0]))
        n = PLAN_STEPS
        here_arrived = (ROBOT_CONFIG.arrival_distance(T, target) < ARRIVE_M
                        and (not has_route or rem_here <= self.route_terminal_band))
        stopped = False
        self._escape_said = None
        if route_blocked or here_arrived:
            row = np.repeat(pose7_from(init_p[None, :2], [theta0], init_p[2])[None], n, axis=1)
            p, said = np.zeros((1, 3)), 'scan=stand (' + ('blocked' if route_blocked else 'arrived') + ')'
            self._scan_traj = self._scan_back = None
            # Standing is what the controller tracks too: the last frame's dense trajectory
            # sent again would keep it driving that one.
            self._drive(row)
        else:
            with Timer(text="[scan] Elapsed time: {milliseconds:.0f} ms"):
                row, p, said, stopped = self._plan_scan(init_p, theta0, obstacle_mask, body, target, n, now,
                                                        esdf)
            said = 'scan=' + said
        if stopped:
            # The words log counters read a standstill by.
            frame_log('WARN', f'All trajectories in collision. {said}')
        frame_log('INFO', f'sel vx={p[0, 0]:.2f} omega={p[0, 1]:.2f} omega2={p[0, 2]:.2f} '
                          f'fwd_ok={int(not stopped)} should_reverse=False '
                          f'follow={follow} mover_refused=0 {said}{getattr(self, "_ghost_said", "")}')
        with self._inputs:
            frame = self._movers
        confirmed = [] if frame is None else [m for m in frame.movers if m.confirmed]
        if confirmed:
            frame_log('INFO', 'movers ' + ' '.join(
                f'{m.id}:{m.cls}:{m.x:.2f},{m.y:.2f},{m.vx:.2f},{m.vy:.2f},{m.age:.1f}' for m in confirmed))
        self.gate_pub.publish(String(data=json.dumps({
            'should_reverse': False,
            'fwd_ok': int(not stopped),
            'turn_ok': 0,
            'rev_ok': 0,
            'n_traj': 1,
            'sel_vx': round(float(p[0, 0]), 3),
            'sel_omega': round(float(p[0, 1]), 3),
            'follow': follow,
            **({'escape': self._escape_said} if self._escape_said else {}),
        })))
        self.publish_selected_path(row, [0], header)
        if self._scan_dense is not None:
            self.scan_max_vel_pub.publish(Float32(data=float(self._scan_dense_vel)))
            self._dense_msg = path_of(self._scan_dense[0], header, getattr(self, '_dense_msg', None))
            self.dense_pub.publish(self._dense_msg)

    def _scan_rows(self, traj, t, init_p, theta0, num_steps):
        """(rows (1, num_steps, 7), turn (rad), dense (1, num_steps, 7)): the B-spline `traj` from
        its time `t` every traj_dt, held at its end. `dense` is it as cmd_vel_control tracks it:
        each pose where the trajectory is, facing SCAN_LOOK_S on along it, else along its
        velocity, else as the pose before (the first: the robot). `rows` is that from the robot
        as it stands, what the checks hold it to; `turn` the controller's first heading off
        the robot's."""
        look = int(round(SCAN_LOOK_S / self._traj_dt))
        times = t + np.arange(num_steps + look) * self._traj_dt
        pos, vel, _ = self._scan.evaluate(traj['ctrl'], traj['ts'], np.minimum(times, traj['duration']))
        heads = np.empty(num_steps)
        h = theta0
        for k in range(num_steps):
            d = pos[k + look] - pos[k]
            if np.hypot(*d) > 0.01:
                h = np.arctan2(d[1], d[0])
            elif np.hypot(*vel[k]) > 0.01:
                h = np.arctan2(vel[k, 1], vel[k, 0])
            heads[k] = h
        dense = pose7_from(pos[:num_steps], heads, init_p[2])[None]
        rows = dense.copy()
        rows[0, 0] = pose7_from(init_p[None, :2], [theta0], init_p[2])[0]
        turn = float(np.arctan2(np.sin(heads[0] - theta0), np.cos(heads[0] - theta0)))
        return rows, turn, dense

    def _scan_executed(self, row, theta0, init_p, v0=(0.0, 0.0), max_vel=SCAN_PARAMS['max_vel']):
        """The pose rows `row` (1, S, 7) as cmd_vel_control drives them from the robot's pose
        `init_p` facing `theta0`, moving at the body-frame speed `v0` (forward, left; m/s) and not
        turning (controller_drive): each traj_dt it turns toward the row's heading by SCAN_KP_YAW
        times the error, at most its yaw-rate limit, past SCAN_HEADING_THRESHOLD where it stands
        with the row's clock stood; else it is asked for the row's velocity plus SCAN_KP_POS times
        the position error, at most `max_vel` (m/s, the speed the rows were planned at), and
        _gentle ramps the speeds and steps the less sideways the faster it turns. (1, S', 7), S'
        at most 3 S.

        **The body is where the controller puts it, not where the rows face.** A trajectory
        that bends faster than the robot can turn leaves its heading behind, and the controller
        then turns in place mid-way, sweeping what no row of the trajectory covers; one that
        steps sideways while turning fast leaves the body behind."""
        out_p, out_h = controller_drive(
            np.ascontiguousarray(row[0, :, :2]), np.ascontiguousarray(heading_of_pose7(row[0].T)),
            np.array(init_p[:2], dtype=float), float(theta0), np.array(v0, dtype=float), SCAN_KP_YAW, SCAN_KP_POS,
            SCAN_HEADING_THRESHOLD, min(SCAN_MAX_VYAW, ROBOT_CONFIG.max_angular_vel), float(max_vel),
            ROBOT_CONFIG.max_lateral_vel, SCAN_MAX_LINEAR_ACC, SCAN_SPIN_ACC, self._traj_dt)
        return pose7_from(out_p, out_h, row[0, 0, 2])[None]

    def _scan_refusal(self, row, turn, init_p, theta0, grid, unseen, max_vel=SCAN_PARAMS['max_vel']):
        """What refuses the pose rows `row` (1, S, 7) -- 'turn collides' or 'turn movers' for the
        turn in place by `turn` (rad) when it is over SCAN_TURN_CHECK_RAD; 'collides', 'unseen' or
        'movers' for the rows as they face and as the controller drives them (_scan_executed, at
        most `max_vel`, the speed they were planned at) -- or None; and the rows' params. The
        circles are held to _gate_margin() on `grid`, the signed distance off the obstacles with
        the body's cells taken out and never relieved (_scan_relief is the planner's), and to the
        seen rule on `unseen` (distance_to_unseen) where they move other than forward
        (tinynav_scan_bind.rows_clear)."""
        d = row[0, 1, :2] - row[0, 0, :2]
        fwd = np.array([np.cos(theta0), np.sin(theta0)])
        h = np.unwrap(heading_of_pose7(row[0, :2].T))
        p = np.array([[float(d @ fwd) / self._traj_dt, (h[1] - h[0]) / self._traj_dt, (h[1] - h[0]) / self._traj_dt]])
        circ, circ_r = self._circles

        def why(rows):
            out = self._scan.rows_clear(grid, unseen, float(self.origin[0]), float(self.origin[1]), self.resolution,
                                        np.c_[rows[0, :, :2], heading_of_pose7(rows[0].T)], circ, circ_r,
                                        self._gate_margin())
            return out['why'] or None
        # The robot moves as the rows start (SCAN plans them on from the trajectory it drives);
        # from rest it would lag and cut a bend's inside. A large turn starts from a standstill.
        faced, v0 = row, np.array([d @ fwd, fwd[0] * d[1] - fwd[1] * d[0]]) / self._traj_dt
        if abs(turn) > SCAN_TURN_CHECK_RAD:
            # A B2's body sweeps 0.6 m about its centre: the turn is checked as rows of its own.
            angles = theta0 + np.linspace(0.0, turn, max(2, int(np.ceil(abs(turn) / 0.1)) + 1))
            spin = _hold_to(pose7_from(np.repeat(init_p[None, :2], len(angles), axis=0), angles, init_p[2])[None],
                            row.shape[1])
            if why(spin):
                return 'turn collides', p
            tp = np.array([[0.0, np.sign(turn), np.sign(turn)]])
            if self.mover_costs(spin, tp, np.ones(1, dtype=bool))[0][0]:
                return 'turn movers', p
            # The turn being the spin's, the rows are judged from the turned pose, as the
            # controller turns to it before it goes: from the robot's, a turn about and a few mm
            # on read as backing.
            faced = row.copy()
            faced[0, 0] = pose7_from(row[0, :1, :2], [theta0 + turn], row[0, 0, 2])[0]
            v0 = np.zeros(2)
        driven = self._scan_executed(faced, theta0, init_p, v0, max_vel)
        for rows in (faced, driven):
            refusal = why(rows)
            if refusal:
                return refusal, p
        # Both at once, held to one length: the movers' check looks MOVER_HORIZON_S ahead only.
        n = max(row.shape[1], driven.shape[1])
        both = np.concatenate([_hold_to(row, n), _hold_to(driven, n)])
        if self.mover_costs(both, np.repeat(p, 2, axis=0), np.zeros(2, dtype=bool))[0].any():
            return 'movers', p
        return None, p

    def _on_movers(self, msg):
        frame = decode_movers(msg.data)
        with self._inputs:
            self._movers = frame

    def _mover_forecast(self, times, now=None):
        """(centres (K, S, 2), radii (K, S)) of the newest movers' discs at `times` (S,) s after
        `now` (s; when None, the last planned frame's, or the movers' own stamp before the first frame).
        Empty (K = 0) when there are no movers, track_movers is off, or they are LOST_HOLD_S from `now`
        either way: a mover_node that stopped publishing leaves nothing, not a mover walking on for
        ever, and a looped bag's start is not planned around the movers of its end."""
        times = np.asarray(times, dtype=np.float64)
        with self._inputs:
            frame = self._movers
        if now is None:
            now = self._plan_now
        if frame is not None and now is None:
            now = frame.stamp
        empty = np.zeros((0, len(times), 2)), np.zeros((0, len(times)))
        if not self._track_movers:
            return empty
        if frame is None or abs(now - frame.stamp) > LOST_HOLD_S:
            self.get_logger().warning(
                f'track_movers is on but no {MOVERS_TOPIC} frame within {LOST_HOLD_S} s of the plan: '
                'is mover_node running? Movers are not avoided', throttle_duration_sec=MOVERS_WARN_S)
            return empty
        return forecast(frame.movers, times, now - frame.stamp)

    def _scan_movers(self):
        """(times (S,), centres (K, S, 2), radii (K, S)): the movers' forecasts every traj_dt over
        MOVER_HORIZON_S from the frame being planned, for the movers' term."""
        times = np.arange(0.0, MOVER_HORIZON_S + 1e-9, self._traj_dt)
        centres, radii = self._mover_forecast(times)
        return times, np.ascontiguousarray(centres, dtype=np.float64), np.ascontiguousarray(radii, dtype=np.float64)

    def _scan_pressed(self, body, esdf):
        """Whether a circle of the body is within one grid cell (the resolution) of its radius and
        _circle_margin() on the distance, or nearer. `body` and `esdf` are _plan_scan's."""
        origin, res, c, fwd = body[:4]
        circ, circ_r = self._circles
        circles = np.asarray(c[:2], float) + circ @ np.array([fwd[:2], [-fwd[1], fwd[0]]])
        i = np.floor((circles[:, 0] - origin[0]) / res).astype(int)
        j = np.floor((circles[:, 1] - origin[1]) / res).astype(int)
        inside = (i >= 0) & (i < esdf.shape[0]) & (j >= 0) & (j < esdf.shape[1])
        return bool((esdf[i[inside], j[inside]] + SCAN_FOOT_CLEARANCE_M < circ_r + self._circle_margin() + res).any())

    def _scan_relief(self, obstacle_mask, body, esdf):
        """(sdf, way_sdf) where the body stands pressed into what it is held to: the planner's
        signed distance raised by its circles' own shortfall of _circle_margin() (start_relief),
        and the same raised by the cap itself, for the A* way (reach) and the escape's search
        alone: a long body leaving a wall it lies along swings its tail in first, which the
        trajectory may do by a little and an eight-way grid search only by a lot. None, None
        otherwise. `esdf` is _plan_scan's. The gate (_scan_refusal) reads neither.

        **Only a body stood still is relieved**, and only until it is clear: one driving past an
        obstacle within its circles' bulge is also short, and relieved there it would trade the
        dilation for nothing. Only the static obstacles are: a person (the dynamic layer's
        cells) closing in would otherwise raise the grid round themselves frame after frame."""
        origin, res, c, fwd, front, rear, half_w = body
        c, fwd = np.asarray(c[:2], float), np.asarray(fwd[:2], float)
        circ, circ_r = self._circles
        reach = float(np.hypot(max(front, rear), half_w))
        circles = c + circ @ np.array([fwd, [-fwd[1], fwd[0]]])
        # Pressed at all, before any distance transform: most frames are not.
        if not self._scan_pressed(body, esdf):
            self._scan_raised = {}
            return None, None
        if not self._scan_raised and self._scan_still is None:
            return None, None

        # What the circles keep beyond touching: the dilation the mask has (none undilated).
        dil_cells = 0 if SCAN_UNDILATED else self.obstacle_config.dilation_cells
        dyn = self.dynamic_cells()
        if dil_cells > 0 and dyn.any():
            dyn = dilate_cross(dyn, dil_cells)
        dyn &= obstacle_mask
        static = obstacle_mask & ~dyn if dyn.any() else obstacle_mask
        plain = ((edt(~static) - edt(static)) * res).astype(np.float32)
        # sdf_off_the_body, which is `plain` itself when the body stands on none of `static`.
        under = static & footprint_cells(static.shape, origin, res, c, fwd, front + res, rear + res, half_w + res)
        off = plain if not under.any() else sdf_off_the_body(static, *body)
        # At most what it was the frame before, while the body stays pressed.
        cap = min(dil_cells * res + self._circle_margin(), self._scan_raised.get('circles', np.inf))
        sdf, raised = start_relief(off, plain, origin, res, c, circles, circ_r + self._circle_margin(), cap, reach,
                                   SCAN_RELIEF_M)
        way_sdf = start_relief(off, plain, origin, res, c, circles, np.inf, cap, reach, SCAN_RELIEF_M)[0] \
            if raised > 0.0 else off
        self._scan_raised = {'circles': raised} if raised > 0.0 else {}
        if static is not obstacle_mask:
            people = sdf_off_the_body(dyn, *body)
            sdf, way_sdf = np.minimum(sdf, people), np.minimum(way_sdf, people)
        return sdf, way_sdf

    def _scan_standstill(self, now, xy=None):
        """The standstill under way (since, where, moves made, the target, whether written), begun
        at `now` when there is none, its target has moved SCAN_TARGET_MOVED_M, or the robot, at
        `xy` when given, is ESCAPE_EPISODE_M from where it began."""
        ep, target = self._scan_episode, self._scan_target
        if ep is None or (target is not None and ep['target'] is not None
                          and np.hypot(*(np.asarray(target[:2], float) - ep['target'])) > SCAN_TARGET_MOVED_M) \
                or (xy is not None and ep['xy'] is not None and np.hypot(*(xy - ep['xy'])) > ESCAPE_EPISODE_M):
            ep = self._scan_episode = dict(since=now, aim_moves=0, written=False,
                                           xy=None if xy is None else np.array(xy, float),
                                           target=None if target is None else np.asarray(target[:2], float))
        elif xy is not None and ep['xy'] is None:
            ep['xy'] = np.array(xy, float)
        return ep

    def _scan_escape(self, init_p, theta0, turn, grid, unseen, now, n, spin=True, aim=False):
        """_plan_scan's return for the move that makes room for a turn by `turn` (rad): the turn
        where it stands (when `spin`), else -- not within SCAN_ESCAPE_WAIT_S of a search that found
        nothing -- straight on or back to where it can make it (_scan_spot), else a step sideways
        (_scan_sidestep); set to be driven on. With `aim` (the turn is to the target, no plan
        refused it) one of the standstill's SCAN_AIM_MOVES. None when there is none, or none left."""
        episode = self._scan_standstill(now)
        if aim and episode['aim_moves'] >= SCAN_AIM_MOVES:
            return None
        rows, what = (self._scan_spin(init_p, theta0, turn, grid, unseen), 'turn first') if spin else (None, '')
        if rows is None:
            if now < self._scan_escape_after:
                return None
            rows, s = self._scan_spot(init_p, theta0, turn, grid, unseen, spin=False)
            if rows is not None:
                what = f"turn spot ({'ahead' if s > 0 else 'back'} {abs(s):.2f} m)"
            else:
                rows, what = self._scan_sidestep(init_p, theta0, turn, grid, unseen)
            if rows is None:
                self._scan_escape_after = now + SCAN_ESCAPE_WAIT_S
                return None
        episode['aim_moves'] += aim
        self._scan_back, self._scan_still = (now, rows, what), None
        rest = _hold_to(rows, n)[:, :n]
        self._drive(rest)
        return rest, self._scan_refusal(rest, 0.0, init_p, theta0, grid, unseen)[1], what, False

    def _escape_step(self, init_p, theta0, goal, grid, unseen, way_grid, now, n, step_one):
        """(_plan_scan's return, or None to stand; what to add to why it stands): the escape's
        next step (ESCAPE_AFTER_S & co.) searched on `way_grid` toward the local target `goal` -- a
        search, the look toward unseen cells it asks for, its moves (smoothed, _escape_smooth_rows,
        when that passes the gate) or, the start free to go, step 1's move (`step_one()`: _plan_scan's
        return, or None when it makes none) or else the turn toward the way set to be driven --,
        or nothing while it waits, has given up, or has no goal. While it waits after a search
        that found the start free to go, step 1's move. `grid` and `unseen` are the gate's
        (_scan_refusal)."""
        e = self._escape
        if e is None:
            e = self._escape = dict(target=np.asarray(self._scan_target[:2], float), round=1, state=None,
                                    researches=0, looked=False, start=None, end=None, after=-np.inf,
                                    refused=False, last=None, gave_up=None, gave_up_at=None)
        here = np.asarray(init_p[:2], float)
        if e['state'] == 'give_up':
            if np.hypot(*(here - e['gave_up'])) <= ESCAPE_RESET_M and now - e['gave_up_at'] < ESCAPE_RETRY_S:
                return None, 'give up'
            e.update(state=None, round=1, start=None, end=None)
        if goal is None:
            return None, ''
        if now < e['after']:
            free = e['state'] is None and e['last'] is not None and e['last']['kind'] == 'start'
            return (step_one() if free else None), ''
        if e['state'] is None and e['start'] is not None:
            d = min(np.hypot(*(here - e['start'])), np.hypot(*(here - e['end'])))
            if d > ESCAPE_RESET_M:
                e['round'] = 1
            elif d <= ESCAPE_AGAIN_M:
                e['round'] += 1
            e.update(start=None, end=None, researches=0, looked=False)
        elif e['state'] == 'drive':          # its moves refused under way
            e['researches'] += 1

        def failed(how):
            e.update(round=e['round'] + 1, researches=0, looked=False, state=None, start=None, end=None,
                     after=now + SCAN_ESCAPE_WAIT_S)
            if e['round'] <= ESCAPE_ROUNDS:
                return None, f'escape {how}'
            e.update(state='give_up', gave_up=here, gave_up_at=now)
            self._escape_said = 'give_up'
            return None, f'escape {how}; give up'

        if e['round'] > ESCAPE_ROUNDS:
            return failed('again')
        if e['researches'] > ESCAPE_RESEARCHES:
            return failed('refused under way')
        self._escape_said = 'search'
        length = float(sum(self._collision_fp[:2]))
        radius = max(2.5, 2.5 * length) if e['round'] > 1 else max(1.5, 1.5 * length)
        circ, circ_r = self._circles
        route = self._route_in_world()
        t0 = time.monotonic()
        r = self._scan.escape(way_grid, unseen, float(self.origin[0]), float(self.origin[1]), self.resolution,
                              np.r_[here, theta0], np.asarray(goal, float),
                              np.zeros((0, 2)) if route is None else np.asarray(route, float), circ, circ_r,
                              self._circle_margin(), radius=radius, sidestep=ROBOT_CONFIG.max_lateral_vel > 0,
                              max_expand=ESCAPE_MAX_EXPAND, goal_checks=ESCAPE_GOAL_CHECKS,
                              goal_expand=SCAN_PARAMS['astar_max_expand'], budget_ms=ESCAPE_BUDGET_MS)
        ms = (time.monotonic() - t0) * 1e3
        moves = list(r.get('moves', []))
        e['last'] = dict(kind=r['kind'], round=e['round'], radius=radius, moves=moves, ms=round(ms, 2),
                         expanded=int(r.get('expanded', 0)), budget=bool(r.get('budget', False)))
        searched = (f"escape search: round {e['round']} radius {radius:.1f} m: {r['kind']}, "
                    f"expanded {r.get('expanded')}, checks {r.get('checks')}, {ms:.1f} ms"
                    f"{', budget' if r.get('budget') else ''}, moves {_escape_label(moves)}")
        if r['kind'] != 'found':
            frame_log('INFO', searched)
        if r['kind'] == 'start':
            # Free to go on the escape's grid, yet no plan: step 1's moves go on while it has one.
            move = step_one()
            if move is not None:
                e.update(state=None, after=now + SCAN_ESCAPE_WAIT_S)
                return move, ''
            turn = float(np.arctan2(np.sin(r['way_yaw'] - theta0), np.cos(r['way_yaw'] - theta0)))
            rows = self._scan_spin(init_p, theta0, turn, grid, unseen) if abs(turn) > SCAN_TURN_CHECK_RAD else None
            if rows is None:
                return failed('start')
            # Driven as a move: stood again here, the round has failed.
            e.update(state='drive', start=here, end=here)
            self._scan_episode = None
            return self._escape_drive(rows, f'escape (turn {np.degrees(turn):+.0f})', init_p, theta0, grid, unseen,
                                      now, n), ''
        if r['kind'] == 'unknown' and not e['looked']:
            rows, turn = self._escape_look(init_p, theta0, float(r['look_yaw']), grid, unseen)
            if rows is not None:
                e.update(looked=True, state='look')
                return self._escape_drive(rows, f'look ({np.degrees(turn):+.0f})', init_p, theta0, grid, unseen,
                                          now, n), ''
        if r['kind'] != 'found':
            return failed(r['kind'])
        for poses, moves in [(r['poses'], r['moves'])] + list(r.get('others', [])):
            poses = np.asarray(poses, float)
            left = ESCAPE_FRAME_BUDGET_MS - (time.monotonic() - t0) * 1e3
            rows, smooth = (self._escape_smooth_rows(poses, moves, init_p[2], way_grid, unseen, left) if left > 0.0
                            else (None, dict(ok=False, why='budget', ms=0.0, iters=0, duration=0.0, rung='blend')))
            if rows is not None and self._scan_refusal(rows, 0.0, init_p, theta0, grid, unseen)[0] is not None:
                rows, smooth = None, dict(smooth, ok=False, why='gate')
            e['last']['smooth'] = smooth
            how = _smooth_name(smooth)
            if rows is None:
                how, rows = f"chain: {smooth['why']}", self._escape_rows(poses, moves, init_p[2])
                if self._scan_refusal(rows, 0.0, init_p, theta0, grid, unseen)[0] is not None:
                    continue
            frame_log('INFO', f'{searched}, {_smooth_label(smooth)}')
            e.update(state='drive', start=here, end=poses[-1, :2].copy())
            self._scan_episode = None
            return self._escape_drive(rows, f'escape ({_escape_label(moves)}; {how})', init_p, theta0, grid,
                                      unseen, now, n), ''
        frame_log('INFO', f'{searched}, {_smooth_label(smooth)}')
        return failed('refused')

    def _escape_drive(self, rows, what, init_p, theta0, grid, unseen, now, n):
        """_plan_scan's return for the escape's rows (1, S, 7), set to be driven on (_scan_back)."""
        self._scan_back, self._scan_still = (now, rows, what), None
        self._escape_said = 'look' if what.startswith('look') else 'drive'
        rest = _hold_to(rows, n)[:, :n]
        self._drive(rest)
        return rest, self._scan_refusal(rest, 0.0, init_p, theta0, grid, unseen)[1], what, False

    def _escape_smooth_rows(self, poses, moves, z, grid, unseen, budget_ms):
        """(rows (1, S, 7) every traj_dt, or None; info: ok, why, ms, iters, duration, rung): the escape's
        `poses` (M, 3) and `moves` as a trajectory from rest to rest (tinynav_scan_bind.escape_smooth)
        on `grid`, the grid the search ran on, at the escape's speeds, within `budget_ms` (> 0).
        None when it fails, `why` says how. The rows are not gated: the caller runs them through
        _scan_refusal."""
        circ, circ_r = self._circles
        out = self._scan.escape_smooth(
            grid, unseen, float(self.origin[0]), float(self.origin[1]), self.resolution, poses, list(moves), circ,
            circ_r, self._circle_margin(), v_fwd=min(ROBOT_CONFIG.traj_max_vel, self._scan_speed()),
            v_back=SCAN_SPOT_SPEED, v_side=SCAN_SPOT_SPEED, acc=ROBOT_CONFIG.traj_max_acc,
            w_max=min(SCAN_MAX_VYAW, ROBOT_CONFIG.max_angular_vel), lat_max=ROBOT_CONFIG.max_lateral_vel,
            tube=ESCAPE_TUBE_M, dt=self._traj_dt, budget_ms=budget_ms)
        info = dict(ok=bool(out['ok']), why=str(out['why']), ms=round(float(out['ms']), 2), iters=int(out['iters']),
                    duration=float(out['duration']), rung=str(out['rung']))
        if not info['ok']:
            return None, info
        p = np.asarray(out['poses'], float)
        return pose7_from(p[:, :2], p[:, 2], z)[None], info

    def _escape_rows(self, poses, moves, z):
        """(1, S, 7) rows through the escape's `poses` (M, 3) every traj_dt: translations at
        SCAN_SPOT_SPEED (sidesteps no faster than max_lateral_vel) facing as they start, turns in
        place at the controller's yaw rate, each the short way between its ends' headings (the
        search's are the start's plus a multiple of 45 deg in [0, 360): a turn- from the start
        ends at +315)."""
        dt = self._traj_dt
        w = min(SCAN_MAX_VYAW, ROBOT_CONFIG.max_angular_vel)
        pts, heads = [poses[0, :2]], [poses[0, 2]]
        for a, b, mv in zip(poses[:-1], poses[1:], moves):
            if mv.startswith('turn'):
                turn = float(np.arctan2(np.sin(b[2] - a[2]), np.cos(b[2] - a[2])))
                s = np.arange(1, max(1, int(np.ceil(abs(turn) / (w * dt)))) + 1)
                s = s / s[-1]
                pts += [a[:2]] * len(s)
                heads += list(heads[-1] + s * turn)
            else:
                v = min(SCAN_SPOT_SPEED, ROBOT_CONFIG.max_lateral_vel) if mv in ('left', 'right') else SCAN_SPOT_SPEED
                s = np.arange(1, max(1, int(np.ceil(np.hypot(*(b[:2] - a[:2])) / (v * dt)))) + 1)
                s = s / s[-1]
                pts += list(a[:2] + np.outer(s, b[:2] - a[:2]))
                heads += [heads[-1]] * len(s)
        return pose7_from(np.array(pts), np.array(heads), z)[None]

    def _escape_look(self, init_p, theta0, look_yaw, grid, unseen):
        """(rows (1, S, 7), turn (rad)): the largest turn in place toward `look_yaw` that passes
        the gate (unseen cells are no obstacle to a turn), in sixths, at least 10 deg, then held
        ESCAPE_LOOK_S; (None, 0) when none does."""
        full = float(np.arctan2(np.sin(look_yaw - theta0), np.cos(look_yaw - theta0)))
        for turn in full * np.arange(6, 0, -1) / 6:
            if abs(turn) < np.radians(10):
                break
            rows = self._scan_spin(init_p, theta0, turn, grid, unseen)
            if rows is not None:
                hold = int(round(ESCAPE_LOOK_S / self._traj_dt))
                return np.concatenate([rows, np.repeat(rows[:, -1:], hold, axis=1)], axis=1), turn
        return None, 0.0

    def _ghosts_near(self, init_p, obstacle_mask, now):
        """The ghosts (stale_ghosts) within GHOST_RANGE_M of the robot at `init_p`, as a mask
        like `obstacle_mask`; None when there are none, or the layers are not this grid."""
        ghosts = self.stale_ghosts(now)
        self._ghost_said = ''
        if ghosts.shape != obstacle_mask.shape or not ghosts.any():
            return None
        xs = self.origin[0] + (np.arange(ghosts.shape[0]) + 0.5) * self.resolution - init_p[0]
        ys = self.origin[1] + (np.arange(ghosts.shape[1]) + 0.5) * self.resolution - init_p[1]
        ghosts = ghosts & (xs[:, None] ** 2 + ys[None, :] ** 2 <= GHOST_RANGE_M ** 2)
        self._ghost_said = f' ghosts={int(ghosts.sum())}' if ghosts.any() else ''
        return ghosts if ghosts.any() else None

    def _ghost_free(self, obstacle_mask, ghosts):
        """`obstacle_mask` with the `ghosts` (undilated cells) taken out, as the frame builds
        it: their dilation too, the other obstacles' and the lane kept."""
        d = self.obstacle_config.dilation_cells
        dilated = not SCAN_UNDILATED and d > 0
        out = obstacle_mask & ~(dilate_cross(ghosts, d) if dilated else ghosts)
        rest = getattr(self, '_obstacles_undilated', None)
        if dilated and rest is not None and rest.shape == ghosts.shape:
            out |= obstacle_mask & dilate_cross(rest & ~ghosts, d)
        if self._lane is not None and self._lane.shape == out.shape:
            out |= obstacle_mask & self._lane
        return out

    def _ghost_look(self, init_p, theta0, aim, ghosts, without_ghosts, unseen, now, n):
        """_plan_scan's return turning to look at a ghost (GHOST_UNSEEN_S) -- the nearest out of
        view by the way reach finds to `aim` on the grid without the ghosts (`without_ghosts()`:
        mask, gate), when that way gets there and passes one --; None when there is none to look at, it looked
        within GHOST_AGAIN_S and GHOST_AGAIN_M, or no turn toward it passes the gate without
        the ghosts. The look is driven as the escape's (_scan_back), held to that gate."""
        last = self._ghost_looked
        if last is not None and now - last[0] < GHOST_AGAIN_S and np.hypot(*(init_p[:2] - last[1])) < GHOST_AGAIN_M:
            return None
        _, gate = without_ghosts()
        circ, circ_r = self._circles
        r = self._scan.reach(gate, float(self.origin[0]), float(self.origin[1]), self.resolution,
                             np.asarray(init_p[:2], float), np.asarray(aim, float), circ, circ_r,
                             self._circle_margin(), SCAN_PARAMS['astar_max_expand'], float(theta0))
        if r is None or r['kind'] in ('none', 'fallback') or not len(r.get('way', ())):
            return None
        cells = np.argwhere(ghosts)
        centres = self.origin[:2] + (cells + 0.5) * self.resolution
        looked = [q for t, q in self._ghost_points if now - t < GHOST_LOOKED_S]
        if len(looked) >= GHOST_LOOKS:
            return None
        if looked:
            far = np.min(np.hypot(*(centres[:, None, :] - np.asarray(looked)[None]).transpose(2, 0, 1)), axis=1)
            centres = centres[far > GHOST_LOOKED_M]
            if not len(centres):
                return None
        reach_m = float(np.hypot(max(self._collision_fp[:2]), self._collision_fp[2])) + SCAN_FOOT_CLEARANCE_M
        for pt in np.asarray(r['way'], float):
            dist = np.hypot(*(centres - pt).T)
            near = dist <= reach_m + self.resolution
            if not near.any():
                continue
            # The nearest of those to the robot, out of view.
            off = centres[near] - init_p[:2]
            yaw = np.arctan2(off[:, 1], off[:, 0])
            lead = np.abs(np.arctan2(np.sin(yaw - theta0), np.cos(yaw - theta0)))
            out_of_view = lead > self._hfov_half
            if not out_of_view.any():
                return None
            k = np.flatnonzero(out_of_view)[np.argmin(np.hypot(*off[out_of_view].T))]
            rows, turn = self._escape_look(init_p, theta0, float(yaw[k]), gate, unseen)
            if rows is None:
                return None
            self._ghost_looked = (now, np.array(init_p[:2], float))
            self._ghost_points = [(t, q) for t, q in self._ghost_points if now - t < GHOST_LOOKED_S] + [
                (now, centres[near][k].copy())]
            self._scan_traj, self._scan_still = None, None
            self._scan_back = (now, rows, f'ghost look ({np.degrees(turn):+.0f})')
            rest = _hold_to(rows, n)[:, :n]
            self._drive(rest)
            return rest, self._scan_refusal(rest, 0.0, init_p, theta0, gate, unseen)[1], self._scan_back[2], False
        return None

    def _scan_sidestep(self, init_p, theta0, turn, grid, unseen):
        """(rows (1, S, 7), what): facing as it does, to the nearest place SCAN_SIDESTEP_M off to
        the left, right, back-left or back-right where the body can turn all the way round, else
        the nearest where it can turn by `turn` (rad), the way there passing the gate
        (_scan_refusal on `grid`, `unseen`) -- each place first screened by the distance there,
        less SCAN_FOOT_CLEARANCE_M, being the body's reach --; (None, '') when none of the first
        SCAN_SIDESTEP_CHECKS such places does. A place the one turn alone passes from may leave
        the plan's own turn refused, and it steps again. cmd_vel_control walks it sideways."""
        esdf = grid - SCAN_FOOT_CLEARANCE_M
        front, rear, half_w = self._collision_fp
        reach = float(np.hypot(max(front, rear), half_w))
        c, s = np.cos(theta0), np.sin(theta0)
        sides = (('left', 0.0, 1.0), ('right', 0.0, -1.0),
                 ('back-left', -np.sqrt(0.5), np.sqrt(0.5)), ('back-right', -np.sqrt(0.5), -np.sqrt(0.5)))
        tried, fallback = 0, (None, '')
        for d in SCAN_SIDESTEP_M:
            for name, bx, by in sides:
                u = np.array([c * bx - s * by, s * bx + c * by])
                p = init_p[:2] + d * u
                cell = self._scan_cell(esdf, p)
                if cell is None or esdf[cell] < reach:
                    continue
                if tried == SCAN_SIDESTEP_CHECKS:
                    return fallback
                tried += 1
                k = max(1, int(np.ceil(d / (SCAN_SPOT_SPEED * self._traj_dt))))
                rows = pose7_from(init_p[:2] + np.outer(np.arange(k + 1) / k * d, u), np.full(k + 1, theta0),
                                  init_p[2])[None]
                if self._scan_refusal(rows, 0.0, init_p, theta0, grid, unseen)[0] is not None:
                    continue
                there = np.r_[p, init_p[2]]
                if self._scan_turns_round(there, theta0, grid, unseen):
                    return rows, f'sidestep ({name} {d:.2f} m)'
                if fallback[0] is None and self._scan_refusal(rows[:, -1:].repeat(2, axis=1), turn, there,
                                                              theta0, grid, unseen)[0] is None:
                    fallback = rows, f'sidestep ({name} {d:.2f} m)'
        return fallback

    def _scan_turns_round(self, p, theta0, grid, unseen):
        """Whether the body at `p` can turn all the way round: as the gate holds the circles on
        `grid`, and as reach does (else reach still finds no way from there, and it steps again)."""
        return (all(self._scan_free(grid, p[:2], theta0 + a) for a in np.linspace(0.0, 2 * np.pi, 36, endpoint=False))
                and self._scan_spin(p, theta0, 2 * np.pi, grid, unseen) is not None)

    def _scan_spin(self, init_p, theta0, turn, grid, unseen):
        """(1, S, 7) rows turning by `turn` (rad) where the robot stands, when they pass the
        gate (_scan_refusal on `grid`, `unseen`); else None."""
        w = min(SCAN_MAX_VYAW, ROBOT_CONFIG.max_angular_vel) * self._traj_dt
        heads = theta0 + np.linspace(0.0, turn, max(2, int(np.ceil(abs(turn) / w)) + 1))
        rows = pose7_from(np.repeat(init_p[None, :2], len(heads), axis=0), heads, init_p[2])[None]
        return rows if self._scan_refusal(rows, 0.0, init_p, theta0, grid, unseen)[0] is None else None

    def _scan_spot(self, init_p, theta0, turn, grid, unseen, spin=True):
        """(rows (1, S, 7), metres): the turn by `turn` (rad) where the robot stands, when `spin`
        and it passes the gate (_scan_refusal on `grid`, `unseen`; metres 0); else straight along
        the heading to the nearest place within SCAN_SPOT_M -- ahead, else behind -- where the
        footprint, SCAN_FOOT_CLEARANCE_M off the obstacles, clears them turned all the way about
        and the turn passes the gate, the way there passing it too. (None, 0) when there is none."""
        rows = self._scan_spin(init_p, theta0, turn, grid, unseen) if spin else None
        if rows is not None:
            return rows, 0.0
        esdf, res = grid - SCAN_FOOT_CLEARANCE_M, self.resolution
        front, rear, half_w = self._collision_fp
        about = float(np.hypot(max(front, rear), half_w)) + 2 * res
        fwd = np.array([np.cos(theta0), np.sin(theta0)])
        for sign in (1.0, -1.0):
            for s in np.arange(1, int(round(SCAN_SPOT_M / res)) + 1) * res:
                p = init_p[:2] + sign * s * fwd
                i, j = int((p[0] - self.origin[0]) / res), int((p[1] - self.origin[1]) / res)
                if not (0 <= i < esdf.shape[0] and 0 <= j < esdf.shape[1]):
                    break
                if esdf[i, j] < about:
                    continue
                k = max(1, int(np.ceil(s / (SCAN_SPOT_SPEED * self._traj_dt))))
                pos = init_p[:2] + sign * np.outer(np.arange(k + 1) / k * s, fwd)
                rows = pose7_from(pos, np.full(k + 1, theta0), init_p[2])[None]
                if self._scan_refusal(rows, 0.0, init_p, theta0, grid, unseen)[0] is not None:
                    break           # the way there is blocked: nothing further along this side
                there = np.r_[p, init_p[2]]
                if self._scan_refusal(rows[:, -1:].repeat(2, axis=1), turn, there, theta0, grid, unseen)[0] is None:
                    return rows, sign * s
        return None, 0.0

    def _scan_free(self, sdf, p, yaw):
        """Whether the body's circles at `p` facing `yaw` keep SCAN_CIRCLE_MARGIN_M beyond their
        radius on the grid `sdf` (the occupancy tinynav_scan_bind.plan holds them to)."""
        circ, circ_r = self._circles
        c = np.asarray(p, float)[None] + circ @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        i = np.floor((c[:, 0] - self.origin[0]) / self.resolution).astype(int)
        j = np.floor((c[:, 1] - self.origin[1]) / self.resolution).astype(int)
        inside = (i >= 0) & (i < sdf.shape[0]) & (j >= 0) & (j < sdf.shape[1])
        return bool(inside.all() and (sdf[i, j] >= circ_r + self._circle_margin()).all())

    def _scan_local_target(self, sdf, init_p, target, max_vel=SCAN_PARAMS['max_vel']):
        """(point, velocity, the route's end) of the local target (getLocalTarget): SCAN_HORIZON_M
        (or as far as the grid reaches) along the route from the robot's nearest point on it, at
        `max_vel` (m/s, the speed planned at) along it;
        the route's end, at rest, when it ends sooner -- moved back along the route to where
        the body is free when occupied (adjustGlobalTargetIfOccupied), None when nowhere is.
        Without a route, `target` stands for it."""
        route = self._route_in_world()
        if route is None or len(route) < 2:
            route = np.array([init_p[:2], np.asarray(target[:2], float)])
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(route, axis=0).T))]
        s0 = polyline_progress(route, init_p[:2])
        lo = np.asarray(self.origin[:2], float) + SCAN_EDGE_M
        hi = np.asarray(self.origin[:2], float) + np.asarray(self.grid_shape[:2]) * self.resolution - SCAN_EDGE_M
        # No further than the grid less SCAN_EDGE_M reaches along the route: back from
        # SCAN_HORIZON_M a cell at a time to the first point on it, or to s0.
        back = s0 + SCAN_HORIZON_M - np.arange(int(np.ceil(SCAN_HORIZON_M / self.resolution)) + 1) * self.resolution
        pts, dirs = polyline_points(route, back)
        stop = (back <= s0) | ((lo <= pts) & (pts <= hi)).all(axis=1)
        k = int(np.argmax(stop)) if stop.any() else len(back) - 1
        if back[k] < cum[-1]:
            return pts[k], dirs[k] * max_vel, False
        ends = np.arange(cum[-1], s0, -self.resolution)
        for pt, d in zip(*polyline_points(route, ends)):
            if self._scan_free(sdf, pt, np.arctan2(d[1], d[0])):
                return pt, np.zeros(2), True
        return None, None, True

    def _scan_stretch(self, sdf, init_p):
        """(labels, own): the grid `sdf`'s cells the body's centre may stand on, labelled by
        the stretch each is in, and the label of the stretch the robot stands by -- the nearest
        such cell within its reach (pressed, its own may not be) --, 0 for none. A centre stands
        clear of what its nearest circle keeps off: a way of the body's (tinynav_scan_bind.reach)
        runs within one stretch, so a target in another has none."""
        circ, circ_r = self._circles
        lab, _ = label(sdf >= circ_r + self._circle_margin() - float(np.min(np.hypot(*circ.T))))
        c = self._scan_cell(sdf, init_p[:2])
        if c is None:
            return lab, 0
        front, rear, half_w = self._collision_fp
        k = int(np.ceil(np.hypot(max(front, rear), half_w)
                        / self.resolution))
        i0, j0 = max(c[0] - k, 0), max(c[1] - k, 0)
        win = lab[i0:c[0] + k + 1, j0:c[1] + k + 1]
        ii, jj = np.nonzero(win)
        if not len(ii):
            return lab, 0
        near = int(np.argmin(np.hypot(ii + i0 - c[0], jj + j0 - c[1])))
        return lab, int(win[ii[near], jj[near]])

    def _scan_cell(self, grid, p):
        """The cell (i, j) of `grid` that `p` is in, or None off it."""
        i, j = np.floor((np.asarray(p, float) - self.origin[:2]) / self.resolution).astype(int)
        return (int(i), int(j)) if 0 <= i < grid.shape[0] and 0 <= j < grid.shape[1] else None

    def _scan_detour(self, sdf, init_p, theta0, goal, stretch):
        """(point, way (N, 2)) to plan to instead of the local target `goal`, which the grid
        `sdf` holds no way to: the first point along the route past it, every
        SCAN_DETOUR_STEP_M, that is on the grid, in the robot's stretch (`stretch`,
        _scan_stretch's), with the body free there facing along the route, and that reach finds
        a way to ending so -- at most SCAN_DETOUR_TRIES searched. A stretch of the route blocked since the map was built is so
        gone round on the grid. None when there is no route or no such point."""
        route = self._route_in_world()
        lab, own = stretch
        if route is None or len(route) < 2 or not own:
            return None
        circ, circ_r = self._circles
        end = float(np.hypot(*np.diff(route, axis=0).T).sum())
        tries = 0
        steps = np.arange(polyline_progress(route, np.asarray(goal, float)) + SCAN_DETOUR_STEP_M,
                          end + 1e-9, SCAN_DETOUR_STEP_M)
        for pt, d in zip(*polyline_points(route, steps)):
            if tries >= SCAN_DETOUR_TRIES:
                break
            ij = self._scan_cell(sdf, pt)
            yaw = float(np.arctan2(d[1], d[0]))
            if ij is None or lab[ij] != own or not self._scan_free(sdf, pt, yaw):
                continue
            tries += 1
            r = self._scan.reach(sdf, float(self.origin[0]), float(self.origin[1]), self.resolution,
                                 np.asarray(init_p[:2], float), pt, circ, circ_r, self._circle_margin(),
                                 SCAN_PARAMS['astar_max_expand'], float(theta0), yaw)
            if 'way' in r:
                return np.asarray(r['point'], float), r['way'], r.get('turns', [])
        return None

    def _scan_start_state(self, init_p, theta0, goal, target, max_vel=SCAN_PARAMS['max_vel']):
        """(velocity, acceleration, both (2,)) a plan from rest starts with along the body's
        heading `theta0` (SCAN_START_*, the model's scan_start_along_heading and
        scan_start_speed, at most `max_vel`), or None: off; no local target `goal`; one off the
        nose by more than SCAN_START_MAX_OFF_RAD -- the controller turns to it first, as it did
        -- or nearer than SCAN_START_MIN_M; or refused along the nose already for this
        `target`, until a plan is driven (_scan_along_refused)."""
        if not ROBOT_CONFIG.scan_start_along_heading or goal is None:
            return None
        refused = self._scan_along_refused
        if refused is not None and np.hypot(*(np.asarray(target[:2], float) - refused)) < SCAN_TARGET_MOVED_M:
            return None
        d = np.asarray(goal, float) - np.asarray(init_p[:2], float)
        if np.hypot(*d) < SCAN_START_MIN_M:
            return None
        off = float(np.arctan2(d[1], d[0])) - theta0
        if abs(np.arctan2(np.sin(off), np.cos(off))) >= SCAN_START_MAX_OFF_RAD:
            return None
        nose = np.array([np.cos(theta0), np.sin(theta0)])
        speed = min(ROBOT_CONFIG.scan_start_speed, max_vel)
        return nose * speed, nose * SCAN_START_ACC_SHARE * SCAN_PARAMS['max_acc']

    def _plan_scan(self, init_p, theta0, obstacle_mask, body, target, num_steps, now, esdf):
        """(rows (1, num_steps, 7), params (1, 3), what happened, stopped): the planner's
        trajectory, SCAN-Planner's FSM over tinynav_scan_bind.plan. In order: a frame stood
        like the last one, answered as it was (SCAN_STOOD_REPLAN_S); a move under way (step 1's
        turn, spot or sidestep, the escape's look or moves), while it passes the checks; the
        B-spline driven, on its clock (stood while the robot turns in place first), while none of
        SCAN_REPLAN_M & co. calls for another and it passes the checks; planned again -- from the
        robot, at the driven one's velocity and acceleration there (none when they lead away from
        the target), to the local target (_scan_local_target), or past it on the route when the
        grid holds no way there (_scan_detour); where reach's way turns about within a body
        length, room made for that turn (_scan_escape) or stood, further on up to a turn sharper
        than a right angle --; tried again from random first guesses -- and checked; the driven
        one while it has a way to go and its first SCAN_EMERGENCY_S pass the checks; step 1: room
        made for the turn a refused plan starts with, or, stood, for the turn to the target
        (_scan_escape) -- from ESCAPE_AFTER_S into a standstill the escape's next step instead
        (_escape_step), step 1 only where its search finds the start free to go --; standing
        still. A standstill makes room for the turn to the target at most SCAN_AIM_MOVES times,
        and is written out SCAN_DUMP_AFTER_S into it. A body pressed into its clearance is held
        to no more than it starts with (_scan_relief) as it is planned; every check, step 1's
        too, is the gate (_scan_refusal) on the grid unrelieved. `esdf` is the distance off
        `obstacle_mask`, the cells under the body taken out (esdf_off_the_body), less
        SCAN_FOOT_CLEARANCE_M."""
        n = num_steps
        self._scan_target = target
        if self._scan_traj is not None and now - self._scan_traj['now'] > SCAN_STALE_S:
            self._scan_traj = None
        e = self._escape
        if e is not None and np.hypot(*(np.asarray(target[:2], float) - e['target'])) > SCAN_TARGET_MOVED_M:
            if self._scan_back is not None and self._scan_back[2].startswith(('escape', 'look')):
                self._scan_back = None
            e = self._escape = None
        self._escape_said = 'give_up' if e is not None and e['state'] == 'give_up' else None
        stood, self._scan_stood = self._scan_stood, None
        if (stood is not None and self._scan_back is None and self._scan_traj is None
                and now - stood['now'] < SCAN_STOOD_REPLAN_S
                and np.hypot(*(init_p[:2] - stood['xy'])) < SCAN_STOOD_MOVED_M
                and abs(np.arctan2(np.sin(theta0 - stood['th']), np.cos(theta0 - stood['th']))) < SCAN_STOOD_TURNED_RAD
                and np.hypot(*(np.asarray(target[:2], float) - stood['target'])) < SCAN_STOOD_MOVED_M):
            self._scan_stood = stood
            self._drive(stood['out'][0])
            return stood['out']
        relieved, way_sdf = self._scan_relief(obstacle_mask, body, esdf)
        # The obstacles alone: the tracked movers are the movers' term's (FAPP's), forecast in time.
        # esdf is the distance less SCAN_FOOT_CLEARANCE_M: the distance is that plus it.
        # The gate's grid is never relieved: a pressed body leaves by rows_clear's own rule, and
        # the raise would hide what the controller's turn-and-go sweeps into (stuck_unseen_go2).
        gate = sdf_off_the_body(obstacle_mask, *body, outside=esdf + SCAN_FOOT_CLEARANCE_M)
        sdf = gate if relieved is None else relieved
        unseen = distance_to_unseen(self.unknown_cells(), self.resolution)
        ghosts = self._ghosts_near(init_p, obstacle_mask, now)
        ghostless = {}

        def without_ghosts():
            # (mask, gate) as the frame's, the ghosts taken out.
            if not ghostless:
                free = self._ghost_free(obstacle_mask, ghosts)
                e2 = esdf_off_the_body(free, edt(~free) * self.resolution, *body) - SCAN_FOOT_CLEARANCE_M
                ghostless.update(mask=free, gate=sdf_off_the_body(free, *body, outside=e2 + SCAN_FOOT_CLEARANCE_M))
            return ghostless['mask'], ghostless['gate']
        if self._scan_back is not None:
            t0, rows, what = self._scan_back
            k = int(round((now - t0) / self._traj_dt))
            escaping = what.startswith(('escape', 'look')) and self._escape is not None
            if k < rows.shape[1] - 1:
                rest = _hold_to(rows[:, k:], n)
                held = without_ghosts()[1] if what.startswith('ghost') and ghosts is not None else gate
                refusal, p = self._scan_refusal(rest, 0.0, init_p, theta0, held, unseen)
                if refusal is None:
                    self._drive(rest)
                    if escaping:
                        self._escape_said = 'look' if what.startswith('look') else 'drive'
                    return rest, p, what, False
            elif escaping and what.startswith('escape'):
                self._escape['state'] = None     # driven: SCAN's again
            self._scan_back = None
        traj, why = self._scan_traj, ''
        max_vel = self._scan_speed()
        params = dict(SCAN_PARAMS, max_vel=max_vel)
        if traj is not None:
            # The clock stands while the controller turns the robot in place first.
            frozen, said_at = self._scan_frozen
            if not (frozen and time.monotonic() - said_at < 0.5):
                traj['t'] = min(traj['duration'], traj['t'] + max(0.0, now - traj['now']))
            traj['now'] = now
            row, turn, dense = self._scan_rows(traj, traj['t'], init_p, theta0, n)
            where = self._scan.evaluate(traj['ctrl'], traj['ts'], np.array([traj['t'], traj['duration']]))[0]
            # A cap dropped under its speed slows it at once, checked as the controller lags it.
            held_vel = min(traj['max_vel'], max_vel)
            refusal, p = self._scan_refusal(row, turn, init_p, theta0, gate, unseen, held_vel)
            replan = (refusal is not None
                      or traj['t'] >= traj['duration'] - 1e-2
                      or ((np.hypot(*(where[0] - traj['start'])) > SCAN_REPLAN_M
                           or abs(traj['max_vel'] - max_vel) > SCAN_SPEED_REPLAN_MPS)
                          and np.hypot(*(where[1] - where[0])) > SCAN_NO_REPLAN_M)
                      or np.hypot(*(where[0] - init_p[:2])) > SCAN_OFF_COURSE_M
                      or np.hypot(*(np.asarray(target[:2]) - traj['target'])) > SCAN_TARGET_MOVED_M)
            if not replan:
                self._scan_still = self._scan_episode = None
                self._drive(dense, held_vel)
                return row, p, 'commit', False
            why = refusal or ''
        reasons = [why] if why else []
        found = None
        mover_times, mover_centres, mover_radii = self._scan_movers()
        goal, goal_v, _ = self._scan_local_target(sdf, init_p, target, max_vel)
        aim = goal
        circ, circ_r = self._circles
        how, way, spot_turn, reach_said = '', None, None, 'reach not run'
        reach_kind = None

        if goal is not None:
            grid = sdf if way_sdf is None else way_sdf

            def reach_goal():
                return self._scan.reach(grid, float(self.origin[0]), float(self.origin[1]), self.resolution,
                                        np.asarray(init_p[:2], float), np.asarray(goal, float), circ,
                                        circ_r, self._circle_margin(), SCAN_PARAMS['astar_max_expand'],
                                        float(theta0))
            stretch = self._scan_stretch(grid, init_p)
            # A target in another stretch -- or, where none may stand, the first cell on from it
            # away from the robot, where reach moves it to -- has no way: not searched for,
            # which would cost the whole stretch the robot is in.
            lab, own = stretch
            ahead = np.asarray(goal, float) - init_p[:2]
            ahead /= max(float(np.hypot(*ahead)), 1e-9)
            g, p = self._scan_cell(grid, goal), np.asarray(goal, float)
            while g is not None and not lab[g]:
                p = p + ahead * self.resolution
                g = self._scan_cell(grid, p)
            walled = bool(own and g is not None and lab[g] != own)
            t_reach = time.monotonic()
            r = None if walled else reach_goal()
            if r is None or 'way' not in r:
                detour = self._scan_detour(grid, init_p, theta0, goal, stretch)
                if detour is not None:
                    r = dict(kind='detour', point=detour[0], way=detour[1], turns=detour[2])
                elif r is None:
                    r = reach_goal()
            reach_kind = r['kind']
            reach_said = (f"reach {r['kind']}, way {len(r.get('way', ()))}, turns {list(r.get('turns', []))}, "
                          f"{(time.monotonic() - t_reach) * 1e3:.1f} ms")
            if r['kind'] == 'none':
                goal = None
                reasons.append('no way')
            elif r['kind'] == 'fallback' or np.hypot(*(r['point'] - goal)) > self.resolution:
                goal, goal_v, how = np.asarray(r['point'], float), np.zeros(2), f", {r['kind'].replace(' ', '-')}"
            way = r.get('way')
            turns = list(r.get('turns', []))
            about = [k for k in turns if k >= 1]
            if way is not None and about:
                # A B-spline cannot turn about, nor be driven to where reach's way does and turn
                # there: on its way the robot faces what it drives at, and may get there with no
                # room to turn (the rig, 2026-11-24 15:15). The way leaving as the robot faces,
                # it makes room for that turn here (_scan_escape), else stands.
                k = about[0]
                on = np.asarray(way[min(k + 4, len(way) - 1)], float) - way[k]
                d = float(np.arctan2(on[1], on[0])) - theta0
                turn = float(np.arctan2(np.sin(d), np.cos(d)))
                # Within a body length it is the robot's own turn to make room for; further on a
                # right angle is a corner of the grid the B-spline rounds, and a sharper turn is
                # planned up to, to be looked at again from nearer.
                near = np.hypot(*(np.asarray(way[k], float) - init_p[:2])) <= sum(self._collision_fp[:2])
                into, out_of = np.subtract(way[k], way[k - 1]), np.subtract(way[k + 1], way[k])
                bend = abs(float(np.arctan2(into[0] * out_of[1] - into[1] * out_of[0], into @ out_of)))
                if near and turns[0] != 0 and abs(turn) > SCAN_TURN_CHECK_RAD:
                    escape = self._scan_escape(init_p, theta0, turn, gate, unseen, now, n)
                    if escape is not None:
                        self._scan_traj = None
                        return escape
                    goal = None
                    reasons.append('no room for the turn about')
                elif near or bend > np.pi / 2 + 1e-3:
                    # Planned up to the turn only where the body can make it, as the rows
                    # are checked: else it would be driven to stand there (the rig, 15:15).
                    at = np.r_[np.asarray(way[k], float), init_p[2]]
                    h_in = float(np.arctan2(into[1], into[0]))
                    d = float(np.arctan2(out_of[1], out_of[0])) - h_in
                    if self._scan_spin(at, h_in, float(np.arctan2(np.sin(d), np.cos(d))), gate, unseen) is not None:
                        goal, goal_v, way, how = at[:2], np.zeros(2), way[:k + 1], how + ', to turn'
                    else:
                        goal = None
                        reasons.append('no room for the turn about')

        if goal is None:
            if not reasons:
                reasons.append('target occupied')
        else:
            v0 = a0 = np.zeros(2)
            if traj is not None:
                _, v, a = self._scan.evaluate(traj['ctrl'], traj['ts'], np.array([traj['t']]))
                if float(v[0] @ way_direction(init_p[:2], way, goal)) >= 0.0:
                    v0, a0 = v[0], a[0]
            # GEN_NEW_TRAJ (nothing driven): the polynomial first guess once, random ones on every
            # call after a failure; REPLAN_TRAJ: the polynomial, then random -- with reach's A* way
            # tried second, when it found one.
            guesses = (['poly'] if traj is not None or self._scan_fails == 0 else []) \
                + (['way'] if way is not None else []) + ['random'] * (1 + SCAN_RANDOM_TRIES)
            if how == ', detour':
                # Round what the polynomial's straight line runs through: the way first.
                guesses = ['way'] + [g for g in guesses if g != 'way']
            starts = [(v0, a0, '')]
            seed = self._scan_start_state(init_p, theta0, goal, target, max_vel) if traj is None else None
            if seed is not None:
                # Along the nose first, one guess on part of the budget; refused, from rest as
                # SCAN plans it, with every guess and what is left -- its failure not counted.
                starts.insert(0, (*seed, ', along'))
            # The plans' own budget: reach's time is not theirs (a dead end's is ~15 ms on a Jetson).
            t_begin = time.monotonic()
            for v_start, a_start, along in starts:
                tries = guesses[:1] if along else guesses[:1 + SCAN_RANDOM_TRIES]
                for attempt, guess in enumerate(tries):
                    left = SCAN_BUDGET_MS - (time.monotonic() - t_begin) * 1e3
                    if left <= 0.0:
                        reasons.append('time budget')
                        break
                    if along:
                        left *= SCAN_START_BUDGET_SHARE
                    random_init = guess == 'random'
                    out = self._scan.plan(sdf, float(self.origin[0]), float(self.origin[1]), self.resolution,
                                          np.asarray(init_p[:2], float), v_start, a_start, goal, goal_v, circ,
                                          circ_r, self._circle_margin(), params, random_init, self._scan_fails,
                                          self._scan_fails + attempt, left,
                                          init_way=way if guess == 'way' else np.zeros((0, 2)),
                                          mover_times=mover_times, mover_centres=mover_centres,
                                          mover_radii=mover_radii)
                    if not out['ok']:
                        reasons.append(('along: ' if along else '') + out['reason'])
                        if not along:
                            self._scan_fails += 1
                        continue
                    cand = dict(ctrl=out['ctrl'], ts=out['ts'], duration=out['duration'], t=0.0, now=now,
                                start=np.asarray(init_p[:2], float), target=np.asarray(target[:2], float),
                                max_vel=max_vel)
                    row, turn, dense = self._scan_rows(cand, 0.0, init_p, theta0, n)
                    refusal, p = self._scan_refusal(row, turn, init_p, theta0, gate, unseen, max_vel)
                    if refusal is None:
                        self._drive(dense, max_vel)
                        found = (cand, row, p, f"plan ({guess}{how}{along}, "
                                                f"rebounds {out['rebounds']}, restarts {out['restarts']})", turn)
                        self._scan_fails = 0
                        self._scan_along_refused = None
                        break
                    reasons.append(('along: ' if along else '') + refusal)
                    if along:
                        continue
                    if refusal in ('turn collides', 'collides') and abs(turn) > SCAN_TURN_CHECK_RAD:
                        spot_turn = turn
                    self._scan_fails += 1
                if found is not None:
                    break
                if along:
                    self._scan_along_refused = np.asarray(target[:2], float)
        look_at = aim if aim is not None else np.asarray(target[:2], float)
        if found is not None:
            if ghosts is not None and (abs(found[4]) >= GHOST_TURN_RAD or reach_kind in ('fallback', 'none')):
                look = self._ghost_look(init_p, theta0, look_at, ghosts, without_ghosts, unseen, now, n)
                if look is not None:
                    return look
            self._scan_traj, row, p, said, _ = found
            self._scan_still = self._scan_episode = None
            return row, p, said, False
        why = ', '.join(dict.fromkeys(reasons))
        if traj is not None and traj['t'] < traj['duration'] - 1e-2:
            row, turn, dense = self._scan_rows(traj, traj['t'], init_p, theta0, n)
            k1 = int(round(SCAN_EMERGENCY_S / self._traj_dt)) + 1
            refusal, p = self._scan_refusal(_hold_to(row[:, :k1], n), turn, init_p, theta0, gate, unseen,
                                            held_vel)
            if refusal is None:
                self._drive(dense, held_vel)
                return row, p, f'kept ({why})', False
        if ghosts is not None:
            look = self._ghost_look(init_p, theta0, look_at, ghosts, without_ghosts, unseen, now, n)
            if look is not None:
                return look
        self._scan_traj = None
        episode = self._scan_standstill(now, init_p[:2])

        def step_one():
            # Room made for the turn a refused plan starts with, or, stood with no plan and the
            # target off the nose, for the turn to it -- never that turn alone (turned to where
            # no plan leads, it found none from there either).
            if spot_turn is not None:
                return self._scan_escape(init_p, theta0, spot_turn, gate, unseen, now, n)
            if self._scan_still is None or aim is None:
                return None
            d = float(np.arctan2(aim[1] - init_p[1], aim[0] - init_p[0])) - theta0
            lead = float(np.arctan2(np.sin(d), np.cos(d)))
            if abs(lead) <= SCAN_TURN_CHECK_RAD or self._scan_turns_round(init_p, theta0, gate, unseen):
                return None
            return self._scan_escape(init_p, theta0, lead, gate, unseen, now, n, spin=False, aim=True)

        if (self._escape is not None and self._escape['state'] is not None) or now - episode['since'] >= ESCAPE_AFTER_S:
            escape, note = self._escape_step(init_p, theta0, aim, gate, unseen, sdf if way_sdf is None else way_sdf,
                                             now, n, step_one)
        else:
            escape, note = step_one(), ''
        if escape is not None:
            return escape
        if note:
            why = f'{why}; {note}'
        still = np.repeat(pose7_from(init_p[None, :2], [theta0], init_p[2])[None], n, axis=1)
        stood_before = self._scan_still is not None
        if self._scan_still is None:
            self._scan_still = now
        frame_log('INFO', reach_said)
        if self._stuck_dump_dir and not episode['written'] and now - episode['since'] >= SCAN_DUMP_AFTER_S:
            episode['written'] = True
            try:
                self._dump_standstill(obstacle_mask, init_p, theta0, target, now, f'{why} | {reach_said}')
            except OSError as e:     # a diagnostic: it may not take the planner down with it
                frame_log('WARN', f'standstill not written: {e}')
        self._drive(still)
        out = still, np.zeros((1, 3)), f'stop ({why})', True
        if stood_before:    # the first frame stood is not relieved yet (_scan_relief): not reused
            self._scan_stood = dict(now=now, xy=np.array(init_p[:2], float), th=float(theta0),
                                    target=np.asarray(target[:2], float), out=out)
        return out

    def _dump_standstill(self, mask, init_p, theta0, target, now, why):
        """The planner's view of a standstill, as an .npz in stuck_dump_dir: the grid it plans
        on and the unknown cells (packed bits), the grid's origin and resolution, the pose
        (x, y, heading), the target, the route in this frame, the body's circles (forward, left,
        radius each) and margin, why it stands, and the escape's round, state and last search with
        its smoothing (JSON)."""
        route = self._route_in_world()
        name = os.path.join(self._stuck_dump_dir, time.strftime('stuck_%Y%m%d_%H%M%S') + f'_{now:.1f}.npz')
        os.makedirs(self._stuck_dump_dir, exist_ok=True)
        np.savez_compressed(name, mask=np.packbits(mask), unknown=np.packbits(self.unknown_cells()),
                            shape=np.array(mask.shape), origin=np.asarray(self.origin, float),
                            resolution=float(self.resolution), pose=np.r_[init_p[:2], theta0],
                            target=np.asarray(target, float),
                            route=np.zeros((0, 2)) if route is None else np.asarray(route, float),
                            circles=np.c_[self._circles[0], np.full(len(self._circles[0]), self._circles[1])],
                            margin=self._circle_margin(),
                            collision_fp=np.asarray(self._collision_fp, float), why=why,
                            escape=json.dumps({} if self._escape is None else dict(
                                round=self._escape['round'], state=self._escape['state'], last=self._escape['last'])))
        frame_log('WARN', f'standstill written to {name}')

    def mover_costs(self, trajectories, params, is_turn, now=None):
        """(rows refused, s each row pays) for the movers' forecasts from `now` (_mover_forecast's). A row is
        refused when within MOVER_HARD_S it brings the body's circles into a disc of
        today's radius further than it starts, and further than standing still would --
        a body already in one may leave it, and someone walking up to the robot does not
        refuse every way it could move. The standstill row is never refused. The disc's
        growth is left to the cost: by it alone every row near someone, standing still
        included, would close in. Every row pays MOVER_S_PER_S per second within
        MOVER_SOFT_M of the grown disc."""
        n = len(trajectories)
        # The horizon: a row's hold past it says nothing of where it goes.
        steps = min(trajectories.shape[1], int(round(MOVER_HORIZON_S / self._traj_dt)) + 1)
        centers, radii = self._mover_forecast(np.arange(steps) * self._traj_dt, now)
        if not len(centers):
            return np.zeros(n, dtype=bool), np.zeros(n)
        trajectories = trajectories[:, :steps]
        gaps = mover_gaps(trajectories, centers, *self._circles)
        h = min(steps, int(round(MOVER_HARD_S / self._traj_dt)) + 1)
        hard = (gaps[:, :h] - radii[:, 0]).min(axis=2)
        # Still by the row's own poses: a sidestep's params (forward speed, yaw rate) are 0.
        moved = np.abs(trajectories[:, :, :2] - trajectories[:, :1, :2]).max(axis=(1, 2)) > 1e-3
        still = ~is_turn & ~moved & (np.abs(params[:, 1]) < 1e-3)
        floor = np.minimum(0.0, hard[:, 0])
        if still.any():
            floor = np.minimum(floor, hard[still, 1:].min(axis=1).max())
        refused = (hard[:, 1:].min(axis=1) < floor - 1e-3) & ~still
        soft = (np.maximum(0.0, MOVER_SOFT_M - (gaps - radii.T).min(axis=2)) / MOVER_SOFT_M) ** 2
        return refused, MOVER_S_PER_S * self._traj_dt * soft.sum(axis=1)

    def unknown_cells(self):
        """(x, y) cells the layers hold no voxel known in the obstacle band: seen neither
        free nor occupied."""
        return ~self._layer_columns().known

    def dynamic_cells(self):
        """(x, y) cells the dynamic layer holds a voxel in."""
        return self._layer_columns().dynamic.copy()

    def build_obstacle_and_esdf(self, T):
        """(climb_region, obstacle_mask, ESDF_map): the frame's climb region, its obstacles
        dilated as the config says, and the distance (m, float32) off the obstacles the
        planner plans on (_plan_mask), which under SCAN_UNDILATED are the undilated ones.
        The dilated mask's own distance is left to its one reader, route_blocked_ahead."""
        robot_z = T[2, 3]
        cols = self._layer_columns(robot_z)
        low, high, band = cols.low, cols.high, (cols.z_lo, cols.z_hi)
        climb_region = self._climb_region(self.origin, self.resolution, low.shape)
        # Undilated kept for SCAN_UNDILATED, then dilated as build_obstacle_map would.
        self._obstacles_undilated = obstacles_from_columns(
            low, high, *band, self.origin, self.resolution, robot_z,
            config=replace(self.obstacle_config, dilation_cells=0), climb_region=climb_region,
            step_m=self._climb_step_m,
        )
        obstacle_mask = self._obstacles_undilated
        if self.obstacle_config.dilation_cells > 0 and np.any(obstacle_mask):
            obstacle_mask = dilate_cross(obstacle_mask, self.obstacle_config.dilation_cells)
        # The lane (lane_mask) walls what the planner plans on, not what it shows.
        self._lane = lane_mask(self._route_in_world(), low.shape, self.origin, self.resolution,
                               self.camera_to_robot_center(T)[:2])
        plan = self._plan_mask(obstacle_mask)
        ESDF_map = edt(~(plan if self._lane is None else plan | self._lane)) * self.resolution
        return climb_region, obstacle_mask, ESDF_map

    def _plan_mask(self, obstacle_mask):
        """The obstacles the planner plans on, and so the ones /planning/obstacle_mask shows:
        the frame's undilated ones under SCAN_UNDILATED, else `obstacle_mask` (the dilated)
        itself. Shown dilated, a body held SCAN_FOOT_CLEARANCE_M off an obstacle reads as
        standing in it."""
        return self._obstacles_undilated if SCAN_UNDILATED else obstacle_mask

    def _on_paired(self, depth_msg, odom_msg):
        """The synchronizer's (depth, odom) pair, filed for the plan thread under the
        depth frame's stamp: pairing already happened in the synchronizer (slop 0.06),
        so the odom rides the depth's stamp here and _take_ready's exact lookup finds
        it either way the odometry line stamps."""
        st = depth_msg.header.stamp
        key = st.sec * 1_000_000_000 + st.nanosec
        with self._inputs:
            self._pending[key] = depth_msg
            self._poses[key] = odom_msg
            if len(self._pending) > PENDING_KEPT:
                del self._pending[min(self._pending)]
            if len(self._poses) > POSES_KEPT:
                del self._poses[next(iter(self._poses))]
            self._inputs.notify()

    def _take_ready(self):
        """(depth, odom) of the newest waiting depth frame that is ready, dropping it and
        every older one; or None. Ready: its own pose is here (by stamp: the bridge stamps
        depth with its pose's), and so is its detector mask -- unless the detector has been
        silent for DETECTOR_SILENT_NS, or the poses have run MASK_WAIT_NS past the frame.
        A frame is kept waiting rather than replaced by the next, which would be left
        waiting the same way. Under _inputs."""
        if not self._pending or not self._poses:
            return None
        newest_pose = max(self._poses)
        for stamp in sorted(self._pending, reverse=True):
            odom = self._poses.get(stamp)
            if odom is None or not (self._masks is None or self._masks.has_mask(stamp)
                                    or self._masks.silent_since(stamp, DETECTOR_SILENT_NS)
                                    or newest_pose - stamp > MASK_WAIT_NS):
                continue
            depth = self._pending[stamp]
            for s in [s for s in self._pending if s <= stamp]:
                del self._pending[s]
            return depth, odom
        return None

    def _warm_up(self):
        """Has numba compile (or load from its cache) what the planner's rarer ways run -- a body
        pressed to a wall, a turn spot, a sidestep, the escape -- on a made-up scene before the
        first frame: else a robot stuck somewhere first waits seconds for it, after a code change
        on a Jetson. The scene is then forgotten."""
        keep = ('origin', 'resolution', '_scan_traj', '_scan_back', '_scan_still', '_scan_dense',
                '_scan_raised', '_scan_fails', '_scan_escape_after', '_scan_episode', '_scan_stood',
                '_scan_target', '_scan_frozen', '_escape', '_escape_said', '_ghost_looked', '_ghost_points')
        missing = object()
        saved = {k: vars(self).get(k, missing) for k in keep}
        overrides = {k: vars(self)[k] for k in ('unknown_cells', 'dynamic_cells') if k in vars(self)}
        res, shape = 0.05, (120, 120)
        try:
            self.origin, self.resolution = np.array([-3.0, -3.0, 0.0]), res
            self.unknown_cells = self.dynamic_cells = lambda: np.zeros(shape, bool)
            front, rear, half_w = self._collision_fp
            circ, circ_r = self._circles
            xs = -3.0 + (np.arange(shape[0]) + 0.5) * res
            ys = -3.0 + (np.arange(shape[1]) + 0.5) * res
            mask = np.zeros(shape, bool)
            # A wall along the left a little inside the circles' clearance, ending ahead; a box
            # behind; the target behind on the right.
            mask[np.ix_(xs <= 0.6, ys >= circ[:, 1].max() + circ_r + self._circle_margin() - 0.03)] = True
            mask[np.ix_((xs >= -rear - 0.35) & (xs <= -rear - 0.1), (ys >= -0.4) & (ys <= 0.2))] = True
            body = (self.origin, res, np.zeros(2), np.array([1.0, 0.0]), front, rear, half_w)
            esdf = esdf_off_the_body(mask, edt(~mask) * res, *body) - SCAN_FOOT_CLEARANCE_M
            target = np.array([-2.0, -0.8, 0.0])
            for k in range(30):
                self._plan_scan(np.zeros(3), 0.0, mask, body, target, PLAN_STEPS, 0.1 * k, esdf)
        finally:
            for k in ('unknown_cells', 'dynamic_cells'):
                vars(self).pop(k, None)
            vars(self).update(overrides)
            for k, v in saved.items():
                if v is missing:
                    vars(self).pop(k, None)
                else:
                    setattr(self, k, v)

    def _warm_up_quietly(self):
        try:
            self._warm_up()
        except Exception as e:      # the warm-up only saves time: it may not stop anything
            frame_log('WARN', f'planner warm-up failed: {e!r}')

    def plan_forever(self):
        """The planning thread (a daemon): plan each ready frame as the inputs complete it.
        A failure while rclpy runs ends the process, as one raised in a callback ends
        rclpy.spin; a thread that died alone would leave a node that runs and never plans.
        One after shutdown is the publishers going away under it."""
        # On a copy: its scene does not touch this node's state, and the frames need not wait.
        threading.Thread(target=copy.copy(self)._warm_up_quietly, daemon=True).start()
        try:
            while True:
                with self._inputs:
                    frame = self._take_ready()
                    while frame is None:
                        self._inputs.wait()
                        frame = self._take_ready()
                self.sync_callback(*frame)
        except BaseException:
            if rclpy.ok():
                traceback.print_exc()
                os._exit(1)

    @Timer(text="\n\n[Planning Loop] Elapsed time: {milliseconds:.0f} ms")
    def sync_callback(self, depth_msg, odom_msg):
        if self.K is None:
            return
        with Timer(text="[preprocess] Elapsed time: {milliseconds:.0f} ms"):
            depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
            T,_ = msg2np(odom_msg)
            fx, fy = self.K[0, 0], self.K[1, 1]
            cx, cy = self.K[0, 2], self.K[1, 2]

        now = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec * 1e-9
        with Timer(text="[raycasting] Elapsed time: {milliseconds:.0f} ms"):
            self.update_occupancy_grid(depth, T, fx, fy, cx, cy, now)

        init_q = np.array([odom_msg.pose.pose.orientation.x, odom_msg.pose.pose.orientation.y, odom_msg.pose.pose.orientation.z, odom_msg.pose.pose.orientation.w])
        self._plan_and_publish(T, init_q, depth_msg.header, depth)

    def _load_lidar_calib(self):
        """`T_lidar_to_cam` from the rig's calibration file, or None.

        The file is FAST-Calib's `Rcl`/`Pcl`, whose semantics are
        `p_cam = Rcl @ p_lidar + Pcl` -- exactly the transform this path needs,
        so it is used as it stands rather than inverted."""
        try:
            import yaml
            with open(self._lidar_calib) as f:
                cal = yaml.safe_load(f)
            T = np.eye(4)
            T[:3, :3] = np.asarray(cal['Rcl'], dtype=float)
            T[:3, 3] = np.asarray(cal['Pcl'], dtype=float)
            return T
        except Exception as e:  # noqa: BLE001 - a missing calib is a disabled source
            self.get_logger().warning(
                f'lidar occupancy: calibration unreadable ({self._lidar_calib}: {e}); '
                'the lidar source stays off')
            return None

    def _read_setting(self, key, valid, default):
        """One setting from pilot's rig file (PILOT_SETTINGS_PATH), where the
        operator's choices live; `default` (usually the env) rules when the file
        has nothing valid. Read once at start-up -- restart-to-apply."""
        import json as _json
        path = os.environ.get('PILOT_SETTINGS_PATH',
                              '/looper/config/pilot_settings.json')
        value = default
        try:
            with open(path) as f:
                doc = _json.load(f)
            saved = doc.get(key)
            if valid is None:
                value = float(saved) if isinstance(saved, (int, float)) else default
            elif saved in valid:
                value = saved
        except (OSError, ValueError):
            pass
        return value

    def _build_lidar_pipeline(self):
        """The lidar source's synchronizer. Built only when the lidar is the
        selected source: the PointCloud2 stream is the expensive one to
        deserialize, and in depth mode nobody consumes it."""
        from sensor_msgs.msg import PointCloud2
        # sensor-data (best_effort) QoS: the sim bridge and the fast-livox
        # driver publish best_effort, and a best_effort sub matches a reliable
        # publisher too -- a RELIABLE sub matches neither's opposite.
        self._lidar_sub = message_filters.Subscriber(
            self, PointCloud2, self._lidar_topic,
            qos_profile=qos_profile_sensor_data)
        self._lidar_pose_sub = message_filters.Subscriber(
            self, Odometry, '/slam/odometry_visual')
        # slop 0.05 s: at the planner's turn rate (pi/3 rad/s) a looser pair turns
        # into up to 12 deg of pose error, smearing the votes along an arc -- the
        # "ring of phantom obstacles while turning" on the sim bench. 10 Hz cloud
        # and 30 Hz pose have a nearest pair within ~33 ms, so 0.05 still pairs.
        self._lidar_sync = message_filters.ApproximateTimeSynchronizer(
            [self._lidar_sub, self._lidar_pose_sub], queue_size=10, slop=0.05)
        self._lidar_sync.registerCallback(self.lidar_sync_callback)

    def lidar_sync_callback(self, cloud_msg, odom_msg):
        """The lidar twin of `sync_callback`: same votes, same planning tail."""
        if self.occupancy_source != 'lidar' or self.T_lidar_to_cam is None:
            return
        if self.K is None:
            return
        with Timer(name='lidar preprocess', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            # read_points hands back a structured array (older builds: tuples of
            # x,y,z); stride it before copying, a MID-360 cloud is ~20k points.
            raw = point_cloud2.read_points(
                cloud_msg, field_names=('x', 'y', 'z'), skip_nans=True)
            if getattr(raw, 'dtype', None) is not None and raw.dtype.names:
                raw = raw[::self.lidar_step]
                points = np.empty((raw.shape[0], 3), dtype=np.float64)
                points[:, 0], points[:, 1], points[:, 2] = raw['x'], raw['y'], raw['z']
            else:
                points = np.array(
                    [tuple(p)[:3] for i, p in enumerate(raw)
                     if i % self.lidar_step == 0], dtype=np.float64).reshape(-1, 3)
            ranges = np.linalg.norm(points, axis=1)
            points = points[(ranges >= self.lidar_min_range) & np.isfinite(ranges)]
            if points.shape[0] == 0:
                return
            T, _ = msg2np(odom_msg)
            T_points_to_world = T @ self.T_lidar_to_cam

        stamp = cloud_msg.header.stamp
        now = stamp.sec + stamp.nanosec * 1e-9
        with Timer(name='lidar raycasting', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            self.update_occupancy_grid_points(points, T_points_to_world, T, now)

        init_q = np.array([odom_msg.pose.pose.orientation.x, odom_msg.pose.pose.orientation.y,
                           odom_msg.pose.pose.orientation.z, odom_msg.pose.pose.orientation.w])
        self._plan_and_publish(T, init_q, cloud_msg.header, None)

    def _plan_and_publish(self, T, init_q, header, depth):
        """Everything past the occupancy update: obstacles, ESDF, the trajectory
        and the publishes. Both sources end here, so a frame planned from the
        lidar and one planned from the camera are scored identically. `depth` is
        the source's depth image, None on the lidar source -- the brake has no
        pixels to measure a gap with there and publishes its open answer."""
        self._plan_now = header.stamp.sec + header.stamp.nanosec * 1e-9
        now = self._plan_now
        with Timer(name='obstacle map', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            climb_region, obstacle_mask, ESDF_map = self.build_obstacle_and_esdf(T)

        with Timer(name='vis', text="[{name}] Elapsed time: {milliseconds:.0f} ms"):
            self.publish_obstacle_mask(self._plan_mask(obstacle_mask), header.stamp)
            if self.occupancy_3d_pub.get_subscription_count() > 0:
                # float32 halves the ~1 MB a frame; its readers only threshold it at 0.1.
                self.occupancy_3d_pub.publish(self.bridge.cv2_to_imgmsg(
                    self.occupancy_grid.astype(np.float32), header=header))

        with Timer(text="[traj gen] Elapsed time: {milliseconds:.0f} ms"):
            init_p = self.camera_to_robot_center(T)
            # One read: poi_change_callback clears it from the executor thread mid-frame.
            target = self.target_pose
            # Nothing to plan toward without a goal. The occupancy grid and the ESDF above
            # are maintained either way.
            if target is None:
                return

        with Timer(text="[route fields] Elapsed time: {milliseconds:.0f} ms"):
            route_xy = self._route_in_world()
            # Strict follow: an obstacle on the route as far as the carrot aims the planner at
            # map_node's stop pose instead, so it does not start round it early; one as far
            # as the stop pose stands the robot. Off when either stream is stale.
            strict_on = (self._strict_follow
                         and self._signal_fresh(self._strict_follow_stamp_ns, self._strict_follow_ttl_ns)
                         and self._signal_fresh(self._stop_stamp_ns, self._strict_follow_ttl_ns))
            if strict_on:
                path_dist_map, remaining_map, _, has_route = build_route_fields(
                    route_xy if route_xy is not None else [], ESDF_map.shape, self.origin, self.resolution,
                )
                xi, yi = ((init_p[:2] - self.origin[:2]) / self.resolution).astype(int)
                rem_here = (remaining_map[xi, yi] if 0 <= xi < remaining_map.shape[0]
                            and 0 <= yi < remaining_map.shape[1] else 1e3)
            else:
                # The fields serve strict follow only. Where the robot is on the route is read
                # off the route itself.
                has_route = route_on_grid(route_xy, ESDF_map.shape, self.origin, self.resolution)
                rem_here = route_left_at(route_xy, init_p[:2]) if has_route else 1e3
            _, _, half_w = self._collision_fp
            strict = strict_on and has_route
            aim_stop = False
            if strict:
                carrot_rem = route_left_at(route_xy, target[:2])
                # On the dilated obstacles, which SCAN_UNDILATED does not plan on.
                route_esdf = (ESDF_map if self._plan_mask(obstacle_mask) is obstacle_mask
                              else edt(~obstacle_mask) * self.resolution)
                aim_stop = route_blocked_ahead(route_esdf, path_dist_map, remaining_map,
                                               rem_here, carrot_rem, half_w)
            route_blocked = False
            if aim_stop:
                stop_rem = route_left_at(route_xy, self._stop_xy)
                stands = (self._strict_stand
                          or not self._signal_fresh(self._strict_stand_stamp_ns,
                                                    self._strict_follow_ttl_ns))
                route_blocked = stands and route_blocked_ahead(
                    route_esdf, path_dist_map, remaining_map, rem_here, stop_rem, half_w)
                target = np.array([self._stop_xy[0], self._stop_xy[1], target[2]])
            # One value for the log and the gate topic: 0 the carrot, 1 the stop pose,
            # 2 standing.
            follow = 2 if route_blocked else int(aim_stop)

        with Timer(text="[traj score] Elapsed time: {milliseconds:.0f} ms"):
            fwd = T[:3, :3] @ np.array([0.0, 0.0, 1.0])
            body = (self.origin, self.resolution, init_p[:2],
                    fwd[:2] / max(float(np.hypot(fwd[0], fwd[1])), 1e-6),
                    *self._collision_fp)
            # SCAN_UNDILATED plans on the undilated obstacles, the footprint held
            # SCAN_FOOT_CLEARANCE_M off them: the distance less that (_plan_scan).
            plan_mask = self._plan_mask(obstacle_mask)
            if self._lane is not None:
                plan_mask = plan_mask | self._lane
            esdf = esdf_off_the_body(plan_mask, ESDF_map, *body) - SCAN_FOOT_CLEARANCE_M
            self._scan_frame(header, T, init_p, plan_mask, body, target, route_blocked, rem_here,
                             has_route, follow, esdf)


        with Timer(text="[brake] Elapsed time: {milliseconds:.0f} ms"):
            if depth is not None:
                self._publish_brake(depth, T, init_p, now, climb_region)
            else:
                # The lidar source has no pixels to measure a gap with.
                self.brake_pub.publish(Float32(data=float('inf')))

    def _publish_brake(self, depth, T, init_p, now, climb_region):
        """/planning/brake_speed for this frame: the depth brake (brake.py) along the dense
        trajectory just published, from the control centre; +inf without one. Points count
        from the step height up (BRAKE ignores what the robot steps over), to the band's top;
        in `climb_region` only those on the frame's obstacles, as the grid counts a step there."""
        dense = self._scan_dense
        speed = float('inf')
        last, self._brake_last = self._brake_last, (now, init_p[:2].copy())
        if dense is not None:
            cfg = self.obstacle_config
            floor = cfg.robot_z_bottom - FLOOR_CLEARANCE_M
            pts = depth_points(depth, T, self.K, self.step,
                               floor + max(cfg.step_height_m, BRAKE_FLOOR_M), cfg.robot_z_top)
            pts = pts[off_the_climb(pts[:, :2], climb_region, self._obstacles_undilated,
                                    self.origin, self.resolution)]
            front, _, half_w = self._collision_fp
            gap = path_gap(pts[:, :2], np.vstack([init_p[None, :2], dense[0][:, :2]]), half_w, front)
            moved = 0.0
            if last is not None and 0.0 < now - last[0] < 0.5:
                moved = float(np.hypot(*(init_p[:2] - last[1]))) / (now - last[0])
            speed = self._brake.update(now, gap, moved)
            if speed < ROBOT_CONFIG.traj_max_vel:
                frame_log('INFO', f'brake gap={gap:.2f} closing={self._brake.closing:.2f} '
                                  f'driven={moved:.2f} allow={speed:.2f}')
        self.brake_pub.publish(Float32(data=speed))



def main(args=None):
    rclpy.init(args=args)
    node = PlanningNode()

    # Line by line: the timings and frame_log go to a file, and a crash must not lose the last.
    sys.stdout.reconfigure(line_buffering=True)
    threading.Thread(target=node.plan_forever, name='planning', daemon=True).start()
    try:
        rclpy.spin(node)
        node.destroy_node()
        rclpy.shutdown()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

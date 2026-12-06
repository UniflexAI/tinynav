"""A tracked instance lifted to the world: where it stands, how big it is, which way its length points.

The points are the instance mask's depth readings, background bleeding past the mask's edge dropped
(depth_inliers). They lie on the faces the camera sees. A disc's class (a person, a dog) is placed
half its class's width behind its surface along the line of sight. Any other is a box the size the
camera saw -- an upright footprint (fit_footprint) between the points' FOOTPRINT_Q quantiles -- and no
class prior: open-vocabulary classes are wrong often enough (a wheel-legged robot as a motorcycle) that
a prior completing it would be wrong as often, and two metres too long. Only its depth along the line
of sight, which a single view hardly sees, is made at least ALONG_RAY_M, added behind what was seen.
A footprint with no dominant direction (round, or a blur) is taken to face along the line of sight.
The mover's size over time is mover_tracker's to smooth.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from tinynav.core.mover_classes import ClassSpec

#: Depth points an instance needs, after the stride, to be lifted; and the depth range (m) they are
#: taken from.
MIN_POINTS = 20
DEPTH_RANGE_M = (0.3, 6.0)
#: The quantiles a box's footprint is taken between: a mask that bleeds onto the floor or a wall for a
#: few points must not make it metres long.
FOOTPRINT_Q = (0.05, 0.95)
#: The least depth (m) a box has along the line of sight, added behind its visible face; and the least
#: width of any side.
ALONG_RAY_M = 0.3
MIN_SIDE_M = 0.2


def depth_sigma(range_m):
    """A measurement's positional sigma (m) at `range_m`: stereo depth error grows with
    the square of the range."""
    return 0.05 + 0.015 * range_m ** 2


def depth_inliers(z: np.ndarray, k: float = 3.0, floor: float = 0.1) -> np.ndarray:
    """Points within max(k * robust sigma, floor) m of the median depth: drops background seen past the mask edge."""
    med = np.median(z)
    dev = np.abs(z - med)
    return dev < max(k * 1.4826 * np.median(dev), floor)


def _quantiles(a: np.ndarray, q) -> list[np.ndarray]:
    """[np.quantile(a, qi, axis=-1) for qi in q], same linear interpolation, from a single np.partition.

    np.quantile's own per-call overhead is most of the fit's time on a Jetson CPU at these sizes.
    """
    n = a.shape[-1]
    pos = np.asarray(q, float) * (n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    part = np.partition(a, np.unique(np.concatenate([lo, hi])), axis=-1)
    out = []
    for i, j, t in zip(lo, hi, pos - lo):
        x, d = part[..., i], part[..., j] - part[..., i]
        out.append(x + d * t if t < 0.5 else part[..., j] - d * (1 - t))  # np.quantile's lerp, for identical results
    return out


def _closeness(xy: np.ndarray, yaws: np.ndarray, q, d0: float) -> np.ndarray:
    """L-shape closeness score per yaw (rad) of footprint points xy (N, 2)."""
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
    dist = []
    for a in (c * xy[:, 0] - s * xy[:, 1], s * xy[:, 0] + c * xy[:, 1]):  # (yaws, points) on the two axes
        lo, hi = _quantiles(a, q)
        d_hi, d_lo = np.maximum(hi[:, None] - a, 0), np.maximum(a - lo[:, None], 0)
        # The visible side is the one the points as a whole lie nearer to.
        near_hi = np.einsum("ij,ij->i", d_hi, d_hi) < np.einsum("ij,ij->i", d_lo, d_lo)
        dist.append(np.where(near_hi[:, None], d_hi, d_lo))
    return (1.0 / np.maximum(np.minimum(*dist), d0)).sum(axis=1)


class Footprint(NamedTuple):
    center: np.ndarray    # (2,) x, y
    size: np.ndarray      # (2,) length >= width, m
    yaw: float            # the length's direction, in [0, pi)
    yaw_reliable: bool    # False when no direction dominates; the box is then aligned with the frame's axes


def fit_footprint(xy: np.ndarray, q=(0.01, 0.99), max_fit_points: int = 300, d0: float = 0.01,
                  min_contrast: float = 1.5) -> Footprint:
    """Rectangle over the ground-plane points xy (N, 2), any right-handed frame, extents taken between
    quantiles q.

    Yaw maximises the L-shape closeness criterion (Zhang et al. 2017) over [0, 90 deg), at 5 deg then
    1 deg around the best: each point's distance to the nearer of the rectangle's two visible sides,
    scored as sum(1 / max(d, d0)). Not minimum area: the hull of two visible faces is a right triangle,
    whose min-area rectangle is equally well aligned with the hypotenuse. A footprint scoring alike at
    every yaw (a round object, best/worst < min_contrast) has no direction: yaw_reliable is False.
    """
    c0 = xy.mean(axis=0)
    p = xy - c0
    fit = p[:: max(1, len(p) // max_fit_points)]
    coarse = np.deg2rad(np.arange(0.0, 90.0, 5.0))
    coarse_score = _closeness(fit, coarse, q, d0)
    fine = (coarse[np.argmax(coarse_score)] + np.deg2rad(np.arange(-4.0, 5.0))) % (np.pi / 2)
    fine_score = _closeness(fit, fine, q, d0)
    i = int(np.argmax(fine_score))
    reliable = bool(fine_score[i] >= min_contrast * coarse_score.min())
    a = float(fine[i]) if reliable else 0.0
    axes = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # the two _closeness projects on
    lo, hi = _quantiles((p @ axes.T).T, q)
    ext = hi - lo
    k = int(np.argmax(ext))
    return Footprint(center=c0 + axes.T @ ((lo + hi) / 2), size=np.array([ext[k], ext[1 - k]]),
                     yaw=float(np.arctan2(axes[k, 1], axes[k, 0]) % np.pi), yaw_reliable=reliable)


class Lift(NamedTuple):
    xy: np.ndarray        # (2,) world centre
    z: float              # world height of the box's centre
    sigma: float          # positional sigma (m) of xy, depth_sigma at the instance's median depth
    size: np.ndarray      # (3,) length >= width, height (m)
    yaw: float            # the length's world direction, in [0, pi)
    yaw_reliable: bool    # the footprint showed it; False: the line of sight's, or 0 for a disc's class
    n_points: int


def depth_view(instances, depth, stride=2):
    """(instances, depth, depth in range) at `stride`: what world_points reads, taken once a frame for
    all its instances."""
    m_img, d_img = instances[::stride, ::stride], depth[::stride, ::stride]
    with np.errstate(invalid='ignore'):
        ok = np.isfinite(d_img) & (d_img > DEPTH_RANGE_M[0]) & (d_img < DEPTH_RANGE_M[1])
    return m_img, d_img, ok


def world_points(instances, track_id, depth, K, T_cam_to_world, stride=2, view=None):
    """((N, 3) world points of `track_id`'s pixels in `instances`, their median depth (m)), or None when
    fewer than MIN_POINTS survive the depth range and depth_inliers. `view` is depth_view's of the same
    frame and `stride`, when the caller has it."""
    m_img, d_img, ok = depth_view(instances, depth, stride) if view is None else view
    v, u = np.nonzero((m_img == track_id) & ok)
    if len(v) < MIN_POINTS:
        return None
    z = d_img[v, u].astype(np.float64)
    keep = depth_inliers(z)
    if keep.sum() < MIN_POINTS:
        return None
    z, u, v = z[keep], u[keep] * stride, v[keep] * stride
    pc = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
    return pc @ T_cam_to_world[:3, :3].T + T_cam_to_world[:3, 3], float(np.median(z))


def lift(instances, track_id, depth, K, T_cam_to_world, spec: ClassSpec, stride=2, view=None) -> Lift | None:
    """`track_id`'s instance in the detector's mask `instances` (the depth image's size), lifted by
    `spec`; None with too few depth points. `T_cam_to_world` is the optical frame's (z forward)."""
    got = world_points(instances, track_id, depth, K, T_cam_to_world, stride, view)
    if got is None:
        return None
    pts, z_med = got
    cam = T_cam_to_world[:2, 3]
    z_lo, z_hi = _quantiles(pts[:, 2], (0.01, 0.99))
    sigma = depth_sigma(z_med)
    if not spec.fit_obb:
        h = max(float(z_hi - z_lo), spec.size[2])
        xy = np.median(pts[:, :2], axis=0)
        ray = xy - cam
        xy = xy + spec.size[1] / 2 * ray / max(np.linalg.norm(ray), 1e-6)
        return Lift(xy, float(z_lo) + h / 2, sigma, np.array([spec.size[0], spec.size[1], h]), 0.0, False, len(pts))

    fp = fit_footprint(pts[:, :2])
    ray = fp.center - cam
    ray = ray / max(np.linalg.norm(ray), 1e-6)
    yaw = fp.yaw if fp.yaw_reliable else float(np.arctan2(ray[1], ray[0]))
    axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    lo, hi = _quantiles((pts[:, :2] @ axes.T).T, FOOTPRINT_Q)
    obs = hi - lo
    c = axes.T @ ((lo + hi) / 2)
    size = np.maximum(obs, MIN_SIDE_M)
    k = int(np.argmax(np.abs(axes @ ray)))          # the axis nearer the line of sight
    if obs[k] < ALONG_RAY_M:
        size[k] = ALONG_RAY_M
        c = c + axes[k] * (ALONG_RAY_M - obs[k]) / 2 * (np.sign((c - cam) @ axes[k]) or 1.0)
    if size[1] > size[0]:
        yaw, size = yaw + np.pi / 2, size[::-1]
    return Lift(c, float(z_lo + z_hi) / 2, sigma, np.array([size[0], size[1], float(z_hi - z_lo)]),
                float(yaw % np.pi), fp.yaw_reliable, len(pts))

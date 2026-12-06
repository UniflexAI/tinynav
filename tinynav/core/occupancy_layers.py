"""What one depth frame says about points already on the planner's grid, and the
detector's masks.

`classify_visibility` reads a frame at the pixel a world point projects to and says
whether that point was hit, seen through, hidden, blind or out of view: the questions
ScanGrid's dynamic layer and the mover tracker ask of a voxel or a person's position.
`DetectionMasks` holds the segmentation masks as MOVER / PARKABLE label images matched
to depth frames by stamp. The grid itself is scan_grid.
"""
from __future__ import annotations

import cv2
import numpy as np

#: Visibility classes, ordered so that a larger value says more about the point: the
#: best of a column's voxels is their max.
OUT, BLIND, INVALID, OCCLUDED, THROUGH, HIT = range(6)
VISIBILITY = ('out', 'blind', 'invalid', 'occluded', 'through', 'hit')
#: How far (m) a depth reading may sit from a point along the optical axis and still be
#: a reading of it: two voxels at the planner's 0.05 m.
HIT_MARGIN_M = 0.1

#: Voxels this close (m) above the obstacle band's floor: on a go2 the floor itself lies
#: there. A hit there is dynamic when a dynamic voxel stands over it.
FLOOR_SLAB_M = 0.1
#: The pixel labels ScanGrid.cast's `groups` carries.
MOVER, PARKABLE = 1, 2
#: How long (s) a dynamic object the camera has lost -- a mover track, a dynamic voxel -- is
#: kept after it was last seen. tinynav navigates on a forward stereo view and answers for
#: what is in it: one that has left it is let go within this, rather than kept where it was
#: last seen, which stood beside the body as a ghost long after the person had walked on
#: and held the robot still. The grid's dynamic layer and the tracker keep the same time.
LOST_HOLD_S = 1.0


def classify_visibility(points_w, depth, T_cam_to_world, fx, fy, cx, cy,
                        margin=HIT_MARGIN_M):
    """(N,) int8 visibility of world points `points_w` (N, 3) in one depth frame.

    `depth` is z-depth in metres (32FC1, NaN or <= 0 invalid) at the intrinsics given;
    `T_cam_to_world` is the optical frame (z forward) the planner ray-casts from. A
    point projecting off the image sideways, or behind the camera, is OUT; one within
    the image's columns but off its rows is BLIND -- with a pitched-down camera that is
    the floor just ahead of the body. The rest compare the reading at the nearest pixel
    with the point's own depth."""
    points_w = np.asarray(points_w, dtype=np.float64).reshape(-1, 3)
    R, t = T_cam_to_world[:3, :3], T_cam_to_world[:3, 3]
    pc = (points_w - t) @ R
    z = pc[:, 2]
    out = np.full(len(points_w), OUT, np.int8)
    front = z > 1e-3
    if not np.any(front):
        return out
    h, w = depth.shape
    u = np.full(len(points_w), -1, np.int64)
    v = np.full(len(points_w), -1, np.int64)
    u[front] = np.floor(fx * pc[front, 0] / z[front] + cx + 0.5).astype(np.int64)
    v[front] = np.floor(fy * pc[front, 1] / z[front] + cy + 0.5).astype(np.int64)
    in_u = front & (u >= 0) & (u < w)
    in_v = (v >= 0) & (v < h)
    out[in_u & ~in_v] = BLIND
    img = in_u & in_v
    d = depth[v[img], u[img]].astype(np.float64)
    zi = z[img]
    valid = np.isfinite(d) & (d > 0)
    out[img] = np.where(~valid, INVALID,
                        np.where(d < zi - margin, OCCLUDED,
                                 np.where(d > zi + margin, THROUGH, HIT)))
    return out


#: How far (ns) a mask's stamp may be from a depth frame's and still label it: the
#: detector runs on the same left image at its own rate.
MASK_MATCH_NS = 60_000_000
#: How long (ns of pose stamps) a depth frame waits for its detector mask. On the robot the
#: mask comes ~100 ms before the depth frame; a perfect detector in a sim sends it with it.
MASK_WAIT_NS = 100_000_000
#: A detector with no mask this long (ns) before a frame is not running: nothing to wait for.
DETECTOR_SILENT_NS = 1_000_000_000
#: Pixels a mask is grown by: depth edges and the mask's do not quite agree.
MASK_GROW_PX = 2


#: A stamp this far (ns) before the newest one held is time going back (a bag played --loop): what
#: is held is dropped, rather than the new inputs as the oldest stamps.
REWIND_NS = 1_000_000_000


class DetectionMasks:
    """The detector's last few instance masks, as MOVER / PARKABLE group images keyed by
    image stamp. A mask and its detections (which name each instance's class) arrive
    separately with the same stamp; a mask counts once both have. Pairing only files
    them: a group image is built when a frame asks for it, so the masks of frames the
    planner skips cost nothing. An instance whose score is under its class's `min_scores`
    entry is static: no group."""

    def __init__(self, mover_classes, parkable_classes, keep=10, min_scores=None):
        self.mover, self.parkable = set(mover_classes), set(parkable_classes)
        self.min_scores = dict(min_scores or {})
        self.keep = keep
        self._masks, self._classes, self._paired, self._groups = {}, {}, {}, {}
        #: (mask shape, depth shape) of the last frame asked for whose mask was another size, or None:
        #: such a frame gets no mask, so the caller says so once.
        self.shape_mismatch = None

    def add_mask(self, stamp_ns, instance_mask):
        self._rewind(stamp_ns)
        self._masks[stamp_ns] = instance_mask
        self._pair(stamp_ns)

    def add_classes(self, stamp_ns, classes, scores=None):
        """`classes` {instance id: class name}, `scores` {instance id: score} (1.0 when None)."""
        self._rewind(stamp_ns)
        self._classes[stamp_ns] = (classes, scores or {i: 1.0 for i in classes})
        self._pair(stamp_ns)

    def _rewind(self, stamp_ns):
        held = [s for d in (self._masks, self._classes, self._paired) for s in d]
        if held and stamp_ns < max(held) - REWIND_NS:
            self._masks, self._classes, self._paired, self._groups = {}, {}, {}, {}

    def _pair(self, stamp_ns):
        if stamp_ns not in self._masks or stamp_ns not in self._classes:
            return
        mask, (classes, scores) = self._masks.pop(stamp_ns), self._classes.pop(stamp_ns)
        lut = np.zeros(256, np.uint8)
        for i, name in classes.items():
            if 0 < i < 256 and scores.get(i, 1.0) >= self.min_scores.get(name, 0.0):
                lut[i] = MOVER if name in self.mover else PARKABLE if name in self.parkable else 0
        self._paired[stamp_ns] = (mask, lut, classes, scores)
        for d in (self._paired, self._groups, self._masks, self._classes):
            for s in sorted(d)[:-self.keep]:
                del d[s]

    def has_mask(self, stamp_ns):
        """True when a paired mask is within MASK_MATCH_NS of `stamp_ns`."""
        return self._nearest_stamp(self._paired, stamp_ns) is not None

    def silent_since(self, stamp_ns, span_ns):
        """True when no mask has paired within `span_ns` before `stamp_ns`: no detector."""
        return not self._paired or stamp_ns - max(self._paired) > span_ns

    def groups_at(self, stamp_ns, shape):
        """The group image whose stamp is nearest `stamp_ns` within MASK_MATCH_NS, or None,
        grown by MASK_GROW_PX. `shape` is the depth image's; a mask of another size is not
        used."""
        s = self._sized(stamp_ns, shape)
        if s is None:
            return None
        if s not in self._groups:
            mask, lut = self._paired[s][:2]
            g = lut[mask]
            if MASK_GROW_PX > 0 and g.any():
                k = 2 * MASK_GROW_PX + 1
                g = cv2.dilate(g, np.ones((k, k), np.uint8))
            self._groups[s] = g
        return self._groups[s]

    def instances_at(self, stamp_ns, shape):
        """(instance mask, {id: class name}, {id: score}) nearest `stamp_ns`, as groups_at, the mask not
        grown, every instance whatever its group; or None."""
        s = self._sized(stamp_ns, shape)
        if s is None:
            return None
        mask, _, classes, scores = self._paired[s]
        return mask, classes, scores

    def _sized(self, stamp_ns, shape):
        """The paired stamp nearest `stamp_ns` whose mask is `shape`, or None (noting shape_mismatch)."""
        s = self._nearest_stamp(self._paired, stamp_ns)
        if s is None:
            return None
        if self._paired[s][0].shape != tuple(shape):
            self.shape_mismatch = (self._paired[s][0].shape, tuple(shape))
            return None
        return s

    @staticmethod
    def _nearest_stamp(d, stamp_ns):
        if not d:
            return None
        s = min(d, key=lambda k: abs(k - stamp_ns))
        return s if abs(s - stamp_ns) <= MASK_MATCH_NS else None

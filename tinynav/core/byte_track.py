"""ByteTrack (Zhang et al., ECCV 2022) over the detector's own rows, with ids that fit a mono8 mask.

Written from the paper and the MIT-licensed reference (github.com/ifzhang/ByteTrack); no code from
ultralytics' AGPL tracker. Each track is a Kalman filter on (centre x, centre y, aspect, height) and
their rates. A frame's detections at or above `high` are matched first, to every live track by IoU
weighted with the detection's score; the tracks left over then take the detections between `low` and
`high`, and the high ones the first match left, by IoU alone -- a person half hidden, scored low, keeps
their track instead of starting a new one. Unconfirmed tracks (born last frame) take what high
detections remain; a high detection still unmatched starts a track at once and is output on that frame,
so every detection the mask would have carried before still carries an id.

Differences from the reference: the second match also takes the high detections the first one left
(with `high` at 0.25, a 0.3 detection fails the score-weighted match where a 0.2 one passes on IoU, and
an open-vocabulary prompt scores most robots there); tracks are carried with the image when the camera
turns (`H`; the robot turning in place otherwise moves every box past its prediction and restarts its
track); the Kalman step is real time, `(t - t_last) / FRAME_DT` frames, as frames are dropped under
load; the class is a score-weighted vote over the track's matches, and the score output is the track's
mean score for that class; ids are 1..MAX_ID, the smallest free one, and an id released is not reused
for ID_COOLDOWN_S, longer than mover_node keeps a lost track.
"""
from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from tinynav.core.occupancy_layers import LOST_HOLD_S

logger = logging.getLogger(__name__)

#: The detector's nominal frame period (s): the Kalman filter's unit step.
FRAME_DT = 1.0 / 15.0
#: How long (s) a lost track waits to be matched again: the reference's 30 frames.
BUFFER_S = 30 * FRAME_DT
#: How long (s) a released id stays unused: past the buffer and mover_node's own hold, so no
#: consumer still holds the old track under it.
ID_COOLDOWN_S = BUFFER_S + LOST_HOLD_S
#: Ids are 1..MAX_ID: a mono8 mask's pixel, 0 the background.
MAX_ID = 255

#: A lost track's IoU with a matched one above which they are one object (the reference's 0.85).
DUPLICATE_IOU = 0.85

_W_POS, _W_VEL = 1.0 / 20.0, 1.0 / 160.0
_H = np.eye(4, 8)


class TrackOutput(NamedTuple):
    """The tracks matched or born this frame, in input row order. `boxes` (M, 4) x1, y1, x2, y2
    are the detections' own, the boxes their masks are cut to, not the tracks' Kalman boxes;
    `scores` the track's mean score for its voted class `classes`; `det_idx` the input row each
    one took."""
    boxes: np.ndarray
    ids: np.ndarray
    scores: np.ndarray
    classes: np.ndarray
    det_idx: np.ndarray


def _xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def rotation_homography(K: np.ndarray, R_prev: np.ndarray, R_now: np.ndarray) -> np.ndarray:
    """The pixel map K R K^-1 of the camera turning from `R_prev` to `R_now` (camera-to-world rotations,
    optical frame): where a still, distant point seen at x last frame is now. Translation is left out --
    its shift depends on each object's depth."""
    return K @ (R_now.T @ R_prev) @ np.linalg.inv(K)


def _iou(a, b):
    """(len(a), len(b)) IoU of x1, y1, x2, y2 boxes."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


def _match(cost, thresh):
    """(pairs, unmatched rows, unmatched cols) of the assignment over `cost`, pairs above `thresh` cut."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= thresh]
    mr, mc = {r for r, _ in pairs}, {c for _, c in pairs}
    return pairs, [r for r in range(cost.shape[0]) if r not in mr], [c for c in range(cost.shape[1]) if c not in mc]


class _Track:
    def __init__(self, tid, box, score, cls, t, confirmed):
        h = box[3] - box[1]
        self.mean = np.r_[_xyah(box), 0.0, 0.0, 0.0, 0.0]
        std = np.array([2 * _W_POS * h, 2 * _W_POS * h, 1e-2, 2 * _W_POS * h,
                        10 * _W_VEL * h, 10 * _W_VEL * h, 1e-5, 10 * _W_VEL * h])
        self.cov = np.diag(std ** 2)
        self.id, self.t_last, self.confirmed, self.lost = tid, t, confirmed, False
        self.votes = {}
        self._vote(score, cls)

    def _vote(self, score, cls):
        s, n = self.votes.get(cls, (0.0, 0))
        self.votes[cls] = (s + score, n + 1)

    def predict(self, frames):
        h = self.mean[3]
        F = np.eye(8)
        F[:4, 4:] = frames * np.eye(4)
        q = np.array([_W_POS * h, _W_POS * h, 1e-2, _W_POS * h, _W_VEL * h, _W_VEL * h, 1e-5, _W_VEL * h])
        self.mean = F @ self.mean
        self.cov = F @ self.cov @ F.T + np.diag(q ** 2) * frames

    def update(self, box, score, cls, t):
        h = self.mean[3]
        R = np.diag(np.array([_W_POS * h, _W_POS * h, 1e-1, _W_POS * h]) ** 2)
        S = _H @ self.cov @ _H.T + R
        K = self.cov @ _H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ (_xyah(box) - _H @ self.mean)
        self.cov = (np.eye(8) - K @ _H) @ self.cov
        self.t_last, self.lost = t, False
        self._vote(score, cls)

    def box(self):
        x, y, a, h = self.mean[:4]
        w = a * h
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    def cls_score(self):
        cls = max(self.votes, key=lambda c: self.votes[c][0])
        s, n = self.votes[cls]
        return cls, s / n


class ByteTracker:
    def __init__(self, high=0.25, low=0.1, new=0.25, match=0.8, fuse_score=True):
        self.high, self.low, self.new, self.match, self.fuse_score = high, low, new, match, fuse_score
        self.tracks: list[_Track] = []
        self._released: dict[int, float] = {}
        self._t = None

    def update(self, t: float, det: np.ndarray, H: np.ndarray | None = None) -> TrackOutput:
        """Advance to `t` (s) and match `det` (N, 6) x1, y1, x2, y2, score, cls. `H` (3, 3), when given, maps
        the last frame's pixels to this one's -- the camera's own turn (rotation_homography): every track's
        predicted centre is carried with the image before matching, its rates and box size as they are.
        A `t` before the last one (a bag played --loop) starts over: no track, no id cooling down."""
        det = np.asarray(det, dtype=np.float64).reshape(-1, 6)
        if self._t is not None and t < self._t:
            self.tracks, self._released, self._t = [], {}, None
        frames = 1.0 if self._t is None else max((t - self._t) / FRAME_DT, 1e-3)
        first = self._t is None
        self._t = t
        for tr in self.tracks:
            if tr.lost:
                tr.mean[7] = 0.0            # as the reference: an unseen box keeps its size
            tr.predict(frames)
            if H is not None:
                p = H @ np.array([tr.mean[0], tr.mean[1], 1.0])
                tr.mean[0], tr.mean[1] = p[0] / p[2], p[1] / p[2]
        # A zero-area row never matches (IoU 0); tracked, it would take a fresh id every frame.
        boxed = (det[:, 2] - det[:, 0] >= 1.0) & (det[:, 3] - det[:, 1] >= 1.0)
        hi = np.flatnonzero(boxed & (det[:, 4] >= self.high))
        lo = np.flatnonzero(boxed & (det[:, 4] >= self.low) & (det[:, 4] < self.high))
        out = []      # (track, det row)

        # 1: confirmed tracks, tracked or lost, against the high detections.
        pool = [tr for tr in self.tracks if tr.confirmed]
        cost = 1.0 - _iou(np.array([tr.box() for tr in pool]).reshape(-1, 4), det[hi, :4])
        if self.fuse_score and cost.size:
            cost = 1.0 - (1.0 - cost) * det[hi, 4][None, :]
        pairs, left_t, left_d = _match(cost, self.match)
        out += [(pool[r], hi[c]) for r, c in pairs]
        hi = hi[left_d]
        # 2: the tracked ones left over against the low detections and the high ones left, by IoU alone.
        pool = [pool[r] for r in left_t if not pool[r].lost]
        cand = np.r_[hi, lo].astype(int)
        pairs, left_t, _ = _match(1.0 - _iou(np.array([tr.box() for tr in pool]).reshape(-1, 4), det[cand, :4]), 0.5)
        out += [(pool[r], cand[c]) for r, c in pairs]
        taken = {int(cand[c]) for _, c in pairs}
        hi = np.array([i for i in hi if i not in taken], dtype=int)
        for r in left_t:
            pool[r].lost = True
        # 3: unconfirmed tracks against the high detections still unmatched; the rest of them go.
        unconf = [tr for tr in self.tracks if not tr.confirmed]
        cost = 1.0 - _iou(np.array([tr.box() for tr in unconf]).reshape(-1, 4), det[hi, :4])
        if self.fuse_score and cost.size:
            cost = 1.0 - (1.0 - cost) * det[hi, 4][None, :]
        pairs, left_t, left_d = _match(cost, 0.7)
        for r, c in pairs:
            unconf[r].confirmed = True
            out.append((unconf[r], hi[c]))
        gone = {id(unconf[r]) for r in left_t}
        hi = hi[left_d]

        for tr, i in out:
            tr.update(det[i, :4], det[i, 4], int(det[i, 5]), t)
        # A lost track on one matched this frame is a duplicate of it, and would later take its box and
        # swap ids: it goes. (The reference keeps the older of the two; the matched one is in the mask.)
        matched = np.array([tr.box() for tr, _ in out]).reshape(-1, 4)
        for tr in self.tracks:
            if tr.lost and len(matched) and _iou(tr.box()[None], matched).max() > DUPLICATE_IOU:
                gone.add(id(tr))
        # Lost past the buffer, or unconfirmed and unmatched: released.
        keep = []
        for tr in self.tracks:
            if id(tr) in gone or (tr.lost and t - tr.t_last > BUFFER_S):
                self._released[tr.id] = t
            else:
                keep.append(tr)
        self.tracks = keep
        for i in hi:
            if det[i, 4] < self.new:
                continue
            tid = self._free_id(t)
            if tid is None:
                logger.warning(f'all {MAX_ID} track ids in use: a detection goes untracked')
                break
            tr = _Track(tid, det[i, :4], det[i, 4], int(det[i, 5]), t, confirmed=first)
            self.tracks.append(tr)
            out.append((tr, i))

        out.sort(key=lambda p: p[1])
        cs = [tr.cls_score() for tr, _ in out]
        return TrackOutput(det[[i for _, i in out], :4].reshape(-1, 4),
                           np.array([tr.id for tr, _ in out], dtype=int),
                           np.array([s for _, s in cs], dtype=float),
                           np.array([c for c, _ in cs], dtype=int),
                           np.array([i for _, i in out], dtype=int))

    def _free_id(self, t):
        used = {tr.id for tr in self.tracks}
        for i in range(1, MAX_ID + 1):
            if i not in used and t - self._released.get(i, -np.inf) >= ID_COOLDOWN_S:
                return i
        return None

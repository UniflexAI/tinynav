"""Movers -- people and the other classes mover_classes tracks -- as filtered tracks: where each is,
and where it will be.

tinynav navigates on a forward stereo view and answers for what is in it. A track the
detector has lost -- out of view, hidden, missed -- is kept LOST_HOLD_S after it was last
matched and then dropped, as the occupancy grid's dynamic layer lets its voxels go after
the same time; seen past sooner, it goes sooner. Kept longer, someone who had walked on
past the side of the body stood there as a disc that refused every turn.

Each track is a constant-velocity Kalman filter in world xy, state [x, y, vx, vy]. Its
process noise is a white-noise-acceleration floor plus a part adapted from the
innovations (FAPP, Lu et al. TRO 2025, after Akhlaghi et al. 2017): a person who turns
or stops widens their own uncertainty, one walking straight keeps it tight. The
detector's track id (byte_track) says which track a measurement is; one that jumps
JUMP_M restarts its track. A track unseen for UNSEEN_AFTER_S is frozen where it was last
matched, at rest, with its disc the size it had then, until COAST_MAX_S (LOST_HOLD_S)
after it was last matched, or the camera sees past that spot.

Measurements are mover_lift's: a disc's class half its class's width behind its visible
surface, a box's class the footprint the camera saw, its size smoothed here (SIZE_ALPHA). mover_node runs the filter and
publishes the tracks (movers_msg); forecast() carries them to a reader's time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from tinynav.core.mover_classes import spec
from tinynav.core.mover_lift import Lift
from tinynav.core.movers_msg import Mover
from tinynav.core.occupancy_layers import HIT, LOST_HOLD_S, THROUGH

#: White-noise acceleration floor of the process noise (m/s^2).
SIGMA_ACC = 0.5
#: Weight of the adapted process noise's past against the newest innovation's.
Q_FORGET = 0.7
#: Matches a tentative track needs to be confirmed, and frames with a mask it may go
#: unmatched before it is dropped. Only confirmed tracks are forecast.
CONFIRM_HITS = 3
TENTATIVE_MISSES = 2
#: Frames with a mask in which the camera saw past a confirmed track's position, with no
#: detection matching it, before it is dropped.
SEEN_ABSENT_FRAMES = 3
#: A track unmatched this long (s) is unseen: the detector may run slower than depth.
UNSEEN_AFTER_S = 0.5
#: How long (s) after it was last matched a track is kept: LOST_HOLD_S, the grid's dynamic
#: layer's too.
COAST_MAX_S = LOST_HOLD_S
#: The positional sigma a forecast's radius is grown by, at most (m).
SIGMA_CAP_M = 0.4
#: A measurement this far (m) from both a track's prediction and where it was last matched is
#: not that track moving but the detector's id handed to someone else: the track restarts there,
#: at rest, rather than being dragged over at a speed nobody walked.
JUMP_M = 1.5
#: Weight of the newest lift in a track's size and footprint yaw.
SIZE_ALPHA = 0.3
#: Above this speed (m/s), and HEADING_SIGMAS of its own uncertainty, a track faces where it moves,
#: whatever its footprint says. The second bound is what keeps a parked car's discs where they are:
#: stereo noise alone carries its filter over 0.3 m/s a few frames in a hundred at 5 m.
HEADING_SPEED_MPS = 0.3
HEADING_SIGMAS = 3.0


def _q_floor(dt):
    """White-noise-acceleration process noise over `dt` s, [x, y, vx, vy]."""
    a, b, c = dt ** 4 / 4.0, dt ** 3 / 2.0, dt ** 2
    I = np.eye(2)
    return SIGMA_ACC ** 2 * np.block([[a * I, b * I], [b * I, c * I]])


_H = np.hstack([np.eye(2), np.zeros((2, 2))])


@dataclass
class Track:
    id: int
    x: np.ndarray
    P: np.ndarray
    last_seen: float
    last_xy: np.ndarray = None   # its position when last matched
    hits: int = 1
    misses: int = 0     # tentative: unmatched frames with a mask
    absent: int = 0     # confirmed: frames with a mask that saw past it, unmatched
    confirmed: bool = False
    frozen: bool = False    # unseen: at rest at last_xy, its covariance fixed
    Q_adapt: np.ndarray = field(default_factory=lambda: np.zeros((4, 4)))
    # What MoverFilter's lift says of it: its class and score, box centre height, (l, w, h), yaw.
    cls: str = 'person'
    score: float = 0.0
    z: float = 0.0
    size: np.ndarray = None
    yaw: float = 0.0

    def predict(self, dt, coasting):
        if coasting:
            if not self.frozen:
                self.x = np.r_[self.last_xy, 0.0, 0.0]
                self.frozen = True
            return
        F = np.eye(4)
        F[:2, 2:] = dt * np.eye(2)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + _q_floor(dt) + self.Q_adapt

    def innovation(self, z, sigma):
        S = _H @ self.P @ _H.T + sigma ** 2 * np.eye(2)
        return z - self.x[:2], S

    def correct(self, z, sigma, t):
        d, S = self.innovation(z, sigma)
        Kg = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + Kg @ d
        self.P = (np.eye(4) - Kg @ _H) @ self.P
        Kd = Kg @ d
        self.Q_adapt = Q_FORGET * self.Q_adapt + (1.0 - Q_FORGET) * np.outer(Kd, Kd)
        self.last_seen, self.hits, self.misses, self.absent = t, self.hits + 1, 0, 0
        self.last_xy = self.x[:2].copy()
        self.confirmed |= self.hits >= CONFIRM_HITS
        self.frozen = False

    def expired(self, t):
        return t - self.last_seen > COAST_MAX_S


class Obs(NamedTuple):
    """One frame's measurement of a track: its lift, and the detector's class and track score."""
    lift: Lift
    cls: str
    score: float


def cover_discs(length, width, max_n=4):
    """(offsets (n,) along the length from the centre, radius) of n equal discs whose union covers a
    length x width rectangle: n = ceil(length / width), at most max_n, each disc over an equal slice."""
    n = int(np.clip(np.ceil(length / max(width, 1e-6)), 1, max_n))
    seg = length / n
    return -length / 2 + seg * (np.arange(n) + 0.5), float(np.hypot(seg / 2, width / 2))


def _discs(tr):
    s = spec(tr.cls)
    if not s.fit_obb:
        return [[0.0, float(s.radius)]]
    off, r = cover_discs(tr.size[0], tr.size[1])
    return [[float(o), r] for o in off]


class MoverFilter:
    """Tracks keyed by the detector's track ids: each a Track (the constant-velocity filter, its
    adapted process noise, its freeze when unseen and its drop when seen past or held too long), with
    no association of its own -- the id says which track a measurement is."""

    def __init__(self):
        self.tracks: dict[int, Track] = {}
        self._t = None

    def step(self, t, meas, visibility):
        """Advance every track to `t` (s) and fold in `meas` ({track id: Obs}), or None for a frame
        with no mask -- tracks then only coast. `visibility(points)` gives occupancy_layers' class of
        world points (K, 3) in this frame, each a track's position at its own centre height; a
        confirmed track no measurement came for is dropped after SEEN_ABSENT_FRAMES frames of THROUGH
        there. A `t` before the last one (a bag played --loop) starts over with no track."""
        if self._t is not None and t < self._t:
            self.tracks = {}
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        for tr in self.tracks.values():
            tr.predict(dt, coasting=t - tr.last_seen > UNSEEN_AFTER_S)
        if meas is None:
            self.tracks = {i: tr for i, tr in self.tracks.items() if not tr.expired(t)}
            return
        for i, o in meas.items():
            tr = self.tracks.get(i)
            z = np.asarray(o.lift.xy, dtype=np.float64)
            if tr is None or tr.expired(t):
                tr = self.tracks[i] = Track(i, np.r_[z, 0.0, 0.0], np.diag([o.lift.sigma ** 2] * 2 + [1.0, 1.0]),
                                            t, z.copy(), size=np.asarray(o.lift.size, float), yaw=o.lift.yaw)
            elif min(np.hypot(*(z - tr.x[:2])), np.hypot(*(z - tr.last_xy))) > JUMP_M:
                tr.x, tr.P = np.r_[z, 0.0, 0.0], np.diag([o.lift.sigma ** 2] * 2 + [1.0, 1.0])
                tr.Q_adapt = np.zeros((4, 4))
                tr.size, tr.yaw = np.asarray(o.lift.size, float), o.lift.yaw
                tr.last_seen, tr.last_xy, tr.frozen = t, z.copy(), False
                tr.hits, tr.misses, tr.absent = tr.hits + 1, 0, 0
            else:
                tr.correct(z, o.lift.sigma, t)
                tr.size = (1.0 - SIZE_ALPHA) * tr.size + SIZE_ALPHA * np.asarray(o.lift.size, float)
                if o.lift.yaw_reliable:
                    e = (1.0 - SIZE_ALPHA) * np.exp(2j * tr.yaw) + SIZE_ALPHA * np.exp(2j * o.lift.yaw)
                    tr.yaw = float(np.angle(e) / 2 % np.pi)
            tr.cls, tr.score, tr.z = o.cls, o.score, o.lift.z
            sigma_v = np.sqrt(np.trace(tr.P[2:, 2:]) / 2.0)
            if np.hypot(*tr.x[2:]) > max(HEADING_SPEED_MPS, HEADING_SIGMAS * sigma_v):
                tr.yaw = float(np.arctan2(tr.x[3], tr.x[2]) % np.pi)
        unmatched = [tr for i, tr in self.tracks.items() if i not in meas]
        conf = [tr for tr in unmatched if tr.confirmed]
        if conf:
            vis = visibility(np.array([[tr.x[0], tr.x[1], tr.z] for tr in conf]))
            for tr, v in zip(conf, vis):
                tr.absent = tr.absent + 1 if v == THROUGH else 0 if v == HIT else tr.absent
        for tr in unmatched:
            tr.misses += not tr.confirmed
        self.tracks = {i: tr for i, tr in self.tracks.items()
                       if (tr.confirmed and tr.absent < SEEN_ABSENT_FRAMES and not tr.expired(t))
                       or (not tr.confirmed and tr.misses < TENTATIVE_MISSES)}

    def confirmed(self):
        return [tr for tr in self.tracks.values() if tr.confirmed]

    def movers(self) -> list[Mover]:
        """Every track as movers_msg publishes it, at the last step's time."""
        return [Mover(id=int(tr.id), cls=tr.cls, group=int(spec(tr.cls).group), score=float(tr.score),
                      confirmed=bool(tr.confirmed), frozen=bool(tr.frozen), x=float(tr.x[0]), y=float(tr.x[1]),
                      z=float(tr.z), vx=float(tr.x[2]), vy=float(tr.x[3]), cov=tr.P.tolist(),
                      size=[float(v) for v in tr.size], yaw=float(tr.yaw), discs=_discs(tr),
                      age=float(self._t - tr.last_seen))
                for tr in self.tracks.values()]


def forecast(movers, times, dt0):
    """(centres (K, S, 2), radii (K, S)) of the confirmed `movers`' discs at `times` (S,) s after a
    moment `dt0` s past the movers' stamp, K their discs in all: the constant-velocity mean (a frozen
    mover stays where it is), each disc its radius plus the positional sigma there, at most SIGMA_CAP_M.
    The sigma is the covariance carried forward without the process noise of the time ahead: the
    planner forecasts again every frame, and that noise would make every disc its cap within a second."""
    times = np.asarray(times, dtype=np.float64)
    c, r = [], []
    for m in movers:
        if not m.confirmed:
            continue
        tau = dt0 + times
        P = np.asarray(m.cov)
        v = np.zeros(2) if m.frozen else np.array([m.vx, m.vy])
        centre = np.array([m.x, m.y]) + tau[:, None] * v
        var = np.trace(P[:2, :2]) / 2.0 + np.zeros_like(tau)
        if not m.frozen:
            var += (2.0 * tau * np.trace(P[:2, 2:]) + tau ** 2 * np.trace(P[2:, 2:])) / 2.0
        grow = np.minimum(np.sqrt(np.maximum(var, 0.0)), SIGMA_CAP_M)
        u = np.array([np.cos(m.yaw), np.sin(m.yaw)])
        for off, rad in m.discs:
            c.append(centre + off * u)
            r.append(rad + grow)
    if not c:
        return np.zeros((0, len(times), 2)), np.zeros((0, len(times)))
    return np.array(c), np.array(r)

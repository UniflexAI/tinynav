import numpy as np
import ctypes as ct

detail = ct.CDLL("/unified/project.so").detail
detail.argtypes = [ct.c_void_p] * 5
detail.restype = None
grid81 = ct.CDLL("/unified/project.so").grid81
grid81.argtypes = [ct.c_int, ct.c_int, ct.c_float] + [ct.c_void_p] * 14
grid81.restype = ct.c_int
from terrain import fuse, terrain
import cv2
from live import Online
from local51 import paste, unit


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def byte(x):
    return (
        cv2.convertScaleAbs(cv2.max(x, 0))
        if x.ndim == 2
        else cv2.convertScaleAbs(cv2.max(x, (0, 0, 0, 0)))
    )


def gray(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


Y, X = np.mgrid[:128, :72].astype("f")
grid = np.dstack([X, Y])
hintcolor = np.full((512, 288, 3), (32, 208, 142), "f")
rimcolor = np.full((512, 288, 3), (90, 255, 192), "f")
personcolor = np.full((512, 288, 3), (255, 174, 39), "uint8")


class Edge(Online):
    def reset(self):
        super().reset()
        self.previous = None
        self.segment = 0
        self.maps75 = []

    def buildmap(self, prob):
        m = self.mapper
        # Points with actual monocular depth observations only, no painted RGB or gap fill.
        right = unit(np.cross(m.vertical, m.basis[:, 2]))
        axes = np.stack([right, np.cross(right, m.vertical), -m.vertical], 1)
        origin = m.loc - m.dist * (m.basis[:, 2] + m.lift * m.basis[:, 1])
        rotation = m.basis @ m.pitch
        res = 0.095
        sz = 96
        n = 0
        cap = 6 * 2304
        ids = np.empty(cap, "i")
        xyz = np.empty((cap, 3), "f")
        gr = np.empty(cap, "f")
        cl = np.empty(cap, "uint8")
        views = np.zeros((sz, sz), "uint8")
        lo = np.full((sz, sz), np.inf, "f")
        hi = -lo
        pack = [
            np.ascontiguousarray(x, "f") for x in [m.loc, axes, origin, rotation, prob]
        ]
        pack.append(np.ascontiguousarray(self.class75, "uint8"))
        assert [x.size for x in pack] == [3, 9, 3, 9, 9216, 9216]
        for t in (0, 1, 3, 6, 9, 13):
            if t >= len(m.history):
                continue
            pts = m.history[t][0]
            assert (
                pts.shape == (len(pts), 3)
                and len(pts) <= 9216
                and pts.dtype == np.float32
                and pts.flags.c_contiguous
            )
            arrays = [pts, *pack, xyz[n:], ids[n:], gr[n:], cl[n:], views, lo, hi]
            n += grid81(len(pts), t, m.f * 0.25, *(a.ctypes.data for a in arrays))
        ids = ids[:n]
        xyz = xyz[:n]
        gr = gr[:n]
        cl = cl[:n]

        def count(index, w=None):
            return np.bincount(index, w, minlength=sz * sz).reshape(sz, sz)

        obs = count(ids)
        h = xyz[:, 2]
        z = count(ids, h) / np.maximum(1, obs)
        spread = np.sqrt(np.maximum(0, count(ids, h * h) / np.maximum(1, obs) - z * z))
        if not m.ok:
            self.maps75.clear()
        raw_height = z.astype("f")
        raw_height[obs == 0] = np.nan
        delta = fuse(
            self.maps75[-1] if self.maps75 else None, m.loc, axes, res, z, views, spread
        )
        ground = count(ids, gr) / np.maximum(1, obs)
        state = np.zeros_like(views)
        state[
            (views >= 2) & (ground > 0.6) & (z < -0.12) & (z > -0.78) & (spread < 0.095)
        ] = 1
        state[(views >= 2) & ((spread > 0.14) | (z > -0.10))] = 2
        # Fit a weighted tangent plane in each cell using local moments.
        wall = count(ids, cl == 7) / np.maximum(1, obs)
        stair = count(ids, cl == 8) / np.maximum(1, obs)
        known = (views >= 2) & (spread < 0.10)
        a, b = np.indices(z.shape, dtype="f") * res

        def pool(x):
            return cv2.boxFilter(
                np.float32(x * known), -1, (5, 5), normalize=False, borderType=0
            )

        n = pool(1)
        mean = lambda x: pool(x) / np.maximum(1, n)
        A, B, Z = map(mean, [a, b, z])
        aa = mean(a * a) - A * A + 0.0004
        bb = mean(b * b) - B * B + 0.0004
        ab = mean(a * b) - A * B
        az = mean(a * z) - A * Z
        bz = mean(b * z) - B * Z
        det = np.maximum(1e-9, aa * bb - ab * ab)
        forward = (az * bb - bz * ab) / det
        right = (bz * aa - az * ab) / det
        residual = np.sqrt(
            np.maximum(0, mean(z * z) - Z * Z - forward * az - right * bz)
        )
        self.pitch75 = 0.0
        slope = np.hypot(forward, right)
        valid = known & (n >= 7) & (det > 1e-5)
        # Step-like changes require support from both sides and a sharp height transition.
        dz = np.zeros_like(z)
        side = np.zeros_like(known)
        dz[1:-1] = z[2:] - z[:-2]
        side[1:-1] = known[2:] & known[:-2]
        ledge = (
            valid
            & side
            & (abs(dz) > 0.085)
            & (abs(dz) < 0.30)
            & (residual > 0.022)
            & (z < 0.06)
        )
        step = ledge | (stair > 0.22) | ((residual > 0.045) & (slope > 0.18))
        state[
            (state == 1)
            & (~valid | (slope > 0.18) | (residual > 0.033) | (hi - lo > 0.12))
        ] = 0
        state[
            valid
            & (ground > 0.45)
            & (slope > 0.18)
            & (slope < 0.48)
            & (residual < 0.032)
            & (z < -0.12)
            & (hi - lo < 0.12)
        ] = 3
        # Discontinuities require measured support. Reject noisy vertical clusters.
        step &= (hi - lo < 0.32) & (z < 0.05) & (wall < 0.35)
        # Preserve a signed riser cue separately from occupancy and semantics.
        jump = np.where(ledge & step, dz, np.nan).astype("f")
        state[(views >= 2) & step] = 4
        state[(views >= 2) & (wall > 0.38) & (hi - lo > 0.14)] = 5
        for ar in [forward, right, residual]:
            ar[~valid] = np.nan
        for ar in [lo, hi]:
            ar[obs == 0] = np.nan
        if not m.ok:
            self.maps75.clear()
        prior = np.zeros_like(views, bool)
        for prev in self.maps75:
            prior |= prior_floor(prev, m.loc, axes, z, views, res)
        retain(
            state,
            prior,
            views,
            ground,
            z,
            lo,
            hi,
            forward,
            right,
            self.pitch75,
            residual,
            wall,
            stair,
        )
        risk = terrain(
            state, views, z, lo, hi, slope, residual, jump, delta, ground, valid
        )
        z[obs == 0] = np.nan
        # Only paint floor where multiple timestamps support the same local cell.
        hits = np.zeros_like(prob)
        agreed = risk.ravel()[ids] == 1
        if agreed.any():
            pts = xyz[agreed] @ axes.T + (m.loc - origin)
            proj = pts @ rotation
            u, v = (
                (
                    proj[:, :2] * ((m.f * 0.25) / np.maximum(0.1, proj[:, 2:]))
                    + np.float32([36, 64 - 0.16 * m.f * 0.25])
                )
                .astype("i")
                .T
            )
            idx = (u >= 0) & (u < 72) & (v >= 0) & (v < 128)
            hits[v[idx], u[idx]] = 1
        self.support = cv2.dilate(hits, np.ones((11, 11), "uint8"))
        self.snapshot = dict(
            risk=risk,
            raw_height=raw_height,
            delta=delta,
            spread=spread.astype("f"),
            jump=jump,
            K=m.K.copy(),
            external_gravity=m.external,
            gravity_world=m.vertical.copy(),
            gravity_camera=m.grav.copy(),
            scale_source="Go2_SLAM_transfer",
            low=lo,
            high=hi,
            forward=forward,
            right=right,
            residual=residual,
            wall=wall.astype("f"),
            stair=stair.astype("f"),
            xyz=xyz.astype("f"),
            state=state,
            height=z.astype("f"),
            views=views,
            score=ground.astype("f"),
            origin=m.loc.copy(),
            axes=axes,
            segment=self.segment,
            cell=res,
        )
        self.maps75.append(
            {
                k: self.snapshot[k]
                for k in ("state", "origin", "axes", "height", "spread", "views")
            }
        )
        self.maps75 = self.maps75[-2:]

    def step(self, bgr, angle=0, down_camera=None):
        self.down_camera = None
        if down_camera is not None:
            a = np.asarray(down_camera, dtype="f")
            if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-4:
                raise ValueError("Expected nonzero finite down vector in optical frame")
            self.down_camera = a
        if angle != 0:
            raise ValueError("Fixed follow camera only")
        self.ingest(bgr)
        m = self.mapper
        if not m.ok:
            self.previous = None
            self.segment += 1
        super().render(0)
        bg = self.bg
        state = self.state
        x = cv2.resize(bg, (72, 128), interpolation=3).astype("f") / 255
        out = self.paint80
        logits = out[:, :, 3:]
        prob = np.exp(logits - logits.max(2, keepdims=True))
        ground = prob[:, :, 1] / prob.sum(2)
        self.class75 = logits.argmax(2)
        clean = np.dstack([out[:, :, :3] * 255, ground])
        # Limit chromatic excursions, especially when geometry is uncertain.
        pred = clean[:, :, :3]
        base = 255 * x
        chroma = base - gray(base)[:, :, None]
        l = gray(pred)
        target = pred - l[:, :, None] - 0.65 * chroma
        clean[:, :, :3] = l[:, :, None] + 0.65 * chroma + np.clip(target, -12, 12)
        lum = byte(gray(x) * 255)
        if self.temporal and self.previous is not None:
            prev, old = self.previous
            flow = cv2.calcOpticalFlowFarneback(
                lum, prev, None, 0.5, 3, 11, 2, 5, 1.1, 0
            )
            uv = grid + flow
            past = cv2.remap(old, uv, None, 1)
            diff = np.abs(gray(past[:, :, :3]) - gray(clean[:, :, :3]))
            conf = np.exp(-np.square(diff / 47)) * (
                (uv[:, :, 0] > 0)
                & (uv[:, :, 0] < 71)
                & (uv[:, :, 1] > 0)
                & (uv[:, :, 1] < 127)
            )
            clean += (
                (past - clean)
                * conf[:, :, None]
                * np.float32(0.73 * (1 - 0.85 * m.turn80))
            )
            # Suppress low-frequency flicker without dragging edge detail.
            dc = blur(gray(past[:, :, :3]) - gray(clean[:, :, :3]), 2.4)
            clean[:, :, :3] += (
                np.clip(dc, -11, 11)[:, :, None] * conf[:, :, None] * 0.28
            )
        self.previous = lum, clean
        clean[:, :, 3] *= 1 - 0.75 * m.reject80
        self.ground82 = clean[:, :, 3]
        self.buildmap(self.ground82)
        self.snapshot["scale_source"] = "TinyNav_stereo_v81"
        # Preserve measured fine textures, avoiding amplification around disocclusions.
        rgb = cv2.resize(clean[:, :, :3], (288, 512), interpolation=1)
        low = cv2.resize(gray(x) * 255, (288, 512))
        prior = None
        if self.temporal and m.ok and m.turn80 < 0.25 and hasattr(self, "prior75"):
            flowmap = cv2.resize(uv * 4 + 1.5, (288, 512))
            prior = cv2.remap(self.prior75, flowmap, None, 1)
        self.prior75 = np.empty_like(low)
        assert (
            bg.shape == rgb.shape == (512, 288, 3)
            and bg.dtype == np.uint8
            and rgb.dtype == np.float32
        )
        assert all(a.flags.c_contiguous for a in (bg, rgb, low))
        detail(
            rgb.ctypes.data,
            bg.ctypes.data,
            low.ctypes.data,
            prior.ctypes.data if prior is not None else None,
            self.prior75.ctypes.data,
        )
        self.clean = paste(cv2.addWeighted(byte(rgb), 0.41, bg, 0.59, 0), m.visible)
        floor = np.uint8(
            (blur(clean[:, :, 3], 1.1) > 0.64)
            & (state[:, :, 3] < 0.25)
            & (Y > 48)
            & (self.support > 0.5)
        )
        floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((4, 4), "uint8"))
        n, L, st, _ = cv2.connectedComponentsWithStats(floor, 8)
        valid = (L != 0) & (st[L, 4] > 270)
        if not m.visible and not valid.any():
            self.hint = np.zeros((512, 288), "uint8")
            return byte(rgb)
        floor = cv2.resize(blur(valid.astype("f"), 0.8), (288, 512))
        rim = cv2.morphologyEx(floor, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
        rgb = cv2.blendLinear(rgb, hintcolor, 1 - 0.085 * floor, 0.085 * floor)
        rgb = cv2.blendLinear(rgb, rimcolor, 1 - 0.56 * rim, 0.56 * rim)
        image = paste(byte(rgb), m.visible)
        mask = np.zeros_like(image[:, :, 0])
        for _, u, v, U, V, layer in m.visible:
            mask[v:V, u:U] = np.maximum(mask[v:V, u:U], layer[:, :, 3])
        if not m.visible:
            self.hint = byte(floor * 255)
            return image
        edge = (
            (cv2.dilate(mask, np.ones((5, 5), "uint8")) - mask).astype("f") * 0.72 / 255
        )
        self.hint = byte(floor * 255)
        return cv2.blendLinear(image, personcolor, 1 - edge, edge)


import numpy as np


def prior_floor(prev, origin, axes, z, views, res):
    n = z.shape[0]
    prior = np.zeros_like(views, bool)
    if prev is not None:
        y, x = np.where((views >= 2) & (z < -0.12) & (z > -0.78))
        p = np.stack([(x - n / 2 + 0.5) * res, (y - 19.5) * res, z[y, x]], 1)
        q = (p @ axes.T + origin - prev["origin"]) @ prev["axes"]
        u, v = np.floor(q[:, :2] / res + [48, 20]).astype(int).T
        ok = (u >= 0) & (v >= 0) & (u < n) & (v < n)
        u = u[ok]
        v = v[ok]
        prior[y[ok], x[ok]] = (prev["state"][v, u] == 1) & (
            abs(q[ok, 2] - prev["height"][v, u]) < 0.128
        )
    return prior


def retain(
    state, prior, views, ground, z, lo, hi, forward, right, pitch, residual, wall, stair
):
    slope = np.hypot(forward - pitch, right)
    strong = (ground > 0.64) & (hi - lo < 0.145) & (slope < 0.23) & (residual < 0.042)
    weak = (
        prior
        & (ground > 0.4)
        & (hi - lo < 0.15)
        & (
            (slope < 0.32) & (residual < 0.05)
            | (~np.isfinite(slope) & (hi - lo < 0.10))
        )
    )
    allow = (
        (views >= 2)
        & (wall < 0.24)
        & (stair < 0.1)
        & (z < -0.12)
        & (z > -0.78)
        & (state < 4)
        & (state != 2)
    )
    state[allow & (strong | weak)] = 1
    return state

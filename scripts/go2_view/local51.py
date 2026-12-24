import cv2, numpy as np

cv2.setNumThreads(2)


def decode80(boxes, proto):
    out = []
    for l, t, w, h in [(0, 0, 288, 512)]:
        b = boxes[0].T
        ids = np.where(b[:, 4] > 0.115)[0]
        if not len(ids):
            continue
        rect = b[ids, :4].copy()
        rect[:, :2] -= rect[:, 2:] * 0.5
        keep = np.asarray(
            cv2.dnn.NMSBoxes(rect.tolist(), b[ids, 4].tolist(), 0.115, 0.46)
        ).reshape(-1)[:12]
        bikes = np.where(np.maximum(b[:, 5], b[:, 7]) > 0.22)[0]

        def decode(i):
            a = cv2.gemm(
                b[i, -32:].reshape(1, 32), proto[0].reshape(32, -1), 1, None, 0
            )
            return cv2.resize(a.reshape(128, 72), (w, h)) > -0.12

        for j in keep:
            i = ids[j]
            x, y, bw, bh = rect[j] * w / 288
            if bh < 10 or (
                w < 288
                and (
                    y < 3
                    or y + bh > h - 3
                    or (l and x < 3)
                    or (not l and x + bw > w - 3)
                )
            ):
                continue
            m = np.zeros((512, 288), np.uint8)

            def add(k):
                u, v, r, s = b[k, :4] * w / 288
                a = max(0, int(u - r / 2) - 1)
                z = min(w, int(u + r / 2) + 2)
                c = max(0, int(v - s / 2) - 1)
                d = min(h, int(v + s / 2) + 2)
                if z > a and d > c:
                    m[t + c : t + d, l + a : l + z] |= decode(k)[c:d, a:z]

            add(i)
            for bike in bikes:
                bx, by, r, s = b[bike, :4] * w / 288
                if (
                    abs(bx - x - bw / 2) < 0.55 * (r + bw)
                    and abs(by - y - bh) < 0.58 * s
                ):
                    add(bike)
                    break
            if m.sum() >= 20:
                out.append((float(b[i, 4]), m))
    return out


def detect(im, props, tracks, gray, preview=False):
    f, h, back, lift, ang = (
        (248.0, 2.75, 7.0, 3.4, 5.0) if gray else (204.0, 1.62, 6.0, 2.5, 13.0)
    )
    K = np.array([[f, 0, 144], [0, f, 256], [0, 0, 1]])
    rad = np.deg2rad(ang)
    s, c = np.sin(rad), np.cos(rad)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    mask = np.zeros((512, 288), np.uint8)
    updated = []
    sel = []
    lum = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    # Short gap recovery uses only current frame appearance.
    for mid, ht, inv, vel, patch, shape, age in tracks:
        if age >= 2:
            continue
        H, W = patch.shape
        u, v = np.rint(mid + vel - [W / 2, H / 2]).astype(int)
        l = max(0, u - 14)
        t = max(0, v - 14)
        r = min(288, u + W + 14)
        b = min(512, v + H + 14)
        if r - l < W or b - t < H:
            continue
        _, score, _, (dx, dy) = cv2.minMaxLoc(
            cv2.matchTemplate(lum[t:b, l:r], patch, cv2.TM_CCOEFF_NORMED)
        )
        if score > 0.78:
            m = np.zeros_like(mask)
            m[t + dy : t + dy + H, l + dx : l + dx + W] = shape
            props.append((-0.1, m))
    for score, whole in sorted(props, key=lambda p: -p[0]):
        if np.count_nonzero(whole & mask) > 0.37 * whole.sum():
            continue
        x1, y1, w, ht = cv2.boundingRect(whole)
        x2 = x1 + w
        y2 = y1 + ht
        roi = whole[y1:y2, x1:x2].astype(bool)
        yi, xi = np.where(roi)
        bottom = y1 + np.percentile(yi, 99.6)
        top = y1 + yi.min()
        prior = max(0.004, (bottom - top) / (f * h * 4.1))
        ground = (bottom - 256 - 0.043 * f) / (f * h)
        inv = (
            0.75 * np.clip(ground, 0.48 * prior, 1.65 * prior) + 0.25 * prior
            if bottom < 506
            else prior
        )
        mid = np.array([x1 + w * 0.5, y1 + ht * 0.5])
        cand = [
            (
                np.linalg.norm(mid - u - vel) / max(18, 0.5 * ht)
                + 0.4 * abs(np.log(ht / t)),
                ix,
            )
            for ix, (u, t, d, vel, *_) in enumerate(tracks)
        ]
        dist, ix = min(cand, default=(100, -1))
        vel = np.zeros(2)
        age = 0
        if score < 0.245 and dist >= 0.92:
            continue
        if dist < 1.05:
            prev, _, last, speed, _, _, gap = tracks.pop(ix)
            vel = 0.7 * (mid - prev) + 0.3 * speed
            age = gap + 1 if score < 0 else 0
            inv = 0.78 * inv + 0.22 * last
        updated.append((mid, ht, inv, vel, lum[y1:y2, x1:x2].copy(), roi, age))
        mask[y1:y2, x1:x2][roi] = 255
        if preview:
            continue
        M = (
            K
            @ rot
            @ (np.eye(3) + np.outer([0, lift * inv, back * inv], [0, 0, 1]))
            @ np.linalg.inv(K)
        )
        if gray:
            M = np.array([[0.89, 0, 15.84], [0, 0.93, -10.8], [0, 0, 1]]) @ M
        src = np.float32([[[x1, y1], [x1, y2], [x2, y1], [x2, y2]]])
        dst = cv2.perspectiveTransform(src, M)[0]
        xx, yy = np.maximum(0, np.floor(dst.min(0)).astype(int) - 2)
        X, Y = np.minimum([288, 512], np.ceil(dst.max(0)).astype(int) + 2)
        if xx >= X or yy >= Y:
            continue
        T = (
            np.array([[1, 0, -xx], [0, 1, -yy], [0, 0, 1]])
            @ M
            @ np.array([[1, 0, x1], [0, 1, y1], [0, 0, 1]])
        )
        layer = cv2.warpPerspective(
            np.dstack([im[y1:y2, x1:x2, ::-1], np.uint8(roi) * 255]) * roi[:, :, None],
            T,
            (X - xx, Y - yy),
        )
        sel.append((inv, xx, yy, X, Y, layer))
    m = mask
    if updated:
        m = cv2.dilate(mask, np.ones((7, 7), "uint8"))
        small = cv2.resize(im, (96, 171), interpolation=cv2.INTER_AREA)
        clean = cv2.resize(
            cv2.inpaint(
                small, cv2.resize(m, (96, 171), interpolation=0), 2, cv2.INPAINT_NS
            ),
            (288, 512),
        )
        im = im.copy()
        cv2.copyTo(clean, m, im)
    return im, sel, updated, m


def paste(im, layers):
    for _, x, y, X, Y, L in sorted(layers, key=lambda a: a[0]):
        roi = im[y:Y, x:X]
        roi[:] = np.minimum(
            255, roi * (1 - L[:, :, 3:4].astype("f") / 255) + L[:, :, :3]
        ).astype(np.uint8)
    return im


import cv2
from collections import deque


class Map:
    def __init__(self, gray):
        self.f = f = 242.4766 if gray else 206.0
        self.pp = np.float32([141.9, 251.7] if gray else [144, 256])
        self.K = np.float32([[f, 0, self.pp[0]], [0, f, self.pp[1]], [0, 0, 1]])
        self.height = 0.395 if gray else 0.30
        self.lift = 0.48 if gray else 0.42
        self.last = None
        self.scale = None
        self.cloud = deque(maxlen=16)
        self.t = 0
        self.world = np.eye(4, dtype="f")
        self.y, self.x = np.mgrid[3:512:7, 3:288:7].astype("f")
        self.ray = np.stack(
            [(self.x - 144) / f, (self.y - 256) / f, np.ones_like(self.x)], 2
        )
        self.ok = False
        self.misses = 0


def unit(a):
    return a / max(1e-6, np.linalg.norm(a))


def rot(a):
    c = np.cos(a)
    s = np.sin(a)
    return np.float32([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class Renderer(Map):
    def __init__(self, gray):
        super().__init__(gray)
        self.goal = 7 if gray else 6
        self.h = 0.416 if gray else 0.435
        self.lift = 0.486 if gray else 0.417
        self.Ki = np.linalg.inv(self.K)
        self.pitch = cv2.Rodrigues(np.float32([-np.deg2rad(5 if gray else 13), 0, 0]))[
            0
        ]
        self.bank = deque(maxlen=16)
        self.up = None
        self.dist = 1.0
        self.far = 0.123
        # normalized inverse depth for the far wall and ray-plane intersection below
        y, x = np.mgrid[1.5:512:4, 1.5:288:4].astype("f")
        self.rays = np.stack([x, y, np.ones_like(x)], 2) @ self.Ki.T
        self.ramp = np.clip((y - 187 - 18 * abs(x - 144) / 144) / 70, 0, 1)
        self.ramp = self.ramp**2 * (3 - 2 * self.ramp)
        self.mix = np.clip((np.arange(512, dtype="f")[:, None] - 209) / 69, 0, 1)
        self.mix = self.mix * self.mix * (3 - 2 * self.mix)

    def ingest(self, im, bg, m, raw):
        self.update(im, m, raw)
        if not self.ok:
            self.bank.clear()
            self.up = None
        R = self.world[:3, :3]
        pos = self.world[:3, 3]
        # Track the down axis and infer a bounded local ground tilt from the depth cloud.
        g = R @ self.grav
        self.vertical = (
            g if not self.ok or self.external else unit(0.91 * self.vertical + 0.09 * g)
        )
        normal = self.vertical
        dep = self.last[1]
        pts = self.ray * dep[3::7, 3::7, None]
        use = (self.y > 324) & (abs(self.x - 144) < 106) & (m[3::7, 3::7] == 0)
        if use.sum() > 100:
            plane = pts[use]
            p = plane - plane.mean(0)
            n = np.linalg.eigh(p.T @ p)[1][:, 0]
            if abs(n[1]) > 0.92:
                normal = unit(normal * 0.94 + 0.06 * (R @ n) * np.sign(n[1]))
        self.up = normal if self.up is None else unit(0.58 * self.up + 0.42 * normal)
        lum = self.last[0]
        focus = cv2.Laplacian(lum[260::2, ::2], cv2.CV_32F)
        self.bank.appendleft(
            (
                self.world,
                cv2.cvtColor(bg, cv2.COLOR_BGR2RGB),
                255 - m,
                min(1.0, cv2.meanStdDev(focus)[1][0, 0] / 35),
            )
        )
        if len(self.bank) > 4:
            centers = np.stack([a[0][:3, 3] for a in self.bank])
            speed = np.median(np.linalg.norm(np.diff(centers, axis=0), axis=1))
            self.dist = 0.91 * self.dist + 0.09 * np.clip(self.goal * speed, 0.39, 1.45)
        # Stabilize horizon without future poses.
        d = unit(
            0.95 * R[:, 2] + 0.05 * self.bank[min(1, len(self.bank) - 1)][0][:3, 2]
        )
        right = unit(np.cross(self.up, d))
        down = unit(np.cross(d, right))
        self.basis = np.stack([right, down, d], 1)
        self.down = unit(0.72 * down + 0.28 * self.up)
        self.loc = pos
        self.far = 0.84 * self.far + 0.16 * np.clip(
            np.median(1 / dep[56:213:5, 40:248:5]) * self.dist, 0.088, 0.16
        )

    def render(self, yaw, layers):
        orient = self.basis @ rot(np.deg2rad(yaw))
        R = orient @ self.pitch
        # Positions relative to the current ego center in follow-distance units.
        origin = -orient[:, 2] - self.lift * orient[:, 1]
        ray = self.rays @ R.T + 0.16 * R[:, 1]
        floor = (ray @ self.down) / (self.h - origin @ self.down)
        # Detect elongated, predominantly vertical edges directly in target ray coordinates.
        # Keep a common camera plane across a facade instead of bending it into the ground.
        uv = (ray + self.far * origin) @ (self.K @ self.bank[0][0][:3, :3].T).T
        uv = uv[:, :, :2] / np.maximum(0.12, uv[:, :, 2:])
        g = cv2.remap(self.last[0], uv, None, 1, borderMode=cv2.BORDER_REPLICATE)
        dx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
        dy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
        line = cv2.blur(np.float32((dx > 35) & (dx > 1.65 * dy)), (3, 13))
        vertical = cv2.GaussianBlur(
            cv2.dilate(np.clip((line - 0.22) * 3.4, 0, 1), np.ones((7, 5), "uint8")),
            (9, 11),
            2,
        )
        bottom = np.clip((86 - np.arange(128, dtype="f")[:, None]) / 18, 0, 1)
        lock = vertical * bottom
        lock = cv2.dilate(lock, np.ones((11, 3), np.uint8))
        turn = np.clip(
            (
                0.995
                - self.bank[min(3, len(self.bank) - 1)][0][:3, 2] @ self.world[:3, 2]
            )
            * 9,
            0,
            1,
        )
        # React to a turn onset without waiting for three frames of pose history.
        if len(self.bank) > 1:
            turn = max(
                turn,
                np.clip(
                    (0.999 - self.bank[1][0][:3, 2] @ self.world[:3, 2]) * 43, 0, 1
                ),
            )
        lock = cv2.GaussianBlur(lock, (7, 13), 1.45)
        # Reduce bending of long columns at the floor transition.
        ramp = self.ramp * (1 - 0.32 * lock)
        ramp = ramp * (1 - 0.42 * turn * (1 - self.ramp))
        inv = (1 - ramp) * self.far + ramp * floor
        # Project depth history into rear camera, using inverse-depth plane fits
        # only in overlapping, well-conditioned regions.
        if hasattr(self, "history"):
            from localmap import projectmap

            self.layers75 = projectmap(self, yaw)
            values = np.stack([a[:, :, -2] * (self.dist / 0.65) for a in self.layers75])
            count = (values > 0).sum(0).astype("f")
            avg = values.sum(0) / np.maximum(1, count)
            error = np.max(abs(values - avg) * (values > 0), 0)
            weight = (count >= 2).astype("f") * (error < 0.055 + 0.1 * avg)
            smooth = lambda a: cv2.boxFilter(a, -1, (9, 7))
            mass = smooth(weight)
            estimate = smooth(avg * weight) / np.maximum(0.001, mass)
            conf = np.clip(mass * 2, 0, 1)
            # Limit wall deformation by estimating one depth per vertical strip.
            wall = cv2.blur(weight * avg, (7, 51)) / np.maximum(
                0.001, cv2.blur(weight, (7, 51))
            )
            correction = np.clip(estimate - inv, -0.085, 0.085)
            correction = correction * (1 - lock) + lock * np.clip(
                wall - inv, -0.055, 0.055
            )
            # Low spatial bandwidth prevents local depth noise bending stair treads.
            delta = cv2.GaussianBlur(conf * correction, (17, 11), 4, sigmaY=2.3)
            if (
                self.ok
                and hasattr(self, "delta75")
                and self.bank[1][0][:3, 2] @ self.world[:3, 2] > 0.998
            ):
                delta = 0.6 * self.delta75 + 0.4 * delta
            self.delta75 = delta
            inv = inv + delta * (0.18 + 0.11 * ramp)
        # Keep visible uprights on a single plane down to the measured foot.
        rows = np.arange(128, dtype="f")[:, None]
        facade = cv2.blur(cv2.dilate(lock, (np.ones((21, 5), "uint8"))), (9, 17))
        facade *= np.clip((95 - rows) / 17, 0, 1)
        strip = cv2.blur(weight * avg, (9, 57)) / np.maximum(
            0.001, cv2.blur(weight, (9, 57))
        )
        upright = np.where(
            cv2.blur(weight, (9, 57)) > 0.16,
            np.clip(strip, self.far * 0.7, self.far * 1.45),
            self.far,
        )
        inv += (upright - inv) * facade * 0.48
        # Bound abrupt ray convergence near wall/floor discontinuities.
        inv = cv2.GaussianBlur(inv, (5, 5), 0.94)
        self.view_inv = inv
        P = ray + inv[:, :, None] * origin
        self.turn80 = float(turn)

        def warpmat(k):
            T = self.bank[k][0]
            center = (T[:3, 3] - self.loc) / self.dist
            # Limit accumulated translation drift over this small keyframe window.
            prior = -self.basis[:, 2] * (k / self.goal)
            # Use short-window odometry for turns. Reject spurious vertical velocity on level ground.
            center = 0.94 * center + 0.06 * prior
            offset = center @ self.down
            center = center - self.down * (
                offset - np.clip(0.15 * offset, -0.028, 0.028)
            )
            uv = (P - inv[:, :, None] * center) @ (self.K @ T[:3, :3].T).T
            return uv[:, :, :2] / np.maximum(uv[:, :, 2:], 0.12)

        ranks = []
        maps = {}
        heading = np.array([T[:3, 2] @ self.world[:3, 2] for T, *_ in self.bank])
        goal = min(len(self.bank) - 1, self.goal)
        stationary = (
            heading[goal] > 0.999
            and np.linalg.norm(self.bank[goal][0][:3, 3] - self.loc) < 0.035
        )
        while goal > 0 and heading[goal] < 0.99:
            goal -= 1
        for k in (
            [0]
            if stationary or turn > 0.4
            else range(max(0, goal - 1), min(goal + 2, len(self.bank)))
        ):
            uv = maps[k] = warpmat(k)
            keep = cv2.remap(self.bank[k][2], uv[76::3, 4:-4:3], None, 0)
            ranks.append(
                (
                    2 * keep.mean() / 255
                    + 0.16 * self.bank[k][3]
                    - 0.18 * abs(k - goal)
                    - 3.6 * (1 - heading[k]),
                    k,
                )
            )
        ranks.sort(reverse=True)
        pick = 0 if turn > 0.40 else ranks[0][1]

        # 4x enlargement must extrapolate the outer half cells, not freeze the border.
        def warp(k):
            uv = maps[k] if k in maps else warpmat(k)
            grid = cv2.resize(uv, (288, 512))
            if k == 0:
                self.source80 = grid
            _, rgb, ok, _ = self.bank[k]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            projected = cv2.remap(gray, grid, None, cv2.INTER_LINEAR)
            return cv2.cvtColor(projected, cv2.COLOR_GRAY2RGB), cv2.remap(
                ok, grid, None, cv2.INTER_LINEAR
            )

        top, vt = warp(0)
        road, vr = warp(pick) if pick else (top.copy(), vt.copy())
        # Fill occlusions with the next visible keyframe, never average competing ground textures.
        validT = vt > 248
        validR = vr > 248
        for k in dict.fromkeys([min(1 if turn > 0.42 else 3, len(self.bank) - 1)]):
            if stationary or k == pick or k == 0 or turn > 0.40:
                continue
            # Skip expensive full-resolution resampling when no coarse holes can be filled.
            if k not in maps:
                maps[k] = warpmat(k)
            coarse = cv2.remap(self.bank[k][2], maps[k], None, 0)
            if (
                np.count_nonzero(
                    (coarse > 248) & ~(validT[2::4, 2::4] | validR[2::4, 2::4])
                )
                < 24
            ):
                continue
            img, ok = warp(k)
            available = ok > 248
            cv2.copyTo(img, np.uint8(available & ~validT), top)
            cv2.copyTo(img, np.uint8(available & ~validR), road)
            validT |= available
            validR |= available
        cv2.copyTo(top, np.uint8(validT & ~validR), road)
        cv2.copyTo(road, np.uint8(validR & ~validT), top)
        self.same_view = pick == 0
        if self.same_view:
            self.reject80 = np.zeros((128, 72), "f")
            self.seam = (top[180:308].copy(),) * 2
            combined = top
        else:
            # Luminance disagreement on the lower plane detects transient reflections.
            # Disallow old bright highlights or floor seams when nearby surfaces disagree.
            a = cv2.resize(
                cv2.cvtColor(top, cv2.COLOR_RGB2GRAY), (72, 128), interpolation=3
            ).astype("f")
            b = cv2.resize(
                cv2.cvtColor(road, cv2.COLOR_RGB2GRAY), (72, 128), interpolation=3
            ).astype("f")
            valid = cv2.resize(np.uint8(validT & validR), (72, 128), interpolation=0)
            shine = (
                np.clip((b - a - 14) / 48, 0, 1)
                * np.clip((b - 80) / 65, 0, 1)
                * valid
                * np.clip((rows - 61) / 18, 0, 1)
            )
            conflict = np.clip((abs(a - b) - 20) / 52, 0, 1) * valid
            self.reject80 = cv2.GaussianBlur(
                np.maximum(shine, conflict * (0.54 + 0.46 * turn)), (5, 5), 1.05
            )
            self.seam = (top[180:308].copy(), road[180:308].copy())
            self.original_top = top[190:320].copy()
            combined = top
            # Anchor clear facade edges to the unwarped current view above the road.
            protect = cv2.resize(
                cv2.GaussianBlur(lock, (7, 13), 2), (288, 512)
            ) * np.float32(validT)
            protect *= np.clip((360 - np.arange(512, dtype="f")[:, None]) / 80, 0, 1)
            if turn > 0.08:
                protect = np.maximum(
                    protect,
                    validT
                    * np.clip((425 - np.arange(512, dtype="f")[:, None]) / 115, 0, 1)
                    * np.float32(turn),
                )
            protect = np.maximum(protect, cv2.resize(self.reject80, (288, 512)))
            road = cv2.blendLinear(road, top, 1 - protect, protect)
            combined[278:] = road[278:]
            alpha = np.broadcast_to(self.mix[209:278], (69, 288)).copy()
            combined[209:278] = cv2.blendLinear(
                top[209:278], road[209:278], 1 - alpha, alpha
            )
            # Protect observed upright contours at the two-image seam.
            keep = 0.24 * cv2.resize(lock, (288, 512))[190:320] * validT[190:320]
            keep *= np.minimum(1.0, np.arange(130, 0, -1, dtype="f")[:, None] / 26)
            combined[190:320] = cv2.blendLinear(
                combined[190:320], self.original_top, 1 - keep, keep
            )
        holes = np.uint8(~(validR | validT)) * 255
        # Camera turns can strand islands of invalidly projected texture in a large gap.
        if not stationary and cv2.countNonZero(holes) > 4400:
            valid = cv2.morphologyEx(
                255 - holes, cv2.MORPH_OPEN, np.ones((7, 7), "uint8")
            )
            n, cc, st, _ = cv2.connectedComponentsWithStats(valid, 8)
            if n > 1:
                area = st[:, 4]
                main = area[1:].max()
                if main > 21000:
                    seen = area > max(400, 0.055 * main)
                    seen[0] = False
                    holes[~seen[cc]] = 255
        self.gaps = holes
        if cv2.countNonZero(holes) > 200 and self.turn80 > 0.28 and len(self.bank) > 1:
            # Only fill newly exposed cells from actual pixels of compatible, recent views.
            for k in (1, 2):
                if k >= len(self.bank) or heading[k] < 0.93:
                    continue
                if k not in maps:
                    maps[k] = warpmat(k)
                if not holes.any():
                    break
                rgb, vis = warp(k)
                use = (vis == 255) & (holes != 0)
                if not use.any():
                    continue
                cv2.copyTo(rgb, use.astype("uint8"), combined)
                holes[use] = 0
        if holes.any():
            small = cv2.resize(combined, (72, 128), interpolation=3)
            fill = cv2.inpaint(
                cv2.cvtColor(small, cv2.COLOR_RGB2GRAY),
                cv2.resize(
                    cv2.dilate(holes, np.ones((5, 5), "uint8")),
                    (72, 128),
                    interpolation=0,
                ),
                3,
                cv2.INPAINT_NS,
            )
            # Blend the boundary into unobserved regions.
            border = cv2.cvtColor(cv2.resize(fill, (288, 512)), cv2.COLOR_GRAY2RGB)
            soft = cv2.GaussianBlur(holes, (13, 13), 3)
            weight = np.maximum(soft, holes).astype("f") / 255
            combined = cv2.blendLinear(combined, border, 1 - weight, weight)
        if yaw:
            shifted = []
            for iv, x, y, X, Y, L in layers:
                center = np.float32([0, self.lift, 1])
                rel = rot(-np.deg2rad(yaw))
                back = iv * self.goal
                M = (
                    self.K
                    @ self.pitch.T
                    @ (
                        rel @ self.pitch
                        + np.outer(center - rel @ center, [0, 0, back / (1 + back)])
                    )
                    @ self.Ki
                )
                M = M @ np.float32([[1, 0, x], [0, 1, y], [0, 0, 1]])
                shifted.append(
                    (iv, 0, 0, 288, 512, cv2.warpPerspective(L, M, (288, 512)))
                )
            layers = shifted
        self.visible = layers
        return combined, pick, holes.mean() / 255


import tensorrt as trt
import sys, ctypes as ct


def report(*args):
    print(*args, file=sys.stderr, flush=True)


cuda = ct.CDLL("libcudart.so.12")


def check(code):
    if code:
        raise RuntimeError(code)


log = trt.Logger(trt.Logger.ERROR)
rt = trt.Runtime(log)
stream = ct.c_void_p()
check(cuda.cudaStreamCreateWithFlags(ct.byref(stream), 1))


def tensor(im):
    mono = im[:, :, 0].astype("f") * (1.0 / 255)
    return np.stack([mono, mono, mono])


prior = np.broadcast_to(
    np.clip((np.arange(128, dtype="f")[:, None] - 63.5) / 34, -1, 1), (128, 288)
)


def seam80(w, mapper, x):
    top, road = mapper.seam
    w = w.reshape(128, 288)
    w = cv2.GaussianBlur(w, (5, 5), 1.1)
    mix = cv2.blendLinear(top, road, 1 - w, w)
    y = x.copy()
    q = fade * ((top.max(2) > 0) & (road.max(2) > 0) & (mapper.gaps[180:308] < 128))
    q *= 1 - cv2.resize(mapper.reject80[45:77], (288, 128)) * 0.95
    y[180:308] = cv2.blendLinear(x[180:308], mix, 1 - q, q)
    return y


fade = np.broadcast_to(
    np.clip((64 - abs(np.arange(128, dtype="f")[:, None] - 64)) / 18, 0, 1), (128, 288)
)


class Follow:
    def reset(self):
        self.tracks = []
        self.mapper = None

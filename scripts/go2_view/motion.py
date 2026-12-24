import ctypes as ct

depthwarp = ct.CDLL("/unified/project.so").depthwarp
depthwarp.argtypes = [ct.c_void_p] * 6
depthwarp.restype = None
"""Causal visual correction relative to shared stereo depth. No ROS publishers."""
import numpy as np, cv2
from shared import Shared, rays


def mat(m):
    p = m.pose.pose.position
    q = m.pose.pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    t = np.eye(4, dtype="f")
    t[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    t[:3, 3] = [p.x, p.y, p.z]
    return t


def img(m):
    return cv2.resize(
        np.ndarray((640, 544), "u1", buffer=m.data, strides=(m.step, 1))[:, 92:452],
        (288, 512),
        interpolation=1,
    )


def delta(ref, cur, z, valid, K, prior, short=False):
    # Skip a redundant PnP solve only when appearance and both motion priors agree.
    if np.trace(prior[:3, :3]) > 2.99994 and np.linalg.norm(prior[:3, 3]) < 0.014:
        diff = cv2.absdiff(
            cv2.resize(ref, (72, 128), interpolation=3),
            cv2.resize(cur, (72, 128), interpolation=3),
        )
        if (
            cv2.mean(diff)[0] < 2.4
            and cv2.countNonZero(cv2.threshold(diff, 14, 255, 0)[1]) < 50
        ):
            return np.eye(4, dtype="f"), 1
    # Solve a small current-to-reference camera offset using only observed depths.
    pts = cv2.goodFeaturesToTrack(
        cv2.resize(ref, (144, 256), interpolation=3),
        120 if short else 74,
        0.012,
        5,
        mask=cv2.resize(valid.astype("uint8"), (144, 256), interpolation=0),
    )
    if pts is None or len(pts) < 14:
        return prior, 0
    pts = pts * 2 + 0.5
    u, v = pts[:, 0].astype("i").T
    d = z[v // 4, u // 4]
    xyz = (
        np.column_stack((pts[:, 0], np.ones(len(pts))))
        @ np.linalg.inv(K).T
        * d[:, None]
    ).astype("f")
    R = prior[:3, :3]
    Q = (xyz - prior[:3, 3]) @ R @ K.T
    seed = np.float32(Q[:, :2] / np.maximum(0.1, Q[:, 2:])).reshape(-1, 1, 2)
    q, st, e = cv2.calcOpticalFlowPyrLK(
        ref,
        cur,
        pts,
        seed,
        winSize=(17, 17),
        maxLevel=3 if short else 2,
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    good = (
        (st[:, 0] > 0)
        & (e[:, 0] < 24)
        & (q[:, 0, 0] >= 0)
        & (q[:, 0, 0] < 288)
        & (q[:, 0, 1] >= 0)
        & (q[:, 0, 1] < 512)
        & (d < 14)
    )
    if good.sum() < 10:
        return prior, 0
    obj = xyz[good]
    uv = q[good, 0].copy()
    ok, r, tr, ids = cv2.solvePnPRansac(
        obj,
        uv,
        K,
        None,
        iterationsCount=32,
        reprojectionError=3.2,
        confidence=0.98,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or len(ids) < max(8, 0.25 * len(obj)):
        return prior, 0
    idx = ids.ravel()
    r, tr = cv2.solvePnPRefineLM(obj[idx], uv[idx], K, None, r, tr)
    D = np.eye(4, dtype="f")
    D[:3, :3] = cv2.Rodrigues(r)[0].T
    D[:3, 3] = -D[:3, :3] @ tr[:, 0]
    if np.linalg.norm(tr) > 0.98 or np.linalg.norm(r) > 0.85:
        return prior, 0
    return D, len(ids)


def bounded(A, B):
    D = np.linalg.inv(A) @ B
    if not np.isfinite(D).all() or np.trace(D[:3, :3]) < 2.2:
        return np.eye(4, dtype="f")
    D[:3, 3] *= min(1.0, 0.65 / (np.linalg.norm(D[:3, 3]) + 1e-6))
    return D


def warp(ray, K, z, valid, D):
    inv = np.zeros((128, 72), "f")
    args = [np.ascontiguousarray(x, "f") for x in (ray, z, D, K)]
    valid = np.ascontiguousarray(valid, "uint8")
    r, z, d, k = args
    assert (
        r.size == 27648
        and z.size == valid.size == 9216
        and d.size == 16
        and k.size == 9
    )
    depthwarp(*(a.ctypes.data for a in [r, z, valid, d, k, inv]))
    seen = inv > 0
    ext = cv2.dilate(inv, np.ones((3, 3), "uint8"))
    smooth = cv2.medianBlur(np.where(seen, inv, ext), 3)
    return 1 / np.maximum(0.05, np.where(smooth > 0, smooth, 0.10)), seen


class Causal(Shared):
    def reset(self):
        super().reset()
        self.anchor = None
        self.recent = None
        self.__dict__.pop("velocity79", None)

    def predict(
        self, key, m, ds, dep, pose, old, K, fused, gyros, prev_stamp, fused_stamp
    ):
        def inertial(delta, s):
            ends = sorted([(t, w) for t, w in gyros if s < t <= key])
            if not ends or ends[0][0] - s > 130000000 or key - ends[-1][0] > 125000000:
                return delta
            ts = np.array([s] + [t for t, _ in ends], dtype=np.int64)
            dt = np.diff(ts) * 1e-9
            dt[-1] += (key - ts[-1]) * 1e-9
            rate = np.array([w for _, w in ends])
            if len(rate) > 4:
                split = len(rate) // 2
                r = (
                    cv2.Rodrigues(np.float32(dt[:split] @ rate[:split]))[0]
                    @ cv2.Rodrigues(np.float32(dt[split:] @ rate[split:]))[0]
                )
            else:
                r = cv2.Rodrigues(np.float32(dt @ rate))[0]
            if np.isfinite(r).all():
                delta[:3, :3] = r
            return delta

        if self.anchor != ds:
            self.raw = self.unpack(dep, pose, K)
            if self.raw is None:
                return None
            self.anchor = ds
            self.old = img(old)
            self.ray = rays(self.raw[2])
        A, z, k, valid = self.raw
        g = img(m)
        F = mat(fused)
        if not np.isfinite(F).all():
            return None
        # Late odometry supplies only a gravity anchor. Propagate rotation with
        # the actual gyro samples and estimate translation from consecutive images.
        late = key - fused_stamp > 230000000
        if late:
            F = F @ inertial(np.eye(4, dtype="f"), fused_stamp)
            A = F
        prior = inertial(bounded(A, F), ds)
        D, n = (
            (np.eye(4, dtype="f"), 0)
            if ds == key
            else delta(self.old, g, z, valid, k, prior)
            if np.trace(prior[:3, :3]) > 2.957
            else (prior, 0)
        )
        depth, mask = warp(self.ray, k, z, valid, D)
        T = A @ D
        if self.recent is not None:
            last, priorF, prev, dep0, v0 = self.recent
            imu = inertial(
                np.eye(4, dtype="f") if late else bounded(priorF, F), prev_stamp
            )
            imu[:3, 3] *= min(1, 0.22 / (np.linalg.norm(imu[:3, 3]) + 1e-6))
            step, count = delta(last, g, dep0, v0, k, imu, True)
            if np.trace(imu[:3, :3].T @ step[:3, :3]) < 2.98:
                step = imu
                count = 0
            angle = np.linalg.norm(cv2.Rodrigues(imu[:3, :3])[0])
            if count and angle > 0.055:
                # Bound short-window drift in weakly textured turns.
                err = cv2.Rodrigues(imu[:3, :3].T @ step[:3, :3])[0]
                correction = min(
                    0.50, count / 60.0, 0.014 / (np.linalg.norm(err) + 1e-6)
                )
                step[:3, :3] = imu[:3, :3] @ cv2.Rodrigues(err * correction)[0]
            if not count:
                step = imu.copy()
                if hasattr(self, "velocity79"):
                    step[:3, 3] = (0.42 if angle > 0.09 else 0.8) * (
                        step[:3, :3].T @ self.velocity79
                    ) + (0.35 if angle > 0.09 else 0.2) * imu[:3, 3]
            self.velocity79 = step[:3, 3].copy()
            local = prev @ step
            T = local
            if count and n:
                # Preserve local smoothness and limit long-term divergence from navigation.
                diff = cv2.Rodrigues(local[:3, :3].T @ (A @ D)[:3, :3])[0]
                T[:3, :3] = (
                    local[:3, :3]
                    @ cv2.Rodrigues(
                        diff * min(0.035, 0.002 / (np.linalg.norm(diff) + 1e-5))
                    )[0]
                )
            prevz, pv = warp(self.ray, k, dep0, v0, step)
            agree = pv & mask & (abs(prevz - depth) < 0.10 * depth)
            depth[agree] += np.float32(0.12 if angle > 0.07 else 0.30) * (
                prevz[agree] - depth[agree]
            )
            depth[pv & ~mask] = prevz[pv & ~mask]
        self.recent = g, F, T, depth, mask
        self.gravity79 = -F[2, :3].copy()
        self.support79 = n
        return T, depth, k, mask

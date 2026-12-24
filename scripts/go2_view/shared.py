import cv2, numpy as np
from local51 import Renderer, detect
from localmap import remember
from edge import Edge


def rays(k):
    y, x = np.mgrid[1.5:512:4, 1.5:288:4].astype("f")
    return np.stack([x, y, np.ones_like(x)], 2) @ np.linalg.inv(k).T


class Stereo(Renderer):
    def __init__(self, k):
        super().__init__(True)
        self.K = k
        self.Ki = np.linalg.inv(k)
        self.pp = k[:2, 2]
        self.f = k[0, 0]
        self.rays = rays(k)
        self.ray = np.stack([self.x, self.y, np.ones_like(self.x)], 2) @ self.Ki.T

    def update(self, bgr, mask, raw):
        T, z, _, valid = raw
        self.ok = (
            self.last is not None
            and np.linalg.norm(self.world[:3, 3] - T[:3, 3]) < 0.8
            and np.trace(self.world[:3, :3].T @ T[:3, :3]) > 2.5
        )
        self.world = T
        self.t += 1
        self.last = (
            cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
            cv2.resize(z, (288, 512), interpolation=0),
            None,
        )
        self.prev_mask = mask


class Shared(Edge):
    def __init__(self):
        from net import Unified

        self.net = Unified()
        self.temporal = True
        self.reset()

    def unpack(self, d, o, K):
        assert (
            isinstance(d, np.ndarray)
            or d.encoding == "32FC1"
            and (d.height, d.width) == (640, 544)
        )
        p = o.pose.pose.position
        q = o.pose.pose.orientation
        x, y, z, w = q.x, q.y, q.z, q.w
        T = np.eye(4, dtype="f")
        T[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        T[:3, 3] = [p.x, p.y, p.z]
        k = K.copy()
        k[0, 2] -= 92
        k[:2, 2] += 0.5
        k[:2] *= 0.8
        k[:2, 2] -= 0.5
        raw = (
            d
            if isinstance(d, np.ndarray)
            else np.ndarray((640, 544), np.float32, buffer=d.data, strides=(d.step, 4))[
                :, 92:452
            ]
        )
        ok = (raw > 0.18) & (raw < 22)
        if (
            not np.isfinite(T).all()
            or ok.mean() < 0.08
            or abs(np.linalg.det(T[:3, :3]) - 1) > 0.01
        ):
            return None

        def pool(a):
            return cv2.resize(a, (72, 128), interpolation=3)

        mass = pool(np.float32(ok))
        inv = pool(np.divide(1, raw, out=np.zeros_like(raw), where=ok)) / np.maximum(
            0.001, mass
        )
        valid = mass > 0.55
        inv = cv2.medianBlur(inv, 3)
        valid &= inv > 0
        z = 1 / np.maximum(0.05, np.where(valid, inv, 0.1))
        return T, z, k, valid

    def ingest(self, bgr):
        im = cv2.resize(bgr, (288, 512))
        T, z, k, valid = self.shared
        if self.mapper is None:
            self.gray = True
            self.mapper = Stereo(k)
        m = self.mapper
        # Predict occlusion from last tracks before the single neural pass.
        bg, self.layers, _, mask = detect(im, [], list(self.tracks), True, True)
        m.external = True
        m.grav = self.gravity79
        m.ingest(im, bg, mask, self.shared)
        self.im80 = im

        def provisional(x):
            self.fields80 = np.ascontiguousarray(x.transpose(2, 0, 1))
            return np.dstack((x, np.zeros((*x.shape[:2], 2), "f")))

        remember(m, provisional)

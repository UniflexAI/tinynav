import ctypes as ct

native = ct.CDLL("/unified/project.so").project
native.argtypes = [ct.c_int, ct.c_float] + [ct.c_void_p] * 5
native.restype = None
import numpy as np, cv2
from collections import deque

H, W = 128, 72


def initmap(m):
    m.history = deque(maxlen=24)
    m.ids = np.arange(H * W)
    m.fovy = np.broadcast_to(np.linspace(-1, 1, H, dtype="f")[:, None], (H, W))
    m.fovx = np.broadcast_to(np.linspace(-1, 1, W, dtype="f")[None, :], (H, W))


def remember(m, encode=None):
    if not hasattr(m, "history"):
        initmap(m)
    if not m.ok:
        m.history.clear()
    T, rgb, mask, _ = m.bank[0]
    rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA) > 246
    z = cv2.resize(m.last[1], (W, H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f") / 255
    contrast = np.minimum(abs(gray - cv2.blur(gray, (3, 3))) * 5, 1)
    shape = np.minimum(abs(z - cv2.blur(z, (3, 3))) / np.maximum(z, 0.1) * 6, 1)
    point = np.dstack(
        [rgb.astype("f") / 255, contrast, shape, np.minimum(1, 1 / np.maximum(z, 0.1))]
    )
    if encode is not None:
        point = encode(point)
    p = (m.rays * z[:, :, None]) @ T[:3, :3].T + T[:3, 3]
    keep = valid & (z > 0.16) & (z < 27)
    m.history.appendleft(
        (np.ascontiguousarray(p[keep], "f"), np.ascontiguousarray(point[keep], "f"))
    )


def projectmap(m, yaw):
    ang = np.deg2rad(yaw)
    c, s = np.cos(ang), np.sin(ang)
    basis = m.basis @ np.float32([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    origin = (m.loc - m.dist * (basis[:, 2] + m.lift * basis[:, 1])).astype("f")
    R = np.ascontiguousarray(basis @ m.pitch, dtype="f")
    planes = []
    for ages in [(0, 2), (6, 9), (14, 20)]:
        feat = np.zeros((H * W, m.history[0][1].shape[-1] + 2), "f")
        for age in reversed(ages):
            if age >= len(m.history):
                continue
            xyz, emb = m.history[age]
            assert emb.shape == (len(xyz), 8) and xyz.shape[1] == 3
            arrays = (xyz, emb, origin, R, feat)
            assert all(a.flags.c_contiguous and a.dtype == np.float32 for a in arrays)
            native(len(xyz), m.f * 0.25, *(a.ctypes.data for a in arrays))
        planes.append(feat.reshape(H, W, -1))
    return planes


def planes(m, yaw, bg):
    a = cv2.resize(bg, (W, H), interpolation=3).astype("f") / 255
    gap = cv2.resize(m.gaps, (W, H), interpolation=3).astype("f") / 255
    return np.dstack([a, gap, m.fovy, abs(m.fovx), *m.layers75]).astype("f")

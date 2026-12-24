import cv2, numpy as np


# Precompute the same rounded figure as the offline preview, in premultiplied BGR.
def _sprite(t):
    unit = 112
    Y, X = np.mgrid[:136, :96].astype("f")
    Y = (Y - 9) / unit
    X = (X - 48) / unit
    patch = np.zeros((136, 96, 3), "f")
    depth = np.full_like(Y, -2)
    color = np.zeros_like(patch)

    def tube(p, q, r1, r2, base):
        v = np.subtract(q, p)
        u = np.clip(
            ((X - p[0]) * v[0] + (Y - p[1]) * v[1]) / (v[:2] @ v[:2] + 1e-7), 0, 1
        )
        radius = r1 * (1 - u) + r2 * u
        dx = (X - p[0] - u * v[0]) / radius
        dy = (Y - p[1] - u * v[1]) / radius
        d = 1 - dx * dx - dy * dy
        dz = np.sqrt(np.maximum(d, 0))
        z = p[2] + u * v[2] + radius * dz
        use = (d > 0) & (z > depth)
        light = np.clip(
            0.57 + 0.41 * (-0.58 * dx - 0.64 * dy + 0.51 * dz) + 0.07 * (dz < 0.45),
            0.35,
            1.15,
        )
        color[use] = np.float32(base) * light[use, None] + np.float32([20, 17, 18])
        depth[use] = z[use]

    amber = [250, 139, 24]
    dark = [48, 68, 87]
    pace = 0.92 * np.sin(t * 9)
    for s in [-1, 1]:
        d = s * pace
        hip = (s * 0.05, 0.505, 0)
        knee = (s * 0.062, 0.72 - 0.025 * d, 0.079 * d)
        foot = (s * (0.07 + 0.016 * d), 0.93 - 0.028 * d, 0.11 * d)
        tube(hip, knee, 0.061, 0.046, dark)
        tube(knee, foot, 0.047, 0.033, dark)
        tube(
            (foot[0], foot[1] + 0.02, foot[2]),
            (foot[0] + s * 0.025, foot[1] + 0.023, foot[2]),
            0.035,
            0.033,
            [25, 40, 53],
        )
        shoulder = (s * 0.105, 0.245, 0)
        elbow = (s * 0.14, 0.375, -d * 0.058)
        wrist = (s * 0.135, 0.49 - 0.025 * d, -d * 0.13 + 0.02)
        tube(shoulder, elbow, 0.046, 0.039, amber)
        tube(elbow, wrist, 0.041, 0.032, amber)
        tube(wrist, (wrist[0], wrist[1] + 0.035, wrist[2]), 0.031, 0.028, dark)
    tube((0, 0.27, 0), (0, 0.467, 0), 0.118, 0.105, amber)
    tube((0, 0.213, 0.068), (0, 0.219, 0.068), 0.067, 0.06, [235, 119, 23])
    tube((0, 0.09, 0.015), (0, 0.12, 0.015), 0.083, 0.079, [54, 65, 76])
    tube((-0.037, 0.108, 0.082), (0.037, 0.108, 0.082), 0.027, 0.027, [34, 45, 53])
    mask = (depth > -1).astype("f")
    rim = cv2.dilate(mask, np.ones((5, 5), "uint8")) - mask
    shadow = np.exp(-((Y - 0.987) ** 2 / 0.0018 + X**2 / 0.036))
    rim = cv2.GaussianBlur(rim, (3, 3), 0.55) * 0.9
    patch[:] = np.where(
        mask[:, :, None] > 0, color, rim[:, :, None] * np.float32([255, 222, 145])
    )
    alpha = np.maximum(mask, rim)
    alpha += 0.38 * shadow * (1 - alpha)
    return np.uint8(np.clip(np.dstack((patch[:, :, ::-1], alpha * 255)), 0, 255))


SPRITES = [_sprite(i * np.pi / 54) for i in range(12)]


def draw(image, cx, bottom, height, phase):
    # Clip at the viewport, without changing body proportions.
    scale = height / 112
    w, h = max(1, round(96 * scale)), max(1, round(136 * scale))
    x, y = round(cx - 48 * scale), round(bottom - 120 * scale)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(image.shape[1], x + w), min(image.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    fg = cv2.resize(
        SPRITES[phase % 12],
        (w, h),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )[y0 - y : y1 - y, x0 - x : x1 - x]
    roi = image[y0:y1, x0:x1]
    roi[:] = np.minimum(
        255, roi * (1 - fg[:, :, 3:].astype("f") / 255) + fg[:, :, :3]
    ).astype(np.uint8)

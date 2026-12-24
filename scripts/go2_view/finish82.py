"""Display only: shade V8.1 projected surfaces without changing map or inference."""

import cv2
import numpy as np

W, H = 288, 512
y, x = np.mgrid[:H, :W].astype("f")
z = 255 / np.maximum(20, y - 166)
u = (x - 144) * z / 241
side = np.abs((x - 144) / 144)
near = np.clip((y - 193) / 135, 0, 1)


def line(v, radius):
    return np.maximum(0, 1 - abs(v - np.rint(v)) / radius)


grid = np.maximum(line(u * 2, 0.008 * z + 0.009), line(z * 2, 0.017 * z * z + 0.006))
grid *= np.clip((y - 215) / 65, 0, 1)
fog = np.uint8(51 + 17 * grid + 13 * (1 - side) - 8 * near)
falloff = np.uint8(10 * side**2 + 7 * near + 3 * grid)
fade = np.clip(0.35 + 0.6 * near + 0.2 * side, 0, 1)
# Cool shadows transition to neutral highlights, in BGR order.
levels = np.arange(256, dtype="f")
tone = np.uint8(
    np.clip(
        np.stack([levels * 0.94 + 12, levels * 0.99 + 4, levels * 1.04 - 5], 1), 0, 255
    )
).reshape(256, 1, 3)
contrast = np.uint8(np.clip((levels - 95) * 1.27 + 100, 0, 255))


def compose(model):
    m = model.mapper
    # m.gaps is the mask BEFORE inpainting, including compatible history.
    gap = cv2.resize(m.gaps, (72, 128), interpolation=cv2.INTER_AREA).astype("f") / 255
    # Thin disconnected slivers in the lower blind zone are not reliable texture.
    measured = cv2.morphologyEx(
        np.uint8(gap < 0.45), cv2.MORPH_OPEN, np.ones((3, 3), "uint8")
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(measured)
    tiny = stats[:, cv2.CC_STAT_AREA] < 180
    tiny[0] = False
    gap[64:][tiny[labels[64:]]] = 1
    missing = cv2.blur(cv2.blur(gap, (9, 9)), (7, 7))
    confidence = np.clip(
        1 - cv2.dilate(gap, np.ones((3, 3), "uint8")) - m.reject80, 0, 1
    )
    # Ground material follows observed light but suppresses specular ripples.
    base = cv2.cvtColor(model.clean, cv2.COLOR_RGB2GRAY)
    raw = cv2.cvtColor(model.bg, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(base, (72, 128), interpolation=cv2.INTER_AREA)
    low = cv2.GaussianBlur(small, (7, 7), 1.6)
    ground = cv2.subtract(
        cv2.resize(cv2.convertScaleAbs(low, alpha=0.64, beta=57), (W, H)), falloff
    )
    floor = cv2.resize(cv2.blur(model.ground82, (5, 5)), (W, H)) * near
    floor = np.clip(floor * 0.78 + near * cv2.resize(missing, (W, H)) * 0.46, 0, 0.93)
    # Transfer only bounded high frequencies where the measured patch agrees.
    delta = cv2.subtract(raw, cv2.GaussianBlur(raw, (7, 7), 1.35), dtype=cv2.CV_32F)
    np.clip(delta, -16, 16, out=delta)
    strength = cv2.resize(confidence, (W, H)) * (0.84 - 0.26 * floor)
    strength *= np.clip(1.25 - cv2.absdiff(raw, base).astype("f") / 48, 0, 1)
    lit = cv2.blendLinear(cv2.LUT(base, contrast), ground, 1 - floor, floor)
    lit = cv2.add(lit, delta * strength, dtype=cv2.CV_8U)
    mist = cv2.resize(missing, (W, H)) * fade
    surface = cv2.blendLinear(lit, fog, 1 - mist, mist)
    bgr = cv2.applyColorMap(surface, tone)
    # Use tracked instance alpha directly, never infer people from color.
    for _, x0, y0, x1, y1, layer in sorted(m.visible, key=lambda obj: obj[0]):
        x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
        a, b, c, d = max(0, x0 - 4), max(0, y0 - 4), min(W, x1 + 4), min(H, y1 + 4)
        alpha = np.zeros((d - b, c - a), np.uint8)
        alpha[y0 - b : y1 - b, x0 - a : x1 - a] = layer[:, :, 3]
        if cv2.countNonZero(alpha) < 6:
            continue
        halo = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        roi = bgr[b:d, a:c]
        person = cv2.cvtColor(base[b:d, a:c], cv2.COLOR_GRAY2BGR)
        fill = cv2.addWeighted(
            person, 0.54, np.full_like(person, (37, 162, 252)), 0.46, 0
        )
        edge = (
            cv2.GaussianBlur(cv2.subtract(halo, alpha), (3, 3), 0.6).astype("f") / 255
        )
        mask = alpha.astype("f") / 255
        shaded = cv2.blendLinear(roi, fill, 1 - mask, mask)
        roi[:] = cv2.blendLinear(
            shaded, np.full_like(roi, (61, 192, 255)), 1 - edge, edge
        )
    return bgr

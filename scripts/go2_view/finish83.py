"""Half-stylized display pass. Geometry here never feeds the planning grid."""

import cv2
import numpy as np
from avatar83 import draw

W, H = 288, 512


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


def byte(a):
    return np.uint8(np.clip(a, 0, 255))


def up(a):
    return cv2.resize(a, (W, H))


# Cool slate in shade, cream highlights. Keep low amplitude camera texture.
levels = np.arange(256, dtype="f")
key = np.clip((levels - 20) / 156, 0, 1)
key -= 0.022 * np.sin(key * 25.13)
col = np.float32
wall = mix(col([74, 53, 34]), col([193, 185, 154]), ease((key + 0.07) / 0.57))
wall = mix(wall, col([216, 243, 251]), ease((key - 0.34) / 0.61))
palette = byte(mix(wall, col([245, 253, 255]), ease((levels - 159) / 66))).reshape(
    256, 1, 3
)
Y, X = np.mgrid[1.5:512:4, 1.5:288:4].astype("f")
center = ease(1 - abs(X - 144) / 160)
sun = np.exp(-(((X - 127 + (Y - 252) * 0.28) / 113) ** 2) - ((Y - 268) / 126) ** 2)
sand = (
    col([144, 157, 166])
    + sun[:, :, None] * col([39, 49, 53])
    + center[:, :, None] * col([14, 13, 14])
)
fog = mix(
    col([158, 141, 114]),
    col([210, 208, 194]),
    center * 0.36 + 0.52 * ease((460 - Y) / 290),
)
mist = up(byte(fog))
mist[5::13, 5::13] += 24
cols = np.arange(72, dtype="f")
size = (72, 128)


def boundary(m, prob, low):
    # Prior from the ground head. Snap only to nearby horizontal evidence.
    p = cv2.GaussianBlur(prob, (7, 7), 1.35)
    on = (p > 0.235) & (Y > 198)
    prior = np.where(on.any(0), on.argmax(0) * 4 + 1.5, 364).astype("f")
    prior = cv2.blur(prior[None, :], (7, 1))[0]
    grad = np.abs(cv2.Sobel(low, cv2.CV_32F, 0, 1))
    support = grad * np.maximum(0, 1 - abs(Y - prior) / 29)
    ix = support.argmax(0)
    trust = np.clip((support.max(0) - 16) / 90, 0, 0.72)
    row = prior + trust * (ix * 4 + 1.5 - prior)
    row = cv2.blur(row.astype("f")[None, :], (5, 1))[0]
    # Reproject last frame's wall contacts with the SLAM transform. Discard
    # occluded, offscreen and inconsistent samples rather than dragging edges.
    R = m.basis @ m.pitch
    origin = m.loc - m.dist * (m.basis[:, 2] + m.lift * m.basis[:, 1])
    previous = getattr(m, "contacts83", None)
    if previous is not None and m.ok and m.turn80 < 0.24:
        q = (previous - origin) @ R
        uv = q[:, :2] / np.maximum(0.1, q[:, 2:]) * m.f + m.pp
        uv[:, 1] -= 0.16 * m.f
        take = (q[:, 2] > 0.25) & (uv[:, 0] >= 0) & (uv[:, 0] < W)
        pts = uv[take]
        if len(pts) > 10 and np.all(np.diff(pts[:, 0]) > 0):
            old = np.interp(X[0], pts[:, 0], pts[:, 1], left=-300, right=-300)
            row += 0.58 * np.maximum(0, 1 - abs(old - row) / 24) * (old - row)
    knots = cv2.approxPolyDP(np.float32(np.column_stack((X[0], row))), 5, False)[:, 0]
    row = np.interp(X[0], knots[:, 0], knots[:, 1]).astype("f")
    rays = (
        np.column_stack(
            ((X[0] - m.pp[0]) / m.f, (row - m.pp[1]) / m.f + 0.16, np.ones_like(row))
        )
        @ R.T
    )
    inv = m.view_inv[
        np.clip(np.rint((row - 1.5) / 4).astype(int), 0, 127), np.arange(72)
    ]
    m.contacts83 = origin + rays * (m.dist / np.maximum(0.1, inv[:, None]))
    return row, origin, R


def compose(model, stamp):
    m = model.mapper
    base = cv2.cvtColor(model.clean, cv2.COLOR_RGB2GRAY)
    people = []
    if m.visible:
        mask = np.zeros_like(base)
        for inv, x, y, r, b, layer in sorted(m.visible, key=lambda item: item[0]):
            alpha = layer[:, :, 3]
            dx, dy, w, h = cv2.boundingRect(cv2.compare(alpha, 80, cv2.CMP_GT))
            if h < 12 or h < 1.05 * w or cv2.countNonZero(alpha) < 40:
                continue
            u = x + dx
            v = y + dy
            # Locate the leg support under the lower body, not the arms.
            foot = alpha[dy + int(h * 0.78) : dy + h, dx : dx + w]
            mom = cv2.moments(foot)
            shift = (
                0
                if not mom["m00"]
                else np.clip(mom["m10"] / mom["m00"] - w * 0.5, -0.12 * w, 0.12 * w)
            )
            people.append((u + w * 0.5 + shift, v + h, h))
            mask[y:b, x:r] = cv2.max(mask[y:b, x:r], alpha)
        if people:
            tiny = cv2.resize(base, size, interpolation=3)
            holes = cv2.dilate(
                cv2.resize(mask, size, interpolation=3), np.ones((3, 3), "uint8")
            )
            cv2.copyTo(
                up(cv2.inpaint(tiny, holes, 2, cv2.INPAINT_NS)),
                cv2.dilate(mask, np.ones((5, 5), "uint8")),
                base,
            )
    low = cv2.resize(base, size, interpolation=3)
    row, origin, R = boundary(m, model.ground82, low)
    for cx, bottom, h in people:
        xc = int(np.clip(cx / 4, 0, 71))
        if bottom < 506 and abs(row[xc] - bottom) < max(32, h * 0.55):
            row -= np.clip(row[xc] - bottom + 4, 0, min(24, 0.32 * h)) * np.exp(
                -(((X[0] - cx) / 49) ** 2)
            )
    dy = Y - row
    # Light falloff and world-fixed tile coordinates for the ground plane.
    down = m.vertical
    rays = m.rays @ R.T + 0.16 * R[:, 1]
    distance = (0.48 + (m.loc - origin) @ down) / np.maximum(0.13, rays @ down)
    world = origin[:2] + rays[:, :, :2] * distance[:, :, None]
    uv = world / 0.75
    seam = np.min(abs(uv - np.rint(uv)), axis=2)
    tile = np.maximum(0, 1 - seam / (0.014 + 0.004 * distance**2)) * ease(
        (Y - 230) / 86
    )
    light = cv2.GaussianBlur(low, (9, 9), 2.2).astype("f")
    shade = np.clip((light - 82) * 0.36, -22, 28) + np.clip(
        (low - light) * 0.22, -16, 20
    )
    shade -= tile * 16 + 38 * np.exp(-abs(dy) / 11)
    ground = byte(sand + shade[:, :, None])
    smooth = cv2.GaussianBlur(base, (5, 5), 1.1)
    tone = cv2.addWeighted(base, 0.56, smooth, 0.44, 0)
    detail = cv2.subtract(cv2.blur(tone, (7, 7)), tone)
    ink = cv2.subtract(tone, cv2.convertScaleAbs(detail, alpha=0.92))
    facade = cv2.applyColorMap(ink, palette)
    weight = up(ease(0.5 + dy / 13))
    image = cv2.blendLinear(facade, up(ground), 1 - weight, weight)
    # Only mark a skirting line where there is evidence for a wall.
    strength = np.clip(cv2.absdiff(low, cv2.blur(low, (5, 5))).astype("f") / 14, 0, 1)
    rim = up((0.09 + 0.35 * strength) * np.exp(-(((dy + 3) / 3.5) ** 2)))
    image = cv2.blendLinear(image, np.full_like(image, (60, 54, 41)), 1 - rim, rim)
    gap = cv2.resize(m.gaps, size, interpolation=3)
    gap = cv2.morphologyEx(gap, cv2.MORPH_CLOSE, np.ones((9, 9), "uint8"))
    fogmix = up(
        ease((cv2.GaussianBlur(gap, (25, 25), 5).astype("f") / 255 - 0.05) / 0.9)
    )
    image = cv2.blendLinear(image, mist, 1 - fogmix, fogmix)
    for cx, bottom, h in people:
        anchor = row[int(np.clip(cx / 4, 0, 71))]
        offset = anchor + 4 - bottom
        if bottom < 505 and abs(offset) < max(28, h * 0.5):
            bottom += np.clip(offset, -0.08 * h, 0.25 * h)
        draw(image, cx, bottom, h, round(stamp * 1e-9 * 16))
    return image

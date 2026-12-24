import numpy as np, cv2


def fuse(prev, loc, axes, res, z, views, spread):
    # Transfer only matched heights. Cells with discontinuities keep their own evidence.
    delta = np.full(z.shape, np.nan, "f")
    if prev is None:
        return delta
    y, x = np.where((views >= 2) & (spread < 0.11))
    p = np.stack([(x - 47.5) * res, (y - 19.5) * res, z[y, x]], 1)
    q = (p @ axes.T + loc - prev["origin"]) @ prev["axes"]
    u, v = np.floor(q[:, :2] / res + [48, 20]).astype(int).T
    ok = (u >= 0) & (v >= 0) & (u < 96) & (v < 96)
    u, v, y, x = u[ok], v[ok], y[ok], x[ok]
    diff = prev["height"][v, u] - q[ok, 2]
    use = (prev["views"][v, u] >= 2) & np.isfinite(diff) & (prev["spread"][v, u] < 0.11)
    delta[y[use], x[use]] = diff[use]
    good = use & (abs(diff) < 0.085)
    speed = 0.68 * np.maximum(0, 1 - (diff[good] / 0.085) ** 2)
    z[y[good], x[good]] += speed * diff[good]
    return delta


def terrain(state, views, z, lo, hi, slope, residual, jump, delta, ground, valid):
    # Independent observation-quality and geometric vetoes, not a motion command.
    support = (views >= 2) & np.isfinite(z)
    rough = hi - lo
    risk = np.zeros_like(state)
    rise = np.isfinite(jump)
    slopes = (
        valid
        & (slope > 0.16)
        & (slope < 0.43)
        & (residual < 0.029)
        & (rough < 0.12)
        & (ground > 0.48)
        & (z < -0.1)
    )
    state[slopes & ((state == 0) | (state == 1))] = 3
    hazard = support & (
        (state == 2)
        | (state == 4)
        | (state == 5)
        | (rough > 0.16)
        | rise
        | (valid & (slope > 0.45))
    )
    near = cv2.dilate(hazard.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    ok = (
        (state == 1)
        & valid
        & (ground > 0.58)
        & (z < -0.12)
        & (z > -0.75)
        & (slope < 0.20)
        & (residual < 0.034)
        & (rough < 0.115)
    )
    stable = (views >= 3) & (abs(delta) < 0.065)
    risk[support & ((state == 3) | near | ((state == 1) & (~ok | ~stable)))] = 2
    risk[ok & stable & ~near] = 1
    risk[hazard] = 3
    return risk

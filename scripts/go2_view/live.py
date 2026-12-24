import numpy as np, cv2
from local51 import Follow, tensor, prior, detect, decode80, seam80
from localmap import planes


class Online(Follow):
    def render(self, angle=0):
        m = self.mapper
        x = m.render(0, self.layers)[0]
        top, road = m.seam
        u = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY).astype("f") / 255
        v = cv2.cvtColor(road, cv2.COLOR_RGB2GRAY).astype("f") / 255
        state = planes(m, 0, x)
        boxes, proto, encoded, w, read, paint = self.net.run(
            tensor(self.im80),
            self.fields80,
            np.stack([u, v, prior, abs(u - v)]),
            np.ascontiguousarray(state.transpose(2, 0, 1)),
        )
        self.paint80 = paint[0].transpose(1, 2, 0)
        bg, self.layers, self.tracks, mask = detect(
            self.im80, decode80(boxes, proto), self.tracks, True
        )
        m.visible = self.layers
        # Commit the current instance mask and encoded features for the next step.
        T, _, _, score = m.bank[0]
        m.bank[0] = (T, cv2.cvtColor(bg, cv2.COLOR_BGR2RGB), 255 - mask, score)
        z = self.shared[1]
        keep = (
            self.shared[3]
            & (z > 0.16)
            & (z < 22)
            & (cv2.resize(mask, (72, 128), interpolation=3) < 8)
        )
        xyz = (m.rays[keep] * z[keep, None]) @ T[:3, :3].T + T[:3, 3]
        m.history[0] = (
            np.ascontiguousarray(xyz, "f"),
            np.ascontiguousarray(encoded[0].transpose(1, 2, 0)[keep], "f"),
        )
        bg = x if m.same_view else seam80(w, m, x)
        if self.layers:
            missing = cv2.remap(mask, m.source80, None, 0)
            if cv2.countNonZero(missing):
                # Current detection can invalidate a newly uncovered background patch.
                tiny = cv2.resize(bg, (72, 128), interpolation=3)
                cover = cv2.resize(missing, (72, 128), interpolation=0)
                patch = cv2.resize(
                    cv2.inpaint(tiny, cover, 2, cv2.INPAINT_NS), (288, 512)
                )
                cv2.copyTo(patch, missing, bg)
        corr = read[0].transpose(1, 2, 0)
        # Keep learned geometry at coherent edges. Attenuate sample-density noise in flat areas.
        lum = cv2.cvtColor(state[:, :, :3], cv2.COLOR_RGB2GRAY)
        lp = cv2.GaussianBlur(corr, (7, 7), 1.55)
        edge = cv2.GaussianBlur(cv2.absdiff(lum, cv2.blur(lum, (3, 3))), (5, 5), 1.0)
        gain = np.minimum(0.76, 0.14 + edge * 5.0)
        correction = lp + gain[:, :, None] * (corr - lp)
        # Fill disocclusions only from historical cells with measured support.
        holes = state[:, :, 3]
        mass = np.zeros_like(holes)
        total = np.zeros_like(corr)
        for start, bias in [(6, 0.85), (16, 1.0), (26, 0.65)]:
            values = state[:, :, start : start + 3]
            mask = state[:, :, start + 9]
            w = mask * bias
            total += w[:, :, None] * values
            mass += w
        denom = cv2.GaussianBlur(mass, (7, 7), 1.0)
        fill = cv2.GaussianBlur(total, (7, 7), 1.0) / (0.001 + denom[:, :, None])
        estimate = state[:, :, :3] + correction
        diff = fill - estimate
        valid = np.minimum(denom * 1.1, 1.0) / (
            1 + (abs(cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)) / 0.21) ** 2
        )
        reliable = (1 - m.reject80) * np.float32(1 - 0.85 * m.turn80)
        correction += diff * (holes * valid * 0.49 * reliable)[:, :, None]
        correction *= 1 - 0.6 * m.reject80[:, :, None]
        # Preserve fine contrast in measured pixels without sharpening gap boundaries.
        tone = cv2.cvtColor(bg, cv2.COLOR_RGB2GRAY)
        texture = cv2.subtract(
            tone, cv2.GaussianBlur(tone, (5, 5), 1.05), dtype=cv2.CV_32F
        )
        texture = np.clip(texture, -13, 13) * 0.095
        texture[m.gaps > 0] = 0
        delta = cv2.resize(correction, (288, 512)) + cv2.merge([texture / 255] * 3)
        rgb = cv2.addWeighted(bg, 1.0, delta, 255.0, 0.0, dtype=cv2.CV_8U)
        # Specular floor and newly exposed areas often have warped dot patterns.
        # Smooth low-contrast noise in the lower plane while retaining strong edges.
        plane = rgb[292:]
        lum = cv2.cvtColor(plane, cv2.COLOR_RGB2GRAY)
        mid = cv2.medianBlur(lum, 5)
        residual = cv2.absdiff(lum, mid)
        noise = cv2.blur(residual, (9, 9))
        coarse = cv2.resize(mid, (72, 55), interpolation=3).astype("f")
        grad = cv2.magnitude(cv2.Sobel(coarse, -1, 1, 0), cv2.Sobel(coarse, -1, 0, 1))
        flat = np.clip((95 - grad) / 75, 0, 1)
        weight = cv2.resize(flat, (288, 220)) * np.clip(noise.astype("f") * 0.38, 0, 1)
        weight *= np.clip(np.arange(220, dtype="f")[:, None] / 45, 0, 1)
        smooth = cv2.GaussianBlur(mid, (7, 7), 1.55)
        plane[:] = cv2.blendLinear(
            plane, cv2.cvtColor(smooth, cv2.COLOR_GRAY2RGB), 1 - weight, weight
        )
        self.bg = rgb
        self.state = state
        return rgb

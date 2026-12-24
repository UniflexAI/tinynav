"""CPU-only V8.3 rendering and per-client blend tests."""

import unittest
from types import SimpleNamespace
import numpy as np
import cv2

from finish83 import compose
from server import clock, display, jpg


class StyleTest(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[1.5:512:4, 1.5:288:4].astype("f")
        mapper = SimpleNamespace(
            turn80=0.0,
            ok=True,
            dist=0.85,
            lift=0.486,
            basis=np.eye(3, dtype="f"),
            pitch=np.eye(3, dtype="f"),
            loc=np.zeros(3, "f"),
            vertical=np.float32([0, 1, 0]),
            pp=np.float32([144, 256]),
            f=243.0,
            view_inv=np.full_like(x, 0.6),
            rays=np.stack(((x - 144) / 243, (y - 256) / 243, np.ones_like(x)), axis=2),
            visible=[],
            gaps=np.zeros((512, 288), np.uint8),
        )
        self.model = SimpleNamespace(
            mapper=mapper,
            ground82=np.float32(y > 290),
            clean=np.full((512, 288, 3), 90, np.uint8),
        )

    def test_ground_stability(self):
        m = self.model
        a = compose(m, 0)
        for j in range(3):
            b = compose(m, j)
        self.assertLess(cv2.absdiff(a, b).mean(), 1)
        self.assertTrue(np.isfinite(m.mapper.contacts83).all())
        self.assertTrue((m.clean == 90).all())

    def test_clipped_people(self):
        m = self.model
        before = compose(m, 0)
        crop = np.full((72, 28, 4), 255, np.uint8)
        m.mapper.visible = [(0.5, 0, 0, 28, 72, crop), (0.8, 260, 440, 288, 512, crop)]
        after = compose(m, 1)
        self.assertGreater(cv2.norm(before[:80], after[:80], cv2.NORM_INF), 40)
        self.assertGreater(cv2.norm(before[-80:], after[-80:], cv2.NORM_INF), 40)

    def test_independent_strength(self):
        base = self.model.clean
        art = compose(self.model, 0)
        data = dict(ts=clock(), ms=0, images=(base, base, base, base, art))
        for weight in (80, 100, 0):
            expected = cv2.addWeighted(base, 1 - weight / 100, art, weight / 100, 0)
            self.assertEqual(display(data, "/frame83", weight)["shaded"], jpg(expected))
        self.assertEqual(display(data, "/frame82", 80)["shaded"], jpg(base))
        self.assertIn("images", data)


if __name__ == "__main__":
    unittest.main()

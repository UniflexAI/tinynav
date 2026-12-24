"""CPU-only checks for the display pass. No ROS, TensorRT or robot required."""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from finish82 import compose


class DisplayTest(unittest.TestCase):
    def setUp(self):
        rgb = np.full((512, 288, 3), 100, np.uint8)
        self.m = SimpleNamespace(
            clean=rgb.copy(),
            bg=rgb.copy(),
            ground82=np.zeros((128, 72), "f"),
            mapper=SimpleNamespace(
                gaps=np.zeros((512, 288), np.uint8),
                reject80=np.zeros((128, 72), "f"),
                visible=[],
            ),
        )

    def test_person_alpha_is_local_and_non_destructive(self):
        before = compose(self.m)
        mask = np.zeros((30, 16, 4), np.uint8)
        mask[2:28, 2:14, 3] = 255
        self.m.mapper.visible = [(1, 0, 0, 16, 30, mask)]
        after = compose(self.m)
        self.assertGreater(int(after[10, 5, 2]) - int(after[10, 5, 0]), 65)
        np.testing.assert_array_equal(before[34:], after[34:])
        self.assertTrue((self.m.clean == 100).all())
        self.m.mapper.visible = []
        np.testing.assert_array_equal(before, compose(self.m))

    def test_reject_unseen_detail(self):
        flat = compose(self.m)
        self.m.bg[:, ::2] = 120
        detailed = compose(self.m)
        self.assertGreater(cv2.norm(detailed, flat, cv2.NORM_INF), 3)
        self.m.mapper.gaps[:] = 255
        unknown = compose(self.m)
        self.m.bg[:] = 100
        np.testing.assert_array_equal(unknown, compose(self.m))
        self.assertLess(unknown[400:].mean(), flat[400:].mean())


if __name__ == "__main__":
    unittest.main()

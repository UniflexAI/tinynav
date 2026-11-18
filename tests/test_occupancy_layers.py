"""occupancy_layers: what one depth frame says about points already on the grid, and the
detector's masks."""
from __future__ import annotations

import unittest

import numpy as np

from tinynav.core import occupancy_layers as ol

#: 64 x 48 pixels, 60 px focal length: ~56 deg wide, ~44 deg tall.
_F, _W, _H = 60.0, 64, 48
_K = np.array([[_F, 0.0, _W / 2], [0.0, _F, _H / 2], [0.0, 0.0, 1.0]])


def _camera_facing_world_x(height=0.5):
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T[:3, 3] = [0.0, 0.0, height]
    return T


class ClassifyVisibilityTest(unittest.TestCase):
    def setUp(self):
        self.T = _camera_facing_world_x()
        self.depth = np.full((_H, _W), 3.0, np.float32)    # a wall 3 m ahead

    def classify(self, *points):
        return list(ol.classify_visibility(np.array(points), self.depth, self.T,
                                           _F, _F, _W / 2, _H / 2))

    def test_on_the_wall_is_hit(self):
        self.assertEqual(self.classify([3.0, 0.0, 0.5]), [ol.HIT])

    def test_before_the_wall_is_seen_through(self):
        self.assertEqual(self.classify([1.5, 0.0, 0.5]), [ol.THROUGH])

    def test_behind_the_wall_is_occluded(self):
        self.assertEqual(self.classify([4.0, 0.0, 0.5]), [ol.OCCLUDED])

    def test_no_reading_is_invalid_not_free(self):
        self.depth[:] = np.nan
        self.assertEqual(self.classify([1.5, 0.0, 0.5]), [ol.INVALID])

    def test_beside_and_behind_are_out(self):
        self.assertEqual(self.classify([0.0, 1.0, 0.5], [-1.0, 0.0, 0.5]), [ol.OUT, ol.OUT])

    def test_the_floor_just_ahead_is_blind(self):
        # 0.3 m ahead and 0.5 m down is ~59 deg below the axis: off the image's rows.
        self.assertEqual(self.classify([0.3, 0.0, 0.0]), [ol.BLIND])


class DetectionMasksTest(unittest.TestCase):
    def setUp(self):
        self.m = ol.DetectionMasks(['person'], ['bicycle'])
        self.mask = np.zeros((20, 30), np.uint8)
        self.mask[5:10, 5:10] = 1
        self.mask[12:15, 20:25] = 2

    def test_a_looped_bag_s_masks_are_taken(self):
        """Time going back: the end of the bag's masks have the largest stamps, and pruning the
        smallest would drop every new one as it paired."""
        dm = ol.DetectionMasks(['person'], [])
        m = np.zeros((4, 4), np.uint8)
        m[1, 1] = 1
        for k in range(20):
            s = 100_000_000_000 + k * 66_000_000
            dm.add_mask(s, m)
            dm.add_classes(s, {1: 'person'})
        s = 1_000_000_000
        dm.add_mask(s, m)
        dm.add_classes(s, {1: 'person'})
        self.assertTrue(dm.has_mask(s))
        self.assertIsNotNone(dm.instances_at(s, (4, 4)))

    def test_a_mask_counts_once_its_classes_arrive(self):
        self.m.add_mask(1000, self.mask)
        self.assertIsNone(self.m.groups_at(1000, self.mask.shape))
        self.m.add_classes(1000, {1: 'person', 2: 'bicycle'})
        g = self.m.groups_at(1000, self.mask.shape)
        self.assertEqual(g[7, 7], ol.MOVER)
        self.assertEqual(g[13, 22], ol.PARKABLE)
        self.assertEqual(g[7, 4], ol.MOVER)               # grown by MASK_GROW_PX
        self.assertEqual(g[0, 0], 0)

    def test_other_classes_are_not_labelled(self):
        self.m.add_classes(1000, {1: 'chair', 2: 'person'})
        self.m.add_mask(1000, self.mask)
        g = self.m.groups_at(1000, self.mask.shape)
        self.assertEqual(g[7, 7], 0)
        self.assertEqual(g[13, 22], ol.MOVER)

    def test_only_a_mask_near_the_depth_frame_is_used(self):
        self.m.add_classes(1000, {1: 'person'})
        self.m.add_mask(1000, self.mask)
        self.assertIsNotNone(self.m.groups_at(1000 + ol.MASK_MATCH_NS, self.mask.shape))
        self.assertIsNone(self.m.groups_at(1000 + ol.MASK_MATCH_NS + 1, self.mask.shape))
        self.assertIsNone(self.m.groups_at(1000, (10, 10)))

    def test_instances_at_pairs_scores(self):
        self.m.add_mask(1000, self.mask)
        self.m.add_classes(1000, {1: 'person', 2: 'bicycle'}, {1: 0.8, 2: 0.4})
        mask, classes, scores = self.m.instances_at(1000 + 30_000_000, self.mask.shape)
        self.assertIs(mask, self.mask)
        self.assertEqual((classes, scores), ({1: 'person', 2: 'bicycle'}, {1: 0.8, 2: 0.4}))
        self.assertIsNone(self.m.instances_at(1000 + ol.MASK_MATCH_NS + 1, self.mask.shape))

    def test_an_instance_under_its_class_min_score_is_static(self):
        m = ol.DetectionMasks(['person', 'robot dog'], [], min_scores={'robot dog': 0.5})
        m.add_mask(1000, self.mask)
        m.add_classes(1000, {1: 'robot dog', 2: 'robot dog'}, {1: 0.6, 2: 0.4})
        g = m.groups_at(1000, self.mask.shape)
        self.assertEqual((g[7, 7], g[13, 22]), (ol.MOVER, 0))

    def test_a_mask_of_another_size_is_said(self):
        """A detector at another resolution than depth gives no mask on any frame: say which sizes."""
        self.m.add_mask(1000, self.mask)
        self.m.add_classes(1000, {1: 'person'})
        self.assertIsNone(self.m.instances_at(1000, (5, 5)))
        self.assertEqual(self.m.shape_mismatch, (self.mask.shape, (5, 5)))
        self.assertIsNone(self.m.groups_at(1000, (5, 5)))
        self.assertIsNotNone(self.m.instances_at(1000, self.mask.shape))


if __name__ == '__main__':
    unittest.main()

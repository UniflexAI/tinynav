"""mover_node's frame: the detector's tracked instances on a depth frame, filtered, as movers."""
import unittest

import numpy as np
import rclpy

from tinynav.core import mover_node as mn
from tinynav.core.mover_classes import spec

K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 30.0], [0.0, 0.0, 1.0]])
T = np.eye(4)
T[:3, :3] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]     # looking along +x


def scene():
    depth = np.full((60, 80), 5.0, np.float32)
    inst = np.zeros((60, 80), np.uint8)
    inst[10:50, 30:50] = 3
    depth[10:50, 30:50] = 2.0
    return depth, inst


def low_dog_scene():
    """A 0.4 m quadruped 2.5 m ahead of a camera 0.5 m up, a wall 5 m ahead behind it."""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from test_mover_lift import K as K2, T as T2, render_box
    inst, i, depth, _, _ = render_box((2.5, 0.0), (0.7, 0.3, 0.4), np.pi / 2)
    return inst, i, np.where(np.isfinite(depth), depth, 5.0).astype(np.float32), K2, T2


class MoverNodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.n = mn.MoverNode()

    def tearDown(self):
        self.n.destroy_node()

    def test_a_looped_bag_s_inputs_are_taken(self):
        """Time going back: the end of the bag's depth frames and poses do not crowd out the start's."""
        from types import SimpleNamespace as ns
        def msg(t_s):
            return ns(header=ns(stamp=ns(sec=int(t_s), nanosec=int(round(t_s % 1 * 1e9)))))
        for k in range(40):
            self.n._on_depth(msg(100.0 + k / 15))
            self.n._on_pose(msg(100.0 + k / 15))
        self.n._on_depth(msg(1.0))
        self.n._on_pose(msg(1.0))
        self.assertEqual(list(self.n._pending), [1_000_000_000])
        self.assertEqual(list(self.n._poses), [1_000_000_000])

    def test_a_person_in_view_becomes_a_confirmed_mover(self):
        depth, inst = scene()
        for k in range(4):
            f = self.n.frame(depth, T, K, 0.1 * k, (inst, {3: 'person'}, {3: 0.9}))
        (m,) = [m for m in f.movers if m.confirmed]
        self.assertEqual((m.id, m.cls), (3, 'person'))
        self.assertAlmostEqual(m.x, 2.0 + spec('person').size[1] / 2, places=1)
        self.assertAlmostEqual(f.stamp, 0.3)
        self.assertEqual(set(f.timing), {'lift_ms', 'filter_ms', 'total_ms'})

    def test_a_frame_without_a_mask_only_coasts(self):
        depth, inst = scene()
        for k in range(4):
            self.n.frame(depth, T, K, 0.1 * k, (inst, {3: 'person'}, {3: 0.9}))
        f = self.n.frame(depth, T, K, 0.4, None)
        self.assertEqual([m.id for m in f.movers if m.confirmed], [3])

    def test_a_robot_under_its_min_score_is_not_a_mover(self):
        depth, inst = scene()
        for k in range(4):
            f = self.n.frame(depth, T, K, 0.1 * k, (inst, {3: 'robot dog'}, {3: 0.4}))
        self.assertEqual(f.movers, [])

    def test_a_mover_under_the_camera_hit_but_undetected_stays(self):
        # The camera sees over a quadruped: past it at its own height is the wall, at the dog
        # itself the reading hits. Missed by the detector, it is still there.
        inst, i, depth, K2, T2 = low_dog_scene()
        for k in range(4):
            self.n.frame(depth, T2, K2, 0.1 * k, (inst, {i: 'robot dog'}, {i: 0.8}))
        for k in range(4, 9):
            f = self.n.frame(depth, T2, K2, 0.1 * k, (inst, {}, {}))
        self.assertEqual([m.id for m in f.movers if m.confirmed], [i])

    def test_aliases_publish_the_canonical_class(self):
        depth, inst = scene()
        f = self.n.frame(depth, T, K, 0.0, (inst, {3: 'robot dog'}, {3: 0.8}))
        self.assertEqual(f.movers[0].cls, 'quadruped')


if __name__ == '__main__':
    unittest.main()

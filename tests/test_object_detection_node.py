"""The detector's outputs from the tracker's: the label image and the rows, and where class names come from."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tinynav.core import object_detection_node as odn
from tinynav.core.byte_track import TrackOutput
from tinynav.core.models_trt import YoloSegTRT


class LabelOutputsTest(unittest.TestCase):
    def test_label_image_carries_every_output_track(self):
        out = TrackOutput(np.array([[0, 0, 4, 4], [2, 2, 6, 6]], float), np.array([7, 200]), np.array([0.3, 0.9]),
                          np.array([0, 1]), np.array([0, 1]))
        m = np.zeros((2, 8, 8), bool)
        m[0, 0:4, 0:4] = True
        m[1, 2:6, 2:6] = True
        label, rows = odn.label_outputs(out, m, ['person', 'quadruped'])
        self.assertEqual(label[0, 0], 7)
        self.assertEqual(label[3, 3], 200)                       # the higher score wins the overlap
        self.assertEqual(label[7, 7], 0)
        self.assertEqual([(r[0], r[1]) for r in rows], [(200, 'quadruped'), (7, 'person')])

    def test_nothing_tracked_is_an_empty_label(self):
        out = TrackOutput(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros(0, int), np.zeros(0, int))
        label, rows = odn.label_outputs(out, np.zeros((0, 8, 8), bool), ['person'], shape=(8, 8))
        self.assertFalse(label.any())
        self.assertEqual(rows, [])


class PoseNearTest(unittest.TestCase):
    def test_the_nearest_pose_within_the_tolerance(self):
        poses = {1_000_000_000: 'a', 1_050_000_000: 'b'}
        self.assertEqual(odn.pose_near(poses, 1_040_000_000), 'b')
        self.assertEqual(odn.pose_near(poses, 1_000_000_000), 'a')
        self.assertIsNone(odn.pose_near(poses, 1_200_000_000))
        self.assertIsNone(odn.pose_near({}, 1_000_000_000))


class NamesPathTest(unittest.TestCase):
    def test_names_file_beside_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / 'yoloe26n_seg_movers_dynamic_x86_64.plan'
            with self.assertRaises(FileNotFoundError):
                YoloSegTRT.names_path(engine)
            (Path(d) / 'yoloe26n_seg_movers_dynamic.names.json').write_text('[]')
            self.assertEqual(YoloSegTRT.names_path(engine), Path(d) / 'yoloe26n_seg_movers_dynamic.names.json')



def _yaw(th):
    """An optical-frame camera-to-world rotation turned by `th` about its own y (the robot's yaw)."""
    return np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])


class CameraTurnTest(unittest.TestCase):
    K = np.array([[300.0, 0.0, 272.0], [0.0, 300.0, 320.0], [0.0, 0.0, 1.0]])

    def test_a_frame_without_its_pose_hands_the_turn_on(self):
        """VIO poses come for every other image: the frame between them gets no turn, and the next
        one gets the whole turn since the last pose, not none."""
        ct = odn.CameraTurn()
        ct.add_pose(0, _yaw(0.0))
        ct.add_pose(200_000_000, _yaw(0.2))
        self.assertIsNone(ct.turn(0, self.K))                              # no frame before it
        self.assertIsNone(ct.turn(100_000_000, self.K))                   # no pose within POSE_MATCH_NS
        np.testing.assert_allclose(ct.turn(200_000_000, self.K),
                                   odn.rotation_homography(self.K, _yaw(0.0), _yaw(0.2)), atol=1e-9)

    def test_time_going_back_starts_over(self):
        """A bag played --loop: its start's poses are taken, and no turn is made across the rewind."""
        ct = odn.CameraTurn()
        for k in range(odn.POSES_KEPT + 5):
            ct.add_pose(100_000_000_000 + k * 66_000_000, _yaw(0.01 * k))
            ct.turn(100_000_000_000 + k * 66_000_000, self.K)
        ct.add_pose(0, _yaw(1.0))
        self.assertIsNone(ct.turn(0, self.K))                             # the last loop's pose is not its prev
        ct.add_pose(66_000_000, _yaw(1.1))
        np.testing.assert_allclose(ct.turn(66_000_000, self.K),
                                   odn.rotation_homography(self.K, _yaw(1.0), _yaw(1.1)), atol=1e-9)


if __name__ == '__main__':
    unittest.main()

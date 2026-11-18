"""ByteTrack on the detector's own rows: ids, the low-score second match, the class vote, id reuse."""
import unittest

import numpy as np

from tinynav.core import byte_track as bt


def box(x, y, s=0.9, c=0):
    return [x, y, x + 40, y + 80, s, c]


class ByteTrackTest(unittest.TestCase):
    def test_every_high_detection_gets_an_id_on_its_first_frame(self):
        out = bt.ByteTracker().update(0.0, np.array([box(10, 10), box(200, 10)]))
        self.assertEqual(sorted(out.ids), [1, 2])
        self.assertEqual(sorted(out.det_idx), [0, 1])

    def test_ids_follow_moving_boxes(self):
        tr = bt.ByteTracker()
        for k in range(10):
            out = tr.update(k / 15, np.array([box(10 + 3 * k, 10), box(200 - 3 * k, 10)]))
        self.assertEqual(dict(zip(out.det_idx, out.ids)), {0: 1, 1: 2})

    def test_a_new_track_after_the_first_frame_is_output_at_once(self):
        tr = bt.ByteTracker()
        tr.update(0.0, np.array([box(10, 10)]))
        out = tr.update(1 / 15, np.array([box(10, 10), box(300, 10)]))
        self.assertEqual(sorted(out.ids), [1, 2])

    def test_a_low_score_detection_keeps_a_track_alive(self):
        tr = bt.ByteTracker()
        for k in range(5):
            tr.update(k / 15, np.array([box(10, 10)]))
        out = tr.update(5 / 15, np.array([box(11, 10, s=0.15)]))
        self.assertEqual(list(out.ids), [1])

    def test_a_low_score_detection_alone_starts_nothing(self):
        self.assertEqual(len(bt.ByteTracker().update(0.0, np.array([box(10, 10, s=0.15)])).ids), 0)

    def test_a_dropped_frame_does_not_break_the_match(self):
        tr = bt.ByteTracker()
        for k in range(8):
            tr.update(k / 15, np.array([box(10 + 6 * k, 10)]))
        out = tr.update(11 / 15, np.array([box(10 + 6 * 11, 10)]))   # 3 frames dropped
        self.assertEqual(list(out.ids), [1])

    def test_the_class_is_a_score_weighted_vote(self):
        tr = bt.ByteTracker()
        for k in range(6):
            tr.update(k / 15, np.array([box(10, 10, s=0.9, c=0)]))
        out = tr.update(6 / 15, np.array([box(10, 10, s=0.5, c=3)]))
        self.assertEqual(list(out.classes), [0])

    def test_score_is_the_tracks_mean_for_its_class(self):
        tr = bt.ByteTracker()
        for s in (0.6, 0.4, 0.3):
            out = tr.update(0.0 if s == 0.6 else (1 / 15 if s == 0.4 else 2 / 15), np.array([box(10, 10, s=s)]))
        self.assertAlmostEqual(float(out.scores[0]), (0.6 + 0.4 + 0.3) / 3, places=6)

    def test_a_released_id_waits_out_the_cooldown(self):
        tr = bt.ByteTracker()
        tr.update(0.0, np.array([box(10, 10)]))
        tr.update(1 / 15, np.array([box(10, 10)]))
        t = 1 / 15 + bt.BUFFER_S + 0.1
        tr.update(t, np.zeros((0, 6)))                                   # id 1 released at t
        self.assertEqual(list(tr.update(t + 0.1, np.array([box(300, 10)])).ids), [2])
        later = tr.update(t + bt.ID_COOLDOWN_S + 0.2, np.array([box(300, 10), box(500, 10)]))
        self.assertIn(1, later.ids)

    def test_a_turn_keeps_the_id_when_the_tracker_is_told_how_the_image_moved(self):
        # The robot turns: a still person's box jumps 60 px a frame, past any IoU with its prediction.
        shift = np.array([[1.0, 0.0, -60.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        plain, comp = bt.ByteTracker(), bt.ByteTracker()
        for k in range(6):
            d = np.array([box(400 - 60 * k, 10)])
            a = plain.update(k / 15, d)
            b = comp.update(k / 15, d, H=None if k == 0 else shift)
        self.assertNotEqual(list(a.ids), [1])
        self.assertEqual(list(b.ids), [1])

    def test_rotation_homography_moves_a_far_point_by_the_turn(self):
        K = np.array([[300.0, 0.0, 272.0], [0.0, 300.0, 320.0], [0.0, 0.0, 1.0]])
        th = 0.1
        Ry = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
        R_prev = np.eye(3)
        p = bt.rotation_homography(K, R_prev, R_prev @ Ry) @ np.array([272.0, 320.0, 1.0])
        np.testing.assert_allclose(p[:2] / p[2], [272.0 - 300.0 * np.tan(th), 320.0], atol=1e-6)
        np.testing.assert_allclose(bt.rotation_homography(K, R_prev, R_prev), np.eye(3), atol=1e-12)

    def test_no_homography_is_no_compensation(self):
        tr1, tr2 = bt.ByteTracker(), bt.ByteTracker()
        for k in range(6):
            d = np.array([box(10 + 3 * k, 10)])
            tr1.update(k / 15, d)
            tr2.update(k / 15, d, H=None)
        np.testing.assert_allclose([t.mean for t in tr1.tracks], [t.mean for t in tr2.tracks])

    def test_boxes_are_the_detections_own(self):
        """The box the mask was cut to, not the Kalman box: a consumer crops the mask with it."""
        tr = bt.ByteTracker()
        for k in range(5):
            tr.update(k / 15, np.array([box(10 + 3 * k, 10)]))
        d = np.array([box(40, 12)])                                   # off the track's prediction
        out = tr.update(5 / 15, d)
        np.testing.assert_array_equal(out.boxes, d[:, :4])

    def test_time_going_back_starts_over(self):
        """A bag played --loop: the end's tracks and id cooldowns do not hold for a whole bag."""
        tr = bt.ByteTracker()
        for k in range(5):
            tr.update(100 + k / 15, np.array([box(10, 10), box(200, 10)]))
        out = tr.update(0.0, np.array([box(400, 10)]))
        self.assertEqual(list(out.ids), [1])
        self.assertEqual(len(tr.tracks), 1)

    def test_a_medium_score_detection_keeps_its_track(self):
        """A 0.3 detection fails the score-fused first match where a 0.2 one would pass the
        second by IoU alone: it gets that second chance too, rather than a new id."""
        tr = bt.ByteTracker()
        for k in range(6):
            tr.update(k / 15, np.array([box(100, 10)]))
        out = tr.update(6 / 15, np.array([box(112, 10, s=0.3)]))   # IoU 0.54 with the track
        self.assertEqual(list(out.ids), [1])

    def test_a_lost_track_stops_growing(self):
        """Someone walking away shrinks frame by frame; occluded, their box keeps the size it
        had (the reference zeroes a lost track's height rate) and they are matched again."""
        tr = bt.ByteTracker()
        for k in range(8):
            d = [[100, 10 + 2 * k, 140, 90 - 2 * k, 0.9, 0]]          # 4 px shorter a frame, centre still
            tr.update(k / 15, np.array(d))
        last = d
        for k in range(8, 23):                                          # one second unseen
            tr.update(k / 15, np.zeros((0, 6)))
        self.assertEqual(list(tr.update(23 / 15, np.array(last)).ids), [1])

    def test_an_empty_box_is_not_tracked(self):
        """A zero-area row can never match (IoU 0): tracked, it would take a fresh id every frame."""
        out = bt.ByteTracker().update(0.0, np.array([[50, 10, 50, 90, 0.9, 0], box(200, 10)]))
        self.assertEqual(list(out.det_idx), [1])

    def test_a_lost_track_on_a_tracked_one_is_dropped(self):
        """Two tracks on one object: the lost one, which would later take the object's box and swap
        ids, goes; the one matched this frame stays."""
        tr = bt.ByteTracker()
        for k in range(5):
            tr.update(k / 15, np.array([box(10, 10), box(300, 10)]))
        tr.update(5 / 15, np.array([box(300, 10)]))                    # id 1 is lost
        lost = next(t for t in tr.tracks if t.id == 1)
        lost.mean[:4] = next(t for t in tr.tracks if t.id == 2).mean[:4]   # drifted onto id 2
        lost.mean[0] += 2.0                                              # IoU 0.9: id 2 takes the box
        lost.mean[4:] = 0.0
        tr.update(6 / 15, np.array([box(300, 10)]))
        self.assertEqual([t.id for t in tr.tracks], [2])

    def test_ids_stay_within_one_byte(self):
        tr = bt.ByteTracker()
        out = tr.update(0.0, np.array([box(5 * i, 5 * (i % 3)) for i in range(300)]))
        self.assertLessEqual(out.ids.max(), bt.MAX_ID)
        self.assertEqual(len(set(out.ids)), len(out.ids))
        self.assertEqual(len(out.ids), bt.MAX_ID)


if __name__ == '__main__':
    unittest.main()

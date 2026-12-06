"""The class table: canonical classes, their prompt aliases, groups and size priors."""
import unittest

from tinynav.core import mover_classes as mc
from tinynav.core.occupancy_layers import MOVER, PARKABLE


class ClassTableTest(unittest.TestCase):
    def test_a_wheelchair_needs_a_robot_s_score(self):
        """The prompt that also scores office chairs: a weak track of one is static, not a mover."""
        self.assertEqual(mc.group_of('wheelchair', 0.3), 0)
        self.assertNotEqual(mc.group_of('wheelchair', 0.6), 0)

    def test_aliases_fold_onto_canonical_classes(self):
        self.assertEqual(mc.canonical('robot dog'), 'quadruped')
        self.assertEqual(mc.canonical('wheeled robot'), 'robot')
        self.assertEqual(mc.canonical('person'), 'person')
        self.assertEqual(mc.canonical('toaster'), 'toaster')

    def test_groups(self):
        for c in ('person', 'quadruped', 'robot', 'dog', 'cat', 'cyclist', 'wheelchair'):
            self.assertEqual(mc.spec(c).group, MOVER, c)
        for c in ('car', 'bicycle', 'motorcycle', 'scooter'):
            self.assertEqual(mc.spec(c).group, PARKABLE, c)
        self.assertIn('robot dog', mc.mover_class_names())
        self.assertIn('wheeled robot', mc.mover_class_names())
        self.assertIn('car', mc.parkable_class_names())
        self.assertNotIn('car', mc.mover_class_names())

    def test_person_keeps_the_tracker_disc(self):
        self.assertEqual(mc.spec('person').radius, 0.3)
        self.assertFalse(mc.spec('person').fit_obb)
        self.assertEqual(mc.spec('toaster'), mc.spec('person'))
        self.assertEqual(mc.spec('car').size, (4.5, 1.8, 1.5))
        self.assertTrue(mc.spec('quadruped').fit_obb)
        self.assertTrue(mc.spec('robot dog').fit_obb)

    def test_robots_need_a_confident_track_to_move(self):
        self.assertEqual(mc.spec('robot dog').min_score, 0.5)
        self.assertEqual(mc.spec('wheeled robot').min_score, 0.5)
        self.assertEqual(mc.group_of('robot dog', 0.6), MOVER)
        self.assertEqual(mc.group_of('robot dog', 0.4), 0)
        self.assertEqual(mc.group_of('toaster', 0.9), 0)

    def test_a_person_kept_alive_by_low_scores_still_moves(self):
        # A track's score is its mean, low second-stage matches included: 0.30, 0.12 x4, 0.40.
        self.assertEqual(mc.group_of('person', (0.30 + 4 * 0.12 + 0.40) / 6), MOVER)
        self.assertEqual(mc.group_of('dog', 0.12), MOVER)

    def test_parkables_need_a_confident_track_too(self):
        # Open-vocabulary vehicle prompts also score boxes and furniture.
        self.assertEqual(mc.group_of('motorcycle', 0.35), 0)
        self.assertEqual(mc.group_of('car', 0.6), PARKABLE)


if __name__ == '__main__':
    unittest.main()

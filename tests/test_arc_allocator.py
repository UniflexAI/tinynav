"""Run from repository root: python -m unittest discover -s tests -p test_arc_allocator.py"""
import math
import unittest

from tinynav.platforms.arc_allocator import ArcAllocator


class TestYaw(unittest.TestCase):
    def test_g1_lattice(self):
        for k in (-2, -1, 1, 2):
            tracker = ArcAllocator()
            rate = 0.75 * k / 7
            commands = [tracker.step(rate, 0.5, 0.5, 0.3, 0.6, 1 / 12) for _ in range(120)]
            self.assertEqual(set(commands), {0.0, math.copysign(0.3, rate)})
            self.assertEqual(commands[::2], commands[1::2])
            self.assertLess(abs(sum(commands) / 12 - 10 * rate), 0.05)

    def test_direction_change_cancels_hold(self):
        tracker = ArcAllocator()
        self.assertEqual(tracker.step(0.28, 0.5, 0.5, 0.3, 0.6, 0.08), 0.3)
        self.assertEqual(tracker.step(-0.28, 0.5, 0.5, 0.3, 0.6, 0.08), -0.3)

    def test_abort(self):
        for dt in (0, -0.1, 0.21, math.nan):
            tracker = ArcAllocator()
            tracker.step(0.25, 0.5, 0.5, 0.3, 0.6, 0.08)
            self.assertEqual(tracker.step(0.25, 0.5, 0.5, 0.3, 0.6, dt), 0)
            self.assertEqual(vars(tracker), vars(ArcAllocator()))

    def test_jitter(self):
        tracker = ArcAllocator()
        error = previous = 0.0
        for dt in (0.075, 0.09, 0.085, 0.08) * 100:
            rate = 0.75 / 7
            error += (rate - previous) * dt
            previous = tracker.step(rate, 0.5, 0.5, 0.3, 0.6, dt)
            self.assertLess(abs(error), 0.06)

    def test_alternating_ticks_preserve_angle(self):
        nominal = 0.75 * 2 / 7
        # One ULP can change which two-tick plan wins a tie.
        near = math.nextafter(nominal, 0.0)
        for rate in (nominal, -nominal, near, -near):
            for ticks in ((0.04, 0.13), (0.13, 0.04)):
                with self.subTest(rate=rate, ticks=ticks):
                    tracker = ArcAllocator()
                    previous = tracker.step(rate, 0.5, 0.5, 0.3, 0.6, ticks[0])
                    error = 0.0
                    for dt in (ticks * 180)[1:]:
                        error += (rate - previous) * dt
                        previous = tracker.step(rate, 0.5, 0.5, 0.3, 0.6, dt)
                        self.assertAlmostEqual(tracker.error, error)
                        self.assertLess(abs(error), 0.05)

    def test_exit_deadband(self):
        tracker = ArcAllocator()
        outputs = [tracker.step(0.6, i / 20, 1.0, 0.3, 0.6, 1 / 12)
                   for i in range(4, 21)]
        self.assertTrue(all(w in (0.0, 0.3) for w in outputs[:6]))
        self.assertTrue(all(0.3 <= w <= 0.6 for w in outputs[6:]))
        self.assertAlmostEqual(outputs[-1], 0.6, places=3)

    def test_reset_mid_block(self):
        tracker = ArcAllocator()
        tracker.step(0.28, 0.5, 0.5, 0.3, 0.6, 0.08)
        tracker.reset()
        self.assertEqual(tracker.step(0.001, 0.5, 0.5, 0.3, 0.6, 0.08), 0)

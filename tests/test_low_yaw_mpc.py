import math
import unittest

from tinynav.platforms.low_yaw_mpc import LowYawMPC


class LowYawTests(unittest.TestCase):
    def test_g1_lattice_at_nominal_and_uneven_ticks(self):
        # The planner samples 15 rates in [-0.75, 0.75]. G1's minimum is 0.30.
        for index in (-2, -1, 1, 2):
            for jitter in (0.0, 0.15):
                with self.subTest(index=index, jitter=jitter):
                    mpc = LowYawMPC(0.3, 12)
                    rate = index * 0.75 / 7
                    now, plan, last_change = 50.0, 50.0, -math.inf
                    previous = error = 0.0
                    for k in range(144):
                        if now - plan >= 0.1:
                            plan = now
                        output = mpc.step(rate, now, plan)
                        self.assertIn(output, (0.0, math.copysign(0.3, rate)))
                        if output != previous:
                            self.assertGreaterEqual(now - last_change, 0.25 - 1e-9)
                            last_change = now
                        dt = (1 + jitter * math.sin(1.19 * k)) / 12
                        error += (rate - output) * dt
                        self.assertLess(abs(error), 0.065)
                        previous = output
                        now += dt

    def test_same_decisions_with_a_different_clock_origin(self):
        def replay(now, rate):
            mpc = LowYawMPC(0.3, 12)
            outputs = []
            for i in range(144):
                now += 1 / 12
                if i % 6 != 5:
                    plan = now
                outputs.append(mpc.step(rate, now, plan))
            return outputs

        for rate in (0.75 / 7, -1.5 / 7):
            expected = replay(0.0, rate)
            for offset in (100.0, 1e6, 1.8e9):
                self.assertEqual(expected, replay(offset, rate))

    def test_timer_can_just_miss_the_first_dwell(self):
        # A 7 Hz plan stream and +/-15% timer jitter can defer the first
        # command until tick four. Include that initial delay in the error.
        mpc = LowYawMPC(0.3, 12)
        now = error = peak = 0.0
        # Three 83 ms intervals add up to 249 ms, one short of the dwell.
        for dt in [0.083, 0.083, 0.083, 0.095] + [1 / 12] * 140:
            plan = math.floor(7 * now) / 7
            error += (1.5 / 7 - mpc.step(1.5 / 7, now, plan)) * dt
            peak = max(peak, abs(error))
            now += dt
        self.assertLess(peak, 0.08)

    def test_same_path_never_arms(self):
        mpc = LowYawMPC(0.3, 12)
        for i in range(12):
            self.assertEqual(mpc.step(0.21, i / 12, 0.0), 0.0)

        # The first late refresh must not release a second of accumulated turning.
        self.assertEqual(mpc.step(0.21, 1.0, 1.0), 0.0)
        self.assertEqual(mpc.error, 0.0)

    def test_short_sign_flips_never_emit_opposite_pulses(self):
        for length in (1, 2, 3):
            mpc = LowYawMPC(0.3, 12)
            for i in range(120):
                rate = (1.5 / 7) * (-1 if (i // length) % 2 else 1)
                self.assertEqual(mpc.step(rate, i / 12, i / 12), 0.0)

    def armed(self, rate):
        mpc = LowYawMPC(0.3, 12)
        for i in range(3):
            self.assertEqual(mpc.step(rate, 1 + i / 12, 1 + i / 12), 0.0)
        self.assertEqual(mpc.step(rate, 1.25, 1.25), math.copysign(0.3, rate))
        return mpc

    def test_interruptions_override_minimum_hold(self):
        for rate in (0.0, 0.01, -0.2, 0.3, math.nan, math.inf):
            mpc = self.armed(0.21)
            self.assertEqual(mpc.step(rate, 1.33, 1.32), 0.0)
            self.assertEqual(mpc.step(0.21, 1.41, 1.40), 0.0)

    def test_timing_discontinuity_discards_the_old_turn(self):
        for jump in (-0.1, 0.0, 0.5):
            mpc = self.armed(-0.2)
            self.assertEqual(mpc.step(-0.2, 1.25 + jump, 1.25 + jump), 0.0)

    def test_replans_charge_the_previous_held_command(self):
        mpc = self.armed(0.2)
        self.assertEqual(mpc.step(0.1, 1.35, 1.34), 0.3)
        self.assertAlmostEqual(mpc.error * 0.3 * mpc.dwell, 0.2 * 0.25 - 0.1 * 0.10)


if __name__ == '__main__':
    unittest.main()

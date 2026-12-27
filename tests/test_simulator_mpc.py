"""CPU-only tests for the simulator's optional speed controller."""

import math
import unittest

from tinynav.platforms.simulator_mpc import predict_speed


def planner_points(speed, yaw_rate):
    # planning_node advances yaw before position and publishes every tenth pose.
    x = y = theta = 0.0
    result = []
    for step in range(1, 31):
        theta += 0.1 * yaw_rate
        x += 0.1 * speed * math.cos(theta)
        y += 0.1 * speed * math.sin(theta)
        if step % 10 == 0:
            result.append((x, y))
    return result


def position_loss(points, speed, yaw_rate):
    # Independent midpoint integration of the simulated command.
    x = y = loss = 0.0
    for i, (px, py) in enumerate(points):
        for j in range(100):
            theta = yaw_rate * (i + (j + 0.5) / 100)
            x += speed * math.cos(theta) / 100
            y += speed * math.sin(theta) / 100
        loss += (x - px) ** 2 + (y - py) ** 2
    return loss


class SimulatorMPCTest(unittest.TestCase):
    def test_forward_lattice(self):
        before = after = 0.0
        for i in range(1, 7):
            for j in range(-7, 8):
                speed, yaw = i / 6, 0.75 * j / 7
                points = planner_points(speed, yaw)
                v = predict_speed(points, yaw, 1.0, 1.0)
                self.assertTrue(0 <= v <= 1)
                if not yaw:
                    self.assertAlmostEqual(v, speed)
                    continue
                old = points[0][0]
                old_loss = position_loss(points, old, yaw)
                new_loss = position_loss(points, v, yaw)
                self.assertLess(new_loss, old_loss, (speed, yaw))
                before += old_loss
                after += new_loss
        # Across the 84 moving turns, require at least a 50% drop in RMS error.
        self.assertLess(math.sqrt(after / before), 0.5)

    def test_straight_and_short_intervals(self):
        for w in (0.0, 1e-12, -1e-12):
            self.assertAlmostEqual(predict_speed([(0.2, 0)], w, 0.25, 1.0), 0.8)
        self.assertEqual(predict_speed([(2, 0)], 0.5, 1, 0.7), 0.7)

    def test_stop_and_reverse_do_not_follow_later_points(self):
        for x in (0.0, -0.3, -2.0):
            self.assertEqual(predict_speed([(x, 0), (1, 1)], 0.5, 1, 1), max(-1, x))

    def test_invalid_inputs(self):
        for points in ([], [(math.nan, 0)], [(1, 0), (0, math.inf)]):
            self.assertEqual(predict_speed(points, 0, 1, 1), 0)
        self.assertEqual(predict_speed([(1, 0)], math.nan, 1, 1), 0)
        self.assertEqual(predict_speed([(1, 0)], 0, 0, 1), 0)

    def test_later_samples_affect_first_control(self):
        self.assertAlmostEqual(predict_speed([(0.5, 0), (0.5, 0)], 0, 1, 1), 0.3)

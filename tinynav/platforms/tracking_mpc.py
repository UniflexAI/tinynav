"""Short-horizon controller for the planner's forward, constant-turn arcs."""

from math import atan2, cos, sin

import numpy as np
from scipy.spatial.transform import Rotation


def center(pose, offset=None):
    p, q = pose.position, pose.orientation
    xyz = np.array([p.x, p.y, p.z], dtype=float)
    quat = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(xyz).all() or not 0.9 < np.linalg.norm(quat) < 1.1:
        raise ValueError("Invalid pose")
    r = Rotation.from_quat(quat).as_matrix()
    if np.hypot(r[0, 2], r[1, 2]) < 0.5:
        raise ValueError("No planar heading")
    if offset is not None:
        xyz -= r @ offset
    return complex(xyz[0], xyz[1]), atan2(r[1, 2], r[0, 2])


def arc(start, end, fraction):
    """Interpolate the sampled arc, including the planner's first 0.1 s step."""
    p, a = start
    q, b = end
    turn = atan2(sin(b - a), cos(b - a))
    half = turn / 2
    ratio = fraction * np.sinc(fraction * half / np.pi) / np.sinc(half / np.pi)
    return p + (q - p) * ratio * np.exp(1j * half * (fraction - 1)), a + turn * fraction


class Tracker:
    """Replan from fresh odometry every tick and use only the first command."""

    def __init__(self, robot, rate, acceleration, planner_dt, stride):
        self.robot = robot
        self.acceleration = acceleration
        self.planner_dt = planner_dt
        self.stride = stride
        self.dt = 1 / rate
        self.times = np.arange(1, 13) * self.dt
        eye = np.eye(len(self.times))
        self.integral = np.tri(len(self.times)) * self.dt
        self.mid = self.integral - 0.5 * eye * self.dt
        self.heading_cost = 0.055
        self.effort = 0.003
        self.angle_gram = self.integral.T @ self.integral
        self.regularizer = self.effort * eye

    def _speeds(self, previous, nominal, first_dt):
        # Each row is one achievable speed ramp under the timer's limiter and deadband.
        minimum = self.robot.min_linear_vel
        targets = np.r_[0.0, np.linspace(minimum, nominal, 8)]
        current = np.full(len(targets), max(0.0, previous), dtype=float)
        ramps = []
        for k in range(len(self.times)):
            step = self.acceleration * (self.dt if k else first_dt)
            current = current + np.clip(targets - current, -step, step)
            current = np.where(current < minimum, np.minimum(minimum, targets), current)
            ramps.append(current)
        return np.stack(ramps, axis=1)

    def _rates(self, speed, basis, goal, yaw, feed, weight):
        # Linearize the midpoint positions with respect to each future turn rate.
        # All speed candidates share the same reference and integration matrices.
        travel = speed * basis
        error = travel @ self.integral.T - goal
        jac = self.integral @ (1j * travel[:, :, None] * self.mid)
        transpose = jac.conj().transpose(0, 2, 1)
        h = (transpose @ jac).real + weight * self.angle_gram + self.regularizer
        g = (transpose @ error[:, :, None]).real[:, :, 0]
        g += weight * (self.integral.T @ (feed * self.times - yaw))
        correction = np.linalg.solve(h, -g[:, :, None])[:, :, 0]
        limit = self.robot.max_angular_vel
        rates = np.clip(feed + correction, -limit, limit)
        # A large opposite correction on a tight curve can leave too little
        # steering authority to catch up with the reference heading.
        margin = limit - abs(feed)
        rates = np.clip(rates, feed - 1.5 * margin, feed + 1.5 * margin)
        return np.where(abs(rates) < self.robot.min_angular_vel, 0.0, rates)

    def choose(self, here, first, second, elapsed, first_dt, previous, nominal, feed):
        planner_dt, stride = self.planner_dt, self.stride
        position, angle = here
        origin, start_angle = arc(first, second, -1 / stride)
        # The original forward command is a chord projected onto the first heading.
        # Recover the planner's speed for an arc sampled after each steering step.
        duration = planner_dt * stride
        turn = feed * duration / (2 * np.pi)
        cruise = abs(second[0] - first[0]) * np.sinc(turn / stride) / (duration * np.sinc(turn))
        # At 0.75 rad/s the current lattice loses just under 12% to projection.
        nominal = np.clip(cruise, nominal, min(self.robot.max_linear_vel, 1.12 * nominal))
        speed = self._speeds(previous, nominal, first_dt)
        # The planner uses right-end Euler steps. Replaying their position
        # error on every replan would steer even an on-track vehicle.
        half = 0.5 * feed * elapsed
        current = origin + nominal * elapsed * np.sinc(half / np.pi) * np.exp(1j * (start_angle + half))
        offset = (current - position) * np.exp(-1j * angle)
        initial = start_angle + 2 * half - angle
        relative = atan2(sin(initial), cos(initial))
        yaw = relative + self.times * feed
        heading = feed * (self.times - 0.5 * self.dt)
        # Match progress to the attainable ramp before asking yaw to correct a lag.
        basis = np.sinc(0.5 * feed * self.dt / np.pi) * np.exp(1j * heading)
        goal = offset + self.integral @ (speed[-1] * basis) * np.exp(1j * relative)
        # Keep the heading closer to the plan as the available turn margin shrinks.
        weight = self.heading_cost + 0.94 * (feed / self.robot.max_angular_vel)**4
        rates = self._rates(speed, basis, goal, yaw, feed, weight)

        # Re-score the bounded inputs using exact constant-twist steps.
        turn = rates @ self.integral.T
        half = 0.5 * rates * self.dt
        step = speed * np.sinc(half / np.pi) * np.exp(1j * (turn - half))
        error = step @ self.integral.T - goal
        cost = abs(error)**2 + weight * (turn - yaw)**2
        cost += self.effort * (rates - feed)**2 + 0.015 * (speed - nominal)**2
        best = np.argmin(cost.sum(axis=1))
        return float(speed[best, 0]), float(rates[best, 0])

"""Finite-set MPC for the constant commands in PlanningNode's trajectory library."""

import numpy as np
from scipy.spatial.transform import Rotation


class LeKiwiMPC:
    def __init__(self, max_speed, max_yaw):
        self.stamp_ns = None
        # generate_trajectory_library_3d uses 7 speeds x 15 yaw rates.
        speed, yaw = np.meshgrid(np.linspace(0, max_speed, 7), np.linspace(-max_yaw, max_yaw, 15))
        self.speed = np.append(speed, -0.3)  # straight reverse vocabulary
        self.yaw = np.append(yaw, 0.0)

        # The planner turns before translating each 100 ms. Path poses
        # 0, 10, 20, 30 are ten integration steps apart, not one.
        angle = -self.yaw[:, None] * (np.arange(1, 31) * 0.1)
        direction = np.stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)), axis=2)
        self.offsets = (direction * self.speed[:, None, None] * 0.1).cumsum(axis=1)[:, 9::10]
        self.angles = angle[:, 9::10]

    def expired(self, now_ns):
        # Preserve the legacy 4-pose age cutoff independently of pose spacing.
        if self.stamp_ns is not None and not 0 <= now_ns - self.stamp_ns < 250_000_000:
            self.stamp_ns = None
            return True
        return False

    def update(self, path, now_ns):
        if path is None:
            self.stamp_ns = None
            return 0.0, 0.0
        stamp = path.header.stamp
        self.stamp_ns = stamp.sec * 10**9 + stamp.nanosec
        if self.expired(now_ns):
            return 0.0, 0.0
        command = self.command(path.poses)
        if command == (0.0, 0.0):
            self.stamp_ns = None
        return command

    def command(self, poses):
        """Replan on each Path. Return (m/s, rad/s) in the base frame."""
        if len(poses) < 2:
            return 0.0, 0.0
        positions, quats = [], []
        for stamped in poses[:4]:
            p, q = stamped.pose.position, stamped.pose.orientation
            positions.append((p.x, p.y, p.z))
            quats.append((q.x, q.y, q.z, q.w))
        if not np.isfinite(positions).all() or not np.isfinite(quats).all():
            return 0.0, 0.0
        if np.any(np.abs(np.linalg.norm(quats, axis=1) - 1.0) > 0.01):
            return 0.0, 0.0

        # Camera +z is forward, +y is down. The planner holds world z fixed.
        rotations = Rotation.from_quat(quats)
        n = len(positions) - 1
        observed = np.subtract(positions[1:], positions[0])[:, :2]
        predicted = self.offsets[:, :n] @ rotations[0].as_matrix()[:2].T
        rotation = (rotations[0].inv() * rotations[1:]).as_rotvec()
        if np.any(np.abs(rotation[:, [0, 2]]) > 0.05):
            return 0.0, 0.0
        angles = rotation[:, 1]
        distance = np.linalg.norm(predicted - observed, axis=2)
        turn = np.abs(self.angles[:, :n] - angles)

        # Minimize position and heading error over the whole horizon.
        # Convert heading error at a 25 cm lever arm. Require a match
        # within 5 cm and 0.05 rad at every published pose.
        best = np.argmin(np.sum(distance**2 + (0.25 * turn)**2, axis=1))
        if np.any(distance[best] > 0.05) or np.any(turn[best] > 0.05):
            return 0.0, 0.0
        return float(self.speed[best]), float(self.yaw[best])

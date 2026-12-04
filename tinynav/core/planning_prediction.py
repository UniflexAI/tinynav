"""Project the previous plan onto the latest measured pose during planning latency."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from tinynav.core.trajectory_timing import SAMPLE_PERIOD_NS

MAX_TRACKING_POSITION_ERROR_M = 0.15
MAX_TRACKING_HEADING_ERROR_RAD = np.deg2rad(15.0)


@dataclass
class PreviousPlan:
    start_ns: int
    poses: np.ndarray
    linear: np.ndarray
    angular: np.ndarray

    def predict(self, measured_pose, stamp_ns, steps):
        elapsed = stamp_ns - self.start_ns
        # Treat old plans as unavailable even if their nominal horizon is long.
        if not 0 <= elapsed <= 4 * SAMPLE_PERIOD_NS:
            return None

        offsets = elapsed / SAMPLE_PERIOD_NS + np.arange(steps + 1)
        sampled = self.sample(offsets)
        if sampled is None:
            return None
        positions, rotations, linear, angular = sampled
        measured_rotation = Rotation.from_quat(measured_pose[3:7])

        # Compare at the depth frame's time, before aligning the old plan to the measurement.
        position_error = np.linalg.norm(measured_pose[:2] - positions[0, :2])
        optical_forward = [0.0, 0.0, 1.0]
        measured_forward = measured_rotation.apply(optical_forward)[:2]
        planned_forward = rotations[0].apply(optical_forward)[:2]
        if min(np.linalg.norm(measured_forward), np.linalg.norm(planned_forward)) < 1e-6:
            return None
        heading_error = np.arctan2(
            measured_forward[0] * planned_forward[1] - measured_forward[1] * planned_forward[0],
            measured_forward @ planned_forward,
        )
        if (position_error > MAX_TRACKING_POSITION_ERROR_M
                or abs(heading_error) > MAX_TRACKING_HEADING_ERROR_RAD):
            return None

        align = measured_rotation * rotations[0].inv()
        predicted = measured_pose[:3] + align.apply(positions - positions[0])
        predicted[:, 2] = measured_pose[2]
        prefix = np.column_stack((predicted, (align * rotations).as_quat()))
        prefix[0] = measured_pose

        linear = align.apply(linear)
        linear[:, 2] = 0.0
        return prefix, linear, align.apply(angular)

    def sample(self, offsets):
        indices = np.arange(len(self.poses))
        if offsets[0] < 0 or offsets[-1] > indices[-1]:
            return None

        def interpolate(values):
            return np.column_stack([
                np.interp(offsets, indices, values[:, axis]) for axis in range(3)
            ])

        rotations = Slerp(indices, Rotation.from_quat(self.poses[:, 3:7]))(offsets)
        return interpolate(self.poses[:, :3]), rotations, interpolate(self.linear), interpolate(self.angular)

    def continuity_cost(self, candidates, activation_ns):
        """Mean position and heading differences over the first second of overlap."""
        offset = (activation_ns - self.start_ns) / SAMPLE_PERIOD_NS
        steps = min(10, candidates.shape[1], int(np.floor(len(self.poses) - 1 - offset)))
        if offset < 0 or steps < 1:
            return np.zeros(len(candidates))
        positions, rotations, _, _ = self.sample(offset + np.arange(1, steps + 1))
        segment = candidates[:, :steps, :]
        position_error = np.linalg.norm(segment[:, :, :2] - positions[None, :, :2], axis=2)
        qx, qy, qz, qw = np.moveaxis(segment[:, :, 3:7], -1, 0)
        candidate_yaw = np.arctan2(qy * qz - qw * qx, qx * qz + qw * qy)
        forward = rotations.apply([0.0, 0.0, 1.0])
        old_yaw = np.arctan2(forward[:, 1], forward[:, 0])
        yaw_delta = candidate_yaw - old_yaw
        heading_error = np.abs(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta)))
        return 250.0 * position_error.mean(axis=1) + 50.0 * heading_error.mean(axis=1)

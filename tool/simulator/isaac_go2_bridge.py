"""ROS 2 boundary of the Isaac Sim Unitree example. No Kit import or hardware driver."""

from collections import deque

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Header


STEP_NS = 5_000_000  # 200 Hz, both bundled policies
FRAME_STEPS = 10
WIDTH, HEIGHT, FOCAL_PX = 848, 480, 424.0
BASELINE = 0.051
LEFT = np.array([0.20, 0.0, 0.115])
RIGHT = LEFT + np.array([0., -BASELINE, 0.])
# Columns are optical right/down/forward in the robot's forward/left/up frame.
BODY_FROM_OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
CAMERAS = ('camera_infra1_optical_frame', 'camera_infra2_optical_frame')
TOPICS = ('/camera/camera/infra1', '/camera/camera/infra2')


def stamp(step):
    seconds, ns = divmod(step * STEP_NS, 1_000_000_000)
    return Time(sec=seconds, nanosec=ns)


def calibration(right):
    cx, cy = WIDTH / 2, HEIGHT / 2
    tx = -FOCAL_PX * BASELINE if right else 0.0
    msg = CameraInfo(width=WIDTH, height=HEIGHT, distortion_model='plumb_bob')
    msg.d = [0.] * 5
    msg.k = [FOCAL_PX, 0., cx, 0., FOCAL_PX, cy, 0., 0., 1.]
    msg.r = np.eye(3).ravel().tolist()
    msg.p = [FOCAL_PX, 0., cx, tx, 0., FOCAL_PX, cy, 0., 0., 0., 1., 0.]
    return msg


def mono8(frame):
    pixels = np.asarray(frame)
    if pixels.dtype != np.uint8 or pixels.shape not in (
        (HEIGHT, WIDTH, 3), (HEIGHT, WIDTH, 4), (HEIGHT, WIDTH)
    ):
        raise ValueError(f"Expected {WIDTH}x{HEIGHT} uint8 mono, RGB or RGBA image")
    if pixels.ndim == 2:
        return pixels.tobytes()
    red, green, blue = pixels[..., :3].astype(np.uint16).transpose(2, 0, 1)
    gray = (77 * red + 150 * green + 29 * blue + 128) >> 8
    return gray.astype(np.uint8).tobytes()


def policy_input(command, robot):
    """Map the bounded Twist to a new simulation policy input for H1."""
    if robot == "go2":
        return command
    if robot != "isaac_h1":
        raise ValueError(f"Unsupported Isaac robot: {robot!r}")
    # The 6.3 PhysX H1 policy creeps forward at zero. Trim the setpoint
    # only at the policy boundary, including when the ROS command expires.
    forward = np.clip(command[0], 0., .6) - .15
    return np.array([forward, 0., np.clip(command[2], -.5, .5)], dtype=np.float32)


class IsaacBridge(Node):
    """One physical pose sample per tick. All timestamps use simulation time."""

    def __init__(self, robot='go2', goal=None, **kwargs):
        super().__init__('isaac_h1_bridge' if robot == 'isaac_h1' else 'isaac_go2_bridge', **kwargs)
        self._clock_pub = self.create_publisher(Clock, '/clock', 10)
        self._imu_pub = self.create_publisher(Imu, '/camera/camera/imu', 100)
        self._info = [calibration(False), calibration(True)]
        self._info_pub = [self.create_publisher(CameraInfo, p + '/camera_info', 5) for p in TOPICS]
        self._image_pub = [self.create_publisher(Image, p + '/image_rect_raw', 5) for p in TOPICS]
        self._poses = deque(maxlen=3)
        self._command = np.zeros(3, dtype=np.float32)
        self._last_command = None
        self._last_pair = -1
        self.tick = 0
        self.create_subscription(Twist, '/cmd_vel', self._receive, 1)

        if goal is not None:
            self._goal = np.asarray(goal, dtype=float)
            # About half the shortest straight rollout: 3 s at vmax / 6.
            self._radius = .15 if robot == "isaac_h1" else .25
            self._sent = False
            self._target_pub = self.create_publisher(Odometry, '/control/target_pose', 1)
            self._clear_pub = self.create_publisher(Odometry, '/mapping/poi_change', 1)
            self.create_subscription(Odometry, '/slam/odometry_visual', self._check_goal, 1)

    def _check_goal(self, msg):
        # Only TinyNav odometry can complete this goal. Use the planner's
        # control center, not the lens or the simulator's ground truth.
        if self._goal is None or msg.header.frame_id != 'world':
            return
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp_ns < 2_000_000_000 or not 0 <= self.tick * STEP_NS - stamp_ns < 500_000_000:
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        quat = [q.x, q.y, q.z, q.w]
        if not np.isfinite([p.x, p.y, *quat]).all() or np.linalg.norm(quat) < 1e-6:
            return
        event = Odometry(header=Header(frame_id='world', stamp=msg.header.stamp))
        event.pose.pose.orientation.w = 1.
        if not self._sent:
            if not self._target_pub.get_subscription_count() or not self._clear_pub.get_subscription_count():
                return
            event.pose.pose.position.x, event.pose.pose.position.y = self._goal.tolist()
            self._target_pub.publish(event)
            self._sent = True
            self.get_logger().info(f"Sent simulation target {self._goal} m")
            return
        forward = Rotation.from_quat(quat).as_matrix()[:2, 2]
        center = np.array([p.x, p.y]) - LEFT[0] * forward
        if np.linalg.norm(center - self._goal) < self._radius:
            self._clear_pub.publish(event)
            self._goal = None
            self.get_logger().info(f"Within {self._radius:.2f} m in estimated XY. Cleared planner target.")

    def _receive(self, msg):
        values = [msg.linear.x, msg.linear.y, msg.angular.z]
        if not np.isfinite(values).all():
            self._last_command = None
            return
        limits = np.array([1.0, 0.5, 0.75])
        self._command[:] = np.clip(values, -limits, limits)
        self._last_command = self.tick

    def command(self):
        if self._last_command is None or (self.tick - self._last_command) * STEP_NS >= 400_000_000:
            return np.zeros(3, dtype=np.float32)
        return self._command.copy()

    def step(self, world_position, world_from_body):
        """Sample the left optical center. The renderer and IMU share this extrinsic."""
        rotation = np.asarray(world_from_body, dtype=float)
        position = np.asarray(world_position, dtype=float)
        if rotation.shape != (3, 3) or position.shape != (3,) or not (
            np.isfinite(rotation).all() and np.isfinite(position).all()
        ):
            raise ValueError("Invalid robot pose")
        self.tick += 1
        self._clock_pub.publish(Clock(clock=stamp(self.tick)))
        self._poses.append((position + rotation @ LEFT, rotation @ BODY_FROM_OPTICAL))
        if len(self._poses) < 3:
            return
        # Centered differences at the middle sample include the mounting lever arm.
        (p0, r0), (p1, r1), (p2, r2) = self._poses
        dt = STEP_NS * 1e-9
        specific_force = (p2 - 2 * p1 + p0) / (dt * dt) + np.array([0., 0., 9.81])
        accel = r1.T @ specific_force
        omega = Rotation.from_matrix(r2 @ r0.T).as_rotvec() / (2 * dt)
        gyro = r1.T @ omega
        msg = Imu(header=Header(stamp=stamp(self.tick - 1), frame_id=CAMERAS[0]))
        msg.orientation_covariance[0] = -1.0
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = accel.tolist()
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = gyro.tolist()
        self._imu_pub.publish(msg)

    def stereo(self, left, right):
        """Publish one complete render pair, without mixing exposure times."""
        if self.tick <= self._last_pair or self.tick == 0:
            raise ValueError("A new simulation step is required for each pair")
        images = [mono8(left), mono8(right)]
        for i, info in enumerate(self._info):
            info.header = Header(stamp=stamp(self.tick), frame_id=CAMERAS[i])
            self._info_pub[i].publish(info)
        for i, data in enumerate(images):
            msg = Image(header=self._info[i].header, width=WIDTH, height=HEIGHT,
                        encoding='mono8', step=WIDTH)
            msg.data = data
            self._image_pub[i].publish(msg)
        self._last_pair = self.tick
        return images

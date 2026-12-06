import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation as R
import numpy as np
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from tinynav.core import atomic_write
from tinynav.core.robot_specs import ROBOT_CONFIG

# Module-level logger for cases where self.get_logger() is not available
logger = logging.getLogger(__name__)

#: This rig's learned yaw bias, `rad_per_m` (left positive), carried from one nav goal's
#: process to the next.
YAW_BIAS_PATH = '/tinynav/tinynav_db/calib/yaw_bias.json'
#: closed_loop_controller's yaw gain, the heading error (rad) past which it turns in place with
#: the trajectory's clock stood, and its yaw-rate limit (rad/s, at most the robot's) -- SCAN
#: advanced_param.xml. planning_node holds a trajectory to the turns these make
#: (_scan_executed), so they are here once.
SCAN_KP_YAW = 1.5
SCAN_HEADING_THRESHOLD = 0.8
SCAN_MAX_VYAW = 1.0
#: How fast (rad/s^2) the SCAN controller's turn may spin up, a reversal counted from zero;
#: easing off is not limited, so it never turns past the heading it converges on.
SCAN_SPIN_ACC = 2.0
#: closed_loop_controller's position gain (1/s): the trajectory's velocity plus this times the
#: position error is the speed asked for. planning_node models it (_scan_executed).
SCAN_KP_POS = 0.8
#: The speed (m/s) planning_node planned the dense trajectory at (scan_speed), sent just before
#: each one: _track_dense's forward limit once that trajectory is taken, traj_max_vel until then.
SCAN_MAX_VEL_TOPIC = '/planning/scan_max_vel'
#: How fast (m/s^2) the commanded forward and sideways speeds may grow (_gentle; the 1 s
#: path's forward speed too): the model's max_linear_acc. planning_node models it
#: (_scan_executed).
SCAN_MAX_LINEAR_ACC = ROBOT_CONFIG.max_linear_acc
#: The VIO is judged against the chassis's leg odometry (/unitree/odometry) over this window
#: (s): what each says the body turned and moved. Walking and turning on a B2 the two agree
#: to 6.9 deg and about 0.2 m at most, the VIO's own jumps aside (5 bags, 2026-11-19).
VIO_WINDOW_S = 0.3
VIO_YAW_TOL = np.deg2rad(12.0)
VIO_STEP_TOL = 0.25
#: How long (s) the two must agree again before the VIO is driven on.
VIO_RECOVER_S = 1.0
#: Leg odometry older than this (s) is no reference: the check stands aside.
LEG_STALE_S = 0.3
#: While the VIO is not trusted the controller drives on the leg odometry: the trajectory
#: it had goes on this long (s), then it only turns to the heading it was at, and stops.
DEAD_RECKON_MOVE_S = 1.0
#: planning_node's depth brake (/planning/brake_speed, tinynav/core/brake.py) caps the forward
#: speed while it is younger than this (s); older, the planner is not looking and the stale
#: path guards stand in.
BRAKE_FRESH_S = 0.5


def _to_body(dx, dy, yaw):
    """The world step (dx, dy) in the frame of a body at heading `yaw`."""
    c, s = np.cos(yaw), np.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


class VioCheck:
    """Whether the VIO can be driven on: its motion over VIO_WINDOW_S against the leg
    odometry's. The VIO can diverge while still saying it tracks; the legs and the
    chassis IMU do not see what the camera sees, so over a fraction of a second they are
    the reference. Without leg odometry (a chassis that has none) it says nothing and the
    VIO is trusted, as with no check at all; leg odometry going stale leaves the verdict
    as it was -- it comes from the driver cmd_vel goes through, so the robot is not
    moving on a VIO judged wrong.

    Poses are the control centre in each source's own frame, (x, y, yaw) in m and rad,
    stamped with one clock (the receiving node's monotonic one). `judge` must run
    whether or not anything drives: it is what trims the histories."""

    def __init__(self):
        self._vio, self._leg = [], []
        self.trusted = True
        self._agree_since = None
        #: (yaw rad, step m) by which the last judged window disagreed, or None.
        self.disagreement = None
        #: While not trusted: (t, VIO pose, leg pose) at the start of the window that first
        #: disagreed -- the last moment the VIO is taken to have been right.
        self._anchor = None
        #: When the VIO stopped being trusted (the judging clock), or None.
        self.untrusted_since = None

    def vio(self, t, x, y, yaw):
        self._vio.append((t, x, y, yaw))

    def leg(self, t, x, y, yaw):
        self._leg.append((t, x, y, yaw))

    def _legs_fresh(self, now):
        return bool(self._leg) and now - self._leg[-1][0] <= LEG_STALE_S

    def judge(self, now):
        """`trusted` after the latest window is judged: both sources' motion over the
        same span, ending at the newest instant both have reached and starting at the VIO
        sample at least VIO_WINDOW_S before it."""
        keep = now - 3 * VIO_WINDOW_S
        self._vio = [s for s in self._vio if s[0] >= keep]
        self._leg = [s for s in self._leg if s[0] >= keep]
        if not self._legs_fresh(now) or not self._vio:
            return self.trusted
        end = min(self._vio[-1][0], self._leg[-1][0])
        before = [s for s in self._vio if s[0] <= end - VIO_WINDOW_S]
        vio, leg = np.array(self._vio), np.array(self._leg)
        if not before or before[-1][0] < leg[0, 0]:
            return self.trusted
        ts = [before[-1][0], end]

        def at(s):
            return (np.interp(ts, s[:, 0], s[:, 1]), np.interp(ts, s[:, 0], s[:, 2]),
                    np.interp(ts, s[:, 0], np.unwrap(s[:, 3])))
        (vx, vy, vyaw), (lx, ly, lyaw) = at(vio), at(leg)
        yaw_diff = abs(float((vyaw[1] - vyaw[0]) - (lyaw[1] - lyaw[0])))
        step_diff = float(np.hypot(*np.subtract(_to_body(vx[1] - vx[0], vy[1] - vy[0], vyaw[0]),
                                                _to_body(lx[1] - lx[0], ly[1] - ly[0], lyaw[0]))))
        if yaw_diff > VIO_YAW_TOL or step_diff > VIO_STEP_TOL:
            self.disagreement = (yaw_diff, step_diff)
            if self.trusted:
                self._anchor = (ts[0], (vx[0], vy[0], float(vyaw[0])), (lx[0], ly[0], float(lyaw[0])))
                self.untrusted_since = now
            self.trusted, self._agree_since = False, None
        elif not self.trusted:
            self._agree_since = now if self._agree_since is None else self._agree_since
            if now - self._agree_since >= VIO_RECOVER_S:
                self.trusted, self._agree_since = True, None
                self._anchor = self.untrusted_since = None
        return self.trusted

    @property
    def anchored_at(self):
        """When (the samples' clock) the VIO was last taken to be right, or None while trusted."""
        return None if self._anchor is None else self._anchor[0]

    def dead_reckoned(self, now):
        """(x, y, yaw) of the control centre in the VIO's frame while it is not trusted:
        the anchor's VIO pose moved by what the legs did since. None while trusted, and
        while the leg odometry is stale."""
        if self._anchor is None or not self._legs_fresh(now):
            return None
        _, (vx, vy, vyaw), (lx, ly, lyaw) = self._anchor
        _, x, y, yaw = self._leg[-1]
        bx, by = _to_body(x - lx, y - ly, lyaw)
        c, s = np.cos(vyaw), np.sin(vyaw)
        heading = vyaw + yaw - lyaw
        return vx + c * bx - s * by, vy + s * bx + c * by, float(np.arctan2(np.sin(heading), np.cos(heading)))


def read_yaw_bias(path):
    """The bias saved at `path`, 0 when there is none or it cannot be read."""
    try:
        with open(path) as f:
            return float(json.load(f)['rad_per_m'])
    except FileNotFoundError:
        return 0.0
    except (KeyError, TypeError, ValueError) as e:
        logger.warning(f'ignoring {path}, not a yaw bias ({e!r})')
        return 0.0


def write_yaw_bias(path, rad_per_m):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write.write_json(path, {'rad_per_m': rad_per_m})

class CmdVelControlNode(Node):
    def __init__(self):
        super().__init__('cmd_vel_control_node')
        self.robot = ROBOT_CONFIG
        self.logger = self.get_logger()  # Use ROS2 logger
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_sub = self.create_subscription(Odometry, '/slam/odometry', self.pose_callback, 10)
        self.create_subscription(Path, '/planning/trajectory_path', self.path_callback, 10)
        # The planner's SCAN trajectory, every planner_dt, tracked as SCAN-Planner's
        # closed-loop controller does (_track_dense) while it is fresh; the 1 s path otherwise.
        self.create_subscription(Path, '/planning/trajectory_dense', self._on_dense, 10)
        self.frozen_pub = self.create_publisher(Bool, '/planning/execution_frozen', 10)
        self.vio_check = VioCheck()
        #: `dense` is held for `_dead_reckon`: the VIO stopped being trusted while nav drove.
        self._held = False
        self.create_subscription(Odometry, '/unitree/odometry', self._on_leg_odom, 10)
        #: (speed m/s, monotonic s received) of the last /planning/brake_speed.
        self._brake = (float('inf'), -float('inf'))
        self.create_subscription(Float32, '/planning/brake_speed',
                                 lambda m: setattr(self, '_brake', (float(m.data), time.monotonic())), 10)
        self.dense = None           # (positions (S, 2), headings (S,), monotonic s received)
        #: The dense trajectories of the last second, oldest first; `dense` is the newest.
        self._denses = []
        self.exec_time = 0.0         # s along it
        self._frozen = False         # the last tick turned in place with the clock stood
        #: What the last _track_dense tracked from, for the `[track]` line (_say_track).
        self._tracked = None
        #: closed_loop_controller's gains and limits (SCAN advanced_param.xml): the position gain,
        #: the yaw ones above, the forward speed limit (m/s; the driven trajectory's,
        #: SCAN_MAX_VEL_TOPIC) and the lateral one (the robot's), and how near the end (m) it stops.
        self.scan_kp_pos, self.scan_kp_yaw = SCAN_KP_POS, SCAN_KP_YAW
        self.scan_heading_threshold = SCAN_HEADING_THRESHOLD
        self.scan_max_vx, self.scan_max_vy = self.robot.traj_max_vel, self.robot.max_lateral_vel
        self._next_max_vx = self.scan_max_vx
        self.create_subscription(Float32, SCAN_MAX_VEL_TOPIC, self._on_scan_max_vel, 10)
        self.scan_max_vyaw = min(SCAN_MAX_VYAW, self.robot.max_angular_vel)
        self.scan_finish_dist = 0.15
        self.T_robot_to_camera = np.array([
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1]]
        )
        self.last_path_time = 0.0
        self.pose = None
        self.path = None

        # === Control loop (ported from planning_node_compare style) ===
        # Planner input is typically 7-10 Hz; over-driving cmd publish rate amplifies jitter.
        self.cmd_rate_hz = 12.0
        # Use minima; actual stale thresholds are scaled by observed planner period.
        self.path_stale_slow_s = 0.35
        self.path_stale_stop_s = 0.8
        self.path_stale_slow_factor = 3.5
        self.path_stale_stop_factor = 5.0
        self.max_linear_acc = SCAN_MAX_LINEAR_ACC   # m/s^2, speeding up (per model)
        self.max_linear_decel = self.robot.max_linear_decel  # m/s^2, slowing down (per model)
        self.max_angular_acc = 0.8  # rad/s^2
        self.max_angular_speed = self.robot.max_angular_vel  # rad/s
        self.max_forward_speed = self.robot.max_linear_vel  # m/s
        #: Exponential brake rate once nav releases /cmd_vel -- the stick's own
        #: rate (pilot's teleop.py TELEOP_BRAKE_PER_S): 95% shed in ~0.5s, about
        #: 0.1 m of rollout at 0.6 m/s. `/nav/active` going false used to publish
        #: one all-zero Twist, a step the chassis read as slamming on (measured on
        #: poi5 2026-11-24: the arrival fired while the planner still commanded
        #: 0.60 m/s and had 1.10 m of path left).
        self.nav_brake_per_s = 6.0
        #: Within this of zero the brake snaps and publishes its one definite zero.
        self.nav_brake_eps = 0.01
        self.planner_dt = 0.1       # trajectory dt in planning_node
        # planning_node publishes path with for j in range(..., step=10), so points are ~1.0 s apart.
        self.path_pose_stride = 10
        self.path_period_ema = 0.12
        self.path_filter_tau = 0.30
        self.lookahead_steps = 1
        # Static-friction compensation: very small vx often cannot move the robot.
        self.min_effective_linear_speed = self.robot.min_linear_vel
        self.min_effective_angular_speed = self.robot.min_angular_vel
        # A turn in place has a floor of its own: some gaits step only above it.
        self.min_effective_spin_speed = max(self.robot.min_angular_vel, self.robot.min_spin_vel)
        # How small a REQUEST means the planner is stopping rather than driving -- not
        # the same quantity as the speed the chassis can execute. See `_snap`.
        self.linear_engage_threshold = 0.04
        # Below the planner's smallest turn (0.107 rad/s), so every turn it asks for
        # is raised to what the chassis executes rather than read as a stop.
        self.angular_engage_threshold = 0.05
        self.max_reverse_speed = 0.3
        # How far back the differenced path has to point before it reads as reverse.
        # A turn-in-place rollout barely translates, so the sign of `raw_vx` there is
        # noise -- and answering it took the robot backwards at full speed with the
        # planner asking for no such thing: 37 of 38 reverses on 122 2026-09-18, and
        # 9 more in one leg it never got through. The reverse vocabulary drives 0.15 and 0.3,
        # so anything between separates them; this sits well clear of both.
        self.reverse_min_vx = 0.05
        # Hack: if path first segment points far away from robot heading,
        # rotate in place instead of publishing near-zero cmd_vel.
        self.force_turn_heading_threshold = np.deg2rad(80.0)
        # The chassis's own yaw while it is told to walk straight, learned from odometry
        # (rad per metre, left positive) and taken off every forward command after the
        # floors: a turn the planner asks for still goes through `_snap`, the correction
        # does not, since it is smaller than any floor. Odometry, not the path, is the
        # reference: a relocalization moves the path and would be learned as a bias.
        #: Metres of straight walking the learned bias converges over.
        self.yaw_bias_metres = 2.0
        self._yaw_bias = read_yaw_bias(YAW_BIAS_PATH)
        # Saved off the control tick: an fsync can stall for as long as the disk is busy.
        self._bias_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='yaw-bias')
        self._bias_said = time.monotonic()
        self._bias_heading = None
        self._bias_settle = 0.0

        self.latest_cmd = Twist()
        self.prev_cmd = Twist()
        #: The command being shed after nav released /cmd_vel (None: not braking).
        self._braking = None
        self.last_cmd_pub_time = time.monotonic()
        self.last_path_update_time = None
        self._paused = False
        self._nav_active = False
        _latched_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, '/nav/paused', self._on_paused, _latched_qos)
        self.create_subscription(Bool, '/nav/active', self._on_nav_active, _latched_qos)
        self.cmd_timer = self.create_timer(1.0 / self.cmd_rate_hz, self.cmd_timer_callback)

    def _on_paused(self, msg: Bool):
        self._paused = msg.data
        self._held = False
        if not self._paused:
            # Reset prev_cmd so resume starts from zero cleanly
            self.prev_cmd = Twist()
        elif self._braking is not None:
            # A pause is a stop, not a ramp: end the release brake on a zero.
            self._braking = None
            self.prev_cmd = Twist()
            self.cmd_pub.publish(Twist())

    def _on_nav_active(self, msg: Bool):
        was_active = self._nav_active
        self._nav_active = bool(msg.data)
        self._held = False
        if self._nav_active:
            # Re-engaged mid-brake: the planner owns /cmd_vel again.
            self._braking = None
        elif was_active:
            self.latest_cmd = Twist()
            self.last_path_update_time = None
            # Shed what was last published rather than step to zero: this edge is
            # where nav hands /cmd_vel back, and the robot may still be doing
            # 0.6 m/s (see `nav_brake_per_s`). `_brake_tick` ends on one exact
            # zero and stays silent, so teleop owns the bus from then on.
            self._braking = Twist()
            self._braking.linear.x = self.prev_cmd.linear.x
            self._braking.angular.z = self.prev_cmd.angular.z

    def _brake_tick(self, dt: float) -> None:
        """One step of the release brake: shed the last command exponentially,
        then publish its one definite zero and go quiet."""
        k = float(np.exp(-self.nav_brake_per_s * dt))
        nxt = Twist()
        nxt.linear.x = self._braking.linear.x * k
        nxt.angular.z = self._braking.angular.z * k
        if (abs(nxt.linear.x) <= self.nav_brake_eps
                and abs(nxt.angular.z) <= self.nav_brake_eps):
            self.cmd_pub.publish(Twist())
            self.prev_cmd = Twist()
            self._braking = None
            return
        self.cmd_pub.publish(nxt)
        self.prev_cmd = nxt
        self._braking = nxt

    def pose_callback(self, msg):
        self.pose = msg
        self.vio_check.vio(time.monotonic(), *self._centre(), self._heading())

    def _on_leg_odom(self, msg):
        """The chassis's leg odometry: base frame x forward, at the control centre."""
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        fwd = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()[:, 0]
        self.vio_check.leg(time.monotonic(), p.x, p.y, float(np.arctan2(fwd[1], fwd[0])))

    def _centre(self):
        """The control centre in odom (x, y): the camera's pose less its offset."""
        q, t = self.pose.pose.pose.orientation, self.pose.pose.pose.position
        return (np.array([t.x, t.y, t.z])
                - R.from_quat([q.x, q.y, q.z, q.w]).as_matrix() @ self.robot.cam_offset_3d)[:2]

    def _on_scan_max_vel(self, msg):
        self._next_max_vx = min(float(msg.data), self.max_forward_speed)

    def _on_dense(self, msg):
        # Planned from the VIO's pose: while that is not trusted, the one held is driven.
        if not msg.poses or not self.vio_check.trusted:
            return
        xy = np.array([[q.pose.position.x, q.pose.position.y] for q in msg.poses])
        heads = []
        for q in msg.poses:
            o = q.pose.orientation
            fwd = R.from_quat([o.x, o.y, o.z, o.w]).as_matrix()[:, 2]
            heads.append(float(np.arctan2(fwd[1], fwd[0])))
        self.dense = (xy, np.array(heads), time.monotonic())
        self.scan_max_vx = self._next_max_vx
        self._denses = [d for d in self._denses if d[2] >= self.dense[2] - 1.0] + [self.dense]
        self.exec_time = 0.0

    def _track_dense(self, dt, pose=None):
        """closed_loop_controller.cpp's cmdCallback on the dense trajectory: the heading toward
        the pose's (where the trajectory will be SCAN_LOOK_S on); off by more than
        scan_heading_threshold, a turn in place with the clock stood and said so; else the
        trajectory's velocity plus scan_kp_pos times the position error, in the body frame as
        forward and lateral speed, with the yaw command. The robot is at `pose` (x, y, yaw of
        the control centre, odom) when given, else where the VIO says."""
        xy, heads, _ = self.dense
        if pose is None:
            centre, yaw = self._centre(), self._heading()
        else:
            centre, yaw = np.array(pose[:2]), pose[2]
        span = (len(xy) - 1) * self.planner_dt

        def at(t):
            u = np.clip(t / self.planner_dt, 0.0, len(xy) - 1)
            k = min(int(u), len(xy) - 2) if len(xy) > 1 else 0
            if len(xy) == 1:
                return xy[0], np.zeros(2), heads[0]
            a = u - k
            return (1 - a) * xy[k] + a * xy[k + 1], (xy[k + 1] - xy[k]) / self.planner_dt, heads[k]

        _, _, yaw_des = at(min(self.exec_time, span))
        yaw_err = float(np.arctan2(np.sin(yaw_des - yaw), np.cos(yaw_des - yaw)))
        vyaw = float(np.clip(self.scan_kp_yaw * yaw_err, -self.scan_max_vyaw, self.scan_max_vyaw))
        cmd = Twist()
        frozen = self._frozen = abs(yaw_err) > self.scan_heading_threshold
        self.frozen_pub.publish(Bool(data=frozen))
        self._tracked = (centre, yaw, yaw_des, yaw_err, vyaw, np.full(2, np.nan), frozen)
        if frozen:
            cmd.angular.z = vyaw
            return cmd
        self.exec_time = min(span, self.exec_time + dt)
        pos_des, vel_des, _ = at(self.exec_time)
        err = pos_des - centre
        c, sn = np.cos(yaw), np.sin(yaw)
        self._tracked = self._tracked[:5] + (np.array([c * err[0] + sn * err[1], -sn * err[0] + c * err[1]]),
                                             frozen)
        v = vel_des + self.scan_kp_pos * err
        n = float(np.hypot(*v))
        cap = max(self.scan_max_vx, self.scan_max_vy)
        if n > cap:
            v = v * cap / n
        cmd.linear.x = float(np.clip(c * v[0] + sn * v[1], -self.scan_max_vx, self.scan_max_vx))
        cmd.linear.y = float(np.clip(-sn * v[0] + c * v[1], -self.scan_max_vy, self.scan_max_vy))
        cmd.angular.z = vyaw
        if self.exec_time >= span and float(np.hypot(*err)) < self.scan_finish_dist:
            cmd = Twist()
        return cmd

    @staticmethod
    def _snap(limited: float, requested: float, min_exec: float, engage: float) -> float:
        """The chassis cannot execute speeds below `min_exec`, so an acceleration-limited
        value inside that band is either a ramp still climbing (snap up) or the tail of a
        stop (snap to 0). The planner's own `requested` says which, judged against
        `engage` -- how small a request means stopping. Using `min_exec` for both makes
        every request inside the band read as a stop, which is what silenced the linear
        axis when min_linear_vel was raised to 0.2.
        """
        if abs(limited) >= min_exec:
            return limited
        if abs(requested) >= engage:
            return float(np.sign(requested) * min_exec)
        return 0.0

    def _clamp_step(self, target: float, current: float, max_delta: float) -> float:
        return float(np.clip(target - current, -max_delta, max_delta) + current)

    def _heading(self) -> float:
        """The robot's heading in odom: the camera's +z (forward) on the ground plane."""
        q = self.pose.pose.pose.orientation
        fwd = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()[:, 2]
        return float(np.arctan2(fwd[1], fwd[0]))

    def _learn_yaw_bias(self, prev, now, dt, straight, turn):
        """One tick of the bias: while told straight, it moves by the yaw odometry saw
        over `yaw_bias_metres`. A turn's tail (`turn` rad/s, stopping at max_angular_acc)
        and a heading jump faster than the chassis can turn are not walking."""
        if not straight:
            self._bias_settle = max(self._bias_settle, now + abs(turn) / self.max_angular_acc)
            return
        self._bias_heading = self._heading()
        if prev is None or now < self._bias_settle:
            return
        d = float(np.arctan2(np.sin(self._bias_heading - prev), np.cos(self._bias_heading - prev)))
        if abs(d) <= self.max_angular_speed * dt:
            self._yaw_bias += d / self.yaw_bias_metres
            if now - self._bias_said >= 5.0:
                self._bias_said = now
                self.logger.info(f'yaw bias {np.degrees(self._yaw_bias):+.2f} deg/m')
                try:
                    saved = self._bias_writer.submit(write_yaw_bias, YAW_BIAS_PATH, self._yaw_bias)
                except RuntimeError:            # destroy_node shut the writer: a tick in flight
                    return
                saved.add_done_callback(
                    lambda f: f.exception() and self.logger.warning(f'yaw bias not saved: {f.exception()!r}'))

    def _stale_stop_s(self):
        return max(self.path_stale_stop_s, self.path_period_ema * self.path_stale_stop_factor)

    def _vio_trusted(self, now):
        """VioCheck's verdict for this tick, logged where it changes. Where it stops trusting
        while nav drives, a dense trajectory is held for `_dead_reckon` (`_hold`)."""
        was = self.vio_check.trusted
        trusted = self.vio_check.judge(now)
        if was and not trusted:
            self._held = self._nav_active and not self._paused and self._hold(now)
            yaw, step = self.vio_check.disagreement
            self.logger.warning(f'[vio] off the leg odometry by {np.degrees(yaw):.1f} deg / {step:.2f} m '
                                f'over {VIO_WINDOW_S}s: ' + ('driving on the legs' if self._held else 'stopping'))
        elif trusted and not was:
            self.logger.info('[vio] driving on it again')
        return trusted

    def _hold(self, now):
        """Makes `dense` the trajectory to dead-reckon on, or says there is none fresh: the
        newest received before the VIO was last taken to be right, so planned from a pose
        that was. Its clock is moved on by the time since, unless the robot was turning in
        place with the clock stood."""
        before = [d for d in self._denses if d[2] <= self.vio_check.anchored_at]
        if not before or now - before[-1][2] >= self._stale_stop_s():
            return False
        if before[-1] is not self.dense:
            self.exec_time += 0.0 if self._frozen else self.dense[2] - before[-1][2]
            self.dense = before[-1]
        return True

    def _dead_reckon(self, now, dt):
        """The command while the VIO is not trusted: the dense trajectory held, tracked on the
        leg odometry -- DEAD_RECKON_MOVE_S of it, then only the turn to its heading there. A
        stop when none was held (the 1 s path is planned from the VIO's pose), and while the
        leg odometry is stale."""
        pose = self.vio_check.dead_reckoned(now)
        if not self._held or pose is None:
            return Twist()
        if now - self.vio_check.untrusted_since < DEAD_RECKON_MOVE_S:
            return self._track_dense(dt, pose)
        cmd = self._track_dense(0.0, pose)
        cmd.linear.x = cmd.linear.y = 0.0
        return cmd

    def _say_track(self, out, on):
        """One `[track]` line per tick the dense trajectory is tracked, for reading a sway off
        the log: the control centre and the heading it was tracked from (`on`: vio, or legs
        while dead-reckoning), the heading wanted and the error, the P yaw command before
        _gentle, the position error (forward, left; m; nan while turning in place), the clock
        along the trajectory, and the command as sent."""
        if self._tracked is None:
            return
        centre, yaw, yaw_des, yaw_err, vyaw, err, frozen = self._tracked
        self.logger.info(
            f'[track] {on} x={centre[0]:.3f} y={centre[1]:.3f} yaw={yaw:.4f} des={yaw_des:.4f} '
            f'err={yaw_err:+.4f} p_wz={vyaw:+.3f} e_fwd={err[0]:+.3f} e_left={err[1]:+.3f} '
            f't={self.exec_time:.2f} frozen={int(frozen)} '
            f'out vx={out.linear.x:.3f} vy={out.linear.y:+.3f} wz={out.angular.z:+.3f}')

    def _brake_cap(self):
        """The forward speed (m/s) the depth brake allows now, +inf when it is stale."""
        speed, at = self._brake
        return speed if time.monotonic() - at < BRAKE_FRESH_S else float('inf')

    def _gentle(self, cmd, dt):
        """The SCAN controller's `cmd`, as the chassis gets it, from `prev_cmd` (what was sent
        last). Turn, forward and sideways speed each grow at most SCAN_SPIN_ACC /
        max_linear_acc a second, from the chassis's floor where they start from rest, and
        shrink at once -- the chassis brakes itself, and a stop or a turn in place happens
        where the planner checked it; a reversal starts from zero. The faster it turns the
        less it steps sideways, not at all at scan_max_vyaw. Forward is capped by the depth
        brake first (_brake_cap)."""
        prev, out = self.prev_cmd, Twist()
        cap = self._brake_cap()
        if cmd.linear.x > cap:
            # Under the chassis's floor it would not walk: it stands.
            cmd.linear.x = cap if cap >= self.min_effective_linear_speed else 0.0

        def grow(v, p, rate, floor):
            had = abs(p) if v * p > 0.0 else 0.0
            return float(np.sign(v) * min(abs(v), max(had + rate * dt, floor)))
        spin_floor = (self.min_effective_spin_speed if cmd.linear.x == 0.0
                      else self.min_effective_angular_speed)
        out.angular.z = grow(cmd.angular.z, prev.angular.z, SCAN_SPIN_ACC, spin_floor)
        side = max(0.0, 1.0 - abs(out.angular.z) / self.scan_max_vyaw)
        out.linear.x = grow(cmd.linear.x, prev.linear.x, self.max_linear_acc,
                            self.min_effective_linear_speed)
        out.linear.y = grow(cmd.linear.y * side, prev.linear.y, self.max_linear_acc, 0.0)
        return out

    def cmd_timer_callback(self):
        now = time.monotonic()
        dt = max(1e-3, now - self.last_cmd_pub_time)
        self.last_cmd_pub_time = now
        # Only a tick that walked straight leaves a heading for the next to difference.
        prev_heading, self._bias_heading = self._bias_heading, None
        trusted = self._vio_trusted(now)

        # A released nav sheds its last command before the bus goes quiet; nav
        # going active again clears `_braking` in `_on_nav_active`.
        if self._braking is not None:
            self._brake_tick(dt)
            return

        if not self._nav_active:
            return

        if self._paused:
            self.cmd_pub.publish(Twist())
            self.prev_cmd = Twist()
            return

        if not trusted:
            self._tracked = None
            out = self._gentle(self._dead_reckon(now, dt), dt)
            self.cmd_pub.publish(out)
            self.prev_cmd = out
            self._say_track(out, 'legs')
            return

        # Stale-path protection: slow down, then stop if planner has not refreshed.
        age = float('inf') if self.last_path_update_time is None else (now - self.last_path_update_time)
        stale_slow_s = max(self.path_stale_slow_s, self.path_period_ema * self.path_stale_slow_factor)
        stale_stop_s = self._stale_stop_s()
        if self.dense is not None and now - self.dense[2] < stale_stop_s and self.pose is not None:
            out = self._gentle(self._track_dense(dt), dt)
            self.cmd_pub.publish(out)
            self.prev_cmd = out
            self._say_track(out, 'vio')
            return
        target_cmd = Twist()
        target_cmd.linear.x = self.latest_cmd.linear.x
        target_cmd.angular.z = self.latest_cmd.angular.z
        if age > stale_stop_s:
            target_cmd.linear.x = 0.0
            target_cmd.angular.z = 0.0
        elif age > stale_slow_s:
            target_cmd.linear.x *= 0.3
            target_cmd.angular.z *= 0.5

        out = Twist()
        out.linear.y = 0.0

        # A reverse is passed through, unsmoothed and turning as it was planned, while the
        # stale/paused guards above still work.
        if target_cmd.linear.x < 0.0:
            out.linear.x = target_cmd.linear.x
            out.angular.z = float(np.clip(target_cmd.angular.z, -self.max_angular_speed, self.max_angular_speed))
            self.cmd_pub.publish(out)
            self.prev_cmd = out
            return

        # Forward/turning commands still get acceleration limiting and robot minimum-speed locks.
        # If we just left reverse mode, do not let acceleration limiting leak another reverse command.
        prev_linear_x = 0.0 if self.prev_cmd.linear.x < 0.0 else self.prev_cmd.linear.x
        slowing = target_cmd.linear.x < prev_linear_x
        max_dv = (self.max_linear_decel if slowing else self.max_linear_acc) * dt
        out.linear.x = self._clamp_step(target_cmd.linear.x, prev_linear_x, max_dv)
        # Do not acceleration-limit yaw. The planner/control layer already decides the turn rate,
        # and forced rotate-in-place should take effect immediately.
        out.angular.z = float(np.clip(target_cmd.angular.z, -self.max_angular_speed, self.max_angular_speed))

        out.linear.x = self._snap(out.linear.x, target_cmd.linear.x,
                                  self.min_effective_linear_speed,
                                  self.linear_engage_threshold)
        spin_floor = (self.min_effective_spin_speed if out.linear.x == 0.0
                      else self.min_effective_angular_speed)
        out.angular.z = self._snap(out.angular.z, target_cmd.angular.z, spin_floor,
                                   self.angular_engage_threshold)
        if self.pose is not None:
            self._learn_yaw_bias(prev_heading, now, dt,
                                 out.linear.x > 0.0 and out.angular.z == 0.0, out.angular.z)
        if out.linear.x > 0.0:
            out.angular.z = float(np.clip(out.angular.z - self._yaw_bias * out.linear.x,
                                          -self.max_angular_speed, self.max_angular_speed))

        self.cmd_pub.publish(out)
        self.prev_cmd = out
        
    def path_callback(self, msg):
        if not self._nav_active:
            return
        if msg is None or self.pose is None:
            return
        if len(msg.poses) < 2:
            return
        self.path = msg

        ros_now = self.get_clock().now().to_msg()
        self.last_path_time = ros_now.sec + ros_now.nanosec * 1e-9
        now_mono = time.monotonic()
        if self.last_path_update_time is not None:
            period = np.clip(now_mono - self.last_path_update_time, 0.05, 0.5)
            self.path_period_ema = 0.85 * self.path_period_ema + 0.15 * float(period)
        self.last_path_update_time = now_mono

        def msg2np(msg):
            T = np.eye(4)
            position = msg.pose.position
            rot = msg.pose.orientation
            quat = [rot.x, rot.y, rot.z, rot.w]
            T[:3, :3] = R.from_quat(quat).as_matrix()
            T[:3, 3] = np.array([position.x, position.y, position.z]).ravel()
            return T
        
        T1 = msg2np(self.path.poses[0])
        step_idx = int(min(self.lookahead_steps, len(self.path.poses) - 1))
        T2 = msg2np(self.path.poses[step_idx])
        T_robot_1 = T1 @ self.T_robot_to_camera
        T_robot_2 = T2 @ self.T_robot_to_camera
        T_robot_2_to_1 = np.linalg.inv(T_robot_1) @ T_robot_2
        p = T_robot_2_to_1[:3, 3]
        heading_err = float(np.arctan2(p[1], p[0]))
        # dt must match actual spacing between published Path poses, not raw trajectory dt.
        dt = self.planner_dt * self.path_pose_stride * max(1, step_idx)
        linear_velocity_vec = p / dt
        r = R.from_matrix(T_robot_2_to_1[:3, :3])
        angular_velocity_vec = r.as_rotvec() / dt

        raw_vx = float(linear_velocity_vec[0])
        is_backward_segment = raw_vx < -self.reverse_min_vx
        if is_backward_segment:
            # The planned speed, capped.
            vx = -min(self.max_reverse_speed, -raw_vx)
        else:
            vx = float(np.clip(raw_vx, 0.0, self.max_forward_speed))
        vy = 0.0
        # A backing segment keeps its turn: dropping it drives a curved reverse straight, its
        # rear into whatever the curve went round.
        vyaw = np.clip(angular_velocity_vec[2], -self.max_angular_speed, self.max_angular_speed)

        # A turn-in-place rollout does not translate, so its heading_err is the bearing
        # of float noise; steering by it overrides the planner's turn with a full-rate
        # spin of either sign. Below reverse_min_vx the segment has no bearing.
        has_bearing = float(np.hypot(linear_velocity_vec[0], linear_velocity_vec[1])) >= self.reverse_min_vx

        # Hack: if path first segment points >80 deg away from robot heading,
        # force an in-place turn. Skip explicit backward segments because reverse
        # naturally has heading_err close to +/-pi.
        if has_bearing and (not is_backward_segment) and abs(heading_err) > self.force_turn_heading_threshold:
            vx = 0.0
            vyaw = float(np.clip(heading_err, -self.max_angular_speed, self.max_angular_speed))
        # Minimal rotate-first gate: apply only for forward motion.
        elif has_bearing and vx > 0.0 and abs(heading_err) > 0.45:
            vx = 0.0
            vyaw = float(np.clip(1.6 * heading_err, -0.6, 0.6))

        vyaw = float(np.clip(vyaw, -self.max_angular_speed, self.max_angular_speed))

        # Store the latest target command directly. Smoothing is intentionally kept
        # only in cmd_timer_callback via acceleration limiting, so planner/control
        # behavior stays easy to reason about during tuning.
        self.latest_cmd.linear.x = float(vx)
        self.latest_cmd.linear.y = float(vy)
        self.latest_cmd.angular.z = float(vyaw)
        age = 0.0 if self.last_path_update_time is None else (time.monotonic() - self.last_path_update_time)
        self.logger.debug(
            f"cmd vx={self.latest_cmd.linear.x:.3f} vyaw={self.latest_cmd.angular.z:.3f} "
            f"path_age={age:.2f}s path_dt_ema={self.path_period_ema:.2f}s lookahead={step_idx}"
        )

    def destroy_node(self):
        self.logger.info("Destroying cmd_vel_control connection.")
        self._bias_writer.shutdown(wait=True)
        super().destroy_node()
        
def main(args=None):
    rclpy.init(args=args)
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(filename)s:%(lineno)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    node = CmdVelControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        
if __name__ == '__main__':
    main()

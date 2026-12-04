// The control law of tinynav/platforms/cmd_vel_control.py, without ROS: every
// callback of that node is a method here, and time is passed in (seconds on the
// monotonic clock) instead of read, so a replay of the same inputs gives the same
// outputs. test/parity.py holds the two to 1e-9.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace cmd_vel_control {

struct Limits {
  double max_linear_acc;   // m/s^2
  double max_linear_vel;   // m/s
  double max_angular_vel;  // rad/s
  double min_linear_vel;
  double min_angular_vel;
  double min_spin_vel;
};

struct Quat { double x = 0, y = 0, z = 0, w = 1; };
struct Pose { double x = 0, y = 0, z = 0; Quat q; };
// A Twist reduced to what the node sets: linear.x, linear.y, angular.z.
struct Cmd { double vx = 0, vy = 0, wz = 0; };

inline double clip(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

// numpy's sign: 0 for 0.
inline double sign(double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); }

inline Quat normalized(const Quat& q) {
  const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  return {q.x / n, q.y / n, q.z / n, q.w / n};
}

inline Quat mul(const Quat& a, const Quat& b) {
  return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
          a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
          a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

// The rotation vector of a unit quaternion, as scipy's as_rotvec.
inline void rotvec(Quat q, double out[3]) {
  if (q.w < 0) q = {-q.x, -q.y, -q.z, -q.w};
  const double s = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
  const double angle = 2.0 * std::atan2(s, q.w);
  const double a2 = angle * angle;
  const double scale = angle <= 1e-3 ? 2.0 + a2 / 12.0 + 7.0 * a2 * a2 / 2880.0
                                     : angle / std::sin(angle / 2.0);
  out[0] = scale * q.x; out[1] = scale * q.y; out[2] = scale * q.z;
}

// The camera's +z (forward) on the ground plane: the robot's heading in odom.
inline double heading(const Quat& raw) {
  const Quat q = normalized(raw);
  const double fx = 2.0 * (q.x * q.z + q.y * q.w);
  const double fy = 2.0 * (q.y * q.z - q.x * q.w);
  return std::atan2(fy, fx);
}

// The chassis cannot execute speeds below `min_exec`, so an acceleration-limited
// value inside that band is either a ramp still climbing (snap up) or the tail of a
// stop (snap to 0). The planner's own `requested`, judged against `engage` (how
// small a request means stopping), says which.
inline double snap(double limited, double requested, double min_exec, double engage) {
  if (std::abs(limited) >= min_exec) return limited;
  if (std::abs(requested) >= engage) return sign(requested) * min_exec;
  return 0.0;
}

inline double clamp_step(double target, double current, double max_delta) {
  return clip(target - current, -max_delta, max_delta) + current;
}

class Control {
 public:
  // What a tick does: publish `cmd` or nothing; `bias_due` asks the node to say and
  // save the yaw bias.
  struct Tick { bool publish = false; Cmd cmd; bool bias_due = false; };

  static constexpr double cmd_rate_hz = 12.0;
  static constexpr double path_stale_slow_s = 0.35;
  static constexpr double path_stale_stop_s = 0.8;
  static constexpr double path_stale_slow_factor = 3.5;
  static constexpr double path_stale_stop_factor = 5.0;
  static constexpr double max_angular_acc = 0.8;
  static constexpr double planner_dt = 0.1;
  static constexpr int path_pose_stride = 10;
  static constexpr std::size_t lookahead_steps = 1;
  static constexpr double linear_engage_threshold = 0.04;
  static constexpr double angular_engage_threshold = 0.05;
  static constexpr double max_reverse_speed = 0.3;
  static constexpr double reverse_min_vx = 0.05;
  static constexpr double force_turn_heading_threshold = 80.0 * M_PI / 180.0;
  static constexpr double yaw_bias_metres = 2.0;

  Control(const Limits& l, double yaw_bias, double now)
      : lim_(l), min_spin_(std::max(l.min_angular_vel, l.min_spin_vel)),
        yaw_bias_(yaw_bias), bias_said_(now), last_cmd_pub_time_(now) {}

  void set_paused(bool paused) {
    paused_ = paused;
    if (!paused_) prev_ = Cmd{};
  }

  // True when the node must publish one stop: nav was just deactivated. After it
  // the node stays silent, so teleop can own /cmd_vel.
  bool set_nav_active(bool active) {
    const bool was = nav_active_;
    nav_active_ = active;
    if (was && !nav_active_) {
      latest_ = Cmd{};
      prev_ = Cmd{};
      has_path_update_ = false;
      return true;
    }
    return false;
  }

  void set_pose(const Quat& q) { pose_ = q; has_pose_ = true; }

  // Returns false when the path is ignored: nav inactive, no odometry yet, or fewer
  // than two poses.
  bool path(const Pose* poses, std::size_t n, double now) {
    if (!nav_active_ || !has_pose_ || n < 2) return false;
    if (has_path_update_) {
      const double period = clip(now - last_path_update_time_, 0.05, 0.5);
      path_period_ema_ = 0.85 * path_period_ema_ + 0.15 * period;
    }
    last_path_update_time_ = now;
    has_path_update_ = true;

    const std::size_t step_idx = std::min(lookahead_steps, n - 1);
    const Pose& a = poses[0];
    const Pose& b = poses[step_idx];
    const Quat q1 = normalized(a.q), q2 = normalized(b.q);
    // Pose 2 in robot frame 1. The robot frame is the camera's turned by
    // T_robot_to_camera (robot x = camera z, y = -camera x, z = -camera y), so a
    // camera-frame vector v is (v.z, -v.x, -v.y) in it.
    const Quat q1c{-q1.x, -q1.y, -q1.z, q1.w};
    const Quat d{b.x - a.x, b.y - a.y, b.z - a.z, 0.0};
    const Quat u = mul(mul(q1c, d), q1);
    const double p[3] = {u.z, -u.x, -u.y};
    double rv[3];
    rotvec(mul(q1c, q2), rv);
    const double heading_err = std::atan2(p[1], p[0]);
    const double dt = planner_dt * path_pose_stride * std::max<double>(1, step_idx);
    const double lin_x = p[0] / dt, lin_y = p[1] / dt;
    const double ang_z = -rv[1] / dt;

    const double raw_vx = lin_x;
    const bool backward = raw_vx < -reverse_min_vx;
    double vx = backward ? -std::min(max_reverse_speed, -raw_vx)
                         : clip(raw_vx, 0.0, lim_.max_linear_vel);
    double vyaw = backward ? 0.0 : clip(ang_z, -lim_.max_angular_vel, lim_.max_angular_vel);
    // A turn-in-place rollout does not translate, so its bearing is float noise.
    const bool has_bearing = std::hypot(lin_x, lin_y) >= reverse_min_vx;
    if (has_bearing && !backward && std::abs(heading_err) > force_turn_heading_threshold) {
      vx = 0.0;
      vyaw = clip(heading_err, -lim_.max_angular_vel, lim_.max_angular_vel);
    } else if (has_bearing && vx > 0.0 && std::abs(heading_err) > 0.45) {
      vx = 0.0;
      vyaw = clip(1.6 * heading_err, -0.6, 0.6);
    }
    vyaw = clip(vyaw, -lim_.max_angular_vel, lim_.max_angular_vel);
    latest_ = {vx, 0.0, vyaw};
    return true;
  }

  Tick tick(double now) {
    Tick t;
    const double dt = std::max(1e-3, now - last_cmd_pub_time_);
    last_cmd_pub_time_ = now;
    // Only a tick that walked straight leaves a heading for the next to difference.
    const bool had_prev = has_bias_heading_;
    const double prev_heading = bias_heading_;
    has_bias_heading_ = false;

    if (!nav_active_) return t;
    t.publish = true;
    if (paused_) {
      prev_ = Cmd{};
      return t;
    }

    const double age = has_path_update_ ? now - last_path_update_time_ : INFINITY;
    const double stale_slow = std::max(path_stale_slow_s, path_period_ema_ * path_stale_slow_factor);
    const double stale_stop = std::max(path_stale_stop_s, path_period_ema_ * path_stale_stop_factor);
    double tvx = latest_.vx, twz = latest_.wz;
    if (age > stale_stop) {
      tvx = 0.0;
      twz = 0.0;
    } else if (age > stale_slow) {
      tvx *= 0.3;
      twz *= 0.5;
    }

    Cmd out;
    // Reverse is the planner's fixed vocabulary: passed through, not smoothed.
    if (tvx < 0.0) {
      out.vx = tvx;
      t.cmd = prev_ = out;
      return t;
    }

    const double prev_vx = prev_.vx < 0.0 ? 0.0 : prev_.vx;
    out.vx = clamp_step(tvx, prev_vx, lim_.max_linear_acc * dt);
    // Yaw is not acceleration-limited: a forced turn in place takes effect at once.
    out.wz = clip(twz, -lim_.max_angular_vel, lim_.max_angular_vel);
    out.vx = snap(out.vx, tvx, lim_.min_linear_vel, linear_engage_threshold);
    const double spin_floor = out.vx == 0.0 ? min_spin_ : lim_.min_angular_vel;
    out.wz = snap(out.wz, twz, spin_floor, angular_engage_threshold);
    if (has_pose_)
      t.bias_due = learn_yaw_bias(had_prev, prev_heading, now, dt,
                                  out.vx > 0.0 && out.wz == 0.0, out.wz);
    if (out.vx > 0.0)
      out.wz = clip(out.wz - yaw_bias_ * out.vx, -lim_.max_angular_vel, lim_.max_angular_vel);
    t.cmd = prev_ = out;
    return t;
  }

  double yaw_bias() const { return yaw_bias_; }
  const Cmd& latest() const { return latest_; }
  const Cmd& prev() const { return prev_; }
  double path_period_ema() const { return path_period_ema_; }
  double bias_settle() const { return bias_settle_; }
  bool has_bias_heading() const { return has_bias_heading_; }
  double bias_heading() const { return bias_heading_; }
  bool has_path_update() const { return has_path_update_; }
  double last_path_update_time() const { return last_path_update_time_; }

 private:
  // One tick of the bias: while told straight, it moves by the yaw odometry saw over
  // yaw_bias_metres. A turn's tail and a heading jump faster than the chassis can
  // turn are not walking. Odometry, not the path, is the reference: a
  // relocalization moves the path and would be learned as a bias.
  bool learn_yaw_bias(bool had_prev, double prev, double now, double dt, bool straight, double turn) {
    if (!straight) {
      bias_settle_ = std::max(bias_settle_, now + std::abs(turn) / max_angular_acc);
      return false;
    }
    bias_heading_ = heading(pose_);
    has_bias_heading_ = true;
    if (!had_prev || now < bias_settle_) return false;
    const double d = std::atan2(std::sin(bias_heading_ - prev), std::cos(bias_heading_ - prev));
    if (std::abs(d) > lim_.max_angular_vel * dt) return false;
    yaw_bias_ += d / yaw_bias_metres;
    if (now - bias_said_ < 5.0) return false;
    bias_said_ = now;
    return true;
  }

  Limits lim_;
  double min_spin_;
  double yaw_bias_;
  double bias_said_;
  double last_cmd_pub_time_;
  double bias_settle_ = 0.0;
  bool has_bias_heading_ = false;
  double bias_heading_ = 0.0;
  Quat pose_;
  bool has_pose_ = false;
  Cmd latest_, prev_;
  bool has_path_update_ = false;
  double last_path_update_time_ = 0.0;
  double path_period_ema_ = 0.12;
  bool paused_ = false;
  bool nav_active_ = false;
};

}  // namespace cmd_vel_control

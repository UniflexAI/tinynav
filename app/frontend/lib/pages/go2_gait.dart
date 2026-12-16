import 'dart:math' as math;
import 'dart:ui';
import '../core/models.dart';

// Display only. Inputs are observed odometry, never command velocities.
class Gait {
  double forward = 0, turn = 0, phase = 0;
  bool get moving => forward != 0 || turn != 0;
  void observe(Pose a, Pose b, double dt) {
    final delta = b.yaw - a.yaw;
    final yaw = math.atan2(math.sin(delta), math.cos(delta));
    final dx = b.x - a.x, dy = b.y - a.y;
    final mid = a.yaw + yaw / 2;
    final v = (dx * math.cos(mid) + dy * math.sin(mid)) / dt, w = yaw / dt;
    if (dt < .015 ||
        dt > .8 ||
        !v.isFinite ||
        !w.isFinite ||
        v.abs() > 2 ||
        w.abs() > 4) {
      forward = turn = 0;
      return;
    }
    forward = v.abs() < .025 ? 0 : v.clamp(-.8, .8);
    turn = w.abs() < .075 ? 0 : w.clamp(-2.0, 2.0);
  }

  void advance(double dt) {
    phase = (phase +
            dt *
                2 *
                math.pi *
                (1.1 + forward.abs() * 1.25 + turn.abs() * .32)) %
        (2 * math.pi);
  }

  // FL, FR, RL, RR. Foot velocity includes the yaw contribution at each hip.
  ({double stride, double lateral, double lift}) foot(int leg) {
    final left = leg.isEven ? 1 : -1, front = leg < 2 ? 1 : -1;
    final p = phase + (left == front ? 0 : math.pi);
    final reach = -math.cos(p) * .14;
    final v = forward - left * .142 * turn;
    final side = front * .1934 * turn;
    return (
      stride: (v * reach).clamp(-.088, .088),
      lateral: side * reach,
      lift: math.min(.055, .018 + .075 * (v.abs() + side.abs())) *
          math.max(0.0, math.sin(p)) *
          (moving ? 1 : 0)
    );
  }
}

// Two-link IK around the official home angles (+0.9, -0.9 absolute).
class LegPose {
  final double hip;
  late final double ca, sa, cb, sb, kx, kz, side;
  static final height = .426 * math.cos(.9);
  static final restX = -.213 * math.sin(.9), restZ = height / 2;
  LegPose(Gait gait, int leg) : hip = leg < 2 ? .1934 : -.1934 {
    final f = gait.foot(leg);
    final h = height - f.lift;
    final tilt = math.atan2(f.stride, h);
    final bend =
        math.acos((math.sqrt(h * h + f.stride * f.stride) / .426).clamp(0, 1));
    final a = tilt - bend + .9, b = tilt + bend - .9;
    ca = math.cos(a);
    sa = math.sin(a);
    cb = math.cos(b);
    sb = math.sin(b);
    kx = hip + restX * ca + restZ * sa;
    kz = .2875 + restX * sa - restZ * ca;
    side = f.lateral / h;
  }
  Offset move(double x, double z, bool lower) {
    final dx = x - hip - (lower ? restX : 0),
        dz = z - .2875 + (lower ? restZ : 0);
    if (lower) return Offset(kx + dx * cb - dz * sb, kz + dx * sb + dz * cb);
    return Offset(hip + dx * ca - dz * sa, .2875 + dx * sa + dz * ca);
  }
}

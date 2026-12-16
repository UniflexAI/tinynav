import 'dart:math' as math;
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/core/models.dart';
import 'package:tinynav_app/pages/go2_gait.dart';

void main() {
  const start = Pose(x: 0, y: 0, yaw: 0);
  test('forward trot alternates diagonals and stops on stationary pose', () {
    final g = Gait()
      ..observe(start, const Pose(x: .04, y: 0, yaw: 0), .1)
      ..advance(.12);
    expect(g.foot(0).lift, greaterThan(0));
    expect(g.foot(3), g.foot(0));
    expect(g.foot(1).lift, 0);
    g.observe(start, start, .1);
    expect(g.moving, false);
  });
  test('left curve lengthens outside stride and pivot moves feet laterally',
      () {
    final g = Gait()..observe(start, const Pose(x: .04, y: 0, yaw: .1), .1);
    expect(g.foot(1).stride.abs(), greaterThan(g.foot(0).stride.abs()));
    g.observe(start, const Pose(x: 0, y: 0, yaw: -.1), .1);
    expect(g.foot(0).lateral, greaterThan(0));
    g.observe(start, const Pose(x: 2, y: 0, yaw: 0), .1);
    expect(g.moving, false);
  });

  test('leg IK keeps the knee joined and reaches each commanded foot', () {
    for (final speed in [0.0, .8, -.8]) {
      for (final turn in [-2.0, 0.0, 2.0]) {
        for (int step = 0; step < 16; step++) {
          final g = Gait()
            ..forward = speed
            ..turn = turn
            ..phase = step * math.pi / 8;
          for (int leg = 0; leg < 4; leg++) {
            final pose = LegPose(g, leg);
            final target = g.foot(leg);
            final hip = Offset(pose.hip, .2875);
            final restKnee = hip + Offset(LegPose.restX, -LegPose.restZ);
            Offset knee(bool lower) =>
                pose.move(restKnee.dx, restKnee.dy, lower);
            final toe = pose.move(hip.dx, hip.dy - LegPose.height, true);
            expect((knee(true) - knee(false)).distance, lessThan(1e-8));
            expect((hip - knee(false)).distance, closeTo(.213, 1e-8));
            expect((toe - knee(true)).distance, closeTo(.213, 1e-8));
            expect(toe.dx - hip.dx, closeTo(target.stride, 1e-8));
            expect(
                toe.dy - hip.dy + LegPose.height, closeTo(target.lift, 1e-8));
            expect(
                pose.side * (hip.dy - toe.dy), closeTo(target.lateral, 1e-8));
          }
        }
      }
    }
  });
}

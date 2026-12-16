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
}

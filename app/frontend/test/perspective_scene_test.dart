import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/core/models.dart';
import 'package:tinynav_app/pages/perspective_scene.dart';

void main() {
  test('surface palette stops at floor and 60 cm', () {
    expect(elevationInk(-.2, 1), const Color(0xff10cfc0));
    expect(elevationInk(.28, 1), const Color(0xffe6ec70));
    expect(elevationInk(1.5, 1), const Color(0xffbf86fa));
    expect(elevationInk(.14, .3).computeLuminance(),
        lessThan(elevationInk(.14, 1).computeLuminance()));
  });
  test('proximity uses offset footprint edges and corners', () {
    const body = Rect.fromLTRB(-.15, -.2, .15, .4);
    expect(occGap(const Offset(.15, .4), body), closeTo(0, 1e-9));
    expect(occGap(const Offset(.45, .8), body), closeTo(.5, 1e-9));
    expect(occTint(.30, 1), const Color(0xffff8273));
    expect(occTint(.80, 1), const Color(0xffffd26c));
    expect(occTint(.81, 1), const Color(0xff80e0e2));
    expect(occTint(2, 1), const Color(0xff96b4cf));
  });
  testWidgets('Perspective indicates missing, live, hidden and stale data',
      (tester) async {
    const frame = PlanningState(
      localized: false,
      trajectory: [TrajPoint(0, 0), TrajPoint(1, 0)],
      globalPath: [],
      odomPose: Pose(x: 0, y: 0, yaw: 0, z: .5),
      voxelPoints: [VoxelPoint(1, .2, .25)],
    );
    Future<void> show(
            {PlanningState? data, bool live = true, bool plan = true}) =>
        tester.pumpWidget(MaterialApp(
            home: Scaffold(
                body: PerspectiveScene(
                    frame: data,
                    obstacles: true,
                    path: true,
                    plan: plan,
                    hull: true,
                    live: live,
                    enabled: true,
                    fill: false))));
    await show();
    expect(find.text('Waiting for pose'), findsOneWidget);
    await show(data: frame);
    expect(find.text('Local trajectory'), findsOneWidget);
    await tester.drag(find.byType(PerspectiveScene), const Offset(130, 0));
    await tester.pump(const Duration(milliseconds: 400));
    await show(data: frame, plan: false);
    expect(find.text('Trajectory hidden'), findsOneWidget);
    await show(data: frame, live: false);
    expect(find.text('Map stale'), findsOneWidget);
  });
}

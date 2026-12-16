import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/core/models.dart';
import 'package:tinynav_app/pages/perspective_scene.dart';
import 'package:tinynav_app/pages/occ_surface.dart';

void main() {
  List<double> gaps(List<VoxelPoint> points) {
    final g = <double>[];
    visitTiles(
        OccSurface(points, .05),
        const Rect.fromLTRB(-.15, -.30, .15, .30),
        1.0,
        Offset.new,
        (_, gap) => g.add(gap));
    return g;
  }

  test('only Go2 camera-relative band contributes proximity alerts', () {
    for (final z in [.6, 1.0, 1.4]) {
      expect(gaps([VoxelPoint(.2, 0, z)]).every((v) => v < .30), isTrue);
    }
    for (final z in [.55, 1.45, 3.0]) {
      expect(gaps([VoxelPoint(.2, 0, z)]).every((v) => v.isInfinite), isTrue);
    }
  });
  test('middle of long wall is near even when both ends are far', () {
    final row = [for (int i = -50; i <= 50; i++) VoxelPoint(i * .05, .45, 1)];
    final distances = gaps(row);
    expect(distances.any((v) => v < .3), isTrue);
    expect(distances.any((v) => v.isInfinite), isTrue);
    expect(gaps([for (final p in row) VoxelPoint(p.x, 3, 1)]), hasLength(6));
  });
  test('near plane clips crossing faces and drops fully hidden faces', () {
    ViewPoint v(double x, double y) => (xy: Offset(x, y), z: x, distance: x);
    final face = [v(0, 0), v(1, 0), v(1, 1), v(0, 1)];
    final out = clipNear(face);
    expect(out, hasLength(4));
    expect(out.every((p) => p.distance >= .65 && p.z >= .65), isTrue);
    expect(clipNear([v(0, 0), v(.5, 0), v(.5, 1)]), isEmpty);
    expect(clipNear([v(0, 0), v(1, 0), v(1, 1), v(.9, 1)]), hasLength(5));
  });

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

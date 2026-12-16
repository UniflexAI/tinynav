import 'package:flutter/gestures.dart';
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
  const frame = PlanningState(
    localized: false,
    trajectory: [TrajPoint(0, 0), TrajPoint(1, 0)],
    globalPath: [],
    odomPose: Pose(x: 0, y: 0, yaw: 0, z: .5),
    voxelPoints: [VoxelPoint(1, .2, .25)],
  );

  Widget scene() => const MaterialApp(
      home: Scaffold(
          body: PerspectiveScene(
              frame: frame,
              obstacles: true,
              path: true,
              plan: true,
              hull: true,
              fill: false)));
  testWidgets('world skips identical telemetry but follows visible changes',
      (tester) async {
    Future<CustomPainter> draw(
        {double x = 0,
        double target = 1,
        double end = 1,
        double voxel = 1,
        double stamp = 0}) async {
      await tester.pumpWidget(MaterialApp(
          home: Scaffold(
              body: PerspectiveScene(
                  frame: PlanningState(
                      localized: false,
                      globalPath: const [],
                      trajectory: [const TrajPoint(0, 0), TrajPoint(end, 0)],
                      odomPose:
                          Pose(x: x, y: 0, z: .5, yaw: 0, timestamp: stamp),
                      navTargetPose: TrajPoint(target, 0),
                      voxelPoints: [VoxelPoint(voxel, .2, .25)]),
                  obstacles: true,
                  path: true,
                  plan: true,
                  hull: true,
                  fill: false))));
      final paints = find.descendant(
          of: find.byType(PerspectiveScene),
          matching: find.byType(CustomPaint));
      return tester.widget<CustomPaint>(paints.first).painter!;
    }

    await draw();
    final base = await draw();
    expect((await draw(stamp: 2)).shouldRepaint(base), isFalse);
    expect((await draw(x: .1)).shouldRepaint(base), isTrue);
    expect((await draw(target: 2)).shouldRepaint(base), isTrue);
    expect((await draw(end: 2)).shouldRepaint(base), isTrue);
    expect((await draw(voxel: .7)).shouldRepaint(base), isTrue);
  });
  testWidgets('wheel and scale signals zoom, clamp, and reset', (tester) async {
    await tester.pumpWidget(scene());
    final view = find.byType(PerspectiveScene);
    final center = tester.getCenter(view);
    double zoom() => (tester.state(view) as dynamic).scale as double;
    Future<void> wheel(double dy) async {
      tester.binding.handlePointerEvent(
          PointerScrollEvent(position: center, scrollDelta: Offset(0, dy)));
      await tester.pump();
    }

    await wheel(-120);
    expect(zoom(), greaterThan(1));
    await wheel(10000);
    expect(zoom(), .65);
    tester.binding
        .handlePointerEvent(PointerScaleEvent(position: center, scale: 5));
    await tester.pump();
    expect(zoom(), 2.2);
    await tester.tapAt(center);
    await tester.pump(const Duration(milliseconds: 80));
    await tester.tapAt(center);
    await tester.pump();
    expect(zoom(), 1);
    await tester.pump(const Duration(milliseconds: 400));
    final a =
        await tester.startGesture(center - const Offset(50, 0), pointer: 7);
    final b =
        await tester.startGesture(center + const Offset(50, 0), pointer: 8);
    for (int i = 0; i < 4; i++) {
      await a.moveBy(const Offset(-12, 0));
      await b.moveBy(const Offset(12, 0));
      await tester.pump();
    }
    await a.up();
    await b.up();
    await tester.pump(const Duration(milliseconds: 400));
    expect(zoom(), greaterThan(1));
  });
  testWidgets('compact OCC keeps labels clear of each other and controls',
      (tester) async {
    addTearDown(() => tester.binding.setSurfaceSize(null));
    for (final size in [
      const Size(280, 160),
      const Size(320, 204),
      const Size(390, 260),
      const Size(640, 180)
    ]) {
      await tester.binding.setSurfaceSize(size);
      await tester.pumpWidget(scene());
      await tester.pump();
      final note = tester.getRect(find.text('Local trajectory'));
      expect(note.bottom, lessThan(size.height - 48));
      final warning = find.textContaining('30 cm', findRichText: true);
      expect(warning, findsOneWidget);
      {
        final bounds = tester.getRect(warning);
        expect(bounds.left, greaterThan(note.right + 12));
        expect(bounds.bottom, lessThan(size.height - 48));
      }
      if (size.height < 210) expect(find.text('Low  '), findsNothing);
      expect(tester.takeException(), isNull);
    }
  });
  testWidgets('Perspective indicates missing, live, hidden and stale data',
      (tester) async {
    Future<void> show(
            {PlanningState? data, bool obstacles = true, bool plan = true}) =>
        tester.pumpWidget(MaterialApp(
            home: Scaffold(
                body: PerspectiveScene(
                    frame: data,
                    obstacles: obstacles,
                    path: true,
                    plan: plan,
                    hull: true,
                    fill: false))));
    await show();
    expect(find.text('Waiting for pose'), findsOneWidget);
    await show(data: frame);
    expect(find.text('Local trajectory'), findsOneWidget);
    await tester.drag(find.byType(PerspectiveScene), const Offset(130, 0));
    await tester.pump(const Duration(milliseconds: 400));
    await show(data: frame, plan: false);
    expect(find.text('Trajectory hidden'), findsOneWidget);
    await show(data: frame, obstacles: false);
    expect(find.text('Obstacles hidden'), findsOneWidget);
  });
}

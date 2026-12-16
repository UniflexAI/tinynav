import 'dart:async';
import 'package:flutter/gestures.dart';
import 'go2_view.dart';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import '../core/models.dart';
import 'occ_surface.dart';
import 'dart:ui' as ui;

part 'occ_projection.dart';

// Horizontal gap to the displayed footprint, independent of camera orbit.
double occGap(Offset p, Rect body) {
  final dx = math.max(0.0, (p.dx - body.center.dx).abs() - body.width / 2);
  final dy = math.max(0.0, (p.dy - body.center.dy).abs() - body.height / 2);
  return math.sqrt(dx * dx + dy * dy);
}

// Relative to the Go2 display band, not an estimated ground plane.
Color elevationInk(double z, double light) {
  const stops = [0.0, .14, .28, .43, .60];
  const inks = [0xff10cfc0, 0xff79edab, 0xffe6ec70, 0xffff9957, 0xffbf86fa];
  Color ink = Color(inks.last);
  for (int i = 1; i < stops.length; i++) {
    if (z <= stops[i]) {
      ink = Color.lerp(Color(inks[i - 1]), Color(inks[i]),
          ((z - stops[i - 1]) / (stops[i] - stops[i - 1])).clamp(0, 1))!;
      break;
    }
  }
  return Color.lerp(const Color(0xff09233a), ink, .58 + .42 * light)!;
}

class PerspectiveScene extends StatefulWidget {
  final PlanningState? frame;
  final bool obstacles, path, plan, hull, live, enabled, fill;
  const PerspectiveScene(
      {super.key,
      required this.frame,
      required this.obstacles,
      required this.path,
      required this.plan,
      required this.hull,
      required this.live,
      required this.enabled,
      required this.fill});
  @override
  State<PerspectiveScene> createState() => _SceneState();
}

class _SceneState extends State<PerspectiveScene> {
  Go2View? dog;
  final frames = ValueNotifier<int>(0);
  final clock = Stopwatch()..start();
  Timer? steps;
  Pose? previous;
  double last = 0, tick = 0;
  double get now => clock.elapsedMicroseconds / 1e6;
  void rest() {
    steps?.cancel();
    steps = null;
    final gait = dog?.gait;
    if (gait != null) {
      gait.forward = gait.turn = 0;
      frames.value++;
    }
  }

  @override
  void didUpdateWidget(PerspectiveScene old) {
    super.didUpdateWidget(old);
    _updateGeometry();
    final p = widget.frame?.odomPose, a = previous;
    final model = dog;
    if (p == null || !widget.live || model == null) {
      previous = null;
      rest();
      return;
    }
    final t = now;
    if (a != null) {
      if (identical(p, a) ||
          (p.timestamp != null &&
              p.timestamp == a.timestamp &&
              p.x == a.x &&
              p.y == a.y &&
              p.yaw == a.yaw)) return;
      if (t - last < .04) return;
      final dt = (p.timestamp ?? 0) - (a.timestamp ?? 0);
      model.gait.observe(a, p, dt > 0 && dt < 1 ? dt : t - last);
      if (!model.gait.moving) {
        rest();
      } else if (steps == null) {
        tick = t;
        steps = Timer.periodic(const Duration(milliseconds: 50), (_) {
          final n = now;
          if (n - last > .55) {
            rest();
            previous = null;
            return;
          }
          model.gait.advance((n - tick).clamp(0, .1));
          tick = n;
          frames.value++;
        });
      }
    }
    previous = p;
    last = t;
  }

  @override
  void initState() {
    super.initState();
    _updateGeometry();
    Go2View.load().then((v) {
      if (mounted) {
        setState(() => dog = v);
      } else {
        v.dispose();
      }
    }, onError: (Object e) {
      debugPrint('Go2 mesh unavailable: $e');
    });
  }

  @override
  void dispose() {
    steps?.cancel();
    frames.dispose();
    dog?.dispose();
    super.dispose();
  }

  List<VoxelPoint>? _points;
  OccSurface? _surface;
  // Repeated snapshots contain fresh lists even when the cloud is unchanged.
  bool _sameCloud(List<VoxelPoint> next) {
    final last = _points;
    if (identical(last, next)) return true;
    if (last == null || last.length != next.length) return false;
    for (var i = 0; i < next.length; i++) {
      final a = last[i], b = next[i];
      if (a.x != b.x || a.y != b.y || a.z != b.z) return false;
    }
    return true;
  }

  void _updateGeometry() {
    final p = widget.frame;
    final step = p?.gridInfo?.resolution ?? .05;
    if (!widget.enabled ||
        !widget.obstacles ||
        p == null ||
        !step.isFinite ||
        step <= 0) {
      _surface = null;
      _points = null;
      return;
    }
    if (_surface?.step != step || !_sameCloud(p.voxelPoints)) {
      _points = p.voxelPoints;
      _surface = OccSurface(p.voxelPoints, step);
    }
  }

  double orbit = 0, scale = 1, base = 1;

  void _onSignal(PointerSignalEvent event) {
    final factor = switch (event) {
      PointerScrollEvent e => math.exp(-e.scrollDelta.dy / 500),
      PointerScaleEvent e => e.scale,
      _ => 1.0,
    };
    if (factor == 1 || factor.isNaN) return;
    GestureBinding.instance.pointerSignalResolver.register(event, (_) {
      setState(() => scale = (scale * factor).clamp(.65, 2.2));
    });
  }

  @override
  Widget build(BuildContext context) {
    final p = widget.frame;
    final planned = widget.plan &&
        widget.live &&
        widget.enabled &&
        (p?.trajectory.length ?? 0) > 1;
    final note = p?.odomPose == null
        ? 'Waiting for pose'
        : !widget.enabled
            ? 'Local map off'
            : !widget.live
                ? 'Map stale'
                : !widget.obstacles
                    ? 'Obstacles hidden'
                    : p!.voxelPoints.isEmpty || p.odomPose?.z == null
                        ? 'Waiting for voxels'
                        : planned
                            ? 'Local trajectory'
                            : widget.plan
                                ? 'No trajectory'
                                : 'Trajectory hidden';
    return Listener(
        onPointerSignal: _onSignal,
        child: GestureDetector(
            onScaleStart: (_) => base = scale,
            onScaleUpdate: (d) => setState(() {
                  orbit += d.focalPointDelta.dx * .008;
                  scale = (base * d.scale).clamp(.65, 2.2);
                }),
            onDoubleTap: () => setState(() {
                  orbit = 0;
                  scale = 1;
                }),
            child: LayoutBuilder(builder: (context, constraints) {
              final half = math.max(0.0, constraints.maxWidth / 2 - 18);
              return Stack(fit: StackFit.expand, children: [
                RepaintBoundary(
                    child: CustomPaint(
                        painter: _World(dog, widget, _surface, orbit,
                            scale * (widget.fill ? 1.2 : 1)))),
                if (dog != null && p?.odomPose != null)
                  IgnorePointer(
                      child: RepaintBoundary(
                          child: CustomPaint(
                              painter: DogLayer(
                                  dog!,
                                  scale * (widget.fill ? 1.2 : 1),
                                  orbit,
                                  frames)))),
                if (constraints.maxHeight >= 210 &&
                    constraints.maxWidth >= 300 &&
                    widget.live &&
                    widget.enabled &&
                    widget.obstacles &&
                    p?.voxelPoints.isNotEmpty == true)
                  const Positioned(
                      right: 12,
                      bottom: 92,
                      child: IgnorePointer(
                          child: DecoratedBox(
                              decoration: BoxDecoration(
                                  color: Color(0xd5101927),
                                  borderRadius:
                                      BorderRadius.all(Radius.circular(12))),
                              child: Padding(
                                  padding: EdgeInsets.symmetric(
                                      horizontal: 10, vertical: 6),
                                  child: Row(
                                      mainAxisSize: MainAxisSize.min,
                                      children: [
                                        Text('Low  ',
                                            style: TextStyle(
                                                color: Colors.white,
                                                fontSize: 11)),
                                        DecoratedBox(
                                            decoration: BoxDecoration(
                                                borderRadius: BorderRadius.all(
                                                    Radius.circular(3)),
                                                gradient:
                                                    LinearGradient(colors: [
                                                  Color(0xff10cfc0),
                                                  Color(0xff79edab),
                                                  Color(0xffe6ec70),
                                                  Color(0xffff9957),
                                                  Color(0xffbf86fa)
                                                ])),
                                            child:
                                                SizedBox(width: 82, height: 6)),
                                        Text('  High',
                                            style: TextStyle(
                                                color: Colors.white,
                                                fontSize: 11))
                                      ]))))),
                if (widget.live &&
                    widget.enabled &&
                    widget.obstacles &&
                    p?.odomPose != null)
                  Positioned(
                      right: 12,
                      bottom: 56,
                      width: half,
                      child: const FittedBox(
                          fit: BoxFit.scaleDown,
                          alignment: Alignment.centerRight,
                          child: IgnorePointer(
                              child: DecoratedBox(
                                  decoration: BoxDecoration(
                                      color: Color(0xd5101927),
                                      borderRadius: BorderRadius.all(
                                          Radius.circular(12))),
                                  child: Padding(
                                      padding: EdgeInsets.symmetric(
                                          horizontal: 9, vertical: 7),
                                      child: Text.rich(TextSpan(
                                          style: TextStyle(
                                              fontSize: 11,
                                              color: Colors.white),
                                          children: [
                                            TextSpan(
                                                text: '▣ ',
                                                style: TextStyle(
                                                    color: Color(0xffff7068))),
                                            TextSpan(text: '≤30 cm   '),
                                            TextSpan(
                                                text: '▣ ',
                                                style: TextStyle(
                                                    color: Color(0xffffbe53))),
                                            TextSpan(text: '≤80 cm'),
                                          ]))))))),
                Positioned(
                    left: 14,
                    bottom: 56,
                    width: half,
                    child: FittedBox(
                        fit: BoxFit.scaleDown,
                        alignment: Alignment.centerLeft,
                        child: IgnorePointer(
                            child: DecoratedBox(
                                decoration: BoxDecoration(
                                    color: const Color(0xD5101927),
                                    borderRadius: BorderRadius.circular(12),
                                    border: Border.all(color: Colors.white12)),
                                child: Padding(
                                    padding: const EdgeInsets.symmetric(
                                        horizontal: 11, vertical: 7),
                                    child: Row(
                                        mainAxisSize: MainAxisSize.min,
                                        children: [
                                          Icon(
                                              planned
                                                  ? Icons.route
                                                  : Icons.layers_outlined,
                                              size: 15,
                                              color: planned
                                                  ? Colors.lightBlueAccent
                                                  : Colors.white60),
                                          const SizedBox(width: 6),
                                          Text(note,
                                              style: const TextStyle(
                                                  color: Colors.white,
                                                  fontSize: 12)),
                                        ])))))),
              ]);
            })));
  }
}

class _World extends CustomPainter {
  final PerspectiveScene scene;
  final double orbit, zoom;
  final OccSurface? surface;
  final Go2View? dog;
  _World(this.dog, this.scene, this.surface, this.orbit, this.zoom);
  @override
  bool shouldRepaint(_World old) =>
      old.dog != dog ||
      old.scene != scene ||
      old.orbit != orbit ||
      old.zoom != zoom;
  @override
  void paint(Canvas canvas, Size size) {
    final bounds = Offset.zero & size;
    canvas.save();
    canvas.clipRect(bounds);
    // Reference lattice only. No inferred floor occupancy.
    canvas.drawRect(
        bounds,
        Paint()
          ..shader = const LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [
                Color(0xff09172c),
                Color(0xff153247),
                Color(0xff217174),
                Color(0xff174859)
              ],
              stops: [
                0,
                .22,
                .70,
                1
              ]).createShader(bounds));
    final data = scene.frame, pose = data?.odomPose;
    if (pose == null || data == null) {
      canvas.restore();
      return;
    }
    final c = math.cos(pose.yaw), s = math.sin(pose.yaw);
    // Local coordinates: right, forward. The pose may be on the camera.
    Offset local(double x, double y) {
      final dx = x - pose.x, dy = y - pose.y;
      return Offset(s * dx - c * dy, c * dx + s * dy);
    }

    final fp = [for (final p in data.footprint) local(p.x, p.y)];
    final box =
        fp.length >= 3 && scene.enabled ? (Path()..addPolygon(fp, true)) : null;
    final rect = box?.getBounds() ?? const Rect.fromLTWH(-.16, -.31, .32, .62);
    final mid = rect.center;
    final co = math.cos(orbit), si = math.sin(orbit);
    final unit = size.shortestSide * .455 * zoom;
    double depth(Offset a) => (a.dy - mid.dy) * co + (a.dx - mid.dx) * si;
    Offset project(Offset a, [double z = 0]) {
      final f = depth(a), r = (a.dx - mid.dx) * co - (a.dy - mid.dy) * si;
      final k = unit * 3.1 / math.max(.65, 3.1 + .854 * f - .52 * z);
      return Offset(size.width * .5 + r * k,
          size.height * .635 - (f * .52 + z * .854) * k);
    }

    final pen = Paint()
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    void line(Offset a, Offset b, int color, double width) {
      canvas.drawLine(
          a,
          b,
          pen
            ..color = Color(color)
            ..strokeWidth = width);
    }

    void poly(List<Offset> v, int color) {
      canvas.drawPath(
          Path()..addPolygon(v, true), Paint()..color = Color(color));
    }

    final lattice = Path(), major = Path();
    Offset at(double r, double f) =>
        project(mid + Offset(r * co + f * si, f * co - r * si));
    void ruled(Offset a, Offset b, bool strong) {
      (strong ? major : lattice)
        ..moveTo(a.dx, a.dy)
        ..lineTo(b.dx, b.dy);
    }

    for (int i = -60; i <= 60; i++) {
      ruled(at(i * .1, -1.8), at(i * .1, 6), i % 5 == 0);
      if (i >= -18) ruled(at(-6, i * .1), at(6, i * .1), i % 5 == 0);
    }
    canvas.drawPath(
        lattice,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = .65
          ..color = const Color(0x387cdbc9));
    canvas.drawPath(
        major,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 1
          ..color = const Color(0x6689eddf));
    canvas.drawRect(
        bounds,
        Paint()
          ..shader = const LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [Color(0xff09172c), Color(0xe609172c), Color(0x0009172c)],
              stops: [0, .105, .30]).createShader(bounds));
    final grid = data.gridInfo;
    if (grid != null && scene.enabled) {
      final corners = [
        for (final o in [
          Offset.zero,
          Offset(grid.width * grid.resolution, 0),
          Offset(grid.width * grid.resolution, grid.height * grid.resolution),
          Offset(0, grid.height * grid.resolution)
        ])
          project(local(grid.originX + o.dx, grid.originY + o.dy))
      ];
      poly(corners, 0x1316d8ba);
      for (int i = 0; i < 4; i++) {
        line(corners[i], corners[(i + 1) % 4], 0x4899f3d9, 1);
      }
    }
    void route(List<TrajPoint> pts, bool bright) {
      if (pts.length < 2) return;
      final path = Path();
      bool start = true;
      for (final p in pts) {
        final a = local(p.x, p.y);
        if (3.1 + .854 * depth(a) < .66) {
          start = true;
          continue;
        }
        final b = project(a, .012);
        if (start) {
          path.moveTo(b.dx, b.dy);
          start = false;
        } else {
          path.lineTo(b.dx, b.dy);
        }
      }
      void stroke(int ink, double width) => canvas.drawPath(
          path,
          Paint()
            ..color = Color(ink)
            ..style = PaintingStyle.stroke
            ..strokeWidth = width
            ..strokeCap = StrokeCap.round
            ..strokeJoin = StrokeJoin.round);
      if (bright) {
        stroke(0x502c9bff, 20);
        stroke(0xff196aff, 9);
        stroke(0xff93ebff, 3);
      } else {
        stroke(0xffecf5ff, 2);
      }
    }

    if (scene.path) route(data.globalPath, false);
    if (scene.plan && scene.live && scene.enabled) route(data.trajectory, true);
    final mesh = surface;
    if (mesh != null && pose.z != null) {
      paintOccupancy(
          canvas, mesh, pose.z!, rect, local, depth, project, scene.live);
    }
    if (scene.hull && box != null) {
      final outline = Path()
        ..addPolygon(fp.map((p) => project(p)).toList(), true);
      canvas.drawPath(outline, Paint()..color = const Color(0x225cdcff));
      canvas.drawPath(
          outline,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.4
            ..color = const Color(0xbb90ffed));
    }
    for (final mark in [data.navTargetPose]) {
      if (mark == null || !scene.live || !scene.enabled) continue;
      final at = local(mark.x, mark.y);
      if (3.1 + .854 * depth(at) < .65) continue;
      canvas.drawCircle(
          project(at),
          7,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = 3
            ..color = Colors.orange);
    }
    if (dog == null) {
      canvas.drawPath(
          Path()
            ..addPolygon([
              project(mid + const Offset(0, .15)),
              project(mid + const Offset(-.09, -.08)),
              project(mid + const Offset(.09, -.08)),
            ], true),
          Paint()..color = Colors.cyanAccent);
      canvas.restore();
      return;
    }
    final shadow = Paint()
      ..color = const Color(0x88050913)
      ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 6);
    canvas.drawOval(
        Rect.fromCenter(
            center: project(mid),
            width: rect.width * unit,
            height: rect.height * unit * .6),
        shadow);
    canvas.restore();
  }
}

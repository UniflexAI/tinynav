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

const _palette = [
  Color(0xff10cfc0),
  Color(0xff79edab),
  Color(0xffe6ec70),
  Color(0xffff9957),
  Color(0xffbf86fa)
];

// Relative to the Go2 display band, not an estimated ground plane.
Color elevationInk(double z, double light) {
  const stops = [0.0, .14, .28, .43, .60];
  Color ink = _palette.last;
  for (int i = 1; i < stops.length; i++) {
    if (z <= stops[i]) {
      ink = Color.lerp(_palette[i - 1], _palette[i],
          ((z - stops[i - 1]) / (stops[i] - stops[i - 1])).clamp(0, 1))!;
      break;
    }
  }
  return Color.lerp(const Color(0xff09233a), ink, .58 + .42 * light)!;
}

class PerspectiveScene extends StatefulWidget {
  final PlanningState? frame;
  final bool obstacles, path, plan, hull, fill;
  const PerspectiveScene(
      {super.key,
      required this.frame,
      required this.obstacles,
      required this.path,
      required this.plan,
      required this.hull,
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
    if (p == null || model == null) {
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
              p.yaw == a.yaw)) {
        return;
      }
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
    if (!widget.obstacles || p == null || !step.isFinite || step <= 0) {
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
    final planned = widget.plan && (p?.trajectory.length ?? 0) > 1;
    final zoom = scale * (widget.fill ? 1.2 : 1);
    final note = switch (p) {
      _ when p?.odomPose == null => 'Waiting for pose',
      _ when !widget.obstacles => 'Obstacles hidden',
      _ when p!.voxelPoints.isEmpty || p.odomPose?.z == null =>
        'Waiting for voxels',
      _ when !widget.plan => 'Trajectory hidden',
      _ => planned ? 'Local trajectory' : 'No trajectory',
    };
    final status = Row(mainAxisSize: MainAxisSize.min, children: [
      Icon(planned ? Icons.route : Icons.layers_outlined,
          size: 15, color: planned ? Colors.lightBlueAccent : Colors.white60),
      const SizedBox(width: 6),
      Text(note, style: const TextStyle(color: Colors.white, fontSize: 12)),
    ]);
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
                        painter: _World(dog, widget, _surface, orbit, zoom))),
                if (dog != null && p?.odomPose != null)
                  IgnorePointer(
                      child: RepaintBoundary(
                          child: CustomPaint(
                              painter: DogLayer(dog!, zoom, orbit, frames)))),
                if (constraints.maxHeight >= 210 &&
                    constraints.maxWidth >= 300 &&
                    widget.obstacles &&
                    p?.voxelPoints.isNotEmpty == true)
                  Positioned(
                      right: 12,
                      bottom: 92,
                      child: _badge(_heightLegend, 10, 6)),
                if (widget.obstacles && p?.odomPose != null)
                  _lowerBadge(_badge(_gapLegend, 9, 7), half, right: true),
                _lowerBadge(
                    _badge(status, 11, 7,
                        border: Border.all(color: Colors.white12)),
                    half),
              ]);
            })));
  }
}

Widget _lowerBadge(Widget child, double width, {bool right = false}) =>
    Positioned(
        left: right ? null : 14,
        right: right ? 12 : null,
        bottom: 56,
        width: width,
        child: FittedBox(
            fit: BoxFit.scaleDown,
            alignment: right ? Alignment.centerRight : Alignment.centerLeft,
            child: child));

Widget _badge(Widget child, double x, double y, {Border? border}) =>
    IgnorePointer(
        child: DecoratedBox(
            decoration: BoxDecoration(
                color: const Color(0xd5101927),
                borderRadius: BorderRadius.circular(12),
                border: border),
            child: Padding(
                padding: EdgeInsets.symmetric(horizontal: x, vertical: y),
                child: child)));

const _legendStyle = TextStyle(fontSize: 11, color: Colors.white);
const _heightLegend = Row(mainAxisSize: MainAxisSize.min, children: [
  Text('Low  ', style: _legendStyle),
  DecoratedBox(
      decoration: BoxDecoration(
          borderRadius: BorderRadius.all(Radius.circular(3)),
          gradient: LinearGradient(colors: _palette)),
      child: SizedBox(width: 82, height: 6)),
  Text('  High', style: _legendStyle),
]);
const _gapLegend = Text.rich(TextSpan(style: _legendStyle, children: [
  TextSpan(text: '▣ ', style: TextStyle(color: Color(0xffff7068))),
  TextSpan(text: '≤30 cm   '),
  TextSpan(text: '▣ ', style: TextStyle(color: Color(0xffffbe53))),
  TextSpan(text: '≤80 cm'),
]));

bool _samePath(List<TrajPoint> a, List<TrajPoint> b) {
  if (identical(a, b)) return true;
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i].x != b[i].x || a[i].y != b[i].y) return false;
  }
  return true;
}

class _World extends CustomPainter {
  final PerspectiveScene scene;
  final double orbit, zoom;
  final OccSurface? surface;
  final Go2View? dog;
  _World(this.dog, this.scene, this.surface, this.orbit, this.zoom);
  // Only compare fields drawn here. New timestamps need not repaint a stationary scene.
  @override
  bool shouldRepaint(covariant _World old) {
    if (old.dog != dog ||
        old.orbit != orbit ||
        old.zoom != zoom ||
        old.surface != surface ||
        old.scene.hull != scene.hull ||
        old.scene.plan != scene.plan ||
        old.scene.path != scene.path) {
      return true;
    }
    final a = old.scene.frame, b = scene.frame;
    if (identical(a, b)) return false;
    if (a == null || b == null) return true;
    final p = a.odomPose, q = b.odomPose, g = a.gridInfo, h = b.gridInfo;
    return (p?.x, p?.y, p?.z, p?.yaw) != (q?.x, q?.y, q?.z, q?.yaw) ||
        (g?.originX, g?.originY, g?.width, g?.height, g?.resolution) !=
            (h?.originX, h?.originY, h?.width, h?.height, h?.resolution) ||
        (a.navTargetPose?.x, a.navTargetPose?.y) !=
            (b.navTargetPose?.x, b.navTargetPose?.y) ||
        !_samePath(a.footprint, b.footprint) ||
        (scene.path && !_samePath(a.globalPath, b.globalPath)) ||
        (scene.plan && !_samePath(a.trajectory, b.trajectory));
  }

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
    final box = fp.length >= 3 ? (Path()..addPolygon(fp, true)) : null;
    final rect = box?.getBounds() ?? const Rect.fromLTWH(-.16, -.31, .32, .62);
    final mid = rect.center;
    final co = math.cos(orbit), si = math.sin(orbit);
    final unit = size.shortestSide * .455 * zoom;
    double depth(Offset a) => (a.dy - mid.dy) * co + (a.dx - mid.dx) * si;
    Offset project(Offset a, [double z = 0]) {
      final f = depth(a), r = (a.dx - mid.dx) * co - (a.dy - mid.dy) * si;
      final k = unit * 3.1 / math.max(_nearPlane, 3.1 + .854 * f - .52 * z);
      return Offset(size.width * .5 + r * k,
          size.height * .635 - (f * .52 + z * .854) * k);
    }

    Paint stroke(int ink, double width, {bool round = false}) => Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = width
      ..strokeCap = round ? StrokeCap.round : StrokeCap.butt
      ..strokeJoin = round ? StrokeJoin.round : StrokeJoin.miter
      ..color = Color(ink);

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
    canvas.drawPath(lattice, stroke(0x387cdbc9, .65));
    canvas.drawPath(major, stroke(0x6689eddf, 1));
    canvas.drawRect(
        bounds,
        Paint()
          ..shader = const LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [Color(0xff09172c), Color(0xe609172c), Color(0x0009172c)],
              stops: [0, .105, .30]).createShader(bounds));
    final grid = data.gridInfo;
    if (grid != null) {
      final corners = [
        for (final o in [
          Offset.zero,
          Offset(grid.width * grid.resolution, 0),
          Offset(grid.width * grid.resolution, grid.height * grid.resolution),
          Offset(0, grid.height * grid.resolution)
        ])
          project(local(grid.originX + o.dx, grid.originY + o.dy))
      ];
      canvas.drawPath(Path()..addPolygon(corners, true),
          Paint()..color = const Color(0x1316d8ba));
      final edge = stroke(0x4899f3d9, 1, round: true);
      for (int i = 0; i < 4; i++) {
        canvas.drawLine(corners[i], corners[(i + 1) % 4], edge);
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
      void trace(int ink, double width) =>
          canvas.drawPath(path, stroke(ink, width, round: true));
      if (bright) {
        trace(0x502c9bff, 20);
        trace(0xff196aff, 9);
        trace(0xff93ebff, 3);
      } else {
        trace(0xffecf5ff, 2);
      }
    }

    if (scene.path) route(data.globalPath, false);
    if (scene.plan) route(data.trajectory, true);
    final mesh = surface;
    if (mesh != null && pose.z != null) {
      paintOccupancy(canvas, mesh, pose.z!, rect, local, depth, project);
    }
    if (scene.hull && box != null) {
      final outline = Path()
        ..addPolygon(fp.map((p) => project(p)).toList(), true);
      canvas.drawPath(outline, Paint()..color = const Color(0x225cdcff));
      canvas.drawPath(outline, stroke(0xbb90ffed, 1.4));
    }
    final mark = data.navTargetPose;
    if (mark != null) {
      final at = local(mark.x, mark.y);
      if (3.1 + .854 * depth(at) >= _nearPlane) {
        canvas.drawCircle(project(at), 7, stroke(0xffff9800, 3));
      }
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

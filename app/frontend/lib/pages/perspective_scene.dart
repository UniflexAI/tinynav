import 'dart:async';
import 'go2_view.dart';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import '../core/models.dart';
import 'occ_surface.dart';
import 'dart:ui' as ui;

// Horizontal gap to the displayed footprint, independent of camera orbit.
double occGap(Offset p, Rect body) {
  final dx = math.max(0.0, (p.dx - body.center.dx).abs() - body.width / 2);
  final dy = math.max(0.0, (p.dy - body.center.dy).abs() - body.height / 2);
  return math.sqrt(dx * dx + dy * dy);
}

Color occTint(double gap, double strength) {
  Color tone(int dark, int light) =>
      Color.lerp(Color(dark), Color(light), strength)!;
  if (gap <= .30) return tone(0xffb42740, 0xffff8273);
  if (gap <= .80) return tone(0xffad5615, 0xffffd26c);
  if (gap <= 1.6) return tone(0xff216578, 0xff80e0e2);
  return tone(0xff354d69, 0xff96b4cf);
}

// Height above the local floor. The hottest hue is reserved for proximity.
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
  final List<OccBlock>? blocks;

  /// Optional planar occupancy from recordings without a 3D cloud.
  final List<TrajPoint> planarCells;
  final bool driving;
  final bool obstacles, path, plan, hull, live, enabled, fill;
  const PerspectiveScene(
      {super.key,
      required this.frame,
      this.driving = false,
      this.blocks,
      this.planarCells = const [],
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
  List<OccBlock>? _blocks;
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

  OccSurface? _geometry(PlanningState? p) {
    if (!widget.enabled || !widget.obstacles || p == null) return null;
    final step = p.gridInfo?.resolution ?? .05;
    if (!step.isFinite || step <= 0) return null;
    if (!_sameCloud(p.voxelPoints) ||
        !identical(_blocks, widget.blocks) ||
        _surface?.step != step) {
      _points = p.voxelPoints;
      _blocks = widget.blocks;
      _surface = OccSurface(p.voxelPoints, step,
          blocks: widget.blocks, maxSpan: math.max(1, (.101 / step).floor()));
    }
    return _surface;
  }

  double orbit = 0, scale = 1, base = 1;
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
                    : widget.planarCells.isNotEmpty
                        ? 'Replay'
                        : (widget.blocks?.isEmpty ?? p!.voxelPoints.isEmpty) ||
                                p?.odomPose?.z == null
                            ? 'Waiting for voxels'
                            : planned
                                ? 'Local trajectory'
                                : widget.plan
                                    ? 'No trajectory'
                                    : 'Trajectory hidden';
    return GestureDetector(
        onScaleStart: (_) => base = scale,
        onScaleUpdate: (d) => setState(() {
              orbit += d.focalPointDelta.dx * .008;
              scale = (base * d.scale).clamp(.65, 2.2);
            }),
        onDoubleTap: () => setState(() {
              orbit = 0;
              scale = 1;
            }),
        child: Stack(fit: StackFit.expand, children: [
          RepaintBoundary(
              child: CustomPaint(
                  painter: _World(dog, widget, _geometry(p), orbit,
                      scale * (widget.fill ? 1.2 : 1)))),
          if (dog != null && p?.odomPose != null)
            IgnorePointer(
                child: RepaintBoundary(
                    child: CustomPaint(
                        painter: DogLayer(dog!, scale * (widget.fill ? 1.2 : 1),
                            orbit, frames)))),
          if (widget.live &&
              widget.enabled &&
              widget.obstacles &&
              p?.voxelPoints.isNotEmpty == true)
            const Positioned(
                right: 12,
                bottom: 50,
                child: IgnorePointer(
                    child: DecoratedBox(
                        decoration: BoxDecoration(
                            color: Color(0xd5101927),
                            borderRadius:
                                BorderRadius.all(Radius.circular(12))),
                        child: Padding(
                            padding: EdgeInsets.symmetric(
                                horizontal: 10, vertical: 6),
                            child:
                                Row(mainAxisSize: MainAxisSize.min, children: [
                              Text('Low  ',
                                  style: TextStyle(
                                      color: Colors.white, fontSize: 11)),
                              DecoratedBox(
                                  decoration: BoxDecoration(
                                      borderRadius:
                                          BorderRadius.all(Radius.circular(3)),
                                      gradient: LinearGradient(colors: [
                                        Color(0xff10cfc0),
                                        Color(0xff79edab),
                                        Color(0xffe6ec70),
                                        Color(0xffff9957),
                                        Color(0xffbf86fa)
                                      ])),
                                  child: SizedBox(width: 82, height: 6)),
                              Text('  High',
                                  style: TextStyle(
                                      color: Colors.white, fontSize: 11))
                            ]))))),
          if (widget.live &&
              widget.enabled &&
              widget.obstacles &&
              p?.odomPose != null)
            const Positioned(
                right: 12,
                bottom: 14,
                child: IgnorePointer(
                    child: DecoratedBox(
                        decoration: BoxDecoration(
                            color: Color(0xd5101927),
                            borderRadius:
                                BorderRadius.all(Radius.circular(12))),
                        child: Padding(
                            padding: EdgeInsets.symmetric(
                                horizontal: 9, vertical: 7),
                            child: Text.rich(TextSpan(
                                style: TextStyle(
                                    fontSize: 11, color: Colors.white),
                                children: [
                                  TextSpan(
                                      text: '▣ ',
                                      style:
                                          TextStyle(color: Color(0xffff7068))),
                                  TextSpan(text: '≤30 cm   '),
                                  TextSpan(
                                      text: '▣ ',
                                      style:
                                          TextStyle(color: Color(0xffffbe53))),
                                  TextSpan(text: '≤80 cm'),
                                ])))))),
          if (!widget.driving)
            Positioned(
                left: 14,
                bottom: 14,
                child: IgnorePointer(
                    child: DecoratedBox(
                        decoration: BoxDecoration(
                            color: const Color(0xD5101927),
                            borderRadius: BorderRadius.circular(12),
                            border: Border.all(color: Colors.white12)),
                        child: Padding(
                            padding: const EdgeInsets.symmetric(
                                horizontal: 11, vertical: 7),
                            child:
                                Row(mainAxisSize: MainAxisSize.min, children: [
                              Icon(
                                  planned ? Icons.route : Icons.layers_outlined,
                                  size: 15,
                                  color: planned
                                      ? Colors.lightBlueAccent
                                      : Colors.white60),
                              const SizedBox(width: 6),
                              Text(note,
                                  style: const TextStyle(
                                      color: Colors.white, fontSize: 12)),
                            ]))))),
        ]));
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
    canvas.drawRect(
        bounds,
        Paint()
          ..shader = const LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [Color(0xff081525), Color(0xff183448), Color(0xff102537)],
              stops: [0, .54, 1]).createShader(bounds));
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
    if (grid != null && scene.enabled && scene.obstacles) {
      for (final cell in scene.planarCells) {
        final r = Rect.fromCenter(
            center: local(cell.x, cell.y),
            width: grid.resolution,
            height: grid.resolution);
        poly(
            [r.topLeft, r.topRight, r.bottomRight, r.bottomLeft]
                .map((v) => project(v))
                .toList(),
            scene.live
                ? occTint(occGap(r.center, rect), .72).toARGB32()
                : 0xff627387);
      }
    }
    void route(List<TrajPoint> pts, bool bright) {
      if (pts.length < 2) return;
      final path = Path();
      bool start = true;
      for (final p in pts) {
        final a = local(p.x, p.y);
        if (depth(a) < -3.8) {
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
    void slab(Offset at, double w, double l, double lo, double hi, int lid,
        int front, int side) {
      final r = Rect.fromCenter(center: at, width: w, height: l);
      final radius = math.min(w, l) * .32;
      final inner = r.deflate(radius);
      final q = <Offset>[];
      for (final (i, corner) in [
        inner.bottomRight,
        inner.bottomLeft,
        inner.topLeft,
        inner.topRight
      ].indexed) {
        for (int j = 0; j <= 5; j++) {
          q.add(
              corner + Offset.fromDirection((i + j / 5) * math.pi / 2, radius));
        }
      }
      final t = [for (final p in q) project(p, hi)];
      final b = [for (final p in q) project(p, lo)];
      final edge = Path()..addPolygon(t, true);
      final skirt = Path()..fillType = PathFillType.nonZero;
      for (int i = 0; i < q.length; i++) {
        final j = (i + 1) % q.length;
        final v = t[j] - t[i], u = b[i] - t[i];
        if (v.dx * u.dy - v.dy * u.dx > 0)
          skirt.addPolygon([t[i], t[j], b[j], b[i]], true);
      }
      canvas.drawPath(
          skirt,
          Paint()
            ..shader = LinearGradient(
                    colors: [Color(front), Color(side), Color(front)])
                .createShader(skirt.getBounds()));
      canvas.drawPath(edge, Paint()..color = Color(lid));
    }

    // Standalone telemetry has no floor plane. Use a relative display origin only.
    final floor = pose.z == null
        ? null
        : data.voxelPoints.fold<double>(
                pose.z!, (lowest, point) => math.min(lowest, point.z)) -
            (surface?.step ?? 0) / 2;
    final mesh = surface;
    if (mesh != null && floor != null) {
      // Project each corner in world coordinates before applying robot yaw.
      // A long wall must never rotate with the robot.
      // Blend light at shared corners only. Never move vertices or bridge a gap.
      final light = <Cell, (double, int)>{};
      final polygons = <({
        double distance,
        List<Offset> corners,
        List<Cell> keys,
        double shade
      })>[];
      Cell key(OccFace f, int i, int j) {
        final a = f.plane, b = f.u + i * f.width, c = f.v + j * f.height;
        return switch (f.axis) {
          0 => (a, b, c),
          1 => (c, a, b),
          _ => (b, c, a)
        };
      }

      for (final face in mesh.faces) {
        VoxelPoint point(double u, double v) =>
            face.at(mesh.origin, mesh.step, u, v);
        final m = point(.5, .5);
        final middle = local(m.x, m.y);
        final h = m.z - floor;
        final dist = depth(middle) * .854 - h * .52;
        if (dist < -3.55) continue;
        Offset screen(VoxelPoint p) => project(local(p.x, p.y), p.z - floor);
        final a = screen(point(0, 0)),
            b = screen(point(1, 0)),
            d = screen(point(0, 1));
        final ab = b - a, ad = d - a;
        if ((ab.dx * ad.dy - ab.dy * ad.dx) * face.sign >= 0) continue;
        final shade = face.axis == 2
            ? 1.0
            : face.axis == 0
                ? 0.28
                : 0.60;
        final keys = [
          key(face, 0, 0),
          key(face, 1, 0),
          key(face, 1, 1),
          key(face, 0, 1)
        ];
        for (final k in keys) {
          final (sum, n) = light[k] ?? (0.0, 0);
          light[k] = (sum + shade, n + 1);
        }
        polygons.add((
          distance: dist,
          corners: [a, b, screen(point(1, 1)), d],
          keys: keys,
          shade: shade
        ));
      }
      polygons.sort((a, b) => b.distance.compareTo(a.distance));
      final verts = <Offset>[], colors = <Color>[];
      for (final f in polygons) {
        final shades = <Color>[];
        double nearest = double.infinity;
        for (final k in f.keys) {
          final (sum, n) = light[k]!;
          final diffuse = .54 * f.shade + .46 * sum / n;
          final z = mesh.origin.z + (k.$3 - .5) * mesh.step - floor;
          final strength = (.85 * f.shade + .15 * diffuse).clamp(0.0, 1.0);
          final gap = occGap(
              local(mesh.origin.x + (k.$1 - .5) * mesh.step,
                  mesh.origin.y + (k.$2 - .5) * mesh.step),
              rect);
          nearest = math.min(nearest, gap);
          shades.add(scene.live
              ? elevationInk(z, strength)
              : Color.lerp(
                  const Color(0xff455365), const Color(0xff8696aa), strength)!);
        }
        final near = scene.live && nearest <= .8;
        final border = near
            ? (nearest <= .30
                ? const Color(0xffff3557)
                : const Color(0xffffb331))
            : const Color(0xff163648);
        final center = (f.corners[0] + f.corners[2]) * .5;
        for (final i in const [0, 1, 2, 0, 2, 3]) {
          verts.add(f.corners[i]);
          colors.add(border);
        }
        for (final i in const [0, 1, 2, 0, 2, 3]) {
          final v = f.corners[i] - center;
          verts.add(
              center + v * (1 - (near ? 1.6 : .45) / math.max(6, v.distance)));
          colors.add(shades[i]);
        }
      }
      if (verts.isNotEmpty) {
        final triangles =
            ui.Vertices(ui.VertexMode.triangles, verts, colors: colors);
        canvas.drawVertices(
            triangles, BlendMode.src, Paint()..isAntiAlias = false);
        triangles.dispose();
      }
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
      if (depth(at) < -3) continue;
      canvas.drawCircle(
          project(at),
          7,
          Paint()
            ..style = PaintingStyle.stroke
            ..strokeWidth = 3
            ..color = Colors.orange);
    }
    // Stylised quadruped, proportions anchored to the planner's footprint.
    final w = rect.width, l = rect.height;
    Offset body(double x, double y) => mid + Offset(x * w, y * l);
    final shadow = Paint()
      ..color = const Color(0x88050913)
      ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 6);
    canvas.drawOval(
        Rect.fromCenter(
            center: project(mid), width: w * unit, height: l * unit * .6),
        shadow);
    if (dog != null) {
      canvas.restore();
      return;
    }
    final legs = [
      for (final y in [1, -1])
        for (final x in [-1, 1]) (x.toDouble(), y.toDouble())
    ]..sort(
        (a, b) => depth(body(b.$1, b.$2)).compareTo(depth(body(a.$1, a.$2))));
    for (final (x, y) in legs) {
      final hip = body(.34 * x, .29 * y),
          knee = body(.4 * x, .29 * y - .115),
          toe = body(.423 * x, .30 * y);
      final a = project(hip, .31),
          b = project(knee, .175),
          d = project(toe, .02);
      canvas.drawCircle(
          d, unit * .035, Paint()..color = const Color(0xff45edda));
      line(d, b, 0xff0a1320, unit * .042);
      line(a, b, 0xff152233, unit * .064);
      line(a, b, 0xffd3eaff, unit * .04);
      canvas.drawCircle(
          b, unit * .025, Paint()..color = const Color(0xff223649));
      canvas.drawCircle(
          d, unit * .023, Paint()..color = const Color(0xff080e17));
    }
    void shell() {
      slab(
          mid, w * .65, l * .78, .245, .34, 0xff354e70, 0xff132541, 0xff426489);
      slab(mid, w * .64, l * .78, .34, .36, 0xff6fffea, 0xff0fc7bb, 0xff78fff3);
      slab(mid, w * .62, l * .77, .36, .40, 0xfff4fbff, 0xff709abd, 0xffc2e1fa);
      if (co > 0)
        line(project(body(-.16, -.392), .308), project(body(.16, -.392), .308),
            0xff62ffdf, unit * .017);
    }

    void head() {
      slab(body(0, .39), w * .66, l * .22, .298, .432, 0xffd7efff, 0xff0c1a37,
          0xff234166);
      for (final x in [-1, 1]) {
        final root = project(body(.20 * x, .36), .43);
        final tip = project(body(.26 * x, .33), .495);
        line(root, tip, 0xff13233e, unit * .053);
        line(root, tip, 0xff5c89ac, unit * .023);
        if (co < -.36)
          line(project(body(.132 * x, .504), .35),
              project(body(.132 * x, .504), .389), 0xff69fff1, unit * .022);
      }
    }

    if (co > 0) {
      head();
      shell();
    } else {
      shell();
      head();
    }
    poly([
      project(body(0, .18), .406),
      project(body(-.13, -.07), .406),
      project(body(0, -.01), .406),
      project(body(.13, -.07), .395)
    ], 0xff1675e6);
    canvas.restore();
  }
}

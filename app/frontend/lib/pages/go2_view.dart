import 'package:flutter/foundation.dart' show Listenable;
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';
import 'package:flutter/services.dart';

import 'go2_gait.dart';
import 'package:flutter/rendering.dart';

// Unitree home pose. Never used for navigation or collision geometry.
class Go2View {
  final ByteData data;
  Go2View(this.data);
  static Future<Go2View> load() async =>
      Go2View(await rootBundle.load('assets/go2/go2.bin'));
  final gait = Gait();
  // Start of each thigh, calf, and next hip in go2.bin, FL/FR/RL/RR.
  static const ranges = [
    (2801, 3500, 4289),
    (4987, 5685, 6473),
    (7171, 7870, 8659),
    (9357, 10055, 10843)
  ];
  double? _angle;
  Vertices? _mesh;
  void dispose() => _mesh?.dispose();
  void draw(Canvas canvas, Offset center, double scale, double angle) {
    if (_angle != angle || gait.moving) {
      final legs = [for (int i = 0; i < 4; i++) LegPose(gait, i)];
      int leg = 0;
      final c = math.cos(angle), s = math.sin(angle);
      final tris = <({double depth, List<Offset> points, Color color})>[];
      for (int i = 0; i + 21 <= data.lengthInBytes; i += 21) {
        final face = i ~/ 21;
        if (leg < 3 && face >= ranges[leg].$3) leg++;
        final animate = gait.moving && face >= ranges[leg].$1;
        double depth = 0;
        Offset point(int off) {
          double read(int k) =>
              data.getInt16(i + off + k, Endian.little) * .0001;
          var x = -read(2), y = read(0), z = read(4);
          if (animate) {
            final moved = legs[leg].move(y, z, face >= ranges[leg].$2);
            y = moved.dx;
            z = moved.dy;
            x -= legs[leg].side * (.2875 - z);
          }
          y += .0256;
          final f = y * c + x * s, r = x * c - y * s;
          depth += .854 * f - .52 * z;
          final k = 3.1 / (3.1 + .854 * f - .52 * z);
          return Offset(r * k, -(.52 * f + .854 * z) * k);
        }

        final a = point(0), b = point(6), d = point(12);
        if ((b.dx - a.dx) * (d.dy - a.dy) >= (b.dy - a.dy) * (d.dx - a.dx))
          continue;
        tris.add((
          depth: depth,
          points: [a, b, d],
          color: Color.fromARGB(255, data.getUint8(i + 18),
              data.getUint8(i + 19), data.getUint8(i + 20))
        ));
      }
      tris.sort((a, b) => b.depth.compareTo(a.depth));
      _mesh?.dispose();
      _mesh = Vertices(VertexMode.triangles, [
        for (final t in tris) ...t.points
      ], colors: [
        for (final t in tris) ...[t.color, t.color, t.color]
      ]);
      _angle = gait.moving ? null : angle;
    }
    canvas.save();
    canvas.translate(center.dx, center.dy);
    canvas.scale(scale);
    canvas.drawVertices(_mesh!, BlendMode.src, Paint()..isAntiAlias = false);
    canvas.restore();
  }
}

class DogLayer extends CustomPainter {
  final Go2View dog;
  final double zoom, orbit;
  DogLayer(this.dog, this.zoom, this.orbit, Listenable frames)
      : super(repaint: frames);
  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.clipRect(Offset.zero & size);
    final center = Offset(size.width * .5, size.height * .635);
    final unit = size.shortestSide * .455 * zoom;
    dog.draw(canvas, center, unit, orbit);
    Offset top(double x, double y) {
      final f = y * math.cos(orbit) + x * math.sin(orbit);
      return center +
          Offset(x * math.cos(orbit) - y * math.sin(orbit),
                  -(.52 * f + .854 * .387)) *
              (unit * 3.1 / (3.1 + .854 * f - .52 * .387));
    }

    canvas.drawPath(
        Path()
          ..addPolygon(
              [top(0, .13), top(-.037, 0), top(0, .032), top(.037, 0)], true),
        Paint()..color = const Color(0xff18dfea));
    canvas.restore();
  }

  @override
  bool shouldRepaint(DogLayer old) =>
      old.dog != dog || old.zoom != zoom || old.orbit != orbit;
}

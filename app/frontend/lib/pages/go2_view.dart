import 'package:flutter/foundation.dart' show Listenable;
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui';
import 'package:flutter/services.dart';

import 'go2_gait.dart';
import 'package:flutter/rendering.dart';

typedef _Triangle = ({double depth, List<Offset> points, Color color});

// Unitree home pose. Never used for navigation or collision geometry.
class Go2View {
  final Float32List _xyz;
  final List<Color> _colors;
  final _fixed = <_Triangle>[];
  bool _wasMoving = false;

  Go2View(ByteData data)
      : _xyz = Float32List((data.lengthInBytes ~/ 21) * 9),
        _colors = [
          for (int i = 18; i < data.lengthInBytes; i += 21)
            Color.fromARGB(255, data.getUint8(i), data.getUint8(i + 1),
                data.getUint8(i + 2))
        ] {
    for (int i = 0; i < _xyz.length; i++) {
      _xyz[i] =
          data.getInt16((i ~/ 9) * 21 + (i % 9) * 2, Endian.little) * .0001;
    }
  }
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
    final rotated = _angle != angle;
    if (rotated || gait.moving || _wasMoving) {
      if (rotated) _fixed.clear();
      final legs = [for (int i = 0; i < 4; i++) LegPose(gait, i)];
      int leg = 0;
      final c = math.cos(angle), s = math.sin(angle);
      final tris = <_Triangle>[];
      for (int face = 0; face < _colors.length; face++) {
        if (leg < 3 && face >= ranges[leg].$3) leg++;
        final fixed = face < ranges[leg].$1;
        if (fixed && !rotated) continue;
        final animate = gait.moving && !fixed;
        double depth = 0;
        Offset point(int off) {
          final i = face * 9 + off;
          var x = -_xyz[i + 1], y = _xyz[i], z = _xyz[i + 2];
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

        final a = point(0), b = point(3), d = point(6);
        if ((b.dx - a.dx) * (d.dy - a.dy) >= (b.dy - a.dy) * (d.dx - a.dx))
          continue;
        (fixed ? _fixed : tris)
            .add((depth: depth, points: [a, b, d], color: _colors[face]));
      }
      tris.addAll(_fixed);
      tris.sort((a, b) => b.depth.compareTo(a.depth));
      _mesh?.dispose();
      _mesh = Vertices(VertexMode.triangles, [
        for (final t in tris) ...t.points
      ], colors: [
        for (final t in tris) ...[t.color, t.color, t.color]
      ]);
      _angle = angle;
      _wasMoving = gait.moving;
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

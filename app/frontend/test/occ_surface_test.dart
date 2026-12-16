import 'dart:math';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/core/models.dart';
import 'package:tinynav_app/pages/occ_surface.dart';

void main() {
  test('a solid row and a packed row expose only six identical faces', () {
    final a = OccSurface(
        [for (int i = 0; i < 12; i++) VoxelPoint(-2 + i * .05, 3, .8)], .05);
    final b = OccSurface([], .05,
        blocks: [
          (
            center: const VoxelPoint(-1.725, 3, .8),
            width: .6,
            length: .05,
            height: .05
          )
        ]);
    expect(a.faces.length, 6);
    expect(b.faces.length, 6);
    for (final m in [a, b]) {
      expect(m.origin.x, closeTo(-2, 1e-8));
      expect(m.faces.fold<int>(0, (s, f) => s + f.width * f.height), 50);
      final end = m.faces.singleWhere((f) => f.axis == 0 && f.sign == 1);
      expect(end.at(m.origin, m.step, .5, .5).x, closeTo(-1.425, 1e-8));
    }
  });
  test('exposed faces exactly match individual cells including holes', () {
    final random = Random(134);
    for (int sample = 0; sample < 32; sample++) {
      final cells = <Cell>{
        (0, 0, 0),
        for (int i = 0; i < 180; i++)
          (random.nextInt(7), random.nextInt(6), random.nextInt(5))
      };
      final mesh = OccSurface([
        for (final (x, y, z) in cells) VoxelPoint(x * .05, y * .05, z * .05)
      ], .05);
      final want = <(int, int, int, int, int)>{};
      for (final (x, y, z) in cells) {
        for (final d in [-1, 1]) {
          final k = d == 1 ? 1 : 0;
          if (!cells.contains((x + d, y, z))) want.add((0, d, x + k, y, z));
          if (!cells.contains((x, y + d, z))) want.add((1, d, y + k, z, x));
          if (!cells.contains((x, y, z + d))) want.add((2, d, z + k, x, y));
        }
      }
      for (final f in mesh.faces) {
        for (int i = 0; i < f.width; i++) {
          for (int j = 0; j < f.height; j++) {
            expect(want.remove((f.axis, f.sign, f.plane, f.u + i, f.v + j)),
                isTrue);
          }
        }
      }
      expect(want, isEmpty);
    }
  });
}

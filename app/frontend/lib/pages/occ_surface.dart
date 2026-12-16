import '../core/models.dart';

typedef Cell = (int, int, int);

// A face spans a rectangle in the two axes following its normal, cyclically.
// Coordinates are grid indices, including for negative world locations.
class OccFace {
  final int axis, sign, plane, u, v, width, height;
  const OccFace(this.axis, this.sign, this.plane, this.u, this.v, this.width,
      this.height);
  VoxelPoint at(VoxelPoint origin, double step, double i, double j) {
    final a = plane - .5, b = u - .5 + i * width, c = v - .5 + j * height;
    final (x, y, z) =
        switch (axis) { 0 => (a, b, c), 1 => (c, a, b), _ => (b, c, a) };
    return VoxelPoint(
        origin.x + x * step, origin.y + y * step, origin.z + z * step);
  }
}

class OccSurface {
  final VoxelPoint origin;
  final double step;
  final List<OccFace> faces;
  OccSurface._(this.origin, this.step, this.faces);

  factory OccSurface(List<VoxelPoint> points, double step) {
    final cells = <Cell>{};
    final origin = points.firstOrNull;
    if (origin == null)
      return OccSurface._(const VoxelPoint(0, 0, 0), step, []);
    Cell index(VoxelPoint p) => (
          ((p.x - origin.x) / step).round(),
          ((p.y - origin.y) / step).round(),
          ((p.z - origin.z) / step).round()
        );
    for (final p in points) {
      cells.add(index(p));
    }
    final faces = <OccFace>[];
    for (int axis = 0; axis < 3; axis++) {
      final planes = <(int, int), Set<(int, int)>>{};
      for (final (x, y, z) in cells) {
        final (a, u, v) =
            switch (axis) { 0 => (x, y, z), 1 => (y, z, x), _ => (z, x, y) };
        for (final d in const [-1, 1]) {
          final other = switch (axis) {
            0 => (x + d, y, z),
            1 => (x, y + d, z),
            _ => (x, y, z + d)
          };
          if (cells.contains(other)) continue;
          (planes[(a + (d > 0 ? 1 : 0), d)] ??= {}).add((u, v));
        }
      }
      planes.forEach((key, remaining) {
        final sorted = remaining.toList()
          ..sort((a, b) =>
              a.$2 == b.$2 ? a.$1.compareTo(b.$1) : a.$2.compareTo(b.$2));
        for (final (u, v) in sorted) {
          if (!remaining.contains((u, v))) continue;
          int w = 1, h = 1;
          while (remaining.contains((u + w, v))) {
            w++;
          }
          rows:
          while (true) {
            for (int i = 0; i < w; i++) {
              if (!remaining.contains((u + i, v + h))) break rows;
            }
            h++;
          }
          for (int j = 0; j < h; j++) {
            for (int i = 0; i < w; i++) {
              remaining.remove((u + i, v + j));
            }
          }
          faces.add(OccFace(axis, key.$2, key.$1, u, v, w, h));
        }
      });
    }
    return OccSurface._(origin, step, faces);
  }
}

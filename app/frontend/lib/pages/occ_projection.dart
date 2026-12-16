part of 'perspective_scene.dart';

// Default GO2_CONFIG in robot_specs.py, relative to camera odometry.
// Standalone telemetry does not carry custom robot bands.
const go2HalfBand = .4;
const _nearPlane = .65;

typedef ViewPoint = ({Offset xy, double z, double distance});

// Clip before perspective division, interpolating the height at each cut.
List<ViewPoint> clipNear(List<ViewPoint> face) {
  if (face.isEmpty || face.every((v) => v.distance >= _nearPlane)) return face;
  final result = <ViewPoint>[];
  var a = face.last;
  for (final b in face) {
    if ((a.distance < _nearPlane) != (b.distance < _nearPlane)) {
      final t = (_nearPlane - a.distance) / (b.distance - a.distance);
      if (t > 0 && t < 1) {
        result.add((
          xy: Offset.lerp(a.xy, b.xy, t)!,
          z: a.z + (b.z - a.z) * t,
          distance: _nearPlane
        ));
      }
    }
    if (b.distance >= _nearPlane) result.add(b);
    a = b;
  }
  return result;
}

// Only subdivide merged faces close enough to cross a warning threshold.
// Test voxel centres in z just like build_obstacle_map, including top/bottom faces.
void visitTiles(
    OccSurface mesh,
    Rect body,
    double cameraZ,
    Offset Function(double, double) local,
    void Function(OccFace, double) emit) {
  void visit(OccFace f) {
    final center = f.at(mesh.origin, mesh.step, .5, .5);
    final z = center.z - cameraZ - (f.axis == 2 ? f.sign * mesh.step / 2 : 0);
    final dz = switch (f.axis) { 0 => f.height, 1 => f.width, _ => 1 };
    final limit = go2HalfBand + (dz - 1) * mesh.step / 2;
    if (z.abs() > limit + 1e-6) return emit(f, double.infinity);
    final xy = local(center.x, center.y);
    if (f.width == 1 && f.height == 1) return emit(f, occGap(xy, body));
    // The local bounding box is conservative even with a rotated footprint.
    Offset delta(double u, double v) {
      final p = f.at(mesh.origin, mesh.step, u, v);
      return local(p.x, p.y) - xy;
    }

    final a = delta(0, 0), b = delta(1, 0);
    final extent = Offset(
        math.max(a.dx.abs(), b.dx.abs()), math.max(a.dy.abs(), b.dy.abs()));
    if (!Rect.fromPoints(xy - extent, xy + extent)
        .inflate(.800001)
        .overlaps(body)) {
      return emit(f, double.infinity);
    }
    if (f.width >= f.height) {
      final n = f.width ~/ 2;
      visit(OccFace(f.axis, f.sign, f.plane, f.u, f.v, n, f.height));
      visit(OccFace(
          f.axis, f.sign, f.plane, f.u + n, f.v, f.width - n, f.height));
    } else {
      final n = f.height ~/ 2;
      visit(OccFace(f.axis, f.sign, f.plane, f.u, f.v, f.width, n));
      visit(OccFace(
          f.axis, f.sign, f.plane, f.u, f.v + n, f.width, f.height - n));
    }
  }

  for (final face in mesh.faces) {
    visit(face);
  }
}

void paintOccupancy(
    Canvas canvas,
    OccSurface mesh,
    double cameraZ,
    Rect body,
    Offset Function(double, double) local,
    double Function(Offset) depth,
    Offset Function(Offset, double) project,
    bool live) {
  final faces = <({
    double d,
    List<Offset> points,
    List<Color> colors,
    Color border,
    bool near
  })>[];
  visitTiles(mesh, body, cameraZ, local, (face, gap) {
    ViewPoint vertex(double u, double v) {
      final p = face.at(mesh.origin, mesh.step, u, v);
      final xy = local(p.x, p.y), z = p.z - cameraZ + go2HalfBand;
      return (xy: xy, z: z, distance: 3.1 + .854 * depth(xy) - .52 * z);
    }

    final clipped =
        clipNear([vertex(0, 0), vertex(1, 0), vertex(1, 1), vertex(0, 1)]);
    if (clipped.length < 3) return;
    final pts = [for (final p in clipped) project(p.xy, p.z)];
    final a = pts[1] - pts.first, b = pts.last - pts.first;
    if ((a.dx * b.dy - a.dy * b.dx) * face.sign >= 0) return;
    final light = const [.28, .60, 1.0][face.axis];
    final near = live && gap <= .8;
    faces.add((
      d: clipped.fold<double>(0, (sum, p) => sum + p.distance) / pts.length,
      points: pts,
      near: near,
      border: !near
          ? const Color(0xff163648)
          : gap <= .3
              ? const Color(0xffff3557)
              : const Color(0xffffb331),
      colors: [
        for (final p in clipped)
          live ? elevationInk(p.z, light) : const Color(0xff627387)
      ]
    ));
  });
  faces.sort((a, b) => b.d.compareTo(a.d));
  final verts = <Offset>[], colors = <Color>[];
  for (final f in faces) {
    final center =
        f.points.reduce((a, b) => a + b) / f.points.length.toDouble();
    for (final outline in const [true, false]) {
      for (int i = 1; i + 1 < f.points.length; i++) {
        for (final j in [0, i, i + 1]) {
          final v = f.points[j] - center;
          verts.add(outline
              ? f.points[j]
              : center +
                  v * (1 - (f.near ? 1.6 : .45) / math.max(6, v.distance)));
          colors.add(outline ? f.border : f.colors[j]);
        }
      }
    }
  }
  if (verts.isEmpty) return;
  final triangles = ui.Vertices(ui.VertexMode.triangles, verts, colors: colors);
  canvas.drawVertices(triangles, BlendMode.src, Paint()..isAntiAlias = false);
  triangles.dispose();
}

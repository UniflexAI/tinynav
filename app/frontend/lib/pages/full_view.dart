import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:dio/dio.dart';
import 'package:flutter/material.dart';

import 'go2_view.dart';

enum LocalMode {
  scene('3D'),
  grid('2D'),
  full('Full View');

  const LocalMode(this.label);
  final String label;
}

class LocalModeMenu extends StatelessWidget {
  const LocalModeMenu({super.key, required this.mode, required this.onChanged});
  final LocalMode mode;
  final ValueChanged<LocalMode> onChanged;
  @override
  Widget build(BuildContext context) => PopupMenuButton<LocalMode>(
        tooltip: 'OCC view',
        initialValue: mode,
        onSelected: onChanged,
        itemBuilder: (_) => [
          for (final option in LocalMode.values)
            PopupMenuItem(value: option, child: Text(option.label)),
        ],
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
          decoration: BoxDecoration(
              color: Colors.black54,
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: Colors.white12)),
          child: Row(mainAxisSize: MainAxisSize.min, children: [
            Text(mode.label,
                style: const TextStyle(
                    color: Colors.white,
                    fontSize: 11,
                    fontWeight: FontWeight.w700)),
            const Icon(Icons.expand_more, size: 14, color: Colors.white70),
          ]),
        ),
      );
}

class FullView extends StatelessWidget {
  const FullView({super.key, required this.host});
  final String? host;
  @override
  Widget build(BuildContext context) => ColoredBox(
      color: const Color(0xff0c151c),
      child: host == null || !TickerMode.of(context)
          ? const Center(child: Text('Waiting for device'))
          : _Feed(key: ValueKey(host), host: host!));
}

class _Feed extends StatefulWidget {
  const _Feed({super.key, required this.host});
  final String host;
  @override
  State<_Feed> createState() => _FeedState();
}

class _FeedState extends State<_Feed> {
  final client = Dio(BaseOptions(
      connectTimeout: const Duration(seconds: 2),
      receiveTimeout: const Duration(seconds: 2)));
  Go2View? dog;
  _Frame? frame;
  String status = 'Connecting to V8.3…';
  double yaw = 0;
  int strength = 80;
  final clock = Stopwatch()..start();
  final painted = <int>[];
  double? fps;

  // Count unique decoded frames that made it to Flutter's paint phase.
  // Gesture repaints and polling retries do not count as camera frames.
  void onFrame(int id) {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || frame?.id != id) return;
      final now = clock.elapsedMicroseconds;
      painted.add(now);
      painted.removeWhere((t) => now - t > 5000000);
      if (painted.length > 2 && now > painted.first) {
        fps = (painted.length - 1) * 1000000 / (now - painted.first);
      }
    });
  }

  bool fill = true;
  double? vertical;

  @override
  void initState() {
    super.initState();
    Go2View.load().then((model) {
      if (!mounted) {
        model.dispose();
        return;
      }
      setState(() => dog = model);
    });
    poll();
  }

  Future<void> poll() async {
    while (mounted) {
      try {
        final url = Uri(
            scheme: 'http',
            host: widget.host,
            port: 8777,
            path: '/frame83',
            queryParameters: {
              'style': strength.toString(),
              if (frame != null) 'id': frame!.id.toString(),
            });
        final res = await client.getUri<Map<String, dynamic>>(url);
        if (!mounted) return;
        final data = res.data?['frame'];
        if (data == null) {
          clear('Waiting for camera / pose');
          continue;
        }
        if (data['id'] == frame?.id) continue;
        final next = await _Frame.decode(data);
        if (!mounted) {
          next.dispose();
          return;
        }
        final gait = dog?.gait;
        if (gait != null) {
          gait.forward = data['moving'] == true ? .42 : 0;
          gait.advance(
              ((next.id - (frame?.id ?? next.id)) / 1e6).clamp(0.0, .25));
        }
        frame?.dispose();
        setState(() => frame = next);
        onFrame(next.id);
      } catch (e) {
        if (!mounted) return;
        clear(e is DioException
            ? 'V8.3 offline · retrying'
            : 'Invalid frame · retrying');
        await Future<void>.delayed(const Duration(seconds: 1));
      }
    }
  }

  void clear(String message) {
    frame?.dispose();
    setState(() {
      painted.clear();
      fps = null;
      frame = null;
      status = message;
    });
  }

  @override
  void dispose() {
    client.close(force: true);
    dog?.dispose();
    frame?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final current = frame;
    if (current == null) return Center(child: Text(status));
    final canOrbit = current.inv != null;
    void reset() => setState(() {
          yaw = 0;
          vertical = null;
        });
    return LayoutBuilder(builder: (context, bounds) {
      final size = bounds.biggest;
      if (size.isEmpty) return const SizedBox.shrink();
      final rect = fullViewRect(size, fill: fill, vertical: vertical);
      final excess = rect.height - size.height;
      final width = math.min(rect.width, size.width);
      return Stack(fit: StackFit.expand, children: [
        MouseRegion(
            cursor: canOrbit || excess > .01
                ? SystemMouseCursors.grab
                : SystemMouseCursors.basic,
            child: GestureDetector(
              behavior: HitTestBehavior.opaque,
              onDoubleTap: reset,
              onVerticalDragUpdate: excess > .01
                  ? (d) {
                      setState(() {
                        final fraction = vertical ?? -rect.top / excess;
                        vertical =
                            (fraction - d.delta.dy / excess).clamp(0.0, 1.0);
                      });
                    }
                  : null,
              onHorizontalDragUpdate: canOrbit
                  ? (d) => setState(() =>
                      yaw = (yaw - d.delta.dx * 30 / width).clamp(-15.0, 15.0))
                  : null,
              child: RepaintBoundary(
                  child: CustomPaint(
                      painter: _Scene(current, dog, canOrbit ? yaw : 0, rect))),
            )),
        Positioned(
          bottom: 12,
          left: 10,
          width: math.min(214.0, size.width * .67),
          child: DecoratedBox(
            decoration: BoxDecoration(
                color: const Color(0xd5192633),
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: Colors.white24)),
            child: Padding(
                padding: const EdgeInsets.fromLTRB(10, 8, 10, 2),
                child: Column(mainAxisSize: MainAxisSize.min, children: [
                  FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Text(
                          'V8.3  ·  ${fps?.toStringAsFixed(1) ?? "…"} fps     Style  $strength%',
                          style: const TextStyle(
                              color: Color(0xffe5f6f3),
                              fontSize: 12,
                              fontWeight: FontWeight.w600,
                              fontFeatures: [
                                ui.FontFeature.tabularFigures()
                              ]))),
                  SizedBox(
                      height: 30,
                      child: SliderTheme(
                          data: SliderTheme.of(context).copyWith(
                              trackHeight: 3,
                              activeTrackColor: const Color(0xff88e3cf),
                              inactiveTrackColor: Colors.white30,
                              thumbColor: const Color(0xffaff8e3),
                              thumbShape: const RoundSliderThumbShape(
                                  enabledThumbRadius: 6),
                              overlayShape: const RoundSliderOverlayShape(
                                  overlayRadius: 12)),
                          child: Slider(
                              value: strength.toDouble(),
                              max: 100,
                              semanticFormatterCallback: (v) =>
                                  'Style ${v.round()} percent',
                              onChanged: (v) =>
                                  setState(() => strength = v.round())))),
                ])),
          ),
        ),
        Positioned(
            top: 44,
            right: 8,
            child: TextButton.icon(
                style: TextButton.styleFrom(
                    backgroundColor: Colors.black54,
                    foregroundColor: Colors.white,
                    minimumSize: const Size(52, 30),
                    padding: const EdgeInsets.symmetric(horizontal: 8)),
                onPressed: reset,
                icon: const Icon(Icons.restart_alt, size: 14),
                label: Text(canOrbit ? '${yaw.round()}°' : 'Fixed',
                    style: const TextStyle(fontSize: 11)))),
        Positioned(
          top: 88,
          right: 8,
          child: TextButton.icon(
            style: TextButton.styleFrom(
                backgroundColor: Colors.black54,
                foregroundColor: Colors.white,
                minimumSize: const Size(52, 30),
                padding: const EdgeInsets.symmetric(horizontal: 8)),
            onPressed: () => setState(() => fill = !fill),
            icon: Icon(fill ? Icons.fit_screen : Icons.open_in_full, size: 14),
            label: Text(fill ? 'Fit' : 'Fill',
                style: const TextStyle(fontSize: 11)),
          ),
        ),
      ]);
    });
  }
}

// Keep the dog's feet near 75% of the viewport on entry. The normalized
// scroll position survives new frames and viewport changes.
Rect fullViewRect(Size viewport, {required bool fill, double? vertical}) {
  final sx = viewport.width / 288;
  final sy = viewport.height / 512;
  final scale = fill ? math.max(sx, sy) : math.min(sx, sy);
  final width = 288 * scale, height = 512 * scale;
  final overflow = height - viewport.height;
  final top = overflow <= 0
      ? -overflow / 2
      : -(vertical == null
              ? 400 * scale - .75 * viewport.height
              : vertical * overflow)
          .clamp(0.0, overflow);
  return Rect.fromLTWH((viewport.width - width) / 2, top, width, height);
}

class _Frame {
  final int id;
  final ui.Image image;
  final Uint8List risk;
  final Uint8List? inv;
  final List<double> k;
  final int style;
  _Frame(this.id, this.image, this.risk, this.inv, this.k, this.style);
  static Future<ui.Image> jpeg(String b64) async {
    final codec = await ui.instantiateImageCodec(base64Decode(b64));
    try {
      return (await codec.getNextFrame()).image;
    } finally {
      codec.dispose();
    }
  }

  static Future<_Frame> decode(Map<String, dynamic> data) async {
    final risk = base64Decode(data['risk']);
    if (risk.length != 96 * 96) throw const FormatException();
    final depth = data['orbit'] == null ? null : base64Decode(data['orbit']);
    final k = (data['intrinsics'] as List? ?? [])
        .cast<num>()
        .map((n) => n.toDouble())
        .toList();
    final id = data['id'] as int;
    final image = await jpeg(data['shaded']);
    return _Frame(
        id,
        image,
        risk,
        depth?.length == 36 * 64 && k.length == 6 ? depth : null,
        k,
        data['style'] as int);
  }

  void dispose() => image.dispose();
}

class _Scene extends CustomPainter {
  final _Frame frame;
  final Go2View? dog;
  final double yaw;
  final Rect rect;
  _Scene(this.frame, this.dog, this.yaw, this.rect);
  @override
  bool shouldRepaint(_Scene old) =>
      rect != old.rect ||
      frame != old.frame ||
      yaw != old.yaw ||
      dog != old.dog;

  // Project the observer's 5-degree pitched rays around the Go2 origin.
  // Fade the outer rays into the unknown-region grid instead of stretching them.
  void orbit(Canvas canvas, Paint paint, double angle) {
    final c = math.cos(angle), s = math.sin(angle);
    final cp = math.cos(math.pi / 36), sp = math.sin(math.pi / 36);
    final k = frame.k;
    final points = <Offset>[], uv = <Offset>[];
    final indices = <int>[];
    final opacity = <Color>[];
    final fade = (yaw.abs() / 9).clamp(0.0, 1.0);
    for (int j = 0; j <= 65; j++) {
      for (int i = 0; i <= 37; i++) {
        final u = (8.0 * i - 4).clamp(0.0, 288.0),
            v = (8.0 * j - 4).clamp(0.0, 512.0);
        final inv =
            frame.inv![(j - 1).clamp(0, 63) * 36 + (i - 1).clamp(0, 35)] / 128;
        final x = (u - k[2]) / k[0], y = (v - k[5]) / k[4] + .16;
        final up = cp * y + sp, forward = cp - sp * y - inv;
        final z = s * x + c * forward + inv;
        final depth = sp * up + cp * z;
        points.add(Offset(k[2] + k[0] * (c * x - s * forward) / depth,
            k[5] + k[4] * ((cp * up - sp * z) / depth - .16)));
        uv.add(Offset(u, v));
        final edge = math.min(math.min(u, 288 - u), math.min(v, 512 - v));
        final a = (edge / 30).clamp(0.0, 1.0);
        opacity.add(Colors.white
            .withAlpha((255 * (1 - fade * (1 - a * a * (3 - 2 * a)))).round()));
        final n = j * 38 + i;
        if (i > 0 && j > 0) {
          indices.addAll([n - 39, n - 38, n, n - 39, n, n - 1]);
        }
      }
    }
    final vertices = ui.Vertices(ui.VertexMode.triangles, points,
        textureCoordinates: uv, indices: indices, colors: opacity);
    final shader = ui.ImageShader(frame.image, TileMode.clamp, TileMode.clamp,
        Matrix4.identity().storage);
    canvas.drawVertices(vertices, BlendMode.modulate, paint..shader = shader);
    vertices.dispose();
    shader.dispose();
  }

  @override
  void paint(Canvas canvas, Size size) {
    final scale = rect.width / 288;
    final angle = yaw * math.pi / 180;
    canvas.save();
    canvas.clipRect(Offset.zero & size);
    canvas.translate(rect.left, rect.top);
    canvas.scale(scale);
    canvas.clipRect(const Rect.fromLTWH(0, 0, 288, 512));
    final paint = Paint()..filterQuality = FilterQuality.low;
    if (angle == 0) {
      canvas.drawImage(frame.image, Offset.zero, paint);
    } else {
      final t = frame.style / 100;
      canvas.drawColor(
          Color.lerp(const Color(0xff202935), const Color(0xff819aaa), t)!,
          BlendMode.srcOver);
      if (t > .3) {
        final dots = Paint()..color = Colors.white24;
        for (double u = 5; u < 288; u += 13) {
          for (double v = 5; v < 512; v += 13) {
            canvas.drawCircle(Offset(u, v), .6, dots);
          }
        }
      }
      final line = Paint()
        ..color = Color.lerp(const Color(0x207fb2c6), Colors.transparent, t)!
        ..strokeWidth = 1;
      canvas.save();
      canvas.clipRect(const Rect.fromLTWH(0, 240, 288, 272));
      for (var i = -4; i <= 4; i++) {
        canvas.drawLine(
            const Offset(144, 166), Offset(144 + i * 163.5, 512), line);
      }
      for (var i = 2; i <= 7; i++) {
        final y = 166.0 + 510 / i;
        canvas.drawLine(Offset(0, y), Offset(288, y), line);
      }
      canvas.restore();
      orbit(canvas, paint, angle);
    }
    canvas.drawOval(
        const Rect.fromLTWH(104, 383, 80, 36),
        Paint()
          ..color = Colors.black38
          ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 9));
    dog?.draw(canvas, const Offset(144, 400), 133, angle);
    canvas.restore();
    final w = math.min(128.0, math.min(size.width * .22, size.height * .25));
    final bottom = size.height - 12;
    final map = Rect.fromLTWH(size.width - w - 8, bottom - w, w, w);
    final border = Paint()
      ..style = PaintingStyle.stroke
      ..color = Colors.white38;
    canvas.drawRect(map, Paint()..color = const Color(0xff13242c));
    canvas.drawRect(map, border);
    canvas.save();
    canvas.translate(map.left, map.top);
    canvas.scale(w / 96);
    const colors = [
      Colors.transparent,
      Color(0xff368d82),
      Color(0xffffb557),
      Color(0xffff6767)
    ];
    final cell = Paint()..isAntiAlias = false;
    for (int y = 0; y < 96; y++) {
      for (int x = 0; x < 96;) {
        final value = frame.risk[96 * y + x];
        final start = x++;
        while (x < 96 && frame.risk[96 * y + x] == value) {
          x++;
        }
        if (value > 0 && value < 4) {
          canvas.drawRect(
              Rect.fromLTWH(
                  start.toDouble(), y.toDouble(), (x - start).toDouble(), 1),
              cell..color = colors[value]);
        }
      }
    }
    canvas.drawPath(
        Path()
          ..moveTo(48, 69)
          ..lineTo(53, 81)
          ..lineTo(48, 79)
          ..lineTo(43, 81)
          ..close(),
        Paint()..color = Colors.white);
    canvas.restore();
  }
}

class ReadOnlyView extends StatelessWidget {
  const ReadOnlyView({super.key, required this.host});
  final String host;

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Full View · Read only')),
        body: SafeArea(child: FullView(host: host)),
      );
}

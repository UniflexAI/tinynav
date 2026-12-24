import 'package:dio/dio.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/providers.dart';
import 'full_view.dart';
import 'package:flutter/foundation.dart' show kIsWeb;

class SetupPage extends ConsumerStatefulWidget {
  const SetupPage({super.key});

  @override
  ConsumerState<SetupPage> createState() => _SetupPageState();
}

class _SetupPageState extends ConsumerState<SetupPage> {
  final _ipController = TextEditingController(
    text: kIsWeb && Uri.base.port == 8781 ? Uri.base.host : '',
  );
  String? _viewHost;
  String? _testResult;
  bool _testOk = false;
  bool _testing = false;

  @override
  void dispose() {
    _ipController.dispose();
    super.dispose();
  }

  Future<void> _testConnection() async {
    final ip = _ipController.text.trim();
    if (ip.isEmpty) return;
    setState(() {
      _testing = true;
      _testResult = null;
    });
    final dio = Dio(BaseOptions(
      connectTimeout: const Duration(seconds: 3),
      receiveTimeout: const Duration(seconds: 3),
    ));
    Future<Map<String, dynamic>?> probe(int port, String path) async {
      try {
        final url = Uri(scheme: 'http', host: ip, port: port, path: path);
        return (await dio.getUri<Map<String, dynamic>>(url)).data;
      } on DioException {
        return null;
      } on FormatException {
        return null;
      }
    }

    final results = await Future.wait([
      probe(8000, '/device/info'),
      probe(8777, '/frame'),
    ]);
    dio.close();
    if (!mounted) return;
    final info = results.first;
    final view = results.last;
    setState(() {
      _testing = false;
      if (_ipController.text.trim() != ip) return;
      _testOk = info != null;
      _viewHost = view?.containsKey('frame') == true ? ip : null;
      final api = info == null ? 'Device API offline (8000)' : 'Connected: ${info['deviceId']}  v${info['firmwareVersion']}';
      final video = _viewHost == null ? 'Full View offline (8777)' :
          view?['frame'] == null ? 'Full View waiting for camera' : 'Full View online';
      _testResult = '$api\n$video';
    });
  }

  Future<void> _connect() async {
    final ip = _ipController.text.trim();
    if (ip.isEmpty) return;
    final prefs = ref.read(sharedPreferencesProvider);
    await prefs.setString('device_ip', ip);
    // Updating this provider switches MaterialApp.home to HomePage automatically.
    ref.read(deviceIpProvider.notifier).state = ip;
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(32),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 400),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.navigation_outlined, size: 72, color: Color(0xFF1565C0)),
                const SizedBox(height: 16),
                const Text('TinyNav',
                    style: TextStyle(fontSize: 30, fontWeight: FontWeight.bold)),
                const SizedBox(height: 6),
                const Text('Enter the device IP address',
                    style: TextStyle(color: Colors.grey)),
                const SizedBox(height: 32),
                TextField(
                  controller: _ipController,
                  onChanged: (_) => setState(() {
                    _testResult = null;
                    _viewHost = null;
                  }),
                  decoration: const InputDecoration(
                    labelText: 'Device IP',
                    hintText: '192.168.1.100',
                    prefixIcon: Icon(Icons.router_outlined),
                    border: OutlineInputBorder(),
                  ),
                  keyboardType: TextInputType.number,
                  onSubmitted: (_) => _testConnection(),
                ),
                const SizedBox(height: 16),
                if (_testResult != null)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 16),
                    child: Row(children: [
                      Icon(
                        _testOk ? Icons.check_circle : Icons.error_outline,
                        color: _testOk ? Colors.green : Colors.red,
                        size: 18,
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          _testResult!,
                          style: TextStyle(color: _testOk ? Colors.green : Colors.red),
                        ),
                      ),
                    ]),
                  ),
                if (_viewHost != null)
                  Padding(
                    padding: const EdgeInsets.only(bottom: 12),
                    child: FilledButton.icon(
                      icon: const Icon(Icons.visibility_outlined),
                      label: const Text('Full View (read only)'),
                      onPressed: () {
                        final host = _viewHost!;
                        Navigator.push(context, MaterialPageRoute(
                          builder: (_) => ReadOnlyView(host: host),
                        ));
                      },
                    ),
                  ),
                Row(children: [
                  Expanded(
                    child: OutlinedButton(
                      onPressed: _testing ? null : _testConnection,
                      child: _testing
                          ? const SizedBox(
                              width: 16,
                              height: 16,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            )
                          : const Text('Test'),
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    flex: 2,
                    child: FilledButton(
                      onPressed: _connect,
                      child: const Text('Connect'),
                    ),
                  ),
                ]),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

import 'dart:async';
import 'dart:math';
import 'package:dio/dio.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'api_errors.dart';
import '../core/providers.dart';

final operateAssistantOpenProvider =
    StateProvider.autoDispose<bool>((ref) => false);

final assistantProvider = ChangeNotifierProvider<AssistantClient>((ref) {
  final dio = ref.watch(dioProvider);
  final base = ref.watch(baseUrlProvider) ?? '';
  SharedPreferences? prefs;
  try {
    prefs = ref.read(sharedPreferencesProvider);
  } on UnimplementedError {/* tests */}
  return AssistantClient(dio, storage: prefs, device: base);
});

bool assistantJobActive(Map<String, dynamic>? job) =>
    ['queued', 'running', 'paused'].contains(job?['status']);

class AssistantClient extends ChangeNotifier {
  AssistantClient(this.dio, {this.storage, this.device = ''}) {
    session = storage?.getString(_sessionKey) ?? _newId();
    storage?.setString(_sessionKey, session);
  }
  final Dio dio;
  final String device;
  final SharedPreferences? storage;
  String get _sessionKey => 'native-llm:$device';
  static String _newId() =>
      '${DateTime.now().microsecondsSinceEpoch}-${Random().nextInt(1 << 30)}';
  late String session;
  bool loading = true, connected = false, submitting = false;
  String chatDraft = '';
  String? error;
  Map<String, dynamic> config = {}, observation = {}, goal = {}, mission = {};
  bool get missionActive => mission['active'] == true;
  bool get goalActive => goal['active'] == true;
  List<Map<String, dynamic>> messages = [];
  Map<String, dynamic>? chatJob;
  Timer? _pollTimer, _observationTimer;
  bool _disposed = false, _polling = false, _observing = false;
  int _views = 0, _generation = 0;
  List<Map<String, dynamic>> get profiles => _maps(config['profiles']);
  String get selected => '${config['selected'] ?? ''}';
  Map<String, dynamic> get profile =>
      profiles.firstWhere((p) => p['id'] == selected, orElse: () => {});
  bool get busyChat => assistantJobActive(chatJob);
  static List<Map<String, dynamic>> _maps(dynamic value) => value is List
      ? [
          for (final x in value)
            if (x is Map) x.cast<String, dynamic>()
        ]
      : [];
  String _path(String path) => '/llm/$path';
  Future<Map<String, dynamic>> get(String path,
      {Map<String, dynamic>? query}) async {
    final r = await dio.get(_path(path), queryParameters: query);
    return (r.data as Map).cast<String, dynamic>();
  }

  Future<Map<String, dynamic>> post(String path,
      [Map<String, dynamic>? body]) async {
    final r = await dio.post(_path(path), data: body ?? <String, dynamic>{});
    return (r.data as Map).cast<String, dynamic>();
  }

  String describe(Object e) {
    if (e is DioException) {
      final data = e.response?.data;
      return data is Map && data['text'] is String
          ? data['text'] as String
          : dioDetail(e);
    }
    return '$e';
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }

  void reportError(Object e) {
    error = describe(e);
    _notify();
  }

  void clearError() {
    error = null;
    _notify();
  }

  void draft(String value) {
    chatDraft = value;
  }

  void attach() {
    _views++;
    if (_views == 1) {
      unawaited(load());
      _observationTimer = Timer.periodic(
          const Duration(seconds: 4), (_) => refreshObservation());
    }
  }

  void detach() {
    _views = max(0, _views - 1);
    if (_views == 0) {
      _observationTimer?.cancel();
      _observationTimer = null;
    }
  }

  Future<void> load() async {
    final generation = ++_generation;
    try {
      final data = await Future.wait([
        get('config'),
        get('history', query: {'session': session}),
        get('jobs'),
        get('goal'),
        get('mission')
      ]);
      if (_disposed || generation != _generation) return;
      config = data[0];
      goal = data[3];
      mission = data[4];
      messages = _maps(data[1]['messages']);
      final jobs = _maps(data[2]['jobs']);
      chatJob = jobs
          .where((j) =>
              ['chat', 'assistant'].contains(j['kind']) &&
              j['session_id'] == session)
          .firstOrNull;
      if (busyChat &&
          (messages.isEmpty || messages.last['content'] != chatJob!['text'])) {
        messages.add({'role': 'user', 'content': chatJob!['text']});
      }
      connected = true;
      error = null;
      _schedulePoll();
    } catch (e) {
      if (!_disposed && generation == _generation) {
        connected = false;
        error = describe(e);
      }
    }
    if (!_disposed && generation == _generation) {
      loading = false;
      _notify();
    }
    await refreshObservation();
  }

  Future<void> _refreshHistory() async {
    final current = session;
    final data = await get('history', query: {'session': current});
    if (_disposed || session != current) return;
    messages = _maps(data['messages']);
    if (chatJob != null && chatJob!['status'] != 'completed' &&
        (messages.isEmpty || messages.last['content'] != chatJob!['text'])) {
      messages.add({'role': 'user', 'content': chatJob!['text']});
    }
  }

  double get recheckTimeout => (config['task_settings']?['recheck_timeout_s'] as num?)?.toDouble() ?? 25;
  Future<void> saveTaskTiming(double seconds) async {
    config = await post('task/settings', {'recheck_timeout_s': seconds});
    _notify();
  }

  Future<void> refreshObservation() async {
    if (_disposed || _observing) return;
    _observing = true;
    try {
      final value = await get('observation');
      if (!_disposed) {
        observation = value;
        mission = await get('mission');
        await _refreshHistory();
        _schedulePoll();
        connected = true;
      }
    } catch (_) {
      if (!_disposed) {
        connected = false;
        observation = {};
      }
    } finally {
      _observing = false;
      _notify();
    }
  }

  Future<bool> send(String text) async {
    text = text.trim();
    if (text.isEmpty || text.length > 8000 || submitting || busyChat) {
      return false;
    }
    submitting = true;
    error = null;
    _notify();
    try {
      final job = await post('messages', {
        'text': text,
        'session_id': session,
        'profile_id': selected,
        'include_image': true,
        'include_state': true,
      });
      if (_disposed) return false;
      chatJob = job;
      chatDraft = '';
      messages = [
        ...messages,
        {'role': 'user', 'content': text}
      ];
      _schedulePoll();
      return true;
    } catch (e) {
      if (!_disposed) error = describe(e);
      return false;
    } finally {
      submitting = false;
      _notify();
    }
  }

  Future<void> cancelMission() async {
    try {
      mission = await post('mission/cancel');
      goal = await get('goal');
      _schedulePoll();
      _notify();
    } catch (e) {
      reportError(e);
    }
  }

  Future<void> cancelGoal() async {
    try {
      final value = await post('goal/cancel');
      if (_disposed) return;
      goal = value;
      _schedulePoll();
      _notify();
    } catch (e) {
      reportError(e);
    }
  }

  void _schedulePoll() {
    if (_disposed) return;
    if (busyChat || goalActive || missionActive) {
      _pollTimer ??= Timer.periodic(
          const Duration(milliseconds: 850), (_) => refreshJobs());
    } else {
      _pollTimer?.cancel();
      _pollTimer = null;
    }
  }

  Future<void> refreshJobs() async {
    if (_disposed || _polling) return;
    _polling = true;
    try {
      if (assistantJobActive(chatJob)) {
        final old = chatJob!;
        Map<String, dynamic> value;
        try {
          value = await get('jobs/${Uri.encodeComponent('${old['id']}')}');
        } on DioException catch (e) {
          if (![400, 404].contains(e.response?.statusCode)) {
            rethrow;
          }
          value = {
            ...old,
            'status': 'lost',
            'error':
                'The device no longer has this request. You can start a new one.'
          };
        }
        if (_disposed) return;
        if (chatJob?['id'] != old['id']) return;
        chatJob = value;
        if (value['error'] != null) error = '${value['error']}';
      }
      goal = await get('goal');
      mission = await get('mission');
      await _refreshHistory();
      connected = true;
    } catch (e) {
      if (!_disposed) {
        connected = false;
        error = describe(e);
      }
    } finally {
      _polling = false;
      _schedulePoll();
      _notify();
    }
  }

  Future<void> control(String action) async {
    final job = chatJob;
    if (!assistantJobActive(job)) return;
    try {
      final value =
          await post('jobs/${Uri.encodeComponent('${job!['id']}')}/$action');
      if (_disposed) return;
      chatJob = value;
      _schedulePoll();
      _notify();
    } catch (e) {
      if (!_disposed) {
        error = describe(e);
        _notify();
      }
    }
  }

  void newChat() {
    if (busyChat || submitting) return;
    _generation++;
    loading = false;
    session = _newId();
    storage?.setString(_sessionKey, session);
    messages = [];
    chatJob = null;
    chatDraft = '';
    error = null;
    _notify();
  }

  Future<void> select(String id) async {
    final value = await post('profiles/select', {'id': id});
    if (!_disposed) {
      config = value;
      _notify();
    }
  }

  Future<void> saveProfile(Map<String, dynamic> body) async {
    final value = await post('profiles/save', body);
    if (!_disposed) {
      config = value;
      _notify();
    }
  }

  Future<void> deleteProfile(String id) async {
    final value = await post('profiles/delete', {'id': id});
    if (!_disposed) {
      config = value;
      _notify();
    }
  }

  Future<String> testConnection(String id) async {
    var job = await post('connection/test', {'profile_id': id});
    final until = DateTime.now().add(const Duration(seconds: 140));
    while (!_disposed &&
        assistantJobActive(job) &&
        DateTime.now().isBefore(until)) {
      await Future<void>.delayed(const Duration(milliseconds: 850));
      if (_disposed) break;
      job = await get('jobs/${Uri.encodeComponent('${job['id']}')}');
    }
    if (job['status'] != 'completed') {
      throw StateError('${job['error'] ?? job['status']}');
    }
    return '${job['result']}';
  }

  @override
  void dispose() {
    _disposed = true;
    _generation++;
    _pollTimer?.cancel();
    _observationTimer?.cancel();
    super.dispose();
  }
}

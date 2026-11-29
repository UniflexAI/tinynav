import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:dio/dio.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:tinynav_app/core/providers.dart';
import 'package:tinynav_app/llm/assistant.dart';
import 'package:tinynav_app/llm/operate_assistant.dart';
import 'package:tinynav_app/llm/assistant_connections.dart';

class Fixture implements HttpClientAdapter {
  final requests = <RequestOptions>[];
  final jobs = <String, Map<String, dynamic>>{};
  final histories = <String, List<Map<String, dynamic>>>{};
  bool finish = true, offline = false, missingJob = false;
  String selected = 'cloud';
  double timeout = 25;
  Map<String, dynamic> goal = {}, mission = {};

  Completer<void>? postGate;
  Map<String, dynamic> get config => {
        'selected': selected,
        'task_settings': {'recheck_timeout_s': timeout},
        'profiles': [
          {
            'id': 'demo',
            'kind': 'demo',
            'name': 'Demo',
            'vision': true,
            'has_api_key': false
          },
          {
            'id': 'cloud',
            'kind': 'openai',
            'name': 'My vision model',
            'model': 'example-vision-model',
            'base_url': 'https://example.test/v1',
            'vision': true,
            'has_api_key': true,
            'headers': {},
            'extra_body': {},
            'timeout_s': 45,
            'max_tokens': 2048
          }
        ]
      };
  @override
  Future<ResponseBody> fetch(
      RequestOptions o, Stream<Uint8List>? stream, Future<void>? cancel) async {
    requests.add(o);
    if (offline)
      throw DioException.connectionError(requestOptions: o, reason: 'offline');
    final path = o.uri.path.split('/llm/').last,
        body = o.data is Map ? o.data as Map : {};
    dynamic value = <String, dynamic>{};
    int code = 200;
    if (path == 'task/settings') {
      timeout = (body['recheck_timeout_s'] as num).toDouble(); value = config;
    } else if (path == 'mission')
      value = mission;
    else if (path == 'mission/cancel')
      value = mission = {...mission, 'active': false, 'status': 'cancelled'};
    else if (path == 'goal')
      value = goal;
    else if (path == 'goal/cancel')
      value = goal = {...goal, 'active': false, 'status': 'cancelled'};
    else if (path == 'config')
      value = config;
    else if (path == 'history')
      value = {'messages': histories['${o.queryParameters['session']}'] ?? []};
    else if (path == 'jobs')
      value = {'jobs': jobs.values.toList().reversed.toList()};
    else if (path == 'observation')
      value = {
        'planner_available': true,
        'frame_age_s': .1,
        'pose_age_s': .1,
        'grid_age_s': .1,
        'candidates': []
      };
    else if (path == 'profiles/select') {
      selected = '${body['id']}';
      value = config;
    } else if (path == 'profiles/save') {
      value = config;
    } else if (path == 'messages' ||
        path == 'chat' ||
        path == 'tasks' ||
        path == 'connection/test') {
      if (postGate != null) await postGate!.future;
      final id = 'job${jobs.length}';
      value = {
        'id': id,
        'session_id': body['session_id'] ?? 'test',
        'kind': path == 'tasks' ? 'task' : 'chat',
        'text': body['text'] ?? 'test',
        'mode': body['mode'] ?? 'preview',
        'profile_name': 'My vision model',
        'status': 'running',
        'steps': [],
        'result': null,
        'image_attached': body['include_image'] == true
      };
      jobs[id] = (value as Map).cast<String, dynamic>();
      code = 202;
    } else if (path.startsWith('jobs/')) {
      if (missingJob)
        return ResponseBody.fromString(
            jsonEncode({'text': 'request not found'}), 400,
            headers: {
              Headers.contentTypeHeader: ['application/json']
            });
      final parts = path.split('/');
      final j = jobs[parts[1]]!;
      if (parts.length == 3) {
        j['status'] = {
          'cancel': 'cancelled',
          'pause': 'paused',
          'resume': 'running'
        }[parts[2]];
      } else if (finish && j['status'] == 'running') {
        j['status'] = 'completed';
        j['result'] = j['kind'] == 'task'
            ? 'Target planned, no motion.'
            : 'I can see the room.';
        if (j['kind'] == 'task')
          j['steps'] = [
            {
              'step': 1,
              'decision': {
                'action': 'move',
                'candidate_id': 'front_left',
                'reason': 'Observe the open side.'
              },
              'execution': {
                'planning': true,
                'status': 'planned',
                'goal_id': 'linked',
                'executed': false,
                'frame': 'world',
                'target': {'x': .45, 'y': .3, 'z': 0},
                'trajectory': [
                  [0, 0, 0],
                  [.2, .1, 0],
                  [.45, .3, 0]
                ],
                'trajectory_points': 3
              }
            }
          ];
        else
          histories['${j['session_id']}'] = [
            {'role': 'user', 'content': j['text']},
            {'role': 'assistant', 'content': j['result']}
          ];
      }
      value = j;
    }
    return ResponseBody.fromString(jsonEncode(value), code, headers: {
      Headers.contentTypeHeader: ['application/json']
    });
  }

  @override
  void close({bool force = false}) {}
  Dio dio() =>
      Dio(BaseOptions(baseUrl: 'http://device:8000'))..httpClientAdapter = this;
}

void main() {
  test('native API stores no key and goal polling does not invoke inference',
      () async {
    final f = Fixture()
      ..goal = {'active': true, 'status': 'planned'}
      ..mission = {
        'id': 'task',
        'active': true,
        'kind': 'navigate',
        'status': 'running',
        'phase': 'moving',
        'steps': 2,
        'calls': 3,
        'message': 'Approaching the doorway'
      };
    final c = AssistantClient(f.dio());
    addTearDown(c.dispose);
    await c.load();
    expect(c.profile.containsKey('api_key'), false);
    expect(await c.send('What is ahead?'), true);
    await c.refreshJobs();
    expect(c.busyChat, false);
    expect(c.goalActive, true);
    for (var i = 0; i < 4; i++) {
      await c.refreshJobs();
    }
    expect(
        f.requests
            .where((r) => r.method == 'POST' && r.path == '/llm/messages')
            .length,
        1);
    expect(await c.send('Go there'), true);
    await c.refreshJobs();
    await c.cancelGoal();
    expect(c.goalActive, false);
  });
  Future<void> pump(WidgetTester t, Fixture f,
      {Size size = const Size(1440, 900), double keyboard = 0}) async {
    await t.binding.setSurfaceSize(size);
    addTearDown(() => t.binding.setSurfaceSize(null));
    SharedPreferences.setMockInitialValues({});
    final prefs = await SharedPreferences.getInstance();
    await t.pumpWidget(ProviderScope(
        overrides: [
          sharedPreferencesProvider.overrideWithValue(prefs),
          deviceIpProvider.overrideWith((_) => 'device'),
          dioProvider.overrideWith((_) => f.dio())
        ],
        child: MaterialApp(
            theme: ThemeData.dark(useMaterial3: true),
            home: Builder(
                builder: (context) => MediaQuery(
                    data: MediaQuery.of(context).copyWith(
                        viewInsets: EdgeInsets.only(bottom: keyboard)),
                    child: Scaffold(
                        body: OperateAssistantWorkspace(
                            child: const Column(children: [
                      OperateAssistantToggle(large: true),
                      Expanded(child: SizedBox(key: ValueKey('native-map')))
                    ]))))))));
    await t.pump();
    await t.pump();
    await t.tap(find.byKey(const ValueKey('operate-assistant-toggle')));
    for (var i = 0; i < 4; i++) {
      await t.pump(const Duration(milliseconds: 100));
    }
  }

  Future<void> close(WidgetTester t) async {
    await t.pumpWidget(const SizedBox());
    await t.pump();
  }

  test('loop history is synchronized without duplicates and keeps a pending question', () async {
    final f = Fixture()..finish = false;
    final c = AssistantClient(f.dio());
    addTearDown(c.dispose);
    await c.load();
    await c.send('What do you see?');
    f.histories[c.session] = [
      {'role': 'assistant', 'content': 'Round 2 · Target reached\nView: Doorway\nWhy: Exit is visible'}];
    await c.refreshJobs();
    await c.refreshJobs();
    expect(c.messages.where((m) => m['content'].toString().startsWith('Round 2')).length, 1);
    expect(c.messages.last['content'], 'What do you see?');
    expect(f.jobs.length, 1);
  });

  testWidgets('task timeout can be set without sending a model request', (t) async {
    final f = Fixture();
    await pump(t, f);
    await t.tap(find.byTooltip('Task timing')); await t.pumpAndSettle();
    await t.enterText(find.byType(TextFormField), '40');
    await t.tap(find.text('Save'));
    for (var i = 0; i < 8; i++) { await t.pump(const Duration(milliseconds:100)); }
    expect(f.timeout, 40);
    expect(f.jobs, isEmpty);
    await close(t);
  });

  testWidgets('a blocked search is visibly paused instead of failed', (t) async {
    final f = Fixture()..mission = {
      'id': 'task', 'active': false, 'status': 'waiting_path', 'phase': 'blocked',
      'objective': 'Find printer and go beside',
      'message': 'No verified movement or retreat path is available. Reposition before retrying.'};
    await pump(t, f);
    expect(find.text('Task paused').hitTestable(), findsOneWidget);
    expect(find.text('Task failed'), findsNothing);
    expect(find.textContaining('No verified movement'), findsOneWidget);
    expect(find.byKey(const ValueKey('assistant-cancel-mission')).hitTestable(), findsOneWidget);
    expect(f.jobs, isEmpty);
    await close(t);
  });

  testWidgets('sensor recovery visibly holds the task and remains cancellable', (t) async {
    final f = Fixture()..mission = {
      'id': 'task', 'active': true, 'status': 'running', 'phase': 'recovering',
      'steps': 9, 'calls': 9, 'objective': 'Cross the corridor and find the restroom',
      'message': 'Depth/odometry interrupted; holding while sensors recover'};
    await pump(t, f);
    expect(find.text('Waiting for sensors').hitTestable(), findsOneWidget);
    expect(find.text('Motion stopped · waiting to resume the original task'), findsOneWidget);
    expect(find.text('Task failed'), findsNothing);
    expect(find.byKey(const ValueKey('assistant-cancel-mission')).hitTestable(), findsOneWidget);
    await close(t);
  });

  testWidgets('overall task remains prominent across running, failed and completed', (t) async {
    final f = Fixture()..mission = {
      'id': 'task', 'active': true, 'status': 'running', 'phase': 'moving',
      'steps': 2, 'calls': 3, 'objective': 'Find the office',
      'message': 'Local target reached. Continuing the task.'};
    f.goal = {'active': false, 'status': 'arrived'};
    await pump(t, f);
    expect(find.text('Continuing task').hitTestable(), findsOneWidget);
    expect(find.text('Local target reached · continuing'), findsOneWidget);
    expect(find.byKey(const ValueKey('assistant-cancel-goal')), findsNothing);
    final c = ProviderScope.containerOf(t.element(find.byType(OperateAssistantWorkspace)))
        .read(assistantProvider);
    f.mission = {...f.mission, 'active': false, 'status': 'failed', 'phase': 'stopped',
      'message': 'No progress after three attempts; task stopped'};
    await t.runAsync(c.refreshJobs); await t.pump();
    expect(find.text('Task failed').hitTestable(), findsOneWidget);
    expect(find.text('Continuing task'), findsNothing);
    await t.tap(find.byTooltip('Task details')); await t.pumpAndSettle();
    expect(find.textContaining('No progress after three attempts'), findsWidgets);
    await t.tap(find.text('Close')); await t.pumpAndSettle();
    f.mission = {...f.mission, 'status': 'completed', 'message': 'Office confirmed in two fresh frames'};
    await t.runAsync(c.refreshJobs); await t.pump();
    expect(find.text('Task completed').hitTestable(), findsOneWidget);
    expect(find.byKey(const ValueKey('assistant-cancel-mission')), findsNothing);
    expect(f.requests.where((r) => r.method == 'POST'), isEmpty);
    await close(t);
  });

  testWidgets('lost connection never looks like a continuing or finished task', (t) async {
    final f = Fixture()..mission = {'id': 'task', 'active': true,
      'status': 'running', 'phase': 'moving'};
    await pump(t, f);
    final c = ProviderScope.containerOf(t.element(find.byType(OperateAssistantWorkspace)))
        .read(assistantProvider);
    f.offline = true;
    await t.runAsync(c.refreshJobs); await t.pump();
    expect(find.text('Connection lost').hitTestable(), findsOneWidget);
    expect(find.text('Continuing task'), findsNothing);
    expect(find.text('Task completed'), findsNothing);
    await close(t);
  });

  testWidgets(
      'native dock has one composer, keeps map, and no plugin or task tabs',
      (t) async {
    await pump(t, Fixture());
    expect(find.byKey(const ValueKey('native-map')), findsOneWidget);
    expect(find.text('Task'), findsNothing);
    expect(find.byKey(const ValueKey('assistant-trajectory')), findsNothing);
    await t.tap(find.byTooltip('Model connections'));
    await t.pumpAndSettle();
    expect(find.byType(AssistantConnections), findsOneWidget);
    expect(find.text('Model supports images'), findsNothing);
    expect(find.text('Image'), findsNothing);
    expect(find.text('Image attached'), findsNothing);
    await close(t);
  });
  testWidgets('Enter sends once; Shift Enter and IME do not send', (t) async {
    final f = Fixture();
    await pump(t, f);
    final input = find.byKey(const ValueKey('assistant-input'));
    await t.enterText(input, 'hello');
    await t.sendKeyEvent(LogicalKeyboardKey.enter);
    for (var i = 0; i < 12; i++) {
      await t.pump(const Duration(milliseconds: 100));
    }
    expect(f.jobs.length, 1);
    expect(f.jobs.values.single['image_attached'], isTrue);
    expect(find.text('Image'), findsNothing);
    await t.enterText(input, 'draft');
    await t.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
    await t.sendKeyEvent(LogicalKeyboardKey.enter);
    await t.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
    await t.pump();
    expect(f.jobs.length, 1);
    t.widget<TextField>(input).controller!.value = const TextEditingValue(
        text: 'zhong', composing: TextRange(start: 0, end: 5));
    await t.sendKeyEvent(LogicalKeyboardKey.enter);
    await t.pump();
    expect(f.jobs.length, 1);
    await close(t);
  });
  for (final example in [
    (const Size(390, 844), 0.0),
    (const Size(390, 844), 300.0),
    (const Size(740, 360), 140.0)
  ]) {
    testWidgets('native compact active target fits $example', (t) async {
      final f = Fixture()
        ..finish = false
        ..goal = {'active': true, 'status': 'planned'}
        ..mission = {
          'id': 'task',
          'active': true,
          'kind': 'navigate',
          'status': 'running',
          'phase': 'moving',
          'steps': 2,
          'calls': 3,
          'message': 'Approaching the doorway'
        };
      await pump(t, f, size: example.$1, keyboard: example.$2);
      await t.enterText(
          find.byKey(const ValueKey('assistant-input')), 'a question');
      await t.pump();
      await t.tap(find.byKey(const ValueKey('assistant-send')));
      for (var i = 0; i < 5; i++) {
        await t.pump(const Duration(milliseconds: 100));
      }
      expect(find.byKey(const ValueKey('assistant-cancel-goal')), findsNothing);
      expect(
          find.byKey(const ValueKey('assistant-cancel-mission')).hitTestable(),
          findsOneWidget);
      expect(find.text('Continuing task').hitTestable(), findsOneWidget);
      expect(t.takeException(), isNull);
      await close(t);
    });
  }
}

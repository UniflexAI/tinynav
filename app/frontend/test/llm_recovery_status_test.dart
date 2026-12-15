import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/llm/task_status.dart';

void main() {
  testWidgets('ordinary navigation recovery is visible without an AI task', (t) async {
    final banner = navigationRecoveryBanner({'localization': {
      'generation': 'recovery', 'active': true, 'phase': 'observing',
      'reason': 'Original route held', 'health': {'stable': false}
    }})!;
    var cancelled = false;
    await t.pumpWidget(MaterialApp(home: Scaffold(body: AssistantTaskStatus(
      task: banner, compact: true, connected: true, onCancel: () => cancelled = true))));
    expect(find.text('Recovering localization'), findsOneWidget);
    expect(find.text('Translation stopped · observing safely'), findsOneWidget);
    expect(find.textContaining('decisions'), findsNothing);
    await t.tap(find.byTooltip('Cancel recovery'));
    expect(cancelled, true);
    expect(t.takeException(), isNull);
    await t.pumpWidget(const SizedBox());
  });
  testWidgets('map alignment and retained task stage are explicit', (t) async {
    await t.pumpWidget(MaterialApp(home: Scaffold(body: AssistantTaskStatus(
      task: const {'active': true, 'status': 'running', 'phase': 'relocalizing',
        'stage': 'approach', 'objective': 'Find restroom', 'recovery_state': {'phase': 'relocalizing'}},
      compact: false, connected: true, onCancel: () {}))));
    expect(find.text('Relocalizing'), findsOneWidget);
    expect(find.text('Waiting for verified map alignment'), findsOneWidget);
    await t.tap(find.byTooltip('Task details'));
    await t.pump();
    expect(find.textContaining('Task stage: approach'), findsOneWidget);
    expect(t.takeException(), isNull);
    await t.pumpWidget(const SizedBox());
  });
  testWidgets('unverified localization stays paused instead of complete', (t) async {
    await t.pumpWidget(MaterialApp(home: Scaffold(body: AssistantTaskStatus(
      task: const {'active': false, 'status': 'waiting_localization', 'phase': 'stopped',
        'message': 'Fresh consistent map fixes required'}, compact: true, connected: true, onCancel: () {}))));
    expect(find.text('Task paused'), findsOneWidget);
    expect(find.text('Fresh consistent map fixes required'), findsOneWidget);
    expect(find.text('Task completed'), findsNothing);
    expect(t.takeException(), isNull);
    await t.pumpWidget(const SizedBox());
  });
}

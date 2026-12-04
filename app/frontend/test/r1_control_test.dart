import 'dart:async';

import 'package:dio/dio.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/core/models.dart';
import 'package:tinynav_app/core/providers.dart';
import 'package:tinynav_app/pages/operate_tab.dart';

void main() {
  testWidgets('R1 requires Stance and confirmation before requesting Start', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(1000, 900);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final status = StreamController<DeviceStatus>();
    addTearDown(status.close);
    final requests = <String>[];
    final dio = Dio();
    dio.interceptors.add(
      InterceptorsWrapper(
        onRequest: (options, handler) {
          requests.add(options.data['command'] as String);
          handler.resolve(
            Response(requestOptions: options, data: {'ok': true}),
          );
        },
      ),
    );
    final noR1Movement = find.byWidgetPredicate(
      (widget) => widget is IgnorePointer && widget.ignoring,
    );
    Future<void> showStatus(int fsmId, {bool transitioning = false}) async {
      status.add(
        DeviceStatus.fromJson({
          'online': true,
          'robotType': 'r1',
          'robotControl': {'fsmId': fsmId, 'transitioning': transitioning},
        }),
      );
      await tester.pumpAndSettle();
    }

    Future<void> selectMode(String mode) async {
      await tester.tap(find.byTooltip('Change R1 mode'));
      await tester.pumpAndSettle();
      await tester.tap(find.widgetWithText(PopupMenuItem<String>, mode));
      await tester.pumpAndSettle();
    }

    Future<void> confirmMode(String mode) async {
      await tester.tap(find.widgetWithText(FilledButton, mode));
      await tester.pumpAndSettle();
    }

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          dioProvider.overrideWithValue(dio),
          deviceStatusProvider.overrideWith((ref) => status.stream),
        ],
        child: const MaterialApp(home: Scaffold(body: OperateTab())),
      ),
    );
    await showStatus(0);
    expect(find.text('ZeroTorque'), findsOneWidget);
    expect(noR1Movement, findsWidgets);
    await tester.tap(find.byTooltip('Change R1 mode'));
    await tester.pumpAndSettle();
    expect(
      tester
          .widget<PopupMenuItem<String>>(
            find.widgetWithText(PopupMenuItem<String>, 'Start'),
          )
          .enabled,
      isFalse,
    );
    await tester.tap(find.widgetWithText(PopupMenuItem<String>, 'Stance'));
    await tester.pumpAndSettle();
    expect(requests, isEmpty);
    await confirmMode('Stance');
    expect(requests, ['stance']);

    await showStatus(4);
    await selectMode('Start');
    expect(requests, ['stance']);
    await confirmMode('Start');
    expect(requests, ['stance', 'start']);
    await showStatus(4, transitioning: true);
    expect(find.text('Changing mode…'), findsOneWidget);
    await showStatus(811);
    expect(find.text('Start'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });
}

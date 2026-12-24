import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/pages/full_view.dart';
import 'package:tinynav_app/pages/operate_tab.dart';

void main() {
  testWidgets('Operate switches OCC modes without a connected robot',
      (tester) async {
    await tester.binding.setSurfaceSize(const Size(390, 844));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    await tester.pumpWidget(const ProviderScope(
      child: MaterialApp(home: Scaffold(body: OperateTab())),
    ));
    for (final mode in [LocalMode.grid, LocalMode.full, LocalMode.scene]) {
      await tester.tap(find.byType(LocalModeMenu));
      await tester.pumpAndSettle();
      await tester.tap(find.text(mode.label).last);
      await tester.pumpAndSettle();
      expect(
          tester.widget<LocalModeMenu>(find.byType(LocalModeMenu)).mode, mode);
      expect(find.byType(FullView),
          mode == LocalMode.full ? findsOneWidget : findsNothing);
    }
  });
}

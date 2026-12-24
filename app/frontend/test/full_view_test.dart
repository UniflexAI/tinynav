import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tinynav_app/pages/full_view.dart';
import 'package:tinynav_app/pages/operate_tab.dart';

void main() {
  test(
      'Full View covers the panel, pans to both edges and fits without stretching',
      () {
    for (final size in [
      const Size(390, 562),
      const Size(850, 560),
      const Size(300, 690)
    ]) {
      final initial = fullViewRect(size, fill: true);
      expect(initial.width / initial.height, closeTo(9 / 16, 1e-8));
      expect(initial.width, greaterThanOrEqualTo(size.width));
      expect(initial.height, greaterThanOrEqualTo(size.height));
      expect(initial.top + initial.height * 400 / 512,
          inInclusiveRange(0, size.height));
      expect(
          fullViewRect(size, fill: true, vertical: -1).top, closeTo(0, 1e-8));
      expect(fullViewRect(size, fill: true, vertical: 2).bottom,
          closeTo(size.height, 1e-8));
      final fit = fullViewRect(size, fill: false);
      expect(fit.width, lessThanOrEqualTo(size.width));
      expect(fit.height, lessThanOrEqualTo(size.height));
    }
  });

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

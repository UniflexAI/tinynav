import 'dart:async';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'assistant.dart';
import 'assistant_connections.dart';

const _mint = Color(0xFF87E4C9),
    _violet = Color(0xFFB4A7FF),
    _muted = Color(0xFF91A2BB),
    _surface = Color(0xFF101A2B);

class OperateAssistantToggle extends ConsumerWidget {
  const OperateAssistantToggle({super.key, this.large = false});
  final bool large;
  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final open = ref.watch(operateAssistantOpenProvider);
    return Padding(
        padding: const EdgeInsets.only(left: 6),
        child: Tooltip(
            message: 'AI Copilot',
            child: Semantics(
                button: true,
                toggled: open,
                child: InkWell(
                    key: const ValueKey('operate-assistant-toggle'),
                    borderRadius: BorderRadius.circular(22),
                    onTap: () => ref
                        .read(operateAssistantOpenProvider.notifier)
                        .state = !open,
                    child: AnimatedContainer(
                        duration: const Duration(milliseconds: 220),
                        padding: EdgeInsets.symmetric(
                            horizontal: large ? 14 : 11, vertical: 10),
                        decoration: BoxDecoration(
                            borderRadius: BorderRadius.circular(22),
                            gradient: LinearGradient(
                                colors:
                                    open
                                        ? [
                                            const Color(0xFF284E4C),
                                            const Color(0xFF343154)
                                          ]
                                        : [
                                            const Color(0xFF1B333B),
                                            const Color(0xFF22263D)
                                          ]),
                            border: Border.all(
                                color: open
                                    ? _mint
                                    : _mint.withValues(alpha: .35)),
                            boxShadow: open
                                ? [
                                    BoxShadow(
                                        color: _mint.withValues(alpha: .12),
                                        blurRadius: 20)
                                  ]
                                : []),
                        child: Row(mainAxisSize: MainAxisSize.min, children: [
                          const Icon(Icons.auto_awesome_rounded,
                              color: _mint, size: 17),
                          const SizedBox(width: 6),
                          Text(large ? 'AI Copilot' : 'AI',
                              style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 12,
                                  fontWeight: FontWeight.w700))
                        ]))))));
  }
}

/// A native dock on wide windows and an in-page bottom panel on smaller ones.
class OperateAssistantWorkspace extends ConsumerWidget {
  const OperateAssistantWorkspace({super.key, required this.child});
  final Widget child;
  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final open = ref.watch(operateAssistantOpenProvider);
    return LayoutBuilder(builder: (context, c) {
      final docked = c.maxWidth >= 1100;
      Widget panel() => AssistantPanel(
          onClose: () =>
              ref.read(operateAssistantOpenProvider.notifier).state = false);
      return Stack(children: [
        Row(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Expanded(child: child),
          if (open && docked)
            SizedBox(
                width: (c.maxWidth * .28).clamp(370.0, 430.0),
                child: Padding(
                    padding: const EdgeInsets.fromLTRB(0, 12, 14, 12),
                    child: panel()))
        ]),
        if (open && !docked)
          Positioned(
              left: 8,
              right: 8,
              bottom: 8,
              height: c.maxHeight < 250
                  ? c.maxHeight
                  : math.min(
                      c.maxHeight - 56, math.max(220, c.maxHeight * .72)),
              child: panel()),
      ]);
    });
  }
}

class AssistantPanel extends ConsumerWidget {
  const AssistantPanel({super.key, required this.onClose});
  final VoidCallback onClose;
  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final client = ref.watch(assistantProvider);
    return _AssistantBody(
        key: ObjectKey(client),
        client: client,
        title: 'AI Copilot',
        onClose: onClose);
  }
}

class _AssistantBody extends StatefulWidget {
  const _AssistantBody(
      {super.key,
      required this.client,
      required this.title,
      required this.onClose});
  final AssistantClient client;
  final String title;
  final VoidCallback onClose;
  @override
  State<_AssistantBody> createState() => _AssistantBodyState();
}

class _AssistantBodyState extends State<_AssistantBody> {
  final _text = TextEditingController(), _scroll = ScrollController();
  int _count = -1;
  late final FocusNode _inputFocus = FocusNode(onKeyEvent: (_, event) {
    if ((event is KeyDownEvent || event is KeyRepeatEvent) &&
        (event.logicalKey == LogicalKeyboardKey.enter ||
            event.logicalKey == LogicalKeyboardKey.numpadEnter) &&
        !HardwareKeyboard.instance.isShiftPressed &&
        !(_text.value.composing.isValid &&
            !_text.value.composing.isCollapsed)) {
      if (event is KeyDownEvent) unawaited(_send());
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  });
  AssistantClient get c => widget.client;
  @override
  void initState() {
    super.initState();
    _text.text = c.chatDraft;
    _text.addListener(() => c.draft(_text.text));
    c.attach();
  }

  Future<void> _send() async {
    if (c.loading || c.submitting || c.busyChat) return;
    final text = _text.text;
    if (await c.send(text) && mounted && _text.text == text) {
      _text.clear();
    }
  }

  Widget chip(String text, {Color color = _mint, IconData? icon}) => Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
      decoration: BoxDecoration(
          color: color.withValues(alpha: .09),
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: color.withValues(alpha: .18))),
      child: Row(mainAxisSize: MainAxisSize.min, children: [
        if (icon != null) ...[
          Icon(icon, size: 12, color: color),
          const SizedBox(width: 4)
        ],
        Text(text,
            style: TextStyle(
                color: color, fontSize: 10, fontWeight: FontWeight.w600))
      ]));
  @override
  Widget build(BuildContext context) => LayoutBuilder(builder: (context, box) {
        final short = box.maxHeight < 440, veryShort = box.maxHeight < 310;
        final count = c.messages.length;
        if (count != _count) {
          _count = count;
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (mounted && _scroll.hasClients) {
              _scroll.animateTo(_scroll.position.maxScrollExtent,
                  duration: const Duration(milliseconds: 180),
                  curve: Curves.easeOut);
            }
          });
        }
        final job = c.chatJob;
        final busy = c.busyChat;
        return Material(
            color: _surface,
            elevation: 12,
            shadowColor: Colors.black54,
            borderRadius: BorderRadius.circular(23),
            clipBehavior: Clip.antiAlias,
            child: DecoratedBox(
                key: const ValueKey('operate-assistant-panel'),
                decoration: BoxDecoration(
                    border: Border.all(color: _mint.withValues(alpha: .22)),
                    borderRadius: BorderRadius.circular(23),
                    gradient: const LinearGradient(
                        begin: Alignment.topLeft,
                        end: Alignment.bottomRight,
                        colors: [Color(0xFF182638), Color(0xFF11182A)])),
                child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Padding(
                          padding: EdgeInsets.fromLTRB(
                              16, veryShort ? 5 : 14, 8, veryShort ? 4 : 9),
                          child: Row(children: [
                            Container(
                                width: 34,
                                height: 34,
                                decoration: BoxDecoration(
                                    borderRadius: BorderRadius.circular(12),
                                    gradient: LinearGradient(colors: [
                                      _mint.withValues(alpha: .2),
                                      _violet.withValues(alpha: .25)
                                    ])),
                                child: const Icon(Icons.auto_awesome_rounded,
                                    size: 19, color: _mint)),
                            const SizedBox(width: 10),
                            Expanded(
                                child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                  Text(widget.title,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(
                                          color: Colors.white,
                                          fontSize: 16,
                                          fontWeight: FontWeight.w700)),
                                  if (!short)
                                    const Text('Observe. Decide. Navigate.',
                                        style: TextStyle(
                                            color: _muted,
                                            fontSize: 10,
                                            letterSpacing: .4))
                                ])),
                            if (veryShort && c.missionActive)
                              IconButton(
                                  key: const ValueKey(
                                      'assistant-cancel-mission'),
                                  tooltip: 'Cancel task',
                                  onPressed: c.cancelMission,
                                  visualDensity: VisualDensity.compact,
                                  icon: const Icon(Icons.stop_circle_outlined,
                                      size: 18, color: Color(0xFFFFA39F))),
                            if (veryShort && c.goalActive)
                              IconButton(
                                  key: const ValueKey('assistant-cancel-goal'),
                                  tooltip: 'Cancel target',
                                  onPressed: c.cancelGoal,
                                  visualDensity: VisualDensity.compact,
                                  icon: const Icon(Icons.my_location,
                                      size: 17, color: _mint)),
                            IconButton(
                                tooltip: 'Model connections',
                                onPressed: () =>
                                    showAssistantConnections(context, c),
                                visualDensity: VisualDensity.compact,
                                icon: const Icon(Icons.tune_rounded,
                                    size: 19, color: _muted)),
                            IconButton(
                                key: const ValueKey('assistant-close'),
                                tooltip: 'Collapse assistant',
                                onPressed: widget.onClose,
                                visualDensity: VisualDensity.compact,
                                icon: const Icon(
                                    Icons.keyboard_arrow_down_rounded,
                                    color: _muted))
                          ])),
                      if (!short)
                        Padding(
                            padding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
                            child: Container(
                                padding:
                                    const EdgeInsets.symmetric(horizontal: 10),
                                decoration: BoxDecoration(
                                    color: Colors.black.withValues(alpha: .18),
                                    border: Border.all(color: Colors.white10),
                                    borderRadius: BorderRadius.circular(12)),
                                child: Row(children: [
                                  Icon(Icons.circle,
                                      size: 7,
                                      color: c.connected
                                          ? _mint
                                          : const Color(0xFFFFC478)),
                                  const SizedBox(width: 9),
                                  Expanded(
                                      child: DropdownButtonHideUnderline(
                                          child: DropdownButton<String>(
                                              key: const ValueKey(
                                                  'assistant-model'),
                                              value: c.profiles.any((p) =>
                                                      p['id'] == c.selected)
                                                  ? c.selected
                                                  : null,
                                              isExpanded: true,
                                              isDense: false,
                                              dropdownColor: _surface,
                                              style: const TextStyle(
                                                  color: Colors.white,
                                                  fontSize: 12),
                                              hint: const Text('Select a model',
                                                  style:
                                                      TextStyle(color: _muted)),
                                              items: [
                                                for (final p in c.profiles)
                                                  DropdownMenuItem(
                                                      value: '${p['id']}',
                                                      child: Text(
                                                          '${p['name']}',
                                                          maxLines: 1,
                                                          overflow: TextOverflow
                                                              .ellipsis))
                                              ],
                                              onChanged: c.loading
                                                  ? null
                                                  : (id) async {
                                                      try {
                                                        await c.select(id!);
                                                      } catch (e) {
                                                        c.reportError(e);
                                                      }
                                                    }))),
                                  const Icon(Icons.hub_outlined,
                                      color: _muted, size: 15)
                                ]))),
                      if (!short)
                        Padding(
                            padding: const EdgeInsets.fromLTRB(16, 12, 16, 0),
                            child: Wrap(spacing: 6, runSpacing: 6, children: [
                              chip(
                                  c.connected ? 'Live context' : 'Disconnected',
                                  color: c.connected
                                      ? _mint
                                      : const Color(0xFFFFC478),
                                  icon: Icons.sensors_rounded),
                              chip(
                                  c.observation['planner_available'] == true
                                      ? 'Planner linked'
                                      : 'Planner not ready',
                                  color: _violet,
                                  icon: Icons.polyline_outlined),
                              chip(
                                  c.observation['device']?['navNodesRunning'] ==
                                          true
                                      ? 'Nav linked'
                                      : c.observation['execution_available'] == true
                                          ? 'Independent AI navigation'
                                          : 'Motion paused or unavailable',
                                  color: _muted)
                            ])),
                      if (c.loading)
                        const Padding(
                            padding: EdgeInsets.only(top: 8),
                            child: LinearProgressIndicator(
                                minHeight: 2, color: _mint)),
                      if (c.error != null)
                        Padding(
                            padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
                            child: Container(
                                padding: const EdgeInsets.fromLTRB(10, 6, 0, 6),
                                decoration: BoxDecoration(
                                    color: const Color(0xFFFFA477)
                                        .withValues(alpha: .1),
                                    borderRadius: BorderRadius.circular(10)),
                                child: Row(children: [
                                  const Icon(Icons.info_outline,
                                      size: 15, color: Color(0xFFFFC478)),
                                  const SizedBox(width: 7),
                                  Expanded(
                                      child: Text(c.error!,
                                          maxLines: short ? 2 : 3,
                                          overflow: TextOverflow.ellipsis,
                                          style: const TextStyle(
                                              color: Color(0xFFFFCE9F),
                                              fontSize: 11))),
                                  IconButton(
                                      tooltip: 'Retry connection',
                                      onPressed: c.load,
                                      icon:
                                          const Icon(Icons.refresh, size: 17)),
                                  IconButton(
                                      tooltip: 'Dismiss',
                                      onPressed: c.clearError,
                                      icon: const Icon(Icons.close, size: 15))
                                ]))),
                      Expanded(
                          child: SingleChildScrollView(
                              key: const ValueKey('assistant-scroll'),
                              controller: _scroll,
                              padding:
                                  const EdgeInsets.fromLTRB(16, 16, 16, 10),
                              child: _chat())),
                      if (c.mission['id'] != null && !veryShort)
                        Padding(
                            padding: const EdgeInsets.fromLTRB(16, 4, 12, 4),
                            child: Container(
                                key: const ValueKey('assistant-mission'),
                                padding: const EdgeInsets.all(9),
                                decoration: BoxDecoration(
                                    color: _violet.withValues(alpha: .09),
                                    borderRadius: BorderRadius.circular(12),
                                    border: Border.all(
                                        color: _violet.withValues(alpha: .25))),
                                child: Row(children: [
                                  const Icon(Icons.route_rounded,
                                      size: 17, color: _violet),
                                  const SizedBox(width: 8),
                                  Expanded(
                                      child: Column(
                                          crossAxisAlignment:
                                              CrossAxisAlignment.start,
                                          children: [
                                        Text(
                                            '${c.mission['kind'] == 'find' ? 'Find object' : 'Navigation task'} · ${c.mission['active'] == true ? c.mission['phase'] : c.mission['status']}',
                                            maxLines: 1,
                                            overflow: TextOverflow.ellipsis,
                                            style: const TextStyle(
                                                color: _violet,
                                                fontSize: 10,
                                                fontWeight: FontWeight.w700)),
                                        if (!veryShort) ...[
                                          const SizedBox(height: 3),
                                          Text(
                                              '${c.mission['objective']} · ${c.mission['message'] ?? ''}',
                                              maxLines: short ? 1 : 2,
                                              overflow: TextOverflow.ellipsis,
                                              style: const TextStyle(
                                                  color: _muted, fontSize: 10)),
                                        ],
                                        Text(
                                            '${c.mission['steps'] ?? 0} steps · ${c.mission['calls'] ?? 0}/${c.mission['max_calls'] ?? 20} decisions',
                                            style: const TextStyle(
                                                color: _muted, fontSize: 9)),
                                      ])),
                                  if (c.missionActive)
                                    IconButton(
                                        key: const ValueKey(
                                            'assistant-cancel-mission'),
                                        tooltip: 'Cancel task',
                                        onPressed: c.cancelMission,
                                        icon: const Icon(
                                            Icons.stop_circle_outlined,
                                            size: 19,
                                            color: Color(0xFFFFA39F))),
                                ]))),
                      if (job != null && busy)
                        Padding(
                            padding: const EdgeInsets.fromLTRB(16, 2, 16, 8),
                            child: Row(children: [
                              const SizedBox(
                                  width: 11,
                                  height: 11,
                                  child: CircularProgressIndicator(
                                      strokeWidth: 1.5, color: _mint)),
                              const SizedBox(width: 8),
                              Expanded(
                                  child: Text(
                                      '${'${job['status']}'} · ${job['profile_name']}',
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style: const TextStyle(
                                          color: _muted, fontSize: 10))),
                              IconButton(
                                  key: const ValueKey('assistant-cancel'),
                                  tooltip: 'Cancel request',
                                  onPressed: () => c.control('cancel'),
                                  icon: const Icon(Icons.stop_circle_outlined,
                                      size: 19, color: Color(0xFFFFA39F)))
                            ])),
                      if (c.goal.isNotEmpty && !veryShort)
                        Padding(
                            padding: const EdgeInsets.fromLTRB(16, 6, 10, 6),
                            child: Row(children: [
                              Icon(
                                  c.goalActive
                                      ? Icons.my_location
                                      : Icons.check_circle_outline,
                                  size: 15,
                                  color: _mint),
                              const SizedBox(width: 7),
                              Expanded(
                                  child: Text(
                                      c.goalActive
                                          ? 'Target active until arrival or cancellation'
                                          : {
                                                'arrived': 'Target reached',
                                                'cancelled': 'Target cancelled',
                                                'failed': 'Target unavailable',
                                                'expired': 'Target ended'
                                              }[c.goal['status']] ??
                                              'No active target',
                                      style: const TextStyle(
                                          color: _muted, fontSize: 10))),
                              if (c.goalActive)
                                IconButton(
                                    key:
                                        const ValueKey('assistant-cancel-goal'),
                                    tooltip: 'Cancel target',
                                    onPressed: c.cancelGoal,
                                    icon: const Icon(Icons.close,
                                        size: 17, color: _mint)),
                            ])),
                      _composer(short: short, veryShort: veryShort, busy: busy),
                    ])));
      });
  Widget _chat() {
    if (c.messages.isEmpty) {
      return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const SizedBox(height: 12),
        const Icon(Icons.blur_on_rounded, color: _mint, size: 40),
        const SizedBox(height: 14),
        const Text('A second pair of eyes.',
            style: TextStyle(
                color: Colors.white,
                fontSize: 23,
                fontWeight: FontWeight.w700,
                height: 1.18)),
        const SizedBox(height: 10),
        const Text(
            'Ask about the live view, then turn an idea into a local target.',
            style: TextStyle(color: _muted, fontSize: 12, height: 1.7)),
        const SizedBox(height: 20),
        for (final text in [
          'What is in front of me?',
          'Where might the exit be?'
        ])
          Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: ActionChip(
                  label: Text(text, style: const TextStyle(fontSize: 11)),
                  avatar: const Icon(Icons.north_east, size: 13, color: _mint),
                  onPressed: () => _text.text = text)),
      ]);
    }
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      for (final m in c.messages)
        Align(
            alignment: m['role'] == 'user'
                ? Alignment.centerRight
                : Alignment.centerLeft,
            child: Container(
                margin: const EdgeInsets.only(bottom: 14),
                padding: const EdgeInsets.all(13),
                constraints: const BoxConstraints(maxWidth: 370),
                decoration: BoxDecoration(
                    color: m['role'] == 'user'
                        ? const Color(0xFF26453F)
                        : const Color(0xFF202A3D),
                    borderRadius: BorderRadius.only(
                        topLeft: const Radius.circular(16),
                        topRight: const Radius.circular(16),
                        bottomLeft:
                            Radius.circular(m['role'] == 'user' ? 16 : 4),
                        bottomRight:
                            Radius.circular(m['role'] == 'user' ? 4 : 16)),
                    border:
                        Border.all(color: Colors.white.withValues(alpha: .04))),
                child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(m['role'] == 'user' ? 'You' : 'COPILOT',
                          style: TextStyle(
                              color: m['role'] == 'user' ? _mint : _violet,
                              fontSize: 9,
                              fontWeight: FontWeight.w700,
                              letterSpacing: 1)),
                      const SizedBox(height: 7),
                      SelectableText('${m['content'] ?? ''}',
                          style: const TextStyle(
                              color: Color(0xFFE5EBF6),
                              fontSize: 12,
                              height: 1.65))
                    ]))),
      if (c.chatJob != null && !c.busyChat)
        Wrap(spacing: 6, children: [
          chip(_status(c.chatJob!), color: _muted),
          if (c.chatJob!['image_missing'] == true)
            chip('No fresh frame', color: const Color(0xFFFFC478))
        ]),
      Align(
          alignment: Alignment.centerLeft,
          child: TextButton.icon(
              onPressed: c.busyChat
                  ? null
                  : () {
                      c.newChat();
                      _text.clear();
                    },
              icon: const Icon(Icons.add_comment_outlined, size: 14),
              label: const Text('New conversation',
                  style: TextStyle(fontSize: 11))))
    ]);
  }

  String _status(Map<String, dynamic> j) =>
      {
        'completed': 'Finished',
        'running': 'Processing',
        'queued': 'Queued',
        'paused': 'Paused',
        'cancelled': 'Cancelled',
        'failed': 'Failed',
        'stopped': 'Stopped',
        'lost': 'Unavailable'
      }[j['status']] ??
      'Ready';
  Widget _composer(
          {required bool short, required bool veryShort, required bool busy}) =>
      Container(
          padding: EdgeInsets.fromLTRB(12, veryShort ? 6 : 10, 12, 10),
          decoration: const BoxDecoration(
              border: Border(top: BorderSide(color: Colors.white10))),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Container(
                decoration: BoxDecoration(
                    color: const Color(0xFF0C1422),
                    borderRadius: BorderRadius.circular(14),
                    border:
                        Border.all(color: Colors.white.withValues(alpha: .12))),
                child:
                    Row(crossAxisAlignment: CrossAxisAlignment.end, children: [
                  Expanded(
                      child: TextField(
                          key: const ValueKey('assistant-input'),
                          controller: _text,
                          focusNode: _inputFocus,
                          minLines: 1,
                          maxLines: short ? 2 : 3,
                          maxLength: 8000,
                          onChanged: c.draft,
                          style: const TextStyle(
                              color: Colors.white, fontSize: 12, height: 1.5),
                          textInputAction: kIsWeb
                              ? TextInputAction.newline
                              : TextInputAction.send,
                          onSubmitted: (_) {
                            if (!HardwareKeyboard.instance.isShiftPressed) {
                              unawaited(_send());
                            }
                          },
                          decoration: const InputDecoration(
                              hintText:
                                  'Ask a question or tell me where to go…',
                              hintStyle: TextStyle(color: _muted, fontSize: 11),
                              border: InputBorder.none,
                              contentPadding: EdgeInsets.all(12),
                              counterText: ''))),
                  Padding(
                      padding: const EdgeInsets.all(5),
                      child: ValueListenableBuilder<TextEditingValue>(
                          valueListenable: _text,
                          builder: (_, value, __) => IconButton.filled(
                              key: const ValueKey('assistant-send'),
                              tooltip: 'Send message',
                              style: IconButton.styleFrom(
                                  backgroundColor: _mint,
                                  foregroundColor: const Color(0xFF102826)),
                              onPressed: busy ||
                                      c.submitting ||
                                      c.loading ||
                                      value.text.trim().isEmpty
                                  ? null
                                  : _send,
                              icon: const Icon(Icons.arrow_upward_rounded,
                                  size: 19))))
                ])),
            if (!veryShort)
              const Padding(
                  padding: EdgeInsets.only(top: 4),
                  child: Align(
                      alignment: Alignment.centerRight,
                      child: Text('Enter to send · Shift+Enter for a new line',
                          textAlign: TextAlign.end,
                          style: TextStyle(color: _muted, fontSize: 9)))),
          ]));
  @override
  void dispose() {
    c.detach();
    _inputFocus.dispose();
    _text.dispose();
    _scroll.dispose();
    super.dispose();
  }
}

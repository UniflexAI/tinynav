import 'package:flutter/material.dart';

/// Overall visual task state, separate from any one model request/local goal.
class AssistantTaskStatus extends StatelessWidget {
  const AssistantTaskStatus(
      {super.key,
      required this.task,
      required this.compact,
      required this.connected,
      required this.onCancel,
      this.localGoal = const {}});
  final Map<String, dynamic> task, localGoal;
  final bool compact, connected;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    final active = task['active'] == true;
    final status = '${task['status']}';
    final reached = localGoal['status'] == 'arrived' &&
        (task['goal_id'] == null || task['goal_id'] == localGoal['id']);
    final phase = task['phase'] == 'moving' && reached
        ? 'continuing'
        : '${task['phase']}';
    final offline = active && !connected;
    final waiting = status.startsWith('waiting_');
    final blocked = active && phase == 'blocked';
    final recovering = active && phase == 'recovering';
    final color = offline || waiting || blocked || recovering
        ? const Color(0xFFFFCC80)
        : active
            ? const Color(0xFFB4A7FF)
            : status == 'failed'
                ? const Color(0xFFFF9898)
                : status == 'completed'
                    ? const Color(0xFF87E4C9)
                    : const Color(0xFFABB9CC);
    final title = offline
        ? 'Connection lost'
        : recovering
            ? 'Waiting for sensors'
            : active
                ? 'Continuing task'
                : status == 'completed'
                    ? 'Task completed'
                    : status == 'failed'
                        ? 'Task failed'
                        : status == 'cancelled'
                            ? 'Task cancelled'
                            : waiting
                                ? 'Task paused'
                                : 'Task stopped';
    final icon = offline
        ? Icons.cloud_off_rounded
        : recovering
            ? Icons.pause_circle_filled_rounded
            : active
                ? Icons.autorenew_rounded
                : status == 'completed'
                    ? Icons.check_circle_rounded
                    : status == 'failed'
                        ? Icons.error_rounded
                        : waiting
                            ? Icons.pause_circle_filled_rounded
                            : Icons.stop_circle_rounded;
    final phaseText = switch (phase) {
      'moving' => 'Moving to local target',
      'blocked' => 'Path blocked · reassessing',
      'observing' => 'Observing / deciding the next step',
      'thinking' => 'Thinking about the next step',
      'waiting' => 'Waiting for the recheck timeout',
      'continuing' => 'Local target reached · continuing',
      'replanning' => 'Choosing another local target',
      'recovering' => 'Motion stopped · waiting to resume the original task',
      'confirming' => 'Checking completion with a fresh image',
      _ => 'Preparing the next step',
    };
    final detail = offline
        ? 'Reconnect to confirm the robot and task status.'
        : active
            ? phaseText
            : '${task['message'] ?? 'No task is running.'}';
    final counts =
        '${task['steps'] ?? 0} steps · ${task['calls'] ?? 0}/${task['max_calls'] ?? 20} decisions';
    void details() => showDialog<void>(
        context: context,
        builder: (context) => AlertDialog(
              title: Text(title),
              content: SingleChildScrollView(
                  child: SelectableText([
                if (task['objective'] != null) '${task['objective']}',
                detail,
                if (active && task['message'] != null) '${task['message']}',
                counts,
                if (task['recheck_timeout_s'] != null)
                  'Recheck timeout: ${task['recheck_timeout_s']} seconds',
                if (task['last_reply'] != null)
                  'Latest AI response:\n${task['last_reply']}',
              ].join('\n\n'))),
              actions: [
                TextButton(
                    onPressed: () => Navigator.pop(context),
                    child: const Text('Close'))
              ],
            ));
    return Semantics(
        liveRegion: true,
        child: Container(
          key: const ValueKey('assistant-mission'),
          margin: EdgeInsets.fromLTRB(12, 2, 12, compact ? 3 : 8),
          clipBehavior: Clip.antiAlias,
          decoration: BoxDecoration(
              color: color.withValues(alpha: .12),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: color.withValues(alpha: .65))),
          child:
              Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Padding(
                padding: EdgeInsets.fromLTRB(
                    10, compact ? 4 : 9, 4, compact ? 4 : 9),
                child: Row(children: [
                  Icon(icon, color: color, size: compact ? 19 : 23),
                  const SizedBox(width: 9),
                  Expanded(
                      child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                        Text(title,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: TextStyle(
                                color: color,
                                fontSize: compact ? 12 : 14,
                                fontWeight: FontWeight.w800)),
                        const SizedBox(height: 2),
                        Text(detail,
                            maxLines: compact ? 1 : 2,
                            overflow: TextOverflow.ellipsis,
                            style: const TextStyle(
                                color: Color(0xFFE1E8F3), fontSize: 11)),
                        if (!compact) ...[
                          const SizedBox(height: 5),
                          Text(counts,
                              style: const TextStyle(
                                  color: Color(0xFFABB9CC), fontSize: 10)),
                        ],
                      ])),
                  IconButton(
                      tooltip: 'Task details',
                      onPressed: details,
                      visualDensity: VisualDensity.compact,
                      icon: Icon(Icons.info_outline_rounded,
                          color: color, size: 18)),
                  if (active || waiting)
                    IconButton(
                        key: const ValueKey('assistant-cancel-mission'),
                        tooltip: 'Cancel task',
                        onPressed: onCancel,
                        visualDensity: VisualDensity.compact,
                        icon: Icon(Icons.stop_circle_outlined,
                            color: color, size: 21)),
                ])),
            if (active && connected)
              LinearProgressIndicator(
                  minHeight: 2,
                  color: color,
                  backgroundColor: color.withValues(alpha: .06)),
          ]),
        ));
  }
}

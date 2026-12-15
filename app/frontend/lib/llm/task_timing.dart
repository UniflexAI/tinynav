import 'package:flutter/material.dart';
import 'assistant.dart';

Future<void> showTaskTiming(
    BuildContext context, AssistantClient client) async {
  var input = client.recheckTimeout.toStringAsFixed(0);
  String? error;
  bool saving = false;
  await showDialog<void>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
            builder: (context, setState) => AlertDialog(
              title: const Text('Task timing'),
              content: SizedBox(
                  width: 340,
                  child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text(
                            'Reached target → observe immediately.\nOtherwise → observe after the timeout.\nEach round appears in the conversation.'),
                        const SizedBox(height: 16),
                        TextFormField(
                            initialValue: input,
                            onChanged: (value) => input = value,
                            keyboardType: TextInputType.number,
                            decoration: InputDecoration(
                                labelText: 'Recheck timeout (seconds)',
                                helperText:
                                    '5–120 seconds · applies to new tasks',
                                errorText: error)),
                      ])),
              actions: [
                TextButton(
                    onPressed:
                        saving ? null : () => Navigator.pop(dialogContext),
                    child: const Text('Cancel')),
                FilledButton(
                    onPressed: saving
                        ? null
                        : () async {
                            final value = double.tryParse(input.trim());
                            if (value == null ||
                                !value.isFinite ||
                                value < 5 ||
                                value > 120) {
                              setState(() => error = 'Enter 5–120 seconds');
                              return;
                            }
                            setState(() {
                              saving = true;
                              error = null;
                            });
                            try {
                              await client.saveTaskTiming(value);
                              if (dialogContext.mounted) {
                                Navigator.pop(dialogContext);
                              }
                            } catch (e) {
                              if (context.mounted) {
                                setState(() {
                                  saving = false;
                                  error = client.describe(e);
                                });
                              }
                            }
                          },
                    child: Text(saving ? 'Saving…' : 'Save')),
              ],
            ),
          ));
}

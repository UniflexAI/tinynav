import 'dart:convert';
import 'package:flutter/material.dart';
import 'assistant.dart';
import 'i18n.dart';

const _ink = Color(0xFF131C2C), _muted = Color(0xFF98A8C0);
const _defaults = {
  'openai': 'https://api.openai.com/v1',
  'responses': 'https://api.openai.com/v1',
  'anthropic': 'https://api.anthropic.com/v1',
  'gemini': 'https://generativelanguage.googleapis.com/v1beta',
  'custom': ''
};

Future<void> showAssistantConnections(
        BuildContext context, AssistantClient client) =>
    showDialog<void>(
        context: context, builder: (_) => AssistantConnections(client: client));

class AssistantConnections extends StatefulWidget {
  const AssistantConnections({super.key, required this.client});
  final AssistantClient client;
  @override
  State<AssistantConnections> createState() => _ConnectionsState();
}

class _ConnectionsState extends State<AssistantConnections> {
  final _form = GlobalKey<FormState>();
  final _name = TextEditingController(),
      _url = TextEditingController(),
      _model = TextEditingController(),
      _key = TextEditingController();
  final _timeout = TextEditingController(),
      _tokens = TextEditingController(),
      _headers = TextEditingController(),
      _extra = TextEditingController();
  final _template = TextEditingController(),
      _response = TextEditingController();
  String? _id, _notice;
  String _kind = 'openai', _tokenField = 'max_tokens', _customAuth = 'bearer';
  bool _vision = true, _clear = false, _busy = false, _secret = true;
  bool get _demo => _id == 'demo';
  AssistantClient get c => widget.client;
  String pretty(dynamic value) =>
      const JsonEncoder.withIndent('  ').convert(value);
  @override
  void initState() {
    super.initState();
    _edit(c.profile);
  }

  void _edit(Map<String, dynamic> p) {
    _id = p['id'] as String?;
    _kind = p['kind'] == 'demo' ? 'openai' : '${p['kind'] ?? 'openai'}';
    _name.text = '${p['name'] ?? ''}';
    _url.text = '${p['base_url'] ?? _defaults[_kind]}';
    _model.text = _demo ? '' : '${p['model'] ?? ''}';
    _key.clear();
    _timeout.text = '${p['timeout_s'] ?? 45}';
    _tokens.text = '${p['max_tokens'] ?? 2048}';
    _headers.text = pretty(p['headers'] ?? {});
    _extra.text = pretty(p['extra_body'] ?? {});
    _template.text = pretty(p['request_template'] ??
        {
          'model': '{{model}}',
          'messages': '{{messages}}',
          'system': '{{system}}',
          'image': '{{image_base64}}',
          'state': '{{state}}'
        });
    _response.text = '${p['response_path'] ?? 'result.answer'}';
    _vision = p['vision'] != false;
    _clear = false;
    _tokenField = '${p['token_field'] ?? 'max_tokens'}';
    _customAuth = '${p['custom_auth'] ?? 'bearer'}';
    _notice = null;
  }

  Future<void> _run(Future<void> Function() action) async {
    setState(() {
      _busy = true;
      _notice = null;
    });
    try {
      await action();
    } catch (e) {
      if (mounted) setState(() => _notice = c.describe(e));
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Widget field(String label, TextEditingController controller,
          {bool password = false, int lines = 1, TextInputType? keyboard}) =>
      Padding(
          padding: const EdgeInsets.only(bottom: 12),
          child: TextFormField(
              controller: controller,
              enabled: !_busy,
              obscureText: password && _secret,
              minLines: lines,
              maxLines: password ? 1 : lines,
              keyboardType: keyboard,
              style: const TextStyle(color: Colors.white, fontSize: 13),
              validator: (v) => (controller == _name ||
                          controller == _url ||
                          (controller == _model && _kind != 'custom')) &&
                      (v ?? '').trim().isEmpty
                  ? tr('Required')
                  : null,
              decoration: InputDecoration(
                  labelText: tr(label),
                  labelStyle: const TextStyle(color: _muted),
                  filled: true,
                  fillColor: const Color(0xFF0C1422),
                  border: OutlineInputBorder(
                      borderRadius: BorderRadius.circular(12)),
                  suffixIcon: password
                      ? IconButton(
                          tooltip: tr('Show / hide key'),
                          icon: Icon(
                              _secret ? Icons.visibility_outlined : Icons.visibility_off_outlined),
                          onPressed: () => setState(() => _secret = !_secret))
                      : null)));
  Future<void> _save() async {
    if (!_form.currentState!.validate()) return;
    await _run(() async {
      Map<String, dynamic> object(String text) {
        final value = jsonDecode(text);
        if (value is! Map) throw FormatException(tr('Use a JSON object.'));
        return value.cast<String, dynamic>();
      }

      final body = <String, dynamic>{
        if (_id != null) 'id': _id,
        'name': _name.text.trim(),
        'kind': _kind,
        'base_url': _url.text.trim(),
        'model': _model.text.trim(),
        'api_key': _key.text,
        'clear_api_key': _clear,
        'vision': _vision,
        'timeout_s': double.parse(_timeout.text),
        'max_tokens': int.parse(_tokens.text),
        'token_field': _tokenField,
        'headers': object(_headers.text),
        'extra_body': object(_extra.text),
        if (_kind == 'custom') ...{
          'request_template': object(_template.text),
          'response_path': _response.text.trim(),
          'custom_auth': _customAuth
        }
      };
      await c.saveProfile(body);
      if (mounted) {
        setState(() {
          _edit(c.profile);
          _notice = tr('Saved and selected.');
        });
      }
    });
  }

  @override
  Widget build(BuildContext context) => Dialog(
      backgroundColor: _ink,
      insetPadding: const EdgeInsets.all(12),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
      child: ConstrainedBox(
          constraints: BoxConstraints(
              maxWidth: 680,
              maxHeight: MediaQuery.sizeOf(context).height * .88),
          child: Column(mainAxisSize: MainAxisSize.min, children: [
            Padding(
                padding: const EdgeInsets.fromLTRB(22, 14, 12, 8),
                child: Row(children: [
                  const Icon(Icons.hub_outlined, color: Color(0xFF8AE8CE)),
                  const SizedBox(width: 10),
                  Expanded(
                      child: Text(tr('Model connections'),
                          style: const TextStyle(
                              fontSize: 19,
                              fontWeight: FontWeight.w700,
                              color: Colors.white))),
                  IconButton(
                      tooltip: tr('Close'),
                      onPressed: () => Navigator.pop(context),
                      icon: const Icon(Icons.close))
                ])),
            Flexible(
                child: SingleChildScrollView(
                    padding: const EdgeInsets.fromLTRB(22, 4, 22, 20),
                    child: Form(
                        key: _form,
                        child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              Text(tr('Keys stay on the device. Leave the key blank to keep it.'),
                                  style: const TextStyle(
                                      color: _muted, fontSize: 12)),
                              const SizedBox(height: 16),
                              Wrap(spacing: 8, runSpacing: 8, children: [
                                for (final p in c.profiles)
                                  ChoiceChip(
                                      label: Text('${p['name']}'),
                                      selected: _id == p['id'],
                                      onSelected: _busy
                                          ? null
                                          : (_) => setState(() => _edit(p))),
                                ActionChip(
                                    avatar: const Icon(Icons.add, size: 16),
                                    label: Text(tr('New connection')),
                                    onPressed: _busy
                                        ? null
                                        : () => setState(() => _edit({})))
                              ]),
                              const SizedBox(height: 20),
                              if (_demo)
                                Padding(
                                    padding: const EdgeInsets.only(bottom: 12),
                                    child: Text(
                                        tr('Demo makes no external API requests. Add a connection for a real model.'),
                                        style: const TextStyle(color: _muted))),
                              field('Connection name', _name),
                              DropdownButtonFormField<String>(
                                  initialValue: _kind,
                                  key: ValueKey('kind-$_kind-$_id'),
                                  decoration: InputDecoration(
                                      labelText: tr('Protocol')),
                                  isExpanded: true,
                                  items: [
                                    for (final e in const {
                                      'openai': 'OpenAI compatible · Chat',
                                      'responses': 'OpenAI · Responses',
                                      'anthropic': 'Claude · Messages',
                                      'gemini': 'Gemini · generateContent',
                                      'custom': 'Custom HTTP'
                                    }.entries)
                                      DropdownMenuItem(
                                          value: e.key,
                                          child: Text(tr(e.value),
                                              overflow: TextOverflow.ellipsis))
                                  ],
                                  onChanged: _busy || _demo
                                      ? null
                                      : (v) => setState(() {
                                            _kind = v!;
                                            _url.text = _defaults[v] ?? '';
                                          })),
                              const SizedBox(height: 16),
                              field('Base URL / full endpoint', _url),
                              field('Model ID', _model),
                              field('API key (blank keeps saved key)', _key,
                                  password: true),
                              if (c.profiles.any((p) =>
                                  p['id'] == _id && p['has_api_key'] == true))
                                Text(tr('Key saved on device'),
                                    style: const TextStyle(
                                        color: Color(0xFF8AE8CE),
                                        fontSize: 12)),
                              CheckboxListTile(
                                  contentPadding: EdgeInsets.zero,
                                  dense: true,
                                  title: Text(tr('Clear saved key')),
                                  value: _clear,
                                  onChanged: _busy || _demo
                                      ? null
                                      : (v) => setState(() => _clear = v!)),
                              CheckboxListTile(
                                  contentPadding: EdgeInsets.zero,
                                  dense: true,
                                  title: Text(tr('Model supports images')),
                                  value: _vision,
                                  onChanged: _busy || _demo
                                      ? null
                                      : (v) => setState(() => _vision = v!)),
                              Row(children: [
                                Expanded(
                                    child: field('Timeout (seconds)', _timeout,
                                        keyboard: TextInputType.number)),
                                const SizedBox(width: 12),
                                Expanded(
                                    child: field('Max output tokens', _tokens,
                                        keyboard: TextInputType.number))
                              ]),
                              if (_kind == 'custom') ...[
                                field('Request JSON template', _template,
                                    lines: 6),
                                field('Response text path', _response),
                                DropdownButtonFormField<String>(
                                    initialValue: _customAuth,
                                    decoration: InputDecoration(
                                        labelText: tr('Authentication')),
                                    items: [
                                      DropdownMenuItem(
                                          value: 'bearer',
                                          child: Text(tr('Bearer token'))),
                                      DropdownMenuItem(
                                          value: 'none',
                                          child: Text(
                                              tr('Template / custom headers')))
                                    ],
                                    onChanged: _busy
                                        ? null
                                        : (v) =>
                                            setState(() => _customAuth = v!)),
                                Padding(
                                    padding: const EdgeInsets.symmetric(
                                        vertical: 12),
                                    child: Text(
                                        tr(
                                            'Variables: {{model}}, {{messages}}, {{prompt}}, {{system}}, {{state}}, {{image_base64}}, {{api_key}}. Use \$ for the full response.'),
                                        style: const TextStyle(
                                            color: _muted, fontSize: 11)))
                              ],
                              ExpansionTile(
                                  tilePadding: EdgeInsets.zero,
                                  title: Text(tr('Advanced request options')),
                                  children: [
                                    field('Headers JSON', _headers, lines: 3),
                                    field('Extra body JSON', _extra, lines: 3),
                                    DropdownButtonFormField<String>(
                                        initialValue: _tokenField,
                                        decoration: InputDecoration(
                                            labelText:
                                                tr('Chat token limit field')),
                                        items: [
                                          for (final s in [
                                            'max_tokens',
                                            'max_completion_tokens'
                                          ])
                                            DropdownMenuItem(
                                                value: s, child: Text(s))
                                        ],
                                        onChanged: _busy
                                            ? null
                                            : (v) => setState(
                                                () => _tokenField = v!))
                                  ]),
                              if (_notice != null)
                                Padding(
                                    padding: const EdgeInsets.symmetric(
                                        vertical: 12),
                                    child: SelectableText(_notice!,
                                        style: const TextStyle(
                                            color: Color(0xFFFFD089),
                                            fontSize: 12))),
                              const SizedBox(height: 16),
                              Wrap(spacing: 10, runSpacing: 10, children: [
                                FilledButton.icon(
                                    onPressed: _busy || _demo ? null : _save,
                                    icon: const Icon(Icons.check, size: 17),
                                    label: Text(tr('Save and use'))),
                                OutlinedButton(
                                    onPressed: _busy || _id == null
                                        ? null
                                        : () => _run(() async {
                                              final text =
                                                  await c.testConnection(_id!);
                                              if (mounted) {
                                                setState(() => _notice =
                                                    '${tr('Connected')}: $text');
                                              }
                                            }),
                                    child: Text(tr('Test saved connection'))),
                                if (_id != null && !_demo)
                                  TextButton(
                                      onPressed: _busy
                                          ? null
                                          : () async {
                                              final yes = await showDialog<
                                                      bool>(
                                                  context: context,
                                                  builder: (ctx) => AlertDialog(
                                                          title: Text(tr(
                                                              'Delete connection?')),
                                                          content:
                                                              Text(_name.text),
                                                          actions: [
                                                            TextButton(
                                                                onPressed: () =>
                                                                    Navigator.pop(
                                                                        ctx,
                                                                        false),
                                                                child: Text(tr(
                                                                    'Cancel'))),
                                                            FilledButton(
                                                                onPressed: () =>
                                                                    Navigator.pop(
                                                                        ctx,
                                                                        true),
                                                                child: Text(tr(
                                                                    'Delete')))
                                                          ]));
                                              if (yes == true) {
                                                await _run(() async {
                                                  await c.deleteProfile(_id!);
                                                  if (mounted) {
                                                    setState(
                                                        () => _edit(c.profile));
                                                  }
                                                });
                                              }
                                            },
                                      child: Text(tr('Delete'),
                                          style: const TextStyle(
                                              color: Color(0xFFFF949E))))
                              ]),
                              if (_busy)
                                const Padding(
                                    padding: EdgeInsets.only(top: 12),
                                    child:
                                        LinearProgressIndicator(minHeight: 2)),
                            ]))))
          ])));
  @override
  void dispose() {
    for (final c in [
      _name,
      _url,
      _model,
      _key,
      _timeout,
      _tokens,
      _headers,
      _extra,
      _template,
      _response
    ]) {
      c.dispose();
    }
    super.dispose();
  }
}

"""tool/slim_map.py on a robot: it keeps the original until the slimmed store reads back right,
can put it back, survives being stopped anywhere, refuses while the map is in use, and
leaves alone what it does not own."""
import dbm.dumb
import http.server
import json
import os
import pickle
import shelve
import socket
import subprocess
import sys
import threading

import numpy as np
import pytest

from tinynav.core.build_map_node import TinyNavDB
from tests.test_map_store import _write_old_map
from tool import slim_map

NO_CHECKS = ['--pilot', 'none', '--no-open-check']


def _run(map_dir, *args):
    return slim_map.main([str(map_dir), *args])


def _stores(map_dir):
    """Every store file's entries, pickled, so a restore can be checked byte for byte."""
    out = {}
    for name in ('depths', 'features'):
        with shelve.open(os.path.join(map_dir, name), flag='r') as s:
            out[name] = {k: pickle.dumps(s[k]) for k in s.keys()}
    return out


def _reads_right(map_dir, depths):
    db = TinyNavDB(str(map_dir), is_scratch=False)
    try:
        for key, depth in depths.items():
            got = db.depths[int(key)]
            assert np.array_equal(got.view(np.uint32), depth.view(np.uint32)), key
    finally:
        db.close()


def test_the_original_stays_until_dropped_and_restore_puts_it_back(tmp_path):
    depths, _ = _write_old_map(tmp_path, np.random.default_rng(20))
    original = _stores(tmp_path)

    assert _run(tmp_path, *NO_CHECKS) == 0
    assert os.path.exists(tmp_path / 'depths_slim_prev.db') and os.path.exists(tmp_path / 'features_slim_prev.db')
    _reads_right(tmp_path, depths)

    assert _run(tmp_path, '--restore', *NO_CHECKS) == 0
    assert _stores(tmp_path) == original
    assert not any(f.endswith(('_slim_prev.db', '_slim_new.db')) for f in os.listdir(tmp_path))

    assert _run(tmp_path, *NO_CHECKS) == 0
    assert _run(tmp_path, '--drop-backups', *NO_CHECKS) == 0
    assert not any('_slim_' in f for f in os.listdir(tmp_path))
    _reads_right(tmp_path, depths)


def _stopped_while_writing(d):
    os.link(d / 'depths.db', d / 'depths_slim_new.db')


def _stopped_after_the_swap(d):
    assert _run(d, *NO_CHECKS) == 0                  # then pretend the read-back never ran


def _stopped_between_the_renames(d):
    assert _run(d, *NO_CHECKS) == 0
    os.rename(d / 'depths.db', d / 'depths_slim_new.db')


def _stopped_with_only_the_backup(d):
    os.rename(d / 'depths.db', d / 'depths_slim_prev.db')


@pytest.mark.parametrize('stop', [_stopped_while_writing, _stopped_after_the_swap,
                                  _stopped_between_the_renames, _stopped_with_only_the_backup])
def test_a_run_stopped_anywhere_is_finished_by_the_next(tmp_path, stop):
    depths, _ = _write_old_map(tmp_path, np.random.default_rng(21))
    original = _stores(tmp_path)
    stop(tmp_path)
    assert _run(tmp_path, *NO_CHECKS) == 0
    assert not os.path.exists(tmp_path / 'depths_slim_new.db')
    _reads_right(tmp_path, depths)
    with shelve.open(str(tmp_path / 'depths'), flag='r') as s:
        assert all(TinyNavDB.is_packed_depth(s[k]) for k in s.keys())
    assert _run(tmp_path, '--restore', *NO_CHECKS) == 0
    assert _stores(tmp_path) == original


def test_a_map_slimmed_to_plain_uint16_is_packed(tmp_path, capsys):
    depths, _ = _write_old_map(tmp_path, np.random.default_rng(12))
    with shelve.open(str(tmp_path / 'depths')) as d:
        for key, depth in depths.items():
            d[key] = TinyNavDB.encode_depth(depth)
    assert _run(tmp_path, *NO_CHECKS) == 0
    assert '5/5 entries to re-encode' in capsys.readouterr().out
    _reads_right(tmp_path, depths)
    with shelve.open(str(tmp_path / 'depths'), flag='r') as d:
        assert all(TinyNavDB.is_packed_depth(d[k]) for k in d.keys())


def test_unknown_keys_of_a_feature_record_and_unknown_entries_are_kept(tmp_path):
    _write_old_map(tmp_path, np.random.default_rng(22))
    extra = {'flexglue_v0_1_compact': {'q': np.arange(64, dtype=np.int8).reshape(8, 8),
                                       's': np.ones(8, np.float16), 'image_size': (64, 48)},
             'note': 'kept', 'parts': [np.zeros(3), 1, 'x']}
    with shelve.open(str(tmp_path / 'features')) as f:
        for k in list(f.keys()):
            f[k] = {**f[k], **extra}
        f['9999'] = ['not', 'a', 'record']
    with shelve.open(str(tmp_path / 'depths')) as d:
        d['9999'] = {'codec': 'someone-else', 'data': b'xyz'}

    assert _run(tmp_path, *NO_CHECKS) == 0
    with shelve.open(str(tmp_path / 'features'), flag='r') as f:
        for k in f.keys():
            if k == '9999':
                assert f[k] == ['not', 'a', 'record']
                continue
            assert f[k]['descps'].dtype == np.float16
            for name, value in extra.items():
                assert pickle.dumps(f[k][name]) == pickle.dumps(value), name
    with shelve.open(str(tmp_path / 'depths'), flag='r') as d:
        assert d['9999'] == {'codec': 'someone-else', 'data': b'xyz'}


class _Pilot(http.server.BaseHTTPRequestHandler):
    #: JSON answers to give first, in order, before {'navWanted': False}.
    answers = []

    def do_GET(self):
        body = json.dumps(_Pilot.answers.pop(0) if _Pilot.answers else {'navWanted': False}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def pilot():
    """A fake pilot's URL; it says nav is off once the answers a test queued are given."""
    server = http.server.HTTPServer(('127.0.0.1', 0), _Pilot)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()
    _Pilot.answers = []


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def test_it_refuses_while_pilot_wants_nav_and_when_pilot_does_not_answer(tmp_path, pilot):
    _write_old_map(tmp_path, np.random.default_rng(23))
    original = _stores(tmp_path)

    _Pilot.answers = [{'navWanted': True}]
    assert _run(tmp_path, '--pilot', pilot, '--no-open-check') == 2
    assert _run(tmp_path, '--pilot', f'http://127.0.0.1:{_free_port()}', '--no-open-check') == 2
    assert _stores(tmp_path) == original and not any('_slim_' in f for f in os.listdir(tmp_path))

    assert _run(tmp_path, '--pilot', pilot, '--no-open-check') == 0


@pytest.mark.parametrize('answer', [{}, ['not', 'an', 'object']])
def test_an_answer_without_navwanted_is_a_refusal(tmp_path, pilot, answer):
    _write_old_map(tmp_path, np.random.default_rng(31))
    original = _stores(tmp_path)
    _Pilot.answers = [answer]
    assert _run(tmp_path, '--pilot', pilot, '--no-open-check') == 2
    assert _stores(tmp_path) == original


def test_a_refusal_right_before_the_swap_leaves_no_new_store_behind(tmp_path, pilot):
    _write_old_map(tmp_path, np.random.default_rng(32))
    original = _stores(tmp_path)
    # The start's check passes, the one before the swap not.
    _Pilot.answers = [{'navWanted': False}, {'navWanted': True}]
    assert _run(tmp_path, '--pilot', pilot, '--no-open-check') == 2
    assert _stores(tmp_path) == original
    assert not any('_slim_' in f for f in os.listdir(tmp_path))


def test_a_store_that_reads_back_wrong_after_the_swap_is_swapped_back(tmp_path, monkeypatch, capsys):
    _write_old_map(tmp_path, np.random.default_rng(22))
    original = _stores(tmp_path)
    encode, matches, shelf_class = slim_map.STORES['depths']
    checks = []

    def wrong_on_read_back(original_entry, new_entry):   # the check before the swap passes
        checks.append(1)
        return matches(original_entry, new_entry) and len(checks) <= len(original['depths'])

    monkeypatch.setitem(slim_map.STORES, 'depths', (encode, wrong_on_read_back, shelf_class))
    assert _run(tmp_path, *NO_CHECKS) == 2
    assert 'the original is put back' in capsys.readouterr().err
    assert _stores(tmp_path)['depths'] == original['depths']
    assert not any(f.startswith('depths_slim_') for f in os.listdir(tmp_path))


def test_a_store_that_cannot_be_read_back_is_swapped_back_too(tmp_path, monkeypatch, capsys):
    _write_old_map(tmp_path, np.random.default_rng(23))
    original = _stores(tmp_path)
    encode, matches, shelf_class = slim_map.STORES['depths']
    checks = []

    def unreadable_on_read_back(original_entry, new_entry):   # a decode error, not a mismatch
        checks.append(1)
        if len(checks) > len(original['depths']):
            raise ValueError('cannot decode')
        return matches(original_entry, new_entry)

    monkeypatch.setitem(slim_map.STORES, 'depths', (encode, unreadable_on_read_back, shelf_class))
    assert _run(tmp_path, *NO_CHECKS) == 2
    assert 'cannot decode' in capsys.readouterr().err
    assert _stores(tmp_path)['depths'] == original['depths']
    assert not any(f.startswith('depths_slim_') for f in os.listdir(tmp_path))


def test_a_store_with_other_keyframes_right_after_the_swap_is_swapped_back(tmp_path, monkeypatch, capsys):
    _write_old_map(tmp_path, np.random.default_rng(24))
    original = _stores(tmp_path)
    encode, matches, shelf_class = slim_map.STORES['depths']

    def edited_after_the_swap(path, flag):        # a keyframe added between the swap and the read-back
        shelf = shelf_class(path, flag='w')
        shelf[999] = np.zeros((4, 4), np.float32)
        shelf.close()
        return shelf_class(path, flag=flag)

    monkeypatch.setitem(slim_map.STORES, 'depths', (encode, matches, edited_after_the_swap))
    assert _run(tmp_path, *NO_CHECKS) == 2
    err = capsys.readouterr().err
    assert 'other keyframes' in err and 'the original is put back' in err and 'by hand' not in err
    assert _stores(tmp_path)['depths'] == original['depths']
    assert not any(f.startswith('depths_slim_') for f in os.listdir(tmp_path))


def test_a_dry_run_reports_a_swap_a_stopped_run_left(tmp_path, capsys):
    _write_old_map(tmp_path, np.random.default_rng(33))
    _stopped_while_writing(tmp_path)
    _stopped_with_only_the_backup(tmp_path)
    before = sorted(os.listdir(tmp_path))
    assert _run(tmp_path, '--dry-run', *NO_CHECKS) == 0
    assert 'a real run finishes it' in capsys.readouterr().out
    assert sorted(os.listdir(tmp_path)) == before


def test_far_legacy_float32_depths_pass_the_round_trip_check():
    rng = np.random.default_rng(34)
    original = rng.uniform(33.0, 65.5, size=(200, 500)).astype(np.float32)
    assert slim_map._depth_matches(original, TinyNavDB.pack_depth(original))


def test_without_lz4_it_stops_and_says_so(tmp_path, monkeypatch, capsys):
    _write_old_map(tmp_path, np.random.default_rng(35))
    original = _stores(tmp_path)
    monkeypatch.setitem(sys.modules, 'lz4', None)
    monkeypatch.setitem(sys.modules, 'lz4.frame', None)
    assert _run(tmp_path, *NO_CHECKS) == 2
    assert 'lz4' in capsys.readouterr().err
    assert _stores(tmp_path) == original and not any('_slim_' in f for f in os.listdir(tmp_path))


@pytest.mark.skipif(os.geteuid() != 0, reason="reads every process's open files: needs root")
def test_it_refuses_while_a_process_has_the_map_open(tmp_path, monkeypatch, capsys):
    _write_old_map(tmp_path, np.random.default_rng(24))
    original = _stores(tmp_path)
    monkeypatch.setattr(slim_map, '_sees_all_processes', lambda: True)
    reader = subprocess.Popen([sys.executable, '-c', 'import sys, time; f = open(sys.argv[1], "rb"); '
                               'print("open", flush=True); time.sleep(60)', str(tmp_path / 'depths.db')],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert reader.stdout.readline().strip() == 'open'
        assert _run(tmp_path, '--pilot', 'none') == 2
        assert str(reader.pid) in capsys.readouterr().err
        assert _stores(tmp_path) == original
    finally:
        reader.kill()
        reader.wait()
    assert _run(tmp_path, '--pilot', 'none') == 0


def test_it_refuses_where_other_containers_processes_cannot_be_seen(tmp_path, monkeypatch):
    _write_old_map(tmp_path, np.random.default_rng(25))
    monkeypatch.setattr(slim_map, '_sees_all_processes', lambda: False)
    assert _run(tmp_path, '--pilot', 'none') == 2
    assert not any('_slim_' in f for f in os.listdir(tmp_path))


def test_an_open_file_it_cannot_read_is_a_refusal_not_a_pass(tmp_path, monkeypatch):
    """Without the right to read another process's fds, it cannot rule that process out."""
    _write_old_map(tmp_path, np.random.default_rng(27))
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if str(path).startswith('/proc/') and '/fd/' in str(path):
            raise PermissionError(1, 'Operation not permitted')
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(slim_map, '_sees_all_processes', lambda: True)
    monkeypatch.setattr(slim_map.os, 'stat', stat)
    reader = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    try:
        assert _run(tmp_path, '--pilot', 'none') == 2
    finally:
        reader.kill()
        reader.wait()
    assert not any('_slim_' in f for f in os.listdir(tmp_path))


def test_restore_refuses_once_keyframes_changed_after_slimming(tmp_path):
    _write_old_map(tmp_path, np.random.default_rng(28))
    assert _run(tmp_path, *NO_CHECKS) == 0
    with shelve.open(str(tmp_path / 'depths')) as d:
        d['5000'] = TinyNavDB.pack_depth(np.zeros((48, 64), np.float32))
    slimmed = _stores(tmp_path)
    assert _run(tmp_path, '--restore', *NO_CHECKS) == 2
    assert _run(tmp_path, '--drop-backups', *NO_CHECKS) == 2
    assert _stores(tmp_path) == slimmed and os.path.exists(tmp_path / 'depths_slim_prev.db')


def test_an_earlier_versions_leftover_is_cleared_and_the_dbm_format_is_kept(tmp_path):
    _write_old_map(tmp_path, np.random.default_rng(29))
    kind = dbm.whichdb(str(tmp_path / 'depths'))
    os.makedirs(tmp_path / '.slim-tmp')
    (tmp_path / '.slim-tmp' / 'depths.db').write_bytes(b'half written')
    assert _run(tmp_path, *NO_CHECKS) == 0
    assert not os.path.exists(tmp_path / '.slim-tmp')
    assert dbm.whichdb(str(tmp_path / 'depths')) == kind


def test_nan_in_a_feature_record_does_not_stop_it(tmp_path):
    _write_old_map(tmp_path, np.random.default_rng(30))
    with shelve.open(str(tmp_path / 'features')) as f:
        for k in list(f.keys()):
            rec = f[k]
            rec['scores'][0, 0] = np.nan
            f[k] = rec
    assert _run(tmp_path, *NO_CHECKS) == 0
    with shelve.open(str(tmp_path / 'features'), flag='r') as f:
        assert all(np.isnan(f[k]['scores'][0, 0]) for k in f.keys())


def test_a_store_in_several_files_is_refused(tmp_path):
    _write_old_map(tmp_path, np.random.default_rng(31))
    with shelve.open(str(tmp_path / 'depths'), flag='r') as src:
        entries = {k: src[k] for k in src.keys()}
    os.remove(tmp_path / 'depths.db')
    with shelve.Shelf(dbm.dumb.open(str(tmp_path / 'depths'), 'c')) as d:
        d.update(entries)
    assert _run(tmp_path, *NO_CHECKS) == 2
    assert not any('_slim_' in f for f in os.listdir(tmp_path))


def test_a_compact_flexglue_record_survives_slimming_and_still_expands(tmp_path):
    """A map built with --flexglue_compact carries COMPACT_KEY next to the SuperPoint record."""
    from tinynav.core import flexglue
    if not hasattr(flexglue, 'COMPACT_KEY'):
        pytest.skip('this tinynav has no compact FlexGlue description')
    from tinynav.core.flexglue import COMPACT_KEY, compress_description, expand_description, load_basis
    basis = load_basis()
    rng = np.random.default_rng(32)
    _write_old_map(tmp_path, rng)
    compact = compress_description({'features': rng.standard_normal((1, 256, 8, 8)).astype(np.float32),
                                    'image_size': (64, 48)}, basis)
    with shelve.open(str(tmp_path / 'features')) as f:
        for k in list(f.keys()):
            f[k] = {**f[k], COMPACT_KEY: compact}
    assert _run(tmp_path, *NO_CHECKS) == 0
    with shelve.open(str(tmp_path / 'features'), flag='r') as f:
        for k in f.keys():
            assert pickle.dumps(f[k][COMPACT_KEY]) == pickle.dumps(compact)
            assert expand_description(f[k][COMPACT_KEY], basis)['features'].shape == (1, 256, 8, 8)

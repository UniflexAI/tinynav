"""Files written whole or not at all (tinynav/core/atomic_write.py) and their users: the
path editor's paths.json and SDF with only the newest backups kept, the video store's
meta.json, and the TensorRT Makefile building each plan aside."""
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from tinynav.core import atomic_write

ROOT = Path(__file__).resolve().parents[1]


def _leftovers(folder) -> list:
    return sorted(p.name for p in Path(folder).iterdir() if p.name.endswith('.tmp'))


def test_writes_replace_whole_and_leave_no_temporary(tmp_path):
    path = tmp_path / 'paths.json'
    atomic_write.write_json(path, {'1': {'points': []}}, indent=2)
    assert json.loads(path.read_text()) == {'1': {'points': []}}
    atomic_write.save_npy(tmp_path / 'sdf_map.npy', np.ones((2, 3), np.float32))
    assert np.load(tmp_path / 'sdf_map.npy').shape == (2, 3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['paths.json', 'sdf_map.npy']


def test_a_process_killed_before_the_rename_leaves_the_old_file(tmp_path):
    path = tmp_path / 'sdf_map.npy'
    atomic_write.save_npy(path, np.zeros(4, np.float32))
    script = textwrap.dedent(f'''
        import os, sys
        sys.path.insert(0, {str(ROOT)!r})
        import numpy as np
        from tinynav.core import atomic_write
        atomic_write.os.replace = lambda *a: os._exit(9)
        atomic_write.save_npy({str(path)!r}, np.ones(4, np.float32))
    ''')
    assert subprocess.run([sys.executable, '-c', script]).returncode == 9
    np.testing.assert_array_equal(np.load(path), np.zeros(4, np.float32))


def test_a_kept_copy_keeps_the_old_bytes_when_the_file_is_replaced(tmp_path):
    sdf = tmp_path / 'sdf_map.npy'
    atomic_write.save_npy(sdf, np.zeros(3, np.float32))
    atomic_write.keep_copy(sdf, tmp_path / 'sdf_map.bak.npy')
    atomic_write.save_npy(sdf, np.ones(3, np.float32))
    np.save(sdf, np.full(3, 2, np.float32))      # a writer that rewrites the file in place
    np.testing.assert_array_equal(np.load(tmp_path / 'sdf_map.bak.npy'), np.zeros(3, np.float32))
    assert _leftovers(tmp_path) == []


def test_a_kept_copy_keeps_the_files_mode_and_times(tmp_path):
    sdf = tmp_path / 'sdf_map.npy'
    atomic_write.save_npy(sdf, np.zeros(3, np.float32))
    os.chmod(sdf, 0o640)
    os.utime(sdf, ns=(1_600_000_000_000_000_000, 1_700_000_000_000_000_000))
    atomic_write.keep_copy(sdf, tmp_path / 'sdf_map.bak.npy')
    st = (tmp_path / 'sdf_map.bak.npy').stat()
    assert (st.st_mode & 0o777, st.st_mtime_ns) == (0o640, 1_700_000_000_000_000_000)


def test_a_symlink_is_followed_not_replaced(tmp_path):
    (tmp_path / 'store').mkdir()
    target = tmp_path / 'store' / 'paths.json'
    atomic_write.write_json(target, {'v': 1})
    link = tmp_path / 'paths.json'
    link.symlink_to(target)
    atomic_write.write_json(link, {'v': 2})
    assert link.is_symlink() and json.loads(target.read_text()) == {'v': 2}
    assert _leftovers(tmp_path) == [] and _leftovers(tmp_path / 'store') == []


def test_two_writers_never_share_a_temporary(tmp_path):
    """Two path editor callbacks saving at once: each file whole, whichever is last."""
    import threading
    path = tmp_path / 'sdf_map.npy'
    arrays = [np.full(200_000, v, np.float32) for v in (1, 2)]
    threads = [threading.Thread(target=atomic_write.save_npy, args=(path, a)) for a in arrays]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    got = np.load(path)
    assert any(np.array_equal(got, a) for a in arrays) and _leftovers(tmp_path) == []


def test_a_rewrite_keeps_the_files_mode(tmp_path):
    path = tmp_path / 'paths.json'
    atomic_write.write_json(path, {})
    os.chmod(path, 0o600)
    atomic_write.write_json(path, {'v': 1})
    assert (path.stat().st_mode & 0o777) == 0o600


@pytest.mark.parametrize('umask', [0o022, 0o002, 0o077])
def test_a_new_file_gets_what_open_would_give_it(tmp_path, umask):
    old = os.umask(umask)
    try:
        atomic_write.write_json(tmp_path / 'new.json', {})
    finally:
        os.umask(old)
    assert ((tmp_path / 'new.json').stat().st_mode & 0o777) == 0o666 & ~umask


@pytest.mark.skipif(os.geteuid() != 0, reason='only root can hand a file to another user')
def test_a_rewrite_keeps_the_files_owner(tmp_path):
    path = tmp_path / 'sdf_map.npy'
    atomic_write.save_npy(path, np.zeros(2, np.float32))
    os.chown(path, 1234, 2345)                 # the host user's file, rewritten by root
    atomic_write.save_npy(path, np.ones(2, np.float32))
    assert (path.stat().st_uid, path.stat().st_gid) == (1234, 2345)


def test_an_owner_it_may_not_set_is_left_as_it_is(tmp_path, monkeypatch):
    path = tmp_path / 'paths.json'
    atomic_write.write_json(path, {})
    monkeypatch.setattr(atomic_write.os, 'geteuid', lambda: 99999)   # not the file's owner
    monkeypatch.setattr(atomic_write.os, 'fchown', mock.Mock(side_effect=PermissionError('no')))
    atomic_write.write_json(path, {'v': 1})           # not root: written all the same
    assert json.loads(path.read_text()) == {'v': 1}
    atomic_write.os.fchown.assert_called_once()


def test_a_failed_write_removes_its_temporary(tmp_path, monkeypatch):
    path = tmp_path / 'meta.json'
    atomic_write.write_json(path, {'v': 1})
    monkeypatch.setattr(atomic_write.os, 'replace', mock.Mock(side_effect=OSError('full')))
    with pytest.raises(OSError):
        atomic_write.write_json(path, {'v': 2})
    assert json.loads(path.read_text()) == {'v': 1} and _leftovers(tmp_path) == []


def test_the_path_editor_keeps_only_the_newest_sdf_backups(tmp_path, monkeypatch):
    pytest.importorskip('viser')
    from tool import path_editor
    sdf = tmp_path / 'sdf_map.npy'
    atomic_write.save_npy(sdf, np.zeros((2, 2), np.float32))
    stamps = iter(f'20261203-10000{i}' for i in range(6))
    monkeypatch.setattr(path_editor.time, 'strftime', lambda _fmt: next(stamps))
    for _ in range(5):
        path_editor._backup_sdf(sdf)
    kept = sorted(p.name for p in tmp_path.glob('sdf_map.bak-*.npy'))
    assert kept == [f'sdf_map.bak-20261203-10000{i}.npy' for i in (2, 3, 4)]
    assert all(np.load(tmp_path / k).shape == (2, 2) for k in kept)
    assert _leftovers(tmp_path) == []


def test_sdf_backups_with_an_unset_clock_neither_stay_for_ever_nor_push_out_the_newest(
        tmp_path, monkeypatch):
    """Made while the clock read 1970: the copy just made is kept over older dated ones;
    once the clock is set, the 1970 copies are the first to go."""
    pytest.importorskip('viser')
    from tool import path_editor
    sdf = tmp_path / 'sdf_map.npy'
    atomic_write.save_npy(sdf, np.zeros((2, 2), np.float32))
    stamps = iter(['20261203-100000', '20261203-100001', '20261203-100002',
                   '19700101-000005', '19700101-000009', '20261204-080000'])
    monkeypatch.setattr(path_editor.time, 'strftime', lambda _fmt: next(stamps))

    def kept():
        return sorted(p.name[len('sdf_map.bak-'):-len('.npy')]
                      for p in tmp_path.glob('sdf_map.bak-*.npy'))
    for _ in range(4):
        path_editor._backup_sdf(sdf)
    assert kept() == ['19700101-000005', '20261203-100001', '20261203-100002']
    path_editor._backup_sdf(sdf)        # still 1970: the other 1970 copy goes, not a dated one
    assert kept() == ['19700101-000009', '20261203-100001', '20261203-100002']
    path_editor._backup_sdf(sdf)        # the clock is set: the 1970 copy goes first
    assert kept() == ['20261203-100001', '20261203-100002', '20261204-080000']


def test_the_path_editor_leaves_backups_it_did_not_name_alone(tmp_path, monkeypatch):
    pytest.importorskip('viser')
    from tool import path_editor
    sdf = tmp_path / 'sdf_map.npy'
    atomic_write.save_npy(sdf, np.zeros((2, 2), np.float32))
    np.save(tmp_path / 'sdf_map.bak-before-demo.npy', np.zeros(1))
    stamps = iter(f'20261203-10000{i}' for i in range(5))
    monkeypatch.setattr(path_editor.time, 'strftime', lambda _fmt: next(stamps))
    for _ in range(5):
        path_editor._backup_sdf(sdf)
    kept = sorted(p.name for p in tmp_path.glob('sdf_map.bak-*.npy'))
    assert kept == ['sdf_map.bak-20261203-100002.npy', 'sdf_map.bak-20261203-100003.npy',
                    'sdf_map.bak-20261203-100004.npy', 'sdf_map.bak-before-demo.npy']


def test_the_path_editor_saves_paths_whole(tmp_path):
    pytest.importorskip('viser')
    from tool import path_editor
    path = tmp_path / 'paths.json'
    path_editor._save_json(path, {1: {'id': 1, 'name': 'P', 'points': [np.zeros(3)], 'color': (1, 2, 3)}})
    assert path_editor._load_json(path)[1]['name'] == 'P'
    assert _leftovers(tmp_path) == []


def test_the_video_store_writes_its_meta_whole(tmp_path):
    pytest.importorskip('av')
    pytest.importorskip('decord')
    from tool.video_db import VideoDB
    db = VideoDB(str(tmp_path / 'v'), mode='write')
    for t in range(3):
        db.write(t, np.full((64, 64), 40 * t, np.uint8))
    db.close()
    assert json.loads((tmp_path / 'v' / 'meta.json').read_text())['ts_to_idx'] == {'0': 0, '1': 1, '2': 2}
    assert _leftovers(tmp_path / 'v') == []
    assert VideoDB(str(tmp_path / 'v'), mode='read').read(2).shape[:2] == (64, 64)


# -- tinynav/models/Makefile --------------------------------------------------------------
FAKE_TRTEXEC = '''#!/bin/sh
# Writes 200000 bytes where --saveEngine says; FAKE_FAIL=1 cuts them short and fails.
for a in "$@"; do case "$a" in --saveEngine=*) out="${a#--saveEngine=}";; esac; done
head -c 200000 /dev/zero > "$out"
[ "${FAKE_FAIL:-0}" = 1 ] && { truncate -s 100 "$out"; exit 1; }
exit 0
'''


@pytest.fixture
def models(tmp_path):
    if not shutil.which('make'):
        pytest.skip('no make')
    shutil.copy(ROOT / 'tinynav/models/Makefile', tmp_path / 'Makefile')
    (tmp_path / 'dinov2_base_224x224_fp16.onnx').write_bytes(b'onnx')
    fake = tmp_path / 'trtexec'
    fake.write_text(FAKE_TRTEXEC)
    fake.chmod(0o755)
    arch = os.uname().machine
    return tmp_path, tmp_path / f'dinov2_base_224x224_fp16_{arch}.plan'


def _make(folder, **env):
    return subprocess.run(['make', '-C', str(folder), 'dinov2', f'TRTEXEC={folder}/trtexec'],
                          capture_output=True, text=True, env={**os.environ, **env})


def test_a_plan_is_built_aside_and_renamed_into_place(models):
    folder, plan = models
    assert _make(folder).returncode == 0
    assert plan.stat().st_size == 200000 and _leftovers(folder) == []
    assert 'Nothing to be done' in _make(folder).stdout


def test_a_failed_build_leaves_no_plan_under_its_name(models):
    folder, plan = models
    assert _make(folder, FAKE_FAIL='1').returncode != 0
    assert not plan.exists()
    assert _leftovers(folder) == [], 'the cut-off plan stayed as a .tmp'
    assert _make(folder).returncode == 0 and plan.stat().st_size == 200000


def test_every_plan_rule_cleans_up_after_a_failed_build():
    """Each trtexec call goes through BUILD_PLAN (builds aside, removes $@.tmp on failure),
    and the matcher's patch script removes its own."""
    text = (ROOT / 'tinynav/models/Makefile').read_text()
    recipes = [line.strip() for line in text.splitlines() if line.startswith('\t')]
    assert not [r for r in recipes if '$(TRTEXEC)' in r], 'a trtexec call not via BUILD_PLAN'
    assert sum(r.startswith('$(BUILD_PLAN)') for r in recipes) >= 9
    (patch,) = [r for r in recipes if 'patch_flexglue_matcher.py' in r]
    assert patch.endswith('|| { rm -f $@.tmp; false; }')


def test_a_bare_make_is_the_help_even_with_a_plan_to_rebuild(models):
    folder, plan = models
    plan.write_bytes(b'')
    out = subprocess.run(['make', '-C', str(folder), f'TRTEXEC={folder}/trtexec'],
                         capture_output=True, text=True)
    assert out.returncode == 0 and 'Show this help' in out.stdout
    assert plan.stat().st_size == 0, 'a bare make built a plan'


def test_an_empty_plan_is_built_again(models):
    folder, plan = models
    assert _make(folder).returncode == 0
    plan.write_bytes(b'')                     # what a power cut left under an older Makefile
    out = _make(folder)
    assert out.returncode == 0 and 'counts as missing' in out.stderr
    assert plan.stat().st_size == 200000

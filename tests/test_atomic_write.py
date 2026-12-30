"""Files a power cut must not leave cut off: atomic_write, its users, and the TensorRT plans."""
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from tinynav.core.atomic_write import atomic_write
from tool import path_editor
from tool.video_db import VideoDB

MODELS = Path(__file__).resolve().parents[1] / 'tinynav/models'


@pytest.fixture
def disk(monkeypatch):
    """The names synced and renamed, in order."""
    calls, fsync, replace = [], os.fsync, os.replace
    monkeypatch.setattr(os, 'fsync', lambda fd: calls.append(Path(os.readlink(f'/proc/self/fd/{fd}')).name) or fsync(fd))
    monkeypatch.setattr(os, 'replace', lambda a, b: calls.append(f'-> {Path(b).name}') or replace(a, b))
    return calls


def test_the_file_is_replaced_once_the_new_one_is_on_the_disk(tmp_path, disk):
    path = tmp_path / 'sdf_map.npy'
    np.save(path, np.zeros(3))
    with atomic_write(path) as f:
        np.save(f, np.ones(3))
        assert not np.load(path).any()
    assert np.load(path).all()
    assert disk == ['sdf_map.npy.tmp', '-> sdf_map.npy', tmp_path.name]
    with pytest.raises(OSError):
        with atomic_write(path) as f:
            f.write(b'cut')
            raise OSError('disk full')
    assert np.load(path).all()


def test_two_writers_at_once_take_turns(tmp_path):
    def write(value):
        with atomic_write(tmp_path / 'sdf_map.npy') as f:
            np.save(f, np.full(200_000, value))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(write, range(40)))
    assert len(np.unique(np.load(tmp_path / 'sdf_map.npy'))) == 1


def test_paths_json_is_replaced_whole(tmp_path, disk):
    paths = {1: {'id': 1, 'name': 'P', 'points': [np.zeros(3)], 'color': (1, 2, 3)}}
    path_editor._save_json(tmp_path / 'paths.json', paths)
    assert path_editor._load_json(tmp_path / 'paths.json')[1]['name'] == 'P'
    assert '-> paths.json' in disk


def test_a_video_is_on_the_disk_before_the_meta_that_names_its_frames(tmp_path, disk):
    video = VideoDB(str(tmp_path), 'write')
    video.write(7, np.zeros((64, 64), np.uint8))
    video.close()
    assert disk == ['video.mp4', 'meta.json.tmp', '-> meta.json', tmp_path.name]
    assert json.loads((tmp_path / 'meta.json').read_text())['ts_to_idx'] == {'7': 0}
    VideoDB(str(tmp_path / 'empty'), 'write').close()


def test_plans_are_built_aside(tmp_path):
    shutil.copy(MODELS / 'Makefile', tmp_path)
    (tmp_path / 'dinov2_base_224x224_fp16.onnx').touch()
    plan = tmp_path / f'dinov2_base_224x224_fp16_{os.uname().machine}.plan'
    trtexec = tmp_path / 'trtexec'
    trtexec.write_text('#!/bin/sh\nfor a; do case $a in --saveEngine=*) echo "$PLAN" > "${a#*=}";; esac; done\n'
                       f'test "$PLAN" = whole && test ! -e {plan}\n')
    trtexec.chmod(0o755)

    def make(contents):
        return subprocess.run(['make', '-C', tmp_path, 'dinov2', f'TRTEXEC={trtexec}'],
                              env={**os.environ, 'PLAN': contents}).returncode
    assert make('cut') != 0 and not plan.exists()
    assert make('whole') == 0 and plan.read_text() == 'whole\n'


def test_every_model_rule_builds_aside():
    recipes = (MODELS / 'Makefile').read_text().replace('\\\n', ' ').splitlines()
    builds = [i for i, line in enumerate(recipes) if line.startswith(('\t$(TRTEXEC)', '\t$(PYTHON)'))]
    assert len(builds) == 10
    assert all('$@.tmp' in recipes[i] and recipes[i + 1] == '\t$(PUBLISH)' for i in builds)

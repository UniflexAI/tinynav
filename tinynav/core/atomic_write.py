"""Files written whole or not at all: into `<file>.tmp` beside the target, fsynced,
renamed over it, the directory fsynced. After a power cut the file is the old one or
the new one, never empty or cut off (AGENTS.md, Disk-write rules). One writer per file:
two at once would share the temporary."""
from __future__ import annotations

import contextlib
import json
import os
import shutil

import numpy as np


def _fsync_dir(folder) -> None:
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, fill) -> None:
    path = os.fspath(path)
    tmp = path + '.tmp'
    try:
        with open(tmp, 'wb') as f:
            fill(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    _fsync_dir(os.path.dirname(os.path.abspath(path)))


def write_bytes(path, data: bytes) -> None:
    _write(path, lambda f: f.write(data))


def write_json(path, doc, **dump_kwargs) -> None:
    """`doc` as JSON (`json.dumps`' keyword arguments) into `path`."""
    write_bytes(path, json.dumps(doc, **dump_kwargs).encode('utf-8'))


def save_npy(path, array, *, allow_pickle: bool = False) -> None:
    """`np.save` into exactly `path` (no `.npy` appended)."""
    _write(path, lambda f: np.save(f, array, allow_pickle=allow_pickle))


def keep_copy(src, dst) -> None:
    """`src` as it is now copied to `dst`, whole: streamed, synced, renamed into place.
    A copy, not a hard link: a writer outside this module may rewrite `src` in place."""
    with open(src, 'rb') as f:
        _write(dst, lambda out: shutil.copyfileobj(f, out, 1 << 20))

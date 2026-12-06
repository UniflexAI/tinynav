"""Files written whole or not at all: into a temporary `.<file>.<random>.tmp` beside the
target, fsynced, renamed over it, the directory fsynced. After a power cut the file is the
old one or the new one, never empty or cut off (AGENTS.md, Disk-write rules). Two writers
at once each write their own temporary; the last rename wins."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import tempfile

import numpy as np


def fsync_path(path) -> None:
    """fsync a file, or a directory (a new entry or a rename in it), by its path."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(root) -> None:
    """fsync every regular file and directory under `root`, then every directory above
    it (a map directory is made anew for each build, and its parents may be new too):
    what a process wrote in place is on disk before it says so, not in the page cache a
    power cut empties. A symlink, FIFO or socket is left alone; an ancestor that cannot
    be opened (no read permission) is skipped."""
    root = os.path.abspath(root)
    for folder, _, files in os.walk(root):
        for name in files:
            path = os.path.join(folder, name)
            if stat.S_ISREG(os.lstat(path).st_mode):
                fsync_path(path)
        fsync_path(folder)
    parent = os.path.dirname(root)
    fsync_path(parent)
    while os.path.dirname(parent) != parent:
        parent = os.path.dirname(parent)
        with contextlib.suppress(OSError):
            fsync_path(parent)


def _umask() -> int:
    """This process's umask, read without changing it (os.umask would, for a moment,
    for every thread)."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('Umask:'):
                    return int(line.split()[1], 8)
    except (OSError, ValueError):
        pass
    old = os.umask(0o022)
    os.umask(old)
    return old


def _write(path, fill) -> None:
    path = os.fspath(path)
    folder, name = os.path.split(os.path.abspath(path))
    try:                     # the replaced file's mode and owner, as writing in place kept them
        st = os.stat(path)
        mode, owner = stat.S_IMODE(st.st_mode), (st.st_uid, st.st_gid)
    except OSError:          # a new file: what `open` would have made
        mode, owner = 0o666 & ~_umask(), None
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f'.{name}.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            os.fchmod(f.fileno(), mode)
            if owner is not None and owner != (os.geteuid(), os.getegid()):
                with contextlib.suppress(PermissionError):   # only root may give a file away
                    os.fchown(f.fileno(), *owner)
            fill(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    fsync_path(folder)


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

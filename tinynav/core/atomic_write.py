"""Files written whole or not at all: into a temporary `.<file>.<random>.tmp` beside the
target, fsynced, renamed over it, the directory fsynced. After a power cut the file is the
old one or the new one, never empty or cut off (AGENTS.md, Disk-write rules). Two writers
at once each write their own temporary; the last rename wins. A symlink is followed: the
file it names is replaced, in that file's directory, which must be writable."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat

import numpy as np


def fsync_path(path) -> None:
    """fsync a file, or a directory (a new entry or a rename in it), by its path."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, fill) -> None:
    path = os.path.realpath(path)
    folder, name = os.path.split(path)
    try:                     # the replaced file's mode and owner, as writing in place kept them
        st = os.stat(path)
    except FileNotFoundError:
        st = None            # a new file: what `open` makes, 0666 less the umask
    tmp = os.path.join(folder, f'.{name}.{os.urandom(6).hex()}.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, 'wb') as f:
            if st is not None:
                os.fchmod(f.fileno(), stat.S_IMODE(st.st_mode))
                if (st.st_uid, st.st_gid) != (os.geteuid(), os.getegid()):
                    with contextlib.suppress(PermissionError):   # only root may give a file away
                        os.fchown(f.fileno(), st.st_uid, st.st_gid)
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
    """`src` as it is now copied to `dst`, whole, with its mode and times (as
    `shutil.copy2`): streamed, synced, renamed into place. A copy, not a hard link: a
    writer outside this module may rewrite `src` in place."""
    with open(src, 'rb') as f:
        st = os.fstat(f.fileno())

        def fill(out):
            shutil.copyfileobj(f, out, 1 << 20)
            out.flush()
            os.fchmod(out.fileno(), stat.S_IMODE(st.st_mode))
            os.utime(out.fileno(), ns=(st.st_atime_ns, st.st_mtime_ns))

        _write(dst, fill)

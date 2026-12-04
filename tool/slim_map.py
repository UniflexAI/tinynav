"""Rewrite a built map's depths and SuperPoint descriptors in TinyNavDB's encoding.

Maps built before it hold depth as float32 metres (1.36 MB a keyframe at 640x544)
and descriptors as float32; this stores depth as uint16 millimetres, lz4-compressed
(~0.39 MB), and the descriptors in FP16 when that is exact. Readers decode through
`TinyNavDB`, so nothing else changes. Depth on a mm grid (Looper's) comes back
bit-identical; other depth within 0.5 mm.

The shelves are Berkeley DB files that do not shrink when an entry is overwritten
with a smaller one, so each store is written anew beside the map (<store>_slim_new),
checked entry by entry against the original, and swapped in; the original stays as
<store>_slim_prev, and every entry is read back through the shelf TinyNavDB reads it
with and checked against it. The backup stays until --drop-backups (which checks
again first); --restore puts it back. A run stopped at any point finishes or rolls
forward when run again. Only depth arrays and a feature record's `descps` are
re-encoded: the other keys of a feature record, and entries it does not recognise,
are copied as they are. Touches no other file of the map.

It refuses while pilot wants nav on or while any process has one of the stores open
(vision, a reloop): an entry swapped under a reader is a stale or torn read. In a
container it needs the host's PID namespace to see other containers' processes, the
right to read their open files, and pilot's port:
`docker run --pid=host --privileged --network=host ...`.

    python3 tool/slim_map.py /tinynav/tinynav_db/maps/<name> [--dry-run | --drop-backups | --restore]
"""
import argparse
import dbm
import importlib
import json
import os
import pickle
import shelve
import shutil
import sys
import time
import urllib.request

import numpy as np

from tinynav.core.build_map_node import DepthShelf, IntKeyShelf, TinyNavDB, shelf_files

#: Where a store is written before the swap, and where the original is kept after it.
_NEW, _PREV = '_slim_new', '_slim_prev'
_BACKUP_HINT = '(--drop-backups once the map checks out, --restore to go back)'


def half_descriptors(features):
    """Narrow legacy FP32 descriptors only when every value is exactly representable."""
    if not isinstance(features, dict):
        return features
    descps = features.get('descps')
    if descps is None or np.asarray(descps).dtype != np.float32:
        return features
    half = descps.astype(np.float16)
    if not np.array_equal(half.astype(np.float32), descps):
        return features
    return {**features, 'descps': half}


def _is_depth(value) -> bool:
    return TinyNavDB.is_packed_depth(value) or (
        isinstance(value, np.ndarray) and (value.dtype == np.uint16 or value.dtype.kind == 'f'))


def _slim_depth(value):
    """A depth array packed; a packed entry (pack_depth returns it), or anything that is
    not a depth, as it is."""
    return TinyNavDB.pack_depth(value) if _is_depth(value) else value


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


def _depth_matches(original, new) -> bool:
    """`new` (as stored, or read back in metres) holds `original`: bit for bit when the
    original was millimetres or on a mm grid (Looper's), else within rounding to the mm
    with only unusable depths dropped. What is not a depth must be copied unchanged."""
    if not _is_depth(original):
        return _same(original, new)
    # Unchanged (the common, cheap case), else the original rounded to the mm and decoded, bit
    # for bit: the decoding is exact and one to one.
    want, got = TinyNavDB.decode_depth(original), TinyNavDB.decode_depth(new)
    return _same_bits(want, got) or _same_bits(TinyNavDB.decode_depth(TinyNavDB.encode_depth(want)), got)


def _same(a, b) -> bool:
    """Equal as values: an FP16 array against the float32 it was halved from counts;
    anything else must be the very same (pickled) value."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) and a.dtype != object:
        b = np.asarray(b)
        if a.dtype == b.dtype:
            return _same_bits(a, b)              # NaN included
        return a.shape == b.shape and np.array_equal(a.astype(np.float32), b.astype(np.float32), equal_nan=True)
    return pickle.dumps(a) == pickle.dumps(b)


def _keys(db) -> list:
    """A shelf's keys in one pass: list(db.keys()) takes len() first, which reads the whole store too."""
    return list(iter(db))


def _nbytes(value) -> int:
    if isinstance(value, dict):
        return sum(_nbytes(v) for v in value.values())
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    return value.nbytes if isinstance(value, np.ndarray) else 0


#: store -> (encode one entry, returning it unchanged when already encoded;
#:           does the stored entry hold the original; the shelf TinyNavDB reads it with)
STORES = {
    'depths': (_slim_depth, _depth_matches, DepthShelf),
    'features': (half_descriptors, _same, IntKeyShelf),
}


# -- the store files ------------------------------------------------------------------

def _files(map_dir: str, name: str) -> list[str]:
    return shelf_files(os.path.join(map_dir, name))


def _store_bytes(map_dir: str, name: str) -> int:
    return sum(os.path.getsize(f) for f in _files(map_dir, name))


def _rename(map_dir: str, src: str, dst: str) -> None:
    for f in _files(map_dir, src):
        os.replace(f, os.path.join(map_dir, dst) + f[len(os.path.join(map_dir, src)):])


def _remove(map_dir: str, name: str) -> None:
    for f in _files(map_dir, name):
        os.remove(f)


def _fsync(*paths: str) -> None:
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


# -- is anything using the map ----------------------------------------------------------

def _nav_wanted(pilot: str):
    """pilot's navWanted, or None when pilot does not answer it."""
    try:
        with urllib.request.urlopen(f'{pilot}/device/status', timeout=5) as r:
            wanted = json.load(r).get('navWanted')
    except (OSError, ValueError, AttributeError):   # AttributeError: an answer that is not an object
        return None
    return wanted if isinstance(wanted, bool) else None   # no navWanted: not a pilot that says


def _sees_all_processes() -> bool:
    """False in a container with its own PID namespace: other containers are not in its /proc."""
    try:
        with open('/proc/1/comm') as f:
            return f.read().strip() in ('systemd', 'init')
    except OSError:
        return False


def _holders(paths: list[str]) -> set[int]:
    """Processes (other than this one) with any of `paths` open, matched by inode, so a
    container that sees the map under another path counts too."""
    wanted = set()
    for path in paths:
        try:
            st = os.stat(path)
        except FileNotFoundError:
            continue
        wanted.add((st.st_dev, st.st_ino))
    found = set()
    for pid in filter(str.isdigit, os.listdir('/proc')):
        if int(pid) == os.getpid():
            continue
        try:
            for fd in os.listdir(f'/proc/{pid}/fd'):
                try:
                    st = os.stat(f'/proc/{pid}/fd/{fd}')
                except (FileNotFoundError, ProcessLookupError):   # closed, or the process ended
                    continue
                if (st.st_dev, st.st_ino) in wanted:
                    found.add(int(pid))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as e:                     # EACCES/EPERM: a reader we cannot rule out
            raise RuntimeError(f"cannot read the open files of pid {pid} ({e.strerror}): run it as root "
                               '(in a container, --privileged)') from e
    return found


def refuse_if_in_use(map_dir: str, pilot, check_open: bool) -> None:
    if pilot is not None:
        wanted = _nav_wanted(pilot)
        if wanted is None:
            raise RuntimeError(f'pilot does not answer at {pilot}, so whether nav is on is unknown '
                               "(--pilot none where no pilot runs)")
        if wanted:
            raise RuntimeError('pilot wants nav on, and vision reads the map: turn nav off first')
    if check_open:
        if not _sees_all_processes():
            raise RuntimeError("this PID namespace hides other containers' processes: run with "
                               '`docker run --pid=host --privileged` (or --no-open-check where nothing else can open the map)')
        paths = [f for n in STORES for s in ('', _NEW, _PREV) for f in _files(map_dir, n + s)]
        pids = _holders(paths)
        if pids:
            raise RuntimeError(f"the map's stores are open in pid {', '.join(map(str, sorted(pids)))}: "
                               'stop what has the map open (nav, a reloop) first')


# -- slimming -------------------------------------------------------------------------

def _pending(map_dir: str, name: str) -> tuple[int, int, int]:
    """(entries, entries to re-encode, bytes saved) of one store."""
    encode = STORES[name][0]
    total = todo = saved = 0
    with shelve.open(os.path.join(map_dir, name), flag='r') as db:
        for key in db.keys():
            value = db[key]
            slim = encode(value)
            total += 1
            if slim is not value:
                todo += 1
                saved += _nbytes(value) - _nbytes(slim)
    return total, todo, saved


def _has(map_dir: str, name: str, suffix: str = '') -> bool:
    return bool(_files(map_dir, name + suffix))


def _stopped_run(map_dir: str, name: str) -> bool:
    """A stopped run left a half-written store, or the backup without the store: what _recover finishes."""
    return _has(map_dir, name, _NEW) or (_has(map_dir, name, _PREV) and not _has(map_dir, name))


def _recover(map_dir: str, name: str) -> bool:
    """Finish what a stopped run left of one store; True when its backup is in place."""
    if _has(map_dir, name, _PREV) and not _has(map_dir, name):
        if _has(map_dir, name, _NEW):
            _rename(map_dir, name + _NEW, name)
            print(f'  {name}: finished a swap a stopped run left')
        else:
            _rename(map_dir, name + _PREV, name)
            print(f'  {name}: put the original back (a stopped run left it as the backup only)')
    if _has(map_dir, name, _NEW):
        _remove(map_dir, name + _NEW)
        print(f'  {name}: removed a half-written store a stopped run left')
    return _has(map_dir, name, _PREV)


def _write_new(map_dir: str, name: str) -> None:
    """The store re-encoded as `<name>_slim_new` and checked entry by entry against the
    original. A failure leaves what it wrote: the caller removes it."""
    encode, matches, _ = STORES[name]
    src_path, dst_path = os.path.join(map_dir, name), os.path.join(map_dir, name + _NEW)
    # The new store in the original's dbm format, whatever this Python's default is.
    kind = dbm.whichdb(src_path)
    if not kind:
        raise RuntimeError(f'{name}: cannot tell which dbm format the store is in; the map is unchanged')
    backend = importlib.import_module(kind)
    started = time.monotonic()
    with shelve.open(src_path, flag='r') as src, shelve.Shelf(backend.open(dst_path, 'n')) as dst:
        keys = _keys(src)
        for i, key in enumerate(keys, 1):
            dst[key] = encode(src[key])
            if i % 500 == 0:
                print(f'    {name}: {i}/{len(keys)} written in {time.monotonic() - started:.0f}s', flush=True)
    _fsync(*_files(map_dir, name + _NEW))
    with shelve.open(src_path, flag='r') as src, shelve.open(dst_path, flag='r') as dst:
        if sorted(keys) != sorted(_keys(dst)):
            raise RuntimeError(f'{name}: the rewritten store has other keys; the map is unchanged')
        for key in keys:
            if not matches(src[key], dst[key]):
                raise RuntimeError(f'{name}: entry {key} does not round-trip; the map is unchanged')
    print(f'    {name}: {len(keys)} entries rewritten and checked in {time.monotonic() - started:.0f}s')


def _read_back(map_dir: str, name: str, wrong: str | None = None) -> None:
    """Every entry of the backup, read through the shelf TinyNavDB uses, matches; `wrong`, when
    given, is what the caller does when the store does not (else what to do about it is said)."""
    _, matches, shelf_class = STORES[name]
    shelf = shelf_class(os.path.join(map_dir, name), flag='r')
    try:
        with shelve.open(os.path.join(map_dir, name + _PREV), flag='r') as prev:
            keys = _keys(prev)
            if sorted(keys) != sorted(_keys(shelf.db)):
                raise RuntimeError(f'{name}: the slimmed store has other keyframes than its backup (edited since it '
                                   'was slimmed?); '
                                   + (wrong or f'the backup is left: delete {name}{_PREV} by hand once the map checks out'))
            for key in keys:
                if not matches(prev[key], shelf[key]):
                    raise RuntimeError(f'{name}: entry {key} reads back wrong through TinyNavDB; '
                                       + (wrong or '--restore puts the original back'))
    finally:
        shelf.close()
    print(f'    {name}: all {len(keys)} entries read back right through TinyNavDB')


def slim(map_dir: str, dry_run: bool, safe) -> None:
    stale = os.path.join(map_dir, '.slim-tmp')   # an earlier version's half-written stores
    if not dry_run and os.path.isdir(stale):
        shutil.rmtree(stale)
        print('  removed .slim-tmp an earlier, stopped run left')
    for name in STORES:
        if dry_run and _stopped_run(map_dir, name):
            print(f'  {name}: a stopped run left {name}{_NEW} or only {name}{_PREV}; a real run finishes it')
            continue
        if not dry_run and _recover(map_dir, name):
            _read_back(map_dir, name)
            print(f'  {name}: slimmed; the original is kept as {name}{_PREV} {_BACKUP_HINT}')
            continue
        if not _files(map_dir, name):
            print(f'  {name}: absent, skipped')
            continue
        total, todo, saved = _pending(map_dir, name)
        before = _store_bytes(map_dir, name)
        print(f'  {name}: {todo}/{total} entries to re-encode, ~{saved / 2**30:.2f} of {before / 2**30:.2f} GiB saved')
        if not todo or dry_run:
            continue
        if len(_files(map_dir, name)) != 1:
            raise RuntimeError(f'{name}: a dbm backend with several files per store cannot be swapped '
                               'in one step; the map is unchanged')
        free = shutil.disk_usage(map_dir).free
        if free < before - saved + (1 << 30):
            raise RuntimeError(f'{name}: {free / 2**30:.1f} GiB free, the rewrite needs '
                               f'{(before - saved) / 2**30:.1f} GiB beside the map, which keeps its original')
        try:
            _write_new(map_dir, name)
            safe()                               # again, right before the swap
        except BaseException:
            _remove(map_dir, name + _NEW)        # not left on the disk, several GB
            raise
        _rename(map_dir, name, name + _PREV)
        _rename(map_dir, name + _NEW, name)
        _fsync(map_dir)
        try:
            _read_back(map_dir, name, wrong='the original is put back')
        except Exception as e:                   # wrong or unreadable, not stopped: a stopped run is finished by the next
            _put_back(map_dir, name)             # nothing has read it yet: undo the swap
            if isinstance(e, RuntimeError):
                raise
            raise RuntimeError(f'{name}: the slimmed store does not read back ({e!r}); the original is put back') from e
        print(f'  {name}: {before / 2**30:.2f} -> {_store_bytes(map_dir, name) / 2**30:.2f} GiB; '
              f'the original is kept as {name}{_PREV} {_BACKUP_HINT}')


def drop_backups(map_dir: str) -> None:
    for name in STORES:
        if not _recover(map_dir, name):
            print(f'  {name}: no backup')
            continue
        _read_back(map_dir, name)
        freed = _store_bytes(map_dir, name + _PREV)
        _remove(map_dir, name + _PREV)
        print(f'  {name}: backup dropped, {freed / 2**30:.2f} GiB freed')


def _put_back(map_dir: str, name: str) -> None:
    """The backup in the store's place, in the order `_recover` finishes when cut short."""
    _remove(map_dir, name)
    _rename(map_dir, name + _PREV, name)
    _fsync(map_dir)


def restore(map_dir: str) -> None:
    for name in STORES:
        if not _recover(map_dir, name):
            print(f'  {name}: no backup, left as it is')
            continue
        with shelve.open(os.path.join(map_dir, name), flag='r') as cur, \
                shelve.open(os.path.join(map_dir, name + _PREV), flag='r') as prev:
            if sorted(_keys(cur)) != sorted(_keys(prev)):
                raise RuntimeError(f'{name}: keyframes were added or removed since it was slimmed, and putting the '
                                   f'backup back would undo that; if that is wanted, move {name}{_PREV} over it by hand')
        _put_back(map_dir, name)
        print(f'  {name}: original put back')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('map_dir')
    what = parser.add_mutually_exclusive_group()
    what.add_argument('--dry-run', action='store_true', help='only say what would be re-encoded')
    what.add_argument('--drop-backups', action='store_true', help='delete the originals once the slimmed stores read back right')
    what.add_argument('--restore', action='store_true', help='put the original stores back')
    parser.add_argument('--pilot', default='http://127.0.0.1:8000',
                        help="the pilot asked whether nav is on; 'none' where no pilot runs")
    parser.add_argument('--no-open-check', action='store_true',
                        help='skip looking for processes with the map open (only where nothing else can open it)')
    args = parser.parse_args(argv)
    if not os.path.exists(os.path.join(args.map_dir, 'poses.npy')):
        print(f'{args.map_dir} is not a map (no poses.npy)', file=sys.stderr)
        return 1
    pilot = None if args.pilot == 'none' else args.pilot.rstrip('/')

    def safe():
        refuse_if_in_use(args.map_dir, pilot, not args.no_open_check)

    print(f'{args.map_dir}:')
    try:
        if not args.dry_run:
            safe()
        if args.restore:
            restore(args.map_dir)
        elif args.drop_backups:
            drop_backups(args.map_dir)
        else:
            slim(args.map_dir, args.dry_run, safe)
    except (RuntimeError, ImportError) as e:      # ImportError: no lz4 to pack the depths with
        print(f'stopped: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())

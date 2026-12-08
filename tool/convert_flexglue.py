#!/usr/bin/env python3
"""Copy a built map with every keyframe's FlexGlue description stored compactly, or in full.

The source map is only read; the copy is a map of its own, so the two can be compared on a
robot and going back is choosing the source again. A keyframe whose full description is stored
(a map built with `--feature_matcher flexglue`) is converted from it; any other one is described
again from the map's infrared video, which needs the FlexGlue engines
(`make -C tinynav/models flexglue`). Everything else is copied as it is.

Run it while nothing navigates: it needs the GPU and about 2 GB of memory to describe, and a
map being read here may not open elsewhere. The copy is written as NEW_MAP.partial and renamed
when it is whole; what a killed run left there does not load as a map (no poses.npy): delete it.

    python3 tool/convert_flexglue.py MAP NEW_MAP           # as --flexglue_compact builds one
    python3 tool/convert_flexglue.py MAP NEW_MAP --full    # as --feature_matcher flexglue alone does
"""
import argparse
import os
import pickle
import shelve
import shutil
import sys

from tinynav.core.flexglue import (COMPACT_KEY, FEATURE_KEY, FlexGlueTRT, compress_description,
                                   load_basis)
from tool.video_db import VideoDB

#: A keyframe's description: 64x64 cells of 256 FP16 channels, or of COMPACT_KEY's 128 INT8 ones.
FULL_BYTES, COMPACT_BYTES = 64 * 64 * 256 * 2, 64 * 64 * 128


def _without_description(record: dict) -> dict:
    """The record but for FlexGlue's description: the key of every form starts with FEATURE_KEY."""
    return {name: value for name, value in record.items() if not name.startswith(FEATURE_KEY)}


def _size(path: str, skip_features: bool = False) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files
               if not (skip_features and d == path and _is_features(f)))


def _is_features(name: str) -> bool:
    return name.startswith('features')           # the store (features.db, or several files) and any copy kept of it


def convert(src: str, dst: str, full: bool = False, make_glue=FlexGlueTRT) -> tuple[int, int]:
    """Write the map `src` as `dst`; (keyframes, how many were described from the video).
    `make_glue` builds the FlexGlue engines, when the first keyframe needs them."""
    src, dst = os.path.realpath(src), os.path.abspath(dst)
    partial, poses = dst + '.partial', os.path.join(src, 'poses.npy')
    if not os.path.exists(poses):
        raise RuntimeError(f'{src} is not a built map (no poses.npy)')
    for path in (dst, partial):
        if os.path.lexists(path):
            raise RuntimeError(f'{path} exists: delete it or choose another name')
    if os.path.commonpath([src, dst]) == src:
        raise RuntimeError('the copy cannot be inside the map')
    basis = None if full else load_basis()       # an unusable one fails here, before anything is written
    key = FEATURE_KEY if full else COMPACT_KEY
    with shelve.open(os.path.join(src, 'features'), flag='r') as old:
        keys = sorted(old, key=int)              # capture order: the video decodes in order
        # A dbm store takes a few % more than its records; the records' other fields are about alike.
        rest = max((len(pickle.dumps(_without_description(old[k]))) for k in keys[::max(1, len(keys) // 20)]), default=0)
        need = _size(src, skip_features=True) + 1.1 * len(keys) * (rest + (FULL_BYTES if full else COMPACT_BYTES))
        free = shutil.disk_usage(os.path.dirname(dst)).free
        print(f'{len(keys)} keyframes; the copy takes about {need / 1e9:.1f} GB, {free / 1e9:.1f} GB are free', flush=True)
        if free < need + 1e9:
            raise RuntimeError('not enough free disk (1 GB has to be left over)')
        video, glue, described = VideoDB(os.path.join(src, 'infra1_images_db'), 'read'), None, 0
        try:
            shutil.copytree(src, partial, ignore=lambda d, names: [
                n for n in names if d == src and (_is_features(n) or n == 'poses.npy')])
            with shelve.open(os.path.join(partial, 'features'), flag='n') as new:
                for i, k in enumerate(keys, 1):
                    stored = old[k]
                    record = _without_description(stored)
                    if FEATURE_KEY in stored:
                        value = stored[FEATURE_KEY]
                        record[key] = value if full else compress_description(value, basis)
                    elif not full and stored.get(COMPACT_KEY, {}).get('basis') == basis.id:
                        record[key] = stored[COMPACT_KEY]
                    else:
                        image = video.read(int(k))
                        if image is None:
                            raise RuntimeError(f"keyframe {k} has no stored description, and the map's video lacks its image")
                        glue = glue or make_glue()
                        record = glue.add_features(record, image, compact=not full)
                        described += 1
                    new[k] = record
                    if i % 500 == 0:
                        print(f'  {i}/{len(keys)}', flush=True)
            with shelve.open(os.path.join(partial, 'features'), flag='r') as new:
                if sorted(new, key=int) != keys or any(key not in new[k] for k in keys):
                    raise RuntimeError('the written features do not read back')
            shutil.copy2(poses, partial)         # last: the copy loads as a map from here on
            os.sync()                            # a power cut after the rename finds it whole
            os.rename(partial, dst)
            os.sync()
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        finally:
            video.close()
    return len(keys), described


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('map', help='the built map; only read')
    parser.add_argument('new_map', help='where the copy goes; must not exist')
    parser.add_argument('--full', action='store_true', help='store the full FP16 description (~2.1 MB a keyframe)')
    args = parser.parse_args(argv)
    try:
        keyframes, described = convert(args.map, args.new_map, args.full)
    except (RuntimeError, OSError, ValueError) as e:   # OSError: no engines, or a map open elsewhere too
        print(f'stopped, nothing was written: {e}', file=sys.stderr)
        return 1
    print(f'{args.new_map}: {keyframes} keyframes, {described} described from the video, {_size(args.new_map) / 1e9:.1f} GB')
    return 0


if __name__ == '__main__':
    sys.exit(main())

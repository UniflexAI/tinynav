#!/usr/bin/env python3
"""Copy a built map with every keyframe's FlexGlue description stored compactly, or in full.

The source map is only read; the copy is a map of its own, whole or not there at all, so the
two can be compared on a robot and going back is choosing the source again. A keyframe whose
full description is stored (a map built with `--feature_matcher flexglue`) is converted from it;
any other one is described again from the map's infrared video, which needs the FlexGlue
engines (`make -C tinynav/models flexglue`). Everything else is copied as it is.

    python3 tool/convert_flexglue.py MAP NEW_MAP           # as --flexglue_compact builds one
    python3 tool/convert_flexglue.py MAP NEW_MAP --full    # as --feature_matcher flexglue alone does
"""
import argparse
import os
import shelve
import shutil
import sys

from tinynav.core.flexglue import (COMPACT_KEY, FEATURE_KEY, FlexGlueTRT, compress_description,
                                   load_basis)
from tool.video_db import VideoDB

#: A keyframe's description on disk at most: 64x64 cells of 256 FP16 channels, or of COMPACT_KEY's.
FULL_BYTES, COMPACT_BYTES = 2_200_000, 550_000


def _size(path: str) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)


def convert(src: str, dst: str, full: bool = False, make_glue=FlexGlueTRT) -> tuple[int, int]:
    """Write the map `src` as `dst`; (keyframes, how many were described from the video).
    `make_glue` builds the FlexGlue engines, when the first keyframe needs them."""
    src, partial = os.path.realpath(src), dst.rstrip('/') + '.partial'
    if not os.path.exists(os.path.join(src, 'poses.npy')):
        raise RuntimeError(f'{src} is not a built map (no poses.npy)')
    for path in (dst, partial):
        if os.path.lexists(path):
            raise RuntimeError(f'{path} exists: remove it or choose another name')
    basis = None if full else load_basis()       # an unusable one fails here, before anything is written
    key = FEATURE_KEY if full else COMPACT_KEY
    described = 0
    with shelve.open(os.path.join(src, 'features'), flag='r') as old:
        keys = sorted(old, key=int)              # capture order: the video decodes in order
        need = _size(src) + len(keys) * (FULL_BYTES if full else COMPACT_BYTES)
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(dst))).free
        print(f'{len(keys)} keyframes; the copy takes at most {need / 1e9:.1f} GB, {free / 1e9:.1f} GB are free', flush=True)
        if free < need + 1e9:
            raise RuntimeError('not enough free disk (1 GB is left over)')
        video, glue = VideoDB(os.path.join(src, 'infra1_images_db'), 'read'), None
        try:
            shutil.copytree(src, partial, ignore=lambda _, names: [n for n in names if n.split('.')[0] == 'features'])
            with shelve.open(os.path.join(partial, 'features'), flag='n') as new:
                for i, k in enumerate(keys, 1):
                    stored = old[k]
                    # One form only, whatever the source has: every form's key starts with FEATURE_KEY.
                    record = {name: v for name, v in stored.items() if not name.startswith(FEATURE_KEY)}
                    if FEATURE_KEY in stored:
                        value = stored[FEATURE_KEY]
                        record[key] = value if full else compress_description(value, basis)
                    elif not full and stored.get(COMPACT_KEY, {}).get('basis') == basis.id:
                        record[key] = stored[COMPACT_KEY]
                    else:
                        glue = glue or make_glue()
                        record = glue.add_features(record, video.read(int(k)), compact=not full)
                        described += 1
                    new[k] = record
                    if i % 500 == 0:
                        print(f'  {i}/{len(keys)}', flush=True)
            with shelve.open(os.path.join(partial, 'features'), flag='r') as new:
                if any(key not in new[k] for k in keys) or len(new) != len(keys):
                    raise RuntimeError('the written features do not read back')
            os.rename(partial, dst)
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
    except RuntimeError as e:
        print(f'stopped: {e}', file=sys.stderr)
        return 1
    print(f'{args.new_map}: {keyframes} keyframes, {described} described from the video, {_size(args.new_map) / 1e9:.1f} GB')
    return 0


if __name__ == '__main__':
    sys.exit(main())

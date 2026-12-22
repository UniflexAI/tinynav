"""Copy a stopped TinyNav map and store every keyframe's FlexGlue description the way maps do now.

A full description is converted. A keyframe with another form, or none, is described again from
the map's infrared video, which needs the engines (make -C tinynav/models flexglue).
"""
import argparse
import os
import shelve
import shutil
import tempfile
from pathlib import Path

from tqdm import tqdm

from tinynav.core.flexglue import MAP_KEY, FlexGlueTRT, compress_description, expand_description, load_basis
from tool.video_db import VideoDB

FULL_KEY = 'flexglue_v0_1'


def convert(source: Path, output: Path):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Choose a new output directory outside the source map')
    basis, glue = load_basis(), None
    video = VideoDB(str(source / 'infra1_images_db'), 'read')
    with (tempfile.TemporaryDirectory(dir=output.parent) as tmp,
          shelve.open(str(source / 'features'), 'r') as original):
        staged = Path(tmp) / 'map'
        # The store is written anew: updated in place it would keep the size of the full form.
        shutil.copytree(source, staged, ignore=lambda folder, names: [
            name for name in names if folder == str(source) and name.split('.')[0] == 'features'])
        with shelve.open(str(staged / 'features'), 'n') as dest:
            for key in tqdm(sorted(original, key=int)):  # the order the video decodes in
                stored = original[key]
                record = {name: value for name, value in stored.items() if not name.startswith('flexglue')}
                if MAP_KEY in stored:
                    record[MAP_KEY] = stored[MAP_KEY]
                elif FULL_KEY in stored:
                    record[MAP_KEY] = compress_description(stored[FULL_KEY], basis)
                else:
                    glue = glue or FlexGlueTRT()
                    record = glue.add_map_features(record, video.read(int(key)))
                dest[key] = record
        with shelve.open(str(staged / 'features'), 'r') as check:
            if not check or set(check) != set(original):
                raise ValueError('Feature key mismatch')
            for key in check:
                expand_description(check[key][MAP_KEY], basis)
        os.sync()  # a power cut after the rename finds the copy whole
        staged.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)

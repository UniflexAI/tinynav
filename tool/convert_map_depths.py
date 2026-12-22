"""Copy a stopped, trusted TinyNav map and convert its depth shelf to plain uint16 mm."""
import argparse
import shelve
import shutil
import tempfile
from pathlib import Path

import lz4.frame
import numpy as np

from tinynav.core.compressed_shelf import open_shelf


def _millimetres(record, key):
    if isinstance(record, dict):
        if record.get('codec') != 'u16mm-lz4':
            raise ValueError(f"depth {key}: unknown codec {record.get('codec')!r}")
        data = lz4.frame.decompress(record['data'])
        record = np.frombuffer(data, dtype=np.uint16).reshape(record['shape'])
    if not isinstance(record, np.ndarray) or record.dtype != np.uint16 or record.ndim != 2:
        raise ValueError(f'depth {key}: expected a 2D uint16 mm array')
    return record


def convert(source: Path, output: Path):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError('Choose a new output directory outside the source map')
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / 'map'
        shutil.copytree(source, staged)
        with open_shelf(str(source / 'depths'), 'r') as original:
            if not original:
                raise ValueError('Empty depth shelf')
            path = str(staged / 'depths')
            # Update the private copy in place to preserve its dbm backend and filenames.
            with shelve.open(path, 'w') as dest:
                for key in original:
                    dest[key] = _millimetres(original[key], key)
            with shelve.open(path, 'r') as check:
                if set(check) != set(original):
                    raise ValueError('Depth key mismatch')
                for key in original:
                    np.testing.assert_array_equal(check[key], _millimetres(original[key], key),
                                                  strict=True, err_msg=f'depth {key}')
        staged.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)

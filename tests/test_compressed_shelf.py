import dbm
import shelve

import lz4.frame
import numpy as np
import pytest

from tinynav.core.compressed_shelf import open_shelf
from tool.convert_map_depths import convert


def test_mixed_shelf(tmp_path):
    path = str(tmp_path / 'store')
    mm = np.full((544, 640), 1234, dtype=np.uint16)
    with shelve.open(path) as plain:
        plain['plain'] = mm
    with open_shelf(path, compression='lz4') as store:
        store['packed'] = {'depth': mm}
        store['small'] = 1
        store.sync()
    with dbm.open(path, 'r') as raw:
        assert raw[b'packed'].startswith(b'\x04\x22\x4d\x18')
        assert len(raw[b'packed']) < mm.nbytes
    with shelve.open(path, 'r') as plain:
        assert plain['small'] == 1
    with open_shelf(path, 'w') as store:
        assert set(store) == {'plain', 'packed', 'small'}
        np.testing.assert_array_equal(store['plain'], mm, strict=True)
        np.testing.assert_array_equal(store['packed']['depth'], mm, strict=True)
        del store['small']
        assert 'small' not in store
        store['packed'] = mm
    with shelve.open(path, 'r') as plain:
        np.testing.assert_array_equal(plain['packed'], mm, strict=True)
    with pytest.raises(ValueError, match='compression'):
        open_shelf(path, compression='other')


def test_corrupt_frame_is_not_a_plain_pickle(tmp_path):
    path = str(tmp_path / 'store')
    with dbm.open(path, 'c') as raw:
        raw[b'bad'] = lz4.frame.compress(b'test')[:-1]
    with open_shelf(path, 'r') as store:
        assert 'bad' in store
        with pytest.raises(RuntimeError):
            store['bad']


def test_convert_robot_map(tmp_path):
    source, output = tmp_path / 'input', tmp_path / 'output'
    source.mkdir()
    (source / 'poses.npy').write_bytes(b'unchanged')
    # Pinned #273 (bd39029c) record.
    legacy = {'codec': 'u16mm-lz4', 'shape': (2, 5), 'data': bytes.fromhex(
        '04224d1868401400000000000000a30f00000015000100a00200e8031027ffff000000000000')}
    mm = np.uint16([[0, 0, 0, 0, 0], [2, 1000, 10000, 65535, 0]])
    with shelve.open(str(source / 'depths')) as store:
        store['42'] = legacy
        store['99'] = mm
    with open_shelf(str(source / 'depths'), compression='lz4') as store:
        store['101'] = np.tile(mm, (100, 1))
    convert(source, output)
    with shelve.open(str(output / 'depths'), 'r') as plain:
        assert set(plain) == {'42', '99', '101'}
        for key in ('42', '99'):
            np.testing.assert_array_equal(plain[key], mm, strict=True)
        np.testing.assert_array_equal(plain['101'], np.tile(mm, (100, 1)), strict=True)
    with shelve.open(str(source / 'depths'), 'r') as original:
        assert original['42'] == legacy
    assert (output / 'poses.npy').read_bytes() == b'unchanged'
    for invalid in (output, source / 'nested'):
        with pytest.raises(ValueError, match='output'):
            convert(source, invalid)


@pytest.mark.parametrize('bad', [{'codec': 'other'}, np.zeros((2, 2), dtype=np.float32)])
def test_failed_conversion_does_not_publish(tmp_path, bad):
    source, output = tmp_path / 'input', tmp_path / 'output'
    source.mkdir()
    with shelve.open(str(source / 'depths')) as store:
        store['1'] = bad
    with pytest.raises(ValueError, match='depth 1'):
        convert(source, output)
    assert not output.exists()

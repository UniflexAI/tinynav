import dbm
import shelve

import lz4.frame
import numpy as np
import pytest

from tinynav.core.compressed_shelf import open_shelf


def test_records_are_lz4_frames_and_come_back(tmp_path):
    path = str(tmp_path / 'store')
    mm = np.full((544, 640), 1234, dtype=np.uint16)
    with open_shelf(path) as store:
        store['depth'] = mm
        store['small'] = 1
        store.sync()
        del store['small']
        assert 'small' not in store
    with dbm.open(path, 'r') as raw:
        assert len(raw[b'depth']) < mm.nbytes
        lz4.frame.decompress(raw[b'depth'])
    with open_shelf(path, 'r') as store:
        assert list(store) == ['depth']
        np.testing.assert_array_equal(store['depth'], mm, strict=True)


def test_plain_and_cut_off_records_are_refused(tmp_path):
    path = str(tmp_path / 'store')
    with shelve.open(path) as plain:
        plain['plain'] = np.ones((2, 2), dtype=np.uint16)
    with dbm.open(path, 'w') as raw:
        raw[b'cut'] = lz4.frame.compress(b'test')[:-1]
    with open_shelf(path, 'r') as store:
        for key in ('plain', 'cut'):
            with pytest.raises(ValueError, match='rebuild the map'):
                store[key]

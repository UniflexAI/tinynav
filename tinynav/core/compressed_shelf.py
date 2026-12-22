"""Per-record compression below shelve's pickle layer."""
import dbm
import shelve
from collections.abc import MutableMapping

import lz4.frame

_LZ4_MAGIC = b'\x04\x22\x4d\x18'


class _ShelfBytes(MutableMapping):
    def __init__(self, db, compression):
        self.db = db
        self.compression = compression

    def __getitem__(self, key):
        data = self.db[key]
        if data.startswith(_LZ4_MAGIC):
            return lz4.frame.decompress(data)
        return data

    def __setitem__(self, key, data):
        if self.compression == 'lz4':
            packed = lz4.frame.compress(data)
            if len(packed) < len(data):
                data = packed
        self.db[key] = data

    def __delitem__(self, key):
        del self.db[key]

    def __contains__(self, key):
        return key in self.db

    def __iter__(self):
        return iter(self.db.keys())

    def __len__(self):
        return len(self.db)

    def sync(self):
        if hasattr(self.db, 'sync'):
            self.db.sync()

    def close(self):
        self.db.close()


def open_shelf(filename, flag='c', *, compression=None):
    """Read plain and LZ4 pickles interchangeably. Compression only affects new writes."""
    if compression not in (None, 'lz4'):
        raise ValueError(f'Unsupported shelf compression: {compression}')
    return shelve.Shelf(_ShelfBytes(dbm.open(filename, flag), compression))

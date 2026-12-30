"""Per-record LZ4 compression below shelve's pickle layer."""
import dbm
import shelve
from collections.abc import MutableMapping

import lz4.frame


class _ShelfBytes(MutableMapping):
    def __init__(self, db):
        self.db = db

    def __getitem__(self, key):
        data = self.db[key]
        try:
            return lz4.frame.decompress(data)
        except RuntimeError as e:
            raise ValueError(f'record {key!r} is not a whole LZ4 frame; rebuild the map') from e

    def __setitem__(self, key, data):
        self.db[key] = lz4.frame.compress(data)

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


def open_shelf(filename, flag='c'):
    """shelve.open, with every record an LZ4 frame."""
    return shelve.Shelf(_ShelfBytes(dbm.open(filename, flag)))

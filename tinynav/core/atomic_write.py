import os
import threading
from contextlib import contextmanager

_LOCK = threading.Lock()  # the path editor's buttons run in threads and share a temporary


@contextmanager
def atomic_write(path):
    """A binary file for the new contents of `path`, synced and renamed over it at the end:
    after a power cut `path` is the old file or the new one, never empty or cut off."""
    tmp = f'{path}.tmp'
    with _LOCK:
        with open(tmp, 'wb') as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        folder = os.open(os.path.dirname(path) or '.', os.O_RDONLY)
        os.fsync(folder)
        os.close(folder)

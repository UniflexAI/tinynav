"""Single producer. Nonblocking snapshot in private IPC namespace."""

import os, struct, time, mmap, fcntl, numpy as np

file = "/tmp/go2_depth81"
size = 64 + 640 * 360 * 4


class Snapshot:
    def __init__(self, write=False):
        self.fd = os.open(file, os.O_RDWR | os.O_CREAT if write else os.O_RDONLY, 0o600)
        if write:
            os.ftruncate(self.fd, size)
        self.mm = mmap.mmap(
            self.fd, size, access=mmap.ACCESS_WRITE if write else mmap.ACCESS_READ
        )
        self.raw = np.ndarray((640, 360), "<f4", buffer=self.mm, offset=64)

    def put(self, key, z, begin):
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            self.raw[:] = z[:, 92:452]
            struct.pack_into("<qdd", self.mm, 0, key, time.monotonic(), begin)
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def get(self, cache):
        try:
            fcntl.flock(self.fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            k, t, b = struct.unpack_from("<qdd", self.mm)
            if k and k not in cache:
                cache[k] = (t, self.raw.copy(), b)
                while len(cache) > 6:
                    cache.pop(next(iter(cache)))
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)


def install(p):
    sink = Snapshot(True)
    original = p.PerceptionNode.process
    run = p.StereoEngineTRT.infer

    async def process(self, left_msg, right_msg):
        s = left_msg.header.stamp
        self.stereo_engine.go81stamp = s.sec * 10**9 + s.nanosec
        return await original(self, left_msg, right_msg)

    async def infer(self, *a, **kw):
        start = time.monotonic()
        out = await run(self, *a, **kw)
        try:
            sink.put(self.go81stamp, out[1], start)
        except Exception as e:
            print("snapshot failed", e, flush=True)
        return out

    p.PerceptionNode.process = process
    p.StereoEngineTRT.infer = infer

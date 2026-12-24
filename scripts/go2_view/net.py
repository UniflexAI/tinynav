from pathlib import Path
from local51 import trt, rt, stream, cuda, ct, check, np


class Unified:
    def __init__(self):
        self.engine = rt.deserialize_cuda_engine(
            Path("/unified/go2-v80.plan").read_bytes()
        )
        self.ctx = self.engine.create_execution_context()
        self.mem = {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(n))
            assert self.engine.get_tensor_dtype(n) == trt.float32
            host = ct.c_void_p()
            ptr = ct.c_void_p()
            check(cuda.cudaHostAlloc(ct.byref(host), int(np.prod(shape)) * 4, 2))
            check(cuda.cudaHostGetDevicePointer(ct.byref(ptr), host, 0))
            arr = np.ctypeslib.as_array(
                ct.cast(host, ct.POINTER(ct.c_float)), shape=shape
            )
            self.mem[n] = (arr, ptr)
            if not self.ctx.set_tensor_address(n, ptr.value):
                raise RuntimeError(n)
        self.calls = 0
        self.done = ct.c_void_p()
        check(
            cuda.cudaEventCreateWithFlags(ct.byref(self.done), 3)
        )  # blocking sync, no timing

    def run(self, frame, hist, pair, scene):
        for key, x in zip(
            ("seg_frame", "hist_encode3", "blend_pair", "scene"),
            (frame, hist, pair, scene),
        ):
            a, p = self.mem[key]
            assert x.flags.c_contiguous and x.nbytes == a.nbytes and x.dtype == a.dtype
            ct.memmove(a.ctypes.data, x.ctypes.data, a.nbytes)
        if self.calls == 1:
            graph = ct.c_void_p()
            self.launch = ct.c_void_p()
            check(cuda.cudaStreamBeginCapture(stream, 1))
            if not self.ctx.execute_async_v3(stream.value):
                raise RuntimeError("TensorRT execution")
            check(cuda.cudaStreamEndCapture(stream, ct.byref(graph)))
            check(
                cuda.cudaGraphInstantiateWithFlags(
                    ct.byref(self.launch), graph, ct.c_ulonglong(0)
                )
            )
            check(cuda.cudaGraphDestroy(graph))
        if self.calls:
            check(cuda.cudaGraphLaunch(self.launch, stream))
        elif not self.ctx.execute_async_v3(stream.value):
            raise RuntimeError("TensorRT execution")
        check(cuda.cudaEventRecord(self.done, stream))
        check(cuda.cudaEventSynchronize(self.done))
        self.calls += 1
        outputs = []
        for n in (
            "seg_boxes",
            "seg_proto",
            "hist_out",
            "blend_weight",
            "read_out",
            "paint_out",
        ):
            a, p = self.mem[n]

            outputs.append(a)
        return outputs

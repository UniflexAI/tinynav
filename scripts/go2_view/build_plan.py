from pathlib import Path
import tensorrt as trt

log = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(log)
network = builder.create_network(0)
parser = trt.OnnxParser(network, log)
if not parser.parse(
    (Path(__file__).resolve().parents[2] / "tinynav/models/go2-v80.onnx").read_bytes()
):
    raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
cfg = builder.create_builder_config()
cfg.set_flag(trt.BuilderFlag.FP16)
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 96 << 20)
cfg.builder_optimization_level = 1
plan = builder.build_serialized_network(network, cfg)
assert plan
Path("go2-v80.plan").write_bytes(bytes(plan))
print(trt.__version__, len(bytes(plan)))

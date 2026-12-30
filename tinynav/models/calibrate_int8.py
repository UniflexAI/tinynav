"""Build TensorRT INT8 calibration caches (SuperPoint, Retinify) or QDQ ONNX (LightGlue).

Usage: python3 calibrate_int8.py <superpoint|retinify|lightglue> <in.onnx> <out> [data_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from cuda import cudart as cu
from onnx import helper, numpy_helper
import tensorrt as trt

DATA_DIR = Path(__file__).resolve().parents[2] / 'tests' / 'data'
IMAGE_FILES = (
    'looper/left.png', 'looper/right.png',
    'realsense/left.png', 'realsense/right.png',
    '000000.png', '000001.png',
    '000000_crop_gray.png', '000001_crop_gray.png',
)
LIGHTGLUE_FP16_HEADS = frozenset({'MatMul_2448', 'MatMul_2450'})
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def checked(result):
    err, *values = result
    if err != cu.cudaError_t.cudaSuccess:
        raise RuntimeError(str(err))
    return values[0] if len(values) == 1 else values


class Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, batches, cache_path):
        super().__init__()
        self.batches = batches
        self.cache_path = cache_path
        self.index = 0
        self.ptrs = {
            k: int(checked(cu.cudaMalloc(max(1, np.ascontiguousarray(v).nbytes))))
            for k, v in batches[0].items()
        }

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.index >= len(self.batches):
            return None
        batch = self.batches[self.index]
        self.index += 1
        for n in names:
            a = np.ascontiguousarray(batch[n])
            checked(cu.cudaMemcpy(self.ptrs[n], a.ctypes.data, a.nbytes, cu.cudaMemcpyKind.cudaMemcpyHostToDevice))
        return [self.ptrs[n] for n in names]

    def read_calibration_cache(self):
        return self.cache_path.read_bytes() if self.cache_path.is_file() else None

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(bytes(cache))

    def close(self):
        for ptr in self.ptrs.values():
            checked(cu.cudaFree(ptr))
        self.ptrs.clear()


def crop_1to1(left, right, out_h, out_w, x0):
    if left.shape[0] < out_h or left.shape[1] < out_w:
        py, px = max(0, out_h - left.shape[0]), max(0, out_w - left.shape[1])
        left = cv2.copyMakeBorder(left, 0, py, 0, px, cv2.BORDER_REFLECT)
        right = cv2.copyMakeBorder(right, 0, py, 0, px, cv2.BORDER_REFLECT)
    y0 = (left.shape[0] - out_h) // 2
    x0 = min(max(0, x0), left.shape[1] - out_w)
    return left[y0:y0 + out_h, x0:x0 + out_w], right[y0:y0 + out_h, x0:x0 + out_w]


def _run_trt_batches(serialized_engine, feeds, out_names):
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    ctx = engine.create_execution_context()
    stream = int(checked(cu.cudaStreamCreate()))
    bufs = {}
    try:
        for i in range(engine.num_io_tensors):
            nm = engine.get_tensor_name(i)
            sh = tuple(int(d) for d in ctx.get_tensor_shape(nm))
            if -1 in sh:
                sh = tuple(int(d) for d in engine.get_tensor_profile_shape(nm, 0)[2])
                if engine.get_tensor_mode(nm) == trt.TensorIOMode.INPUT:
                    ctx.set_input_shape(nm, sh)
            arr = np.zeros(sh, dtype=np.dtype(trt.nptype(engine.get_tensor_dtype(nm))))
            ptr = int(checked(cu.cudaMalloc(max(1, arr.nbytes))))
            bufs[nm] = (arr, ptr)
            ctx.set_tensor_address(nm, ptr)
        outputs = []
        for feed in feeds:
            for k, v in feed.items():
                arr, ptr = bufs[k]
                if arr.shape != v.shape:
                    ctx.set_input_shape(k, v.shape)
                    arr = np.ascontiguousarray(v.astype(arr.dtype))
                else:
                    np.copyto(arr, v.astype(arr.dtype))
                checked(cu.cudaMemcpy(ptr, arr.ctypes.data, arr.nbytes, cu.cudaMemcpyKind.cudaMemcpyHostToDevice))
            ctx.execute_async_v3(stream_handle=stream)
            checked(cu.cudaStreamSynchronize(stream))
            snap = {}
            for nm in out_names:
                arr, ptr = bufs[nm]
                checked(cu.cudaMemcpy(arr.ctypes.data, ptr, arr.nbytes, cu.cudaMemcpyKind.cudaMemcpyDeviceToHost))
                snap[nm] = arr.copy()
            outputs.append(snap)
        return outputs
    finally:
        for _, ptr in bufs.values():
            checked(cu.cudaFree(ptr))
        checked(cu.cudaStreamDestroy(stream))


def build_lightglue_qdq(onnx_path, out_onnx_path, data_dir=DATA_DIR):
    """Insert explicit QDQ around LightGlue's 90 backbone linear MatMuls, keeping -inf masks and final heads in FP16."""
    onnx_path, out_onnx_path = Path(onnx_path), Path(out_onnx_path)
    imgs = [cv2.imread(str(Path(data_dir) / rel), cv2.IMREAD_GRAYSCALE) for rel in IMAGE_FILES]
    if any(im is None for im in imgs):
        raise FileNotFoundError(f'Missing calibration images under {data_dir}')

    sp_onnx = onnx_path.with_name('superpoint_fp16_dynamic.onnx')
    builder = trt.Builder(TRT_LOGGER)
    sp_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    sp_parser = trt.OnnxParser(sp_net, TRT_LOGGER)
    if not sp_parser.parse_from_file(str(sp_onnx)):
        raise RuntimeError([str(sp_parser.get_error(i)) for i in range(sp_parser.num_errors)])
    sp_cfg = builder.create_builder_config()
    sp_cfg.builder_optimization_level = 0
    sp_cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 29)
    sp_cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    prof.set_shape('image', (1, 1, 320, 424), (1, 1, 320, 424), (1, 1, 320, 424))
    prof.set_shape('keypoint_threshold', (1, 1), (1, 1), (1, 1))
    sp_cfg.add_optimization_profile(prof)
    sp_bytes = builder.build_serialized_network(sp_net, sp_cfg)

    thr = np.array([[0.0005]], dtype=np.float32)
    aug_imgs = [v for im in imgs for v in (im, cv2.flip(im, 1))]
    sp_feeds = [{'image': cv2.resize(im, (424, 320))[None, None], 'keypoint_threshold': thr} for im in aug_imgs]
    sp_outs = _run_trt_batches(sp_bytes, sp_feeds, ('kpts', 'descps', 'mask'))
    feats = []
    for im, o in zip(aug_imgs, sp_outs):
        k = o['kpts'].astype(np.float32).copy()
        k[0, :, 0] = (k[0, :, 0] + 0.5) * (im.shape[1] / 424.0) - 0.5
        k[0, :, 1] = (k[0, :, 1] + 0.5) * (im.shape[0] / 320.0) - 0.5
        feats.append((k, o['descps'].astype(np.float32), o['mask'][:, :, None].astype(bool),
                      np.array([[im.shape[1], im.shape[0]]], dtype=np.int32)))

    model = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    act_names = sorted({
        n.input[0] for n in model.graph.node
        if n.op_type == 'MatMul' and n.name not in LIGHTGLUE_FP16_HEADS
        and n.input[1] in inits and n.input[0] not in inits
        and inits[n.input[1]].ndim == 2 and min(inits[n.input[1]].shape) >= 256
    })

    lg_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    lg_parser = trt.OnnxParser(lg_net, TRT_LOGGER)
    if not lg_parser.parse_from_file(str(onnx_path)):
        raise RuntimeError([str(lg_parser.get_error(i)) for i in range(lg_parser.num_errors)])
    marked = {lg_net.get_output(i).name for i in range(lg_net.num_outputs)}
    for li in range(lg_net.num_layers):
        lyr = lg_net.get_layer(li)
        for oi in range(lyr.num_outputs):
            t = lyr.get_output(oi)
            if t is not None and t.name in act_names and t.name not in marked:
                lg_net.mark_output(t)
                marked.add(t.name)
    lg_cfg = builder.create_builder_config()
    lg_cfg.builder_optimization_level = 0
    lg_cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    lg_cfg.set_flag(trt.BuilderFlag.FP16)
    lg_bytes = builder.build_serialized_network(lg_net, lg_cfg)

    m_thr = np.array([[0.1]], dtype=np.float32)
    pair_idxs = [(i, i + 1) for i in range(0, len(feats), 2)] + [(i, i + 2) for i in range(0, len(feats) - 2, 2)]
    lg_feeds = [{
        'kpts0': feats[a][0], 'kpts1': feats[b][0], 'desc0': feats[a][1], 'desc1': feats[b][1],
        'mask0': feats[a][2], 'mask1': feats[b][2], 'img_shape0': feats[a][3], 'img_shape1': feats[b][3],
        'threshold': m_thr,
    } for a, b in pair_idxs]
    act_p = {an: [] for an in act_names}
    for snap in _run_trt_batches(lg_bytes, lg_feeds, act_names):
        for an in act_names:
            finite = np.abs(snap[an].astype(np.float32))
            finite = finite[np.isfinite(finite)]
            if finite.size:
                act_p[an].append(float(np.percentile(finite, 99.995)))

    new_nodes, inserted_act_dq, q_idx = [], {}, 0
    for n in model.graph.node:
        if (n.op_type == 'MatMul' and n.name not in LIGHTGLUE_FP16_HEADS
                and n.input[1] in inits and n.input[0] not in inits
                and inits[n.input[1]].ndim == 2 and min(inits[n.input[1]].shape) >= 256):
            an, wn = n.input[0], n.input[1]
            w = inits[wn].astype(np.float32)
            safe_an, safe_wn = an.replace(':', '_'), wn.replace(':', '_')
            if an not in inserted_act_dq:
                a_scale = np.float32(max(max(act_p[an]), 1e-5) / 127.0)
                asz, azp, qo, dqo = f'qdq_{safe_an}_s', f'qdq_{safe_an}_zp', f'qdq_{safe_an}_i8', f'qdq_{safe_an}_dq'
                model.graph.initializer.extend([
                    numpy_helper.from_array(np.array(a_scale, dtype=np.float32), asz),
                    numpy_helper.from_array(np.array(0, dtype=np.int8), azp),
                ])
                new_nodes.append(helper.make_node('QuantizeLinear', [an, asz, azp], [qo], name=f'Q_{safe_an}'))
                new_nodes.append(helper.make_node('DequantizeLinear', [qo, asz, azp], [dqo], name=f'DQ_{safe_an}'))
                inserted_act_dq[an] = dqo
            w_scale = (np.maximum(np.max(np.abs(w), axis=0), 1e-6) / 127.0).astype(np.float32)
            w_int8 = np.clip(np.round(w / w_scale[None, :]), -127, 127).astype(np.int8)
            wq, ws, wzp, wdq = f'qw_{safe_wn}_{q_idx}', f'qws_{safe_wn}_{q_idx}', f'qwz_{safe_wn}_{q_idx}', f'qwd_{q_idx}'
            model.graph.initializer.extend([
                numpy_helper.from_array(w_int8, wq),
                numpy_helper.from_array(w_scale, ws),
                numpy_helper.from_array(np.zeros(w.shape[1], dtype=np.int8), wzp),
            ])
            new_nodes.append(helper.make_node('DequantizeLinear', [wq, ws, wzp], [wdq], name=f'DQW_{q_idx}', axis=1))
            new_nodes.append(helper.make_node('MatMul', [inserted_act_dq[an], wdq], list(n.output), name=n.name))
            q_idx += 1
            continue
        new_nodes.append(n)

    used = {inp for nd in new_nodes for inp in nd.input}
    kept = [i for i in model.graph.initializer if i.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    onnx.checker.check_model(model)
    tmp = out_onnx_path.with_suffix('.onnx.tmp')
    onnx.save(model, str(tmp))
    tmp.replace(out_onnx_path)


def build_calibration_cache(kind, onnx_path, cache_path, data_dir=DATA_DIR):
    if kind == 'lightglue':
        build_lightglue_qdq(onnx_path, cache_path, data_dir)
        return
    imgs = [cv2.imread(str(Path(data_dir) / rel), cv2.IMREAD_GRAYSCALE) for rel in IMAGE_FILES]
    if any(im is None for im in imgs):
        raise FileNotFoundError(f'Missing calibration images under {data_dir}')

    if kind == 'superpoint':
        thr = np.array([[0.0005]], dtype=np.float32)
        batches = [
            {
                'image': cv2.resize(
                    np.clip((im.astype(np.float32) / 255.0) ** g * 255.0, 0, 255).astype(np.uint8),
                    (424, 320),
                )[None, None],
                'keypoint_threshold': thr,
            }
            for im in imgs for g in (0.8, 1.0, 1.2)
        ]
        shapes = {
            'image': ((1, 1, 240, 272), (1, 1, 320, 424), (1, 1, 320, 424)),
            'keypoint_threshold': ((1, 1), (1, 1), (1, 1)),
        }
    elif kind == 'retinify':
        batches = []
        for left, right in zip(imgs[0::2], imgs[1::2]):
            samples = [(cv2.resize(left, (544, 640)), cv2.resize(right, (544, 640)))]
            for x0 in {0, max(0, left.shape[1] - 544)}:
                samples.append(crop_1to1(left, right, 640, 544, x0))
            for l_patch, r_patch in samples:
                for gain in (0.9, 1.1):
                    batches.append({
                        'left': np.clip(l_patch.astype(np.float32) * gain, 0.0, 255.0)[None, :, :, None],
                        'right': np.clip(r_patch.astype(np.float32) * gain, 0.0, 255.0)[None, :, :, None],
                    })
        shapes = {
            'left': ((1, 480, 544, 1), (1, 640, 544, 1), (1, 640, 848, 1)),
            'right': ((1, 480, 544, 1), (1, 640, 544, 1), (1, 640, 848, 1)),
        }
    else:
        raise ValueError(f'Unknown model: {kind}')

    onnx_path, cache_path = Path(onnx_path), Path(cache_path)
    cache_path.unlink(missing_ok=True)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])

    config = builder.create_builder_config()
    config.builder_optimization_level = 0
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    profile = builder.create_optimization_profile()
    for name, (mn, opt, mx) in shapes.items():
        profile.set_shape(name, mn, opt, mx)
    config.add_optimization_profile(profile)
    config.set_calibration_profile(profile)

    tmp = cache_path.with_suffix('.calib.tmp')
    calibrator = Calibrator(batches, tmp)
    try:
        config.int8_calibrator = calibrator
        if builder.build_serialized_network(network, config) is None or not tmp.is_file():
            raise RuntimeError(f'Calibration failed for {onnx_path}')
        tmp.replace(cache_path)
    finally:
        calibrator.close()


if __name__ == '__main__':
    kind, src, dst, *rest = sys.argv[1:]
    build_calibration_cache(kind, src, dst, Path(rest[0]) if rest else DATA_DIR)
    print(f'{dst}: {Path(dst).stat().st_size} bytes')

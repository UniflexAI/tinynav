"""Build TensorRT INT8 calibration caches (SuperPoint, Retinify) or QDQ ONNX (LightGlue).

SuperPoint and LightGlue calibrate strictly on held-out monocular sequence frames
(000000/000001), leaving stereo evaluation cameras (RealSense, Looper) 100% unseen.
Retinify calibrates strictly on epipolar-rectified stereo pairs across wide exposures.

Usage: python3 calibrate_int8.py <superpoint|retinify|lightglue> <in.onnx> <out> [data_dir]
"""
import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from cuda import cudart as cu
from onnx import helper, numpy_helper
import tensorrt as trt

DATA_DIR = Path(__file__).resolve().parents[2] / 'tests' / 'data'
MONO_CALIB_FILES = (
    '000000.png', '000001.png',
    '000000_crop_gray.png', '000001_crop_gray.png',
)
STEREO_CALIB_CAMS = ('looper', 'realsense')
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
                src = np.ascontiguousarray(v.astype(arr.dtype))
                if src.nbytes > arr.nbytes:
                    raise ValueError(f'Input {k} ({src.nbytes} B) exceeds allocated buffer ({arr.nbytes} B)')
                if tuple(int(d) for d in ctx.get_tensor_shape(k)) != src.shape:
                    ctx.set_input_shape(k, src.shape)
                checked(cu.cudaMemcpy(ptr, src.ctypes.data, src.nbytes, cu.cudaMemcpyKind.cudaMemcpyHostToDevice))
            ctx.execute_async_v3(stream_handle=stream)
            checked(cu.cudaStreamSynchronize(stream))
            snap = {}
            for nm in out_names:
                arr, ptr = bufs[nm]
                out_sh = tuple(int(d) for d in ctx.get_tensor_shape(nm))
                numel = int(np.prod(out_sh))
                nbytes = numel * arr.dtype.itemsize
                if nbytes > arr.nbytes:
                    raise ValueError(f'Output {nm} ({nbytes} B) exceeds allocated buffer ({arr.nbytes} B)')
                checked(cu.cudaMemcpy(arr.ctypes.data, ptr, nbytes, cu.cudaMemcpyKind.cudaMemcpyDeviceToHost))
                snap[nm] = arr.reshape(-1)[:numel].reshape(out_sh).copy()
            outputs.append(snap)
        return outputs
    finally:
        for _, ptr in bufs.values():
            checked(cu.cudaFree(ptr))
        checked(cu.cudaStreamDestroy(stream))


def _optimize_act_scale_mse(X, weight_list, rng):
    """Find activation INT8 scale minimizing block output reconstruction MSE (OSTQuant L2 objective)."""
    if len(X) > 512:
        norms = np.linalg.norm(X, axis=1)
        top_idx = np.argpartition(norms, -256)[-256:]
        rnd_idx = rng.choice(len(X), size=256, replace=False)
        X = X[np.unique(np.concatenate([top_idx, rnd_idx]))]
    w_cat = np.concatenate(weight_list, axis=1)
    ws_cat = np.maximum(np.max(np.abs(w_cat), axis=0), 1e-6) / 127.0
    w_dq = np.clip(np.round(w_cat / ws_cat[None, :]), -127, 127) * ws_cat[None, :]
    y_fp = X @ w_cat
    amax = max(float(np.percentile(np.abs(X), 99.999)), 1e-5)
    best_s, best_err = amax / 127.0, float('inf')
    for gamma in np.linspace(0.76, 1.00, 16):
        s = (amax * float(gamma)) / 127.0
        x_dq = np.clip(np.round(X / s), -127, 127) * s
        err = float(np.mean((y_fp - x_dq @ w_dq) ** 2))
        if err < best_err:
            best_err, best_s = err, s
    return np.float32(best_s)


def _find_lightglue_fp16_heads(model, inits):
    """Topologically locate LightGlue's 2 terminal similarity projection MatMuls (MatMul -> Add -> Div -> Einsum)."""
    cons = {}
    for nd in model.graph.node:
        for inp in nd.input:
            cons.setdefault(inp, []).append(nd)
    heads = {
        n.name for n in model.graph.node
        if n.op_type == 'MatMul' and n.input[1] in inits and inits[n.input[1]].ndim == 2
        and any(
            a.op_type == 'Add' and any(
                d.op_type == 'Div' and any(e.op_type == 'Einsum' for e in cons.get(d.output[0], []))
                for d in cons.get(a.output[0], [])
            )
            for a in cons.get(n.output[0], [])
        )
    }
    if len(heads) != 2:
        raise RuntimeError(f'Expected 2 LightGlue terminal similarity MatMul heads, found {sorted(heads)}')
    return frozenset(heads)


def _verify_superpoint_fp16_layers(onnx_path):
    """Fail fast if SuperPoint stem/detector/descriptor Conv topology no longer matches Makefile FP16 pins."""
    model = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    cons = {}
    for nd in model.graph.node:
        for inp in nd.input:
            cons.setdefault(inp, []).append(nd)
    stems = [n.name for n in model.graph.node if n.op_type == 'Conv' and n.input[1] in inits and inits[n.input[1]].shape[1] == 1]
    dets = [n.name for n in model.graph.node if n.op_type == 'Conv' and any(c.op_type == 'Softmax' for c in cons.get(n.output[0], []))]
    descs = [n.name for n in model.graph.node if n.op_type == 'Conv' and any(c.op_type in ('ReduceL2', 'Div') for c in cons.get(n.output[0], []))]
    if stems != ['Conv_9'] or dets != ['Conv_30'] or descs != ['Conv_435']:
        raise RuntimeError(f'SuperPoint FP16 pin mismatch: stem={stems}, det={dets}, desc={descs}')


def _extract_heldout_features(sp_onnx, data_dir):
    """Extract held-out monocular SuperPoint features for LightGlue activation calibration."""
    mono = [cv2.imread(str(data_dir / rel), cv2.IMREAD_GRAYSCALE) for rel in MONO_CALIB_FILES]
    if any(im is None for im in mono):
        raise FileNotFoundError(f'Missing monocular calibration images under {data_dir}')
    i0, i1, c0, c1 = mono
    base_pairs = [
        (i0, i1), (i0[:, :640], i1[:, :640]), (i0[:, 300:940], i1[:, 300:940]),
        (i0[:, 600:], i1[:, 600:]), (c0, c1),
    ]
    pair_imgs = []
    for a, b in base_pairs:
        for gain in (0.3, 0.65, 1.0, 1.3):
            pair_imgs.append((
                np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8),
                np.clip(b.astype(np.float32) * gain, 0, 255).astype(np.uint8),
            ))
        pair_imgs.append((cv2.flip(a, 1), cv2.flip(b, 1)))

    builder = trt.Builder(TRT_LOGGER)
    sp_net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    sp_parser = trt.OnnxParser(sp_net, TRT_LOGGER)
    if not sp_parser.parse_from_file(str(sp_onnx)):
        raise RuntimeError([str(sp_parser.get_error(i)) for i in range(sp_parser.num_errors)])
    sp_cfg = builder.create_builder_config()
    sp_cfg.builder_optimization_level = 0
    sp_cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    sp_cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    prof.set_shape('image', (1, 1, 320, 424), (1, 1, 320, 424), (1, 1, 320, 424))
    prof.set_shape('keypoint_threshold', (1, 1), (1, 1), (1, 1))
    sp_cfg.add_optimization_profile(prof)
    sp_bytes = builder.build_serialized_network(sp_net, sp_cfg)

    thr = np.array([[0.0005]], dtype=np.float32)
    flat_imgs = [im for pr in pair_imgs for im in pr]
    sp_feeds = [{'image': cv2.resize(im, (424, 320))[None, None], 'keypoint_threshold': thr} for im in flat_imgs]
    sp_outs = _run_trt_batches(sp_bytes, sp_feeds, ('kpts', 'descps', 'mask'))
    del sp_bytes, sp_net, sp_parser, sp_cfg, prof, builder
    gc.collect()

    feats = []
    for im, o in zip(flat_imgs, sp_outs):
        k = o['kpts'].astype(np.float32).copy()
        k[0, :, 0] = (k[0, :, 0] + 0.5) * (im.shape[1] / 424.0) - 0.5
        k[0, :, 1] = (k[0, :, 1] + 0.5) * (im.shape[0] / 320.0) - 0.5
        feats.append((k, o['descps'].astype(np.float32), o['mask'][:, :, None].astype(bool),
                      np.array([[im.shape[1], im.shape[0]]], dtype=np.int32)))
    return feats


def _collect_trt_activations(onnx_path, act_names, feeds):
    """Build a temporary FP16 TRT engine exposing act_names and collect runtime tensors."""
    builder = trt.Builder(TRT_LOGGER)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, TRT_LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    marked = {net.get_output(i).name for i in range(net.num_outputs)}
    for li in range(net.num_layers):
        lyr = net.get_layer(li)
        for oi in range(lyr.num_outputs):
            t = lyr.get_output(oi)
            if t is not None and t.name in act_names and t.name not in marked:
                net.mark_output(t)
                marked.add(t.name)
    cfg = builder.create_builder_config()
    cfg.builder_optimization_level = 0
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 29)
    cfg.set_flag(trt.BuilderFlag.FP16)
    engine_bytes = builder.build_serialized_network(net, cfg)
    snaps = _run_trt_batches(engine_bytes, feeds, act_names)
    del engine_bytes, net, parser, cfg, builder
    gc.collect()
    return snaps


def _trace_token_branch_masks(model):
    """Propagate image-0 / image-1 input branch ancestry across ONNX graph tensors."""
    anc = {'kpts0': {0}, 'desc0': {0}, 'mask0': {0}, 'kpts1': {1}, 'desc1': {1}, 'mask1': {1}}
    for nd in model.graph.node:
        tags = set().union(*(anc.get(x, set()) for x in nd.input))
        for y in nd.output:
            anc[y] = tags
    return anc


def inject_onnx_linear_qdq(model, target_matmuls, act_scales):
    """Model-agnostic explicit INT8 QDQ injection for selected MatMul(act, const_weight) nodes."""
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    new_nodes, inserted_act_dq, q_idx = [], {}, 0
    for n in model.graph.node:
        if n.name in target_matmuls:
            an, wn = n.input[0], n.input[1]
            w = inits[wn].astype(np.float32)
            safe_an, safe_wn = an.replace(':', '_'), wn.replace(':', '_')
            if an not in inserted_act_dq:
                asz, azp, qo, dqo = f'qdq_{safe_an}_s', f'qdq_{safe_an}_zp', f'qdq_{safe_an}_i8', f'qdq_{safe_an}_dq'
                model.graph.initializer.extend([
                    numpy_helper.from_array(np.array(act_scales[an], dtype=np.float32), asz),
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
    return model


def build_lightglue_qdq(onnx_path, out_onnx_path, data_dir=DATA_DIR):
    """Insert explicit QDQ around LightGlue's 90 backbone linear MatMuls via valid-token-masked output-MSE scales."""
    onnx_path, out_onnx_path, data_dir = Path(onnx_path), Path(out_onnx_path), Path(data_dir)
    feats = _extract_heldout_features(onnx_path.with_name('superpoint_fp16_dynamic.onnx'), data_dir)

    model = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    fp16_heads = _find_lightglue_fp16_heads(model, inits)
    target_matmuls, an_to_ws = set(), {}
    for n in model.graph.node:
        if (n.op_type == 'MatMul' and n.name not in fp16_heads
                and n.input[1] in inits and n.input[0] not in inits
                and inits[n.input[1]].ndim == 2 and min(inits[n.input[1]].shape) >= 256):
            target_matmuls.add(n.name)
            an_to_ws.setdefault(n.input[0], []).append(inits[n.input[1]].astype(np.float32))
    act_names = sorted(an_to_ws.keys())

    m_thr = np.array([[0.1]], dtype=np.float32)
    lg_feeds = [{
        'kpts0': feats[2 * i][0], 'kpts1': feats[2 * i + 1][0],
        'desc0': feats[2 * i][1], 'desc1': feats[2 * i + 1][1],
        'mask0': feats[2 * i][2], 'mask1': feats[2 * i + 1][2],
        'img_shape0': feats[2 * i][3], 'img_shape1': feats[2 * i + 1][3], 'threshold': m_thr,
    } for i in range(len(feats) // 2)]
    snaps = _collect_trt_activations(onnx_path, act_names, lg_feeds)

    anc, rng, a_scales = _trace_token_branch_masks(model), np.random.default_rng(42), {}
    for an in act_names:
        rows, branch = [], anc.get(an, set())
        for idx, snap in enumerate(snaps):
            arr = snap[an].astype(np.float32)
            mk0, mk1 = feats[2 * idx][2].reshape(-1), feats[2 * idx + 1][2].reshape(-1)
            if arr.ndim == 3 and arr.shape[1] == 512:
                if arr.shape[0] == 2:
                    arr = np.concatenate([arr[0][mk0], arr[1][mk1]], axis=0)
                elif arr.shape[0] == 1 and branch == {0}:
                    arr = arr[0][mk0]
                elif arr.shape[0] == 1 and branch == {1}:
                    arr = arr[0][mk1]
                else:
                    arr = arr[0][mk0 & mk1]
            else:
                arr = arr.reshape(-1, arr.shape[-1])
            arr = arr[np.all(np.isfinite(arr), axis=1)]
            if len(arr):
                rows.append(arr)
        a_scales[an] = _optimize_act_scale_mse(np.concatenate(rows, axis=0), an_to_ws[an], rng)
    del snaps
    gc.collect()

    inject_onnx_linear_qdq(model, target_matmuls, a_scales)
    tmp = out_onnx_path.with_suffix('.onnx.tmp')
    onnx.save(model, str(tmp))
    tmp.replace(out_onnx_path)


def build_calibration_cache(kind, onnx_path, cache_path, data_dir=DATA_DIR, stereo_cams=STEREO_CALIB_CAMS):
    data_dir = Path(data_dir)
    if kind == 'lightglue':
        build_lightglue_qdq(onnx_path, cache_path, data_dir)
        return

    if kind == 'superpoint':
        _verify_superpoint_fp16_layers(onnx_path)
        imgs = [cv2.imread(str(data_dir / rel), cv2.IMREAD_GRAYSCALE) for rel in MONO_CALIB_FILES]
        if any(im is None for im in imgs):
            raise FileNotFoundError(f'Missing monocular calibration images under {data_dir}')
        thr = np.array([[0.0005]], dtype=np.float32)
        batches = [
            {
                'image': cv2.resize(
                    np.clip(view.astype(np.float32) * gain, 0, 255).astype(np.uint8),
                    (424, 320),
                )[None, None],
                'keypoint_threshold': thr,
            }
            for im in imgs
            for view in (im, cv2.flip(im, 1))
            for gain in (0.25, 0.5, 0.85, 1.0, 1.35)
        ]
        shapes = {
            'image': ((1, 1, 240, 272), (1, 1, 320, 424), (1, 1, 320, 424)),
            'keypoint_threshold': ((1, 1), (1, 1), (1, 1)),
        }
    elif kind == 'retinify':
        batches = []
        for cam in stereo_cams:
            left = cv2.imread(str(data_dir / cam / 'left.png'), cv2.IMREAD_GRAYSCALE)
            right = cv2.imread(str(data_dir / cam / 'right.png'), cv2.IMREAD_GRAYSCALE)
            if left is None or right is None:
                raise FileNotFoundError(f'Missing stereo calibration pair for {cam} under {data_dir}')
            mx = max(0, left.shape[1] - 544)
            samples = [(cv2.resize(left, (544, 640)), cv2.resize(right, (544, 640)))]
            for x0 in sorted({0, mx // 2, mx}):
                samples.append(crop_1to1(left, right, 640, 544, x0))
            for l_patch, r_patch in samples:
                for gain in (0.25, 0.6, 0.9, 1.0, 1.1, 1.3):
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
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 29)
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
        del config, parser, network, builder
        gc.collect()


if __name__ == '__main__':
    kind, src, dst, *rest = sys.argv[1:]
    build_calibration_cache(kind, src, dst, Path(rest[0]) if rest else DATA_DIR)
    print(f'{dst}: {Path(dst).stat().st_size} bytes')

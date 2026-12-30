import argparse
import asyncio
import os
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from cuda import cudart as cu
from scipy.spatial import cKDTree
import tensorrt as trt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tinynav.core.models_trt import LightGlueTRT, RetinifyTRT, SuperPointTRT  # noqa: E402
from tinynav.models.calibrate_int8 import build_calibration_cache, checked  # noqa: E402

MODELS = ROOT / 'tinynav' / 'models'
DATA = ROOT / 'tests' / 'data'
ARCH = platform.machine()


def _load_calib(path):
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    K = np.array([[float(v) for v in lines[i].split()] for i in range(1, 4)], dtype=np.float32)
    return K, float(lines[-1].split(':', 1)[1].strip())


def _backproject_matches(kpts_prev, kpts_curr, depth, K):
    u, v = kpts_curr[:, 0].astype(np.int32), kpts_curr[:, 1].astype(np.int32)
    ok = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    u, v, kp0, kp1 = u[ok], v[ok], kpts_prev[ok], kpts_curr[ok]
    z = depth[v, u]
    okz = (z > 0.1) & (z < 10.0)
    z, kp0, kp1 = z[okz], kp0[okz], kp1[okz]
    pts3d = np.stack([(kp1[:, 0] - K[0, 2]) * z / K[0, 0], (kp1[:, 1] - K[1, 2]) * z / K[1, 1], z], axis=1)
    return pts3d.astype(np.float32), kp0.astype(np.float32)


def _solve_stereo_pnp(f0, f1, match_idx, depth, K):
    valid = np.where(match_idx != -1)[0].astype(np.int32)
    pts3d, pts2d = _backproject_matches(f1['kpts'][0][match_idx[valid]], f0['kpts'][0][valid], depth, K)
    cv2.setRNGSeed(42)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(pts3d, pts2d, K, None)
    assert ok and inliers is not None
    return len(inliers), cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def test_superpoint_calibration_cache(tmp_path=None):
    cache = (Path(tmp_path) if tmp_path is not None else Path('/tmp')) / 'sp_test.calib'
    build_calibration_cache('superpoint', MODELS / 'superpoint_fp16_dynamic.onnx', cache, DATA)
    assert cache.is_file() and 'EntropyCalibration2' in cache.read_text(errors='replace').splitlines()[0]
    cache.unlink(missing_ok=True)


def test_lightglue_qdq_export(tmp_path=None):
    out = (Path(tmp_path) if tmp_path is not None else Path('/tmp')) / 'lg_test_qdq.onnx'
    build_calibration_cache('lightglue', MODELS / 'lightglue_fp16.onnx', out, DATA)
    model = onnx.load(str(out))
    onnx.checker.check_model(model)
    assert sum(1 for n in model.graph.node if n.op_type == 'QuantizeLinear') > 0
    out.unlink(missing_ok=True)


def test_int8_stereo_pipeline():
    sp = SuperPointTRT(os.environ.get('TINYNAV_SUPERPOINT_PLAN', str(MODELS / f'superpoint_fp16_dynamic_{ARCH}.plan')))
    lg = LightGlueTRT(os.environ.get('TINYNAV_LIGHTGLUE_PLAN', str(MODELS / f'lightglue_fp16_{ARCH}.plan')))
    ret = RetinifyTRT(os.environ.get('TINYNAV_RETINIFY_PLAN', str(MODELS / f'retinify_0_1_5_dynamic_{ARCH}.plan')))

    for cam in ('looper', 'realsense'):
        left = cv2.imread(str(DATA / cam / 'left.png'), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(DATA / cam / 'right.png'), cv2.IMREAD_GRAYSCALE)
        K, baseline = _load_calib(DATA / cam / 'calib.txt')
        sp.infer.cache_clear()
        lg.infer.cache_clear()
        f0, f1 = asyncio.run(sp.infer(left)), asyncio.run(sp.infer(right))
        assert sp.infer.cache_info().hits == 0
        assert int(np.sum(f0['mask'])) >= 100 and int(np.sum(f1['mask'])) >= 100

        shape = np.array([left.shape[1], left.shape[0]], dtype=np.int64)
        m = asyncio.run(lg.infer(f0['kpts'], f1['kpts'], f0['descps'], f1['descps'], f0['mask'], f1['mask'], shape, shape))
        assert lg.infer.cache_info().hits == 0 and int(np.sum(m['match_indices'][0] != -1)) >= 50

        disp, depth = asyncio.run(ret.infer(left, right, np.array([[baseline]], np.float32), np.array([[K[0, 0]]], np.float32)))
        assert disp.shape == left.shape and np.isfinite(disp).all()
        assert int(np.sum((depth > 0.1) & (depth < 20.0))) > left.size // 4
        inliers, _, _ = _solve_stereo_pnp(f0, f1, m['match_indices'][0], depth, K)
        assert inliers >= 50


def _ensure_fp16_refs(ref_dir: Path):
    ref_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        'sp': Path(os.environ.get('TINYNAV_SUPERPOINT_FP16_PLAN', str(ref_dir / f'sp_fp16_{ARCH}.plan'))),
        'lg': Path(os.environ.get('TINYNAV_LIGHTGLUE_FP16_PLAN', str(ref_dir / f'lg_fp16_{ARCH}.plan'))),
        'ret': Path(os.environ.get('TINYNAV_RETINIFY_FP16_PLAN', str(ref_dir / f'ret_fp16_{ARCH}.plan'))),
    }
    if not all(p.is_file() for p in paths.values()):
        subprocess.run([
            'make', '-C', str(MODELS), 'PRECISION=fp16', f'PYTHON={sys.executable}',
            f'SUPERPOINT_ENGINE={paths["sp"]}',
            f'LIGHTGLUE_ENGINE={paths["lg"]}',
            f'RETINIFY_ENGINE={paths["ret"]}',
            'superpoint', 'lightglue', 'retinify',
        ], check=True)
    return paths


def _time_cuda(model_trt, prep_fn, warmup=40, iters=200):
    if hasattr(model_trt.infer, 'cache_clear'):
        model_trt.infer.cache_clear()
    out = prep_fn()
    if hasattr(model_trt.infer, 'cache_info'):
        assert model_trt.infer.cache_info().hits == 0

    def _step():
        if model_trt.graph_exec is not None:
            checked(cu.cudaGraphLaunch(model_trt.graph_exec, model_trt.stream))
        else:
            model_trt.context.execute_async_v3(stream_handle=model_trt.stream)

    for _ in range(warmup):
        _step()
    checked(cu.cudaStreamSynchronize(model_trt.stream))
    ev0, ev1 = checked(cu.cudaEventCreate()), checked(cu.cudaEventCreate())
    times = []
    try:
        for _ in range(iters):
            checked(cu.cudaEventRecord(ev0, model_trt.stream))
            _step()
            checked(cu.cudaEventRecord(ev1, model_trt.stream))
            checked(cu.cudaEventSynchronize(ev1))
            times.append(float(checked(cu.cudaEventElapsedTime(ev0, ev1))))
    finally:
        checked(cu.cudaEventDestroy(ev0))
        checked(cu.cudaEventDestroy(ev1))
    return out, float(np.median(times)), float(np.percentile(times, 95))


def run_benchmark(iters=200):
    refs = _ensure_fp16_refs(Path(f'/tmp/tinynav_fp16_ref_{ARCH}'))
    sp_p = Path(os.environ.get('TINYNAV_SUPERPOINT_PLAN', str(MODELS / f'superpoint_fp16_dynamic_{ARCH}.plan')))
    lg_p = Path(os.environ.get('TINYNAV_LIGHTGLUE_PLAN', str(MODELS / f'lightglue_fp16_{ARCH}.plan')))
    ret_p = Path(os.environ.get('TINYNAV_RETINIFY_PLAN', str(MODELS / f'retinify_0_1_5_dynamic_{ARCH}.plan')))

    sp0, sp1 = SuperPointTRT(str(refs['sp'])), SuperPointTRT(str(sp_p))
    lg0, lg1 = LightGlueTRT(str(refs['lg'])), LightGlueTRT(str(lg_p))
    ret0, ret1 = RetinifyTRT(str(refs['ret'])), RetinifyTRT(str(ret_p))

    prop = checked(cu.cudaGetDeviceProperties(0))
    dev_name = prop.name.decode(errors='replace').strip('\x00')
    print(f'\n### INT8 vs FP16 Benchmark ({dev_name} · `{ARCH}` · TensorRT {trt.__version__} · uncached CUDA events, N={iters})\n')
    print('| Model | Scene | FP16 p50 / p95 (ms) | INT8 p50 / p95 (ms) | Speedup | Plan (MB) |')
    print('|---|---|---:|---:|---:|---:|')

    acc_lines = []
    for cam in ('realsense', 'looper'):
        left = cv2.imread(str(DATA / cam / 'left.png'), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(DATA / cam / 'right.png'), cv2.IMREAD_GRAYSCALE)
        K, baseline = _load_calib(DATA / cam / 'calib.txt')
        sh = np.array([left.shape[1], left.shape[0]], dtype=np.int64)
        bf, ff = np.array([[baseline]], np.float32), np.array([[K[0, 0]]], np.float32)

        f0_ref, sp0_50, sp0_95 = _time_cuda(sp0, lambda: asyncio.run(sp0.infer(left)), iters=iters)
        f0_i8, sp1_50, sp1_95 = _time_cuda(sp1, lambda: asyncio.run(sp1.infer(left)), iters=iters)
        sp0.infer.cache_clear()
        sp1.infer.cache_clear()
        f1_ref, f1_i8 = asyncio.run(sp0.infer(right)), asyncio.run(sp1.infer(right))

        m_ref, lg0_50, lg0_95 = _time_cuda(
            lg0, lambda: asyncio.run(lg0.infer(f0_ref['kpts'], f1_ref['kpts'], f0_ref['descps'], f1_ref['descps'], f0_ref['mask'], f1_ref['mask'], sh, sh)), iters=iters)
        lg1.infer.cache_clear()
        _, lg1_50, lg1_95 = _time_cuda(
            lg1, lambda: asyncio.run(lg1.infer(f0_ref['kpts'], f1_ref['kpts'], f0_ref['descps'], f1_ref['descps'], f0_ref['mask'], f1_ref['mask'], sh, sh)), iters=iters)
        lg1.infer.cache_clear()
        m_e2e = asyncio.run(lg1.infer(f0_i8['kpts'], f1_i8['kpts'], f0_i8['descps'], f1_i8['descps'], f0_i8['mask'], f1_i8['mask'], sh, sh))

        (d_ref, dep_ref), r0_50, r0_95 = _time_cuda(ret0, lambda: asyncio.run(ret0.infer(left, right, bf, ff)), iters=iters)
        (d_i8, dep_i8), r1_50, r1_95 = _time_cuda(ret1, lambda: asyncio.run(ret1.infer(left, right, bf, ff)), iters=iters)

        for label, a50, a95, b50, b95, p0, p1 in (
            ('SuperPoint', sp0_50, sp0_95, sp1_50, sp1_95, refs['sp'], sp_p),
            ('LightGlue', lg0_50, lg0_95, lg1_50, lg1_95, refs['lg'], lg_p),
            ('Retinify', r0_50, r0_95, r1_50, r1_95, refs['ret'], ret_p),
        ):
            print(f'| {label} | `{cam}` ({left.shape[0]}x{left.shape[1]}) | {a50:.2f} / {a95:.2f} | {b50:.2f} / {b95:.2f} | {a50 / b50:.2f}x | {p0.stat().st_size / 1e6:.2f} -> {p1.stat().st_size / 1e6:.2f} |')

        mk0, mk1 = f0_ref['mask'].reshape(-1).astype(bool), f0_i8['mask'].reshape(-1).astype(bool)
        k0, d0 = f0_ref['kpts'][0][mk0], f0_ref['descps'][0][mk0].astype(np.float32)
        k1, d1 = f0_i8['kpts'][0][mk1], f0_i8['descps'][0][mk1].astype(np.float32)
        dists, nn = cKDTree(k1).query(k0, k=1)
        near = dists <= 1.5
        n0 = d0[near] / np.maximum(np.linalg.norm(d0[near], axis=1, keepdims=True), 1e-8)
        n1 = d1[nn[near]] / np.maximum(np.linalg.norm(d1[nn[near]], axis=1, keepdims=True), 1e-8)
        cos = float(np.mean(np.sum(n0 * n1, axis=1)))
        rep = float(np.mean(dists <= 2.0)) * 100.0

        lg1.infer.cache_clear()
        m_same = asyncio.run(lg1.infer(f0_ref['kpts'], f1_ref['kpts'], f0_ref['descps'], f1_ref['descps'], f0_ref['mask'], f1_ref['mask'], sh, sh))
        i_ref, i_same = m_ref['match_indices'][0], m_same['match_indices'][0]
        v_ref = i_ref != -1
        agree = float(np.mean(i_ref[v_ref] == i_same[v_ref])) * 100.0

        valid_d = (d_ref > 0.5) & np.isfinite(d_ref) & np.isfinite(d_i8)
        diff_d = np.abs(d_ref[valid_d] - d_i8[valid_d])
        inl0, R0, t0 = _solve_stereo_pnp(f0_ref, f1_ref, i_ref, dep_ref, K)
        inl1, R1, t1 = _solve_stereo_pnp(f0_i8, f1_i8, m_e2e['match_indices'][0], dep_i8, K)
        dt_mm = float(np.linalg.norm(t0 - t1) * 1000.0)
        dr_deg = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1.0) / 2.0, -1.0, 1.0))))
        acc_lines.append(
            f'- **`{cam}` ({left.shape[0]}x{left.shape[1]})**: SuperPoint cosine `{cos:.4f}` (`<=2px` `{rep:.1f}%`) · '
            f'LightGlue match agreement `{agree:.1f}%` · Retinify MAE `{float(np.mean(diff_d)):.2f} px` (`>3px` `{float(np.mean(diff_d > 3.0)) * 100:.2f}%`) · '
            f'End-to-end INT8 stereo PnP inliers `{inl0} -> {inl1}`, pose delta `{dt_mm:.1f} mm` / `{dr_deg:.3f}°`.'
        )

    print('\n' + '\n'.join(acc_lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', action='store_true')
    ap.add_argument('--iters', type=int, default=200)
    args = ap.parse_args()
    if args.benchmark:
        run_benchmark(args.iters)
    else:
        test_superpoint_calibration_cache()
        test_lightglue_qdq_export()
        test_int8_stereo_pipeline()

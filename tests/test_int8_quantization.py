import asyncio
import os
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tinynav.core.models_trt import LightGlueTRT, RetinifyTRT, SuperPointTRT  # noqa: E402
from tinynav.models.calibrate_int8 import build_calibration_cache  # noqa: E402

MODELS = ROOT / 'tinynav' / 'models'
DATA = ROOT / 'tests' / 'data'
ARCH = platform.machine()


def _load_calib(path):
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    K = np.array([[float(v) for v in lines[i].split()] for i in range(1, 4)], dtype=np.float32)
    return K, float(lines[-1].split(':', 1)[1].strip())


def test_superpoint_calibration_cache(tmp_path=None):
    cache = (Path(tmp_path) if tmp_path is not None else Path('/tmp')) / 'sp_test.calib'
    build_calibration_cache('superpoint', MODELS / 'superpoint_fp16_dynamic.onnx', cache, DATA)
    assert cache.is_file() and 'EntropyCalibration2' in cache.read_text(errors='replace').splitlines()[0]
    cache.unlink(missing_ok=True)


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
        assert int(np.sum(f0['mask'])) >= 100 and int(np.sum(f1['mask'])) >= 100

        shape = np.array([left.shape[1], left.shape[0]], dtype=np.int64)
        m = asyncio.run(lg.infer(f0['kpts'], f1['kpts'], f0['descps'], f1['descps'], f0['mask'], f1['mask'], shape, shape))
        assert int(np.sum(m['match_indices'][0] != -1)) >= 50

        disp, depth = asyncio.run(ret.infer(left, right, np.array([[baseline]], np.float32), np.array([[K[0, 0]]], np.float32)))
        assert disp.shape == left.shape and np.isfinite(disp).all()
        assert int(np.sum((depth > 0.1) & (depth < 20.0))) > left.size // 4

    ref_plan = os.environ.get('TINYNAV_SUPERPOINT_FP16_PLAN')
    if ref_plan and Path(ref_plan).is_file():
        sp_ref = SuperPointTRT(ref_plan)
        img = cv2.imread(str(DATA / '000000.png'), cv2.IMREAD_GRAYSCALE)
        sp.infer.cache_clear()
        r0, r1 = asyncio.run(sp_ref.infer(img)), asyncio.run(sp.infer(img))
        m0, m1 = r0['mask'].reshape(-1).astype(bool), r1['mask'].reshape(-1).astype(bool)
        k0, d0 = r0['kpts'][0][m0], r0['descps'][0][m0].astype(np.float32)
        k1, d1 = r1['kpts'][0][m1], r1['descps'][0][m1].astype(np.float32)
        dists, idx = cKDTree(k1).query(k0, k=1)
        near = dists <= 1.5
        assert float(np.mean(dists <= 2.0)) >= 0.70
        n0 = d0[near] / np.maximum(np.linalg.norm(d0[near], axis=1, keepdims=True), 1e-8)
        n1 = d1[idx[near]] / np.maximum(np.linalg.norm(d1[idx[near]], axis=1, keepdims=True), 1e-8)
        assert float(np.mean(np.sum(n0 * n1, axis=1))) >= 0.98


if __name__ == '__main__':
    test_superpoint_calibration_cache()
    test_int8_stereo_pipeline()

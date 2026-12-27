"""Verify SuperPoint and Retinify INT8 TensorRT engines and calibration."""
import asyncio
import os
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tinynav.core.models_trt import LightGlueTRT, RetinifyTRT, SuperPointTRT  # noqa: E402
from tinynav.models.calibrate_int8 import build_calibration_cache  # noqa: E402

MODELS_DIR = REPO_ROOT / "tinynav" / "models"
DATA_DIR = REPO_ROOT / "tests" / "data"
ARCH = platform.machine()


def _load_calib(calib_path: Path) -> tuple[np.ndarray, float]:
    lines = [ln.strip() for ln in calib_path.read_text().splitlines() if ln.strip()]
    K = np.array([[float(v) for v in lines[i].split()] for i in range(1, 4)], dtype=np.float32)
    baseline = float(lines[-1].split(":", 1)[1].strip())
    return K, baseline


def test_superpoint_calibration_cache_generation(tmp_path=None):
    out_dir = Path(tmp_path) if tmp_path is not None else Path("/tmp")
    cache_file = out_dir / "test_superpoint_int8.calib"
    build_calibration_cache("superpoint", MODELS_DIR / "superpoint_fp16_dynamic.onnx", cache_file, DATA_DIR)
    assert cache_file.is_file() and cache_file.stat().st_size > 500
    header = cache_file.read_text(errors="replace").splitlines()[0]
    assert "EntropyCalibration2" in header
    cache_file.unlink(missing_ok=True)


def test_superpoint_and_retinify_int8_engines():
    sp_path = Path(os.environ.get("TINYNAV_SUPERPOINT_PLAN", MODELS_DIR / f"superpoint_fp16_dynamic_{ARCH}.plan"))
    lg_path = Path(os.environ.get("TINYNAV_LIGHTGLUE_PLAN", MODELS_DIR / f"lightglue_fp16_{ARCH}.plan"))
    ret_path = Path(os.environ.get("TINYNAV_RETINIFY_PLAN", MODELS_DIR / f"retinify_0_1_5_dynamic_{ARCH}.plan"))

    superpoint = SuperPointTRT(str(sp_path))
    lightglue = LightGlueTRT(str(lg_path))
    retinify = RetinifyTRT(str(ret_path))

    for stereo_name in ("looper", "realsense"):
        stereo_dir = DATA_DIR / stereo_name
        left = cv2.imread(str(stereo_dir / "left.png"), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(stereo_dir / "right.png"), cv2.IMREAD_GRAYSCALE)
        assert left is not None and right is not None
        K, baseline = _load_calib(stereo_dir / "calib.txt")

        superpoint.infer.cache_clear()
        lightglue.infer.cache_clear()
        f_left = asyncio.run(superpoint.infer(left))
        f_right = asyncio.run(superpoint.infer(right))
        valid_l = int(np.sum(f_left["mask"]))
        valid_r = int(np.sum(f_right["mask"]))
        assert valid_l >= 100 and valid_r >= 100, f"{stereo_name}: too few keypoints ({valid_l}, {valid_r})"

        shape = np.array([left.shape[1], left.shape[0]], dtype=np.int64)
        matches = asyncio.run(
            lightglue.infer(
                f_left["kpts"], f_right["kpts"],
                f_left["descps"], f_right["descps"],
                f_left["mask"], f_right["mask"],
                shape, shape,
            )
        )
        num_matches = int(np.sum(matches["match_indices"][0] != -1))
        assert num_matches >= 50, f"{stereo_name}: too few LightGlue matches ({num_matches})"

        disp, depth = asyncio.run(
            retinify.infer(
                left, right,
                np.array([[baseline]], dtype=np.float32),
                np.array([[K[0, 0]]], dtype=np.float32),
            )
        )
        assert disp.shape == left.shape and depth.shape == left.shape
        assert np.isfinite(disp).all()
        assert int(np.sum((depth > 0.1) & (depth < 20.0))) > (left.size // 4)

    fp16_sp_env = os.environ.get("TINYNAV_SUPERPOINT_FP16_PLAN")
    if fp16_sp_env and Path(fp16_sp_env).is_file():
        sp_fp16 = SuperPointTRT(fp16_sp_env)
        img = cv2.imread(str(DATA_DIR / "000000.png"), cv2.IMREAD_GRAYSCALE)
        r_ref = asyncio.run(sp_fp16.infer(img))
        superpoint.infer.cache_clear()
        r_int8 = asyncio.run(superpoint.infer(img))
        m_ref = r_ref["mask"].reshape(-1).astype(bool)
        m_int8 = r_int8["mask"].reshape(-1).astype(bool)
        k_ref, d_ref = r_ref["kpts"][0][m_ref], r_ref["descps"][0][m_ref].astype(np.float32)
        k_int8, d_int8 = r_int8["kpts"][0][m_int8], r_int8["descps"][0][m_int8].astype(np.float32)
        dists, idx = cKDTree(k_int8).query(k_ref, k=1)
        near = dists <= 1.5
        assert float(np.mean(dists <= 2.0)) >= 0.70
        n0 = d_ref[near] / np.maximum(np.linalg.norm(d_ref[near], axis=1, keepdims=True), 1e-8)
        n1 = d_int8[idx[near]] / np.maximum(np.linalg.norm(d_int8[idx[near]], axis=1, keepdims=True), 1e-8)
        cos_sim = float(np.mean(np.sum(n0 * n1, axis=1)))
        assert cos_sim >= 0.98, f"Descriptor cosine similarity too low: {cos_sim:.4f}"


if __name__ == "__main__":
    test_superpoint_calibration_cache_generation()
    test_superpoint_and_retinify_int8_engines()
    print("INT8 quantization verification passed.")

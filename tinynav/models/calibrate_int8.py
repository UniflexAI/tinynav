"""Generate TensorRT INT8 entropy calibration caches for SuperPoint and Retinify.

Uses real infrared/grayscale stereo images under tests/data/ so engines can be
calibrated on-device across TensorRT versions (x86_64 and Jetson aarch64)
without external datasets or extra dependencies.

Usage:
    python3 calibrate_int8.py superpoint superpoint_fp16_dynamic.onnx superpoint_int8_x86_64.calib
    python3 calibrate_int8.py retinify retinify_0_1_5_dynamic.onnx retinify_int8_x86_64.calib
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
from cuda import cudart

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "tests" / "data"


def _checked(result):
    err, *values = result
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error: {err}")
    return values[0] if len(values) == 1 else values


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, batches: list[dict[str, np.ndarray]], cache_path: Path):
        super().__init__()
        self.batches = batches
        self.cache_path = cache_path
        self.index = 0
        self.device_ptrs = {
            name: int(_checked(cudart.cudaMalloc(max(1, np.ascontiguousarray(arr).nbytes))))
            for name, arr in batches[0].items()
        }

    def get_batch_size(self) -> int:
        return 1

    def get_batch(self, names: list[str]):
        if self.index >= len(self.batches):
            return None
        batch = self.batches[self.index]
        self.index += 1
        ptrs = []
        for name in names:
            arr = np.ascontiguousarray(batch[name])
            _checked(
                cudart.cudaMemcpy(
                    self.device_ptrs[name],
                    arr.ctypes.data,
                    arr.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                )
            )
            ptrs.append(self.device_ptrs[name])
        return ptrs

    def read_calibration_cache(self):
        return self.cache_path.read_bytes() if self.cache_path.is_file() else None

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(bytes(cache))

    def close(self):
        for ptr in self.device_ptrs.values():
            _checked(cudart.cudaFree(ptr))
        self.device_ptrs.clear()


def _load_images(data_dir: Path) -> list[np.ndarray]:
    rel_paths = [
        "looper/left.png",
        "looper/right.png",
        "realsense/left.png",
        "realsense/right.png",
        "000000.png",
        "000001.png",
        "000000_crop_gray.png",
        "000001_crop_gray.png",
    ]
    images = []
    for rel in rel_paths:
        path = data_dir / rel
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Missing calibration image: {path}")
        images.append(img)
    return images


def _superpoint_batches(images: list[np.ndarray]) -> tuple[list[dict[str, np.ndarray]], dict]:
    threshold = np.array([[0.0005]], dtype=np.float32)
    batches = []
    for img in images:
        for gamma in (0.8, 1.0, 1.2):
            scaled = np.clip((img.astype(np.float32) / 255.0) ** gamma * 255.0, 0, 255).astype(np.uint8)
            for flip in (False, True):
                cur = cv2.flip(scaled, 1) if flip else scaled
                resized = cv2.resize(cur, (424, 320), interpolation=cv2.INTER_LINEAR)
                batches.append({"image": resized[None, None, :, :], "keypoint_threshold": threshold})
    shapes = {
        "image": ((1, 1, 240, 272), (1, 1, 320, 424), (1, 1, 320, 424)),
        "keypoint_threshold": ((1, 1), (1, 1), (1, 1)),
    }
    return batches, shapes


def _crop_or_pad_1to1(left: np.ndarray, right: np.ndarray, out_h: int, out_w: int, x_off: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract 1:1 horizontal stereo patches without squashing pixel disparities."""
    h, w = left.shape
    if h < out_h:
        pad_y = out_h - h
        left = cv2.copyMakeBorder(left, 0, pad_y, 0, 0, cv2.BORDER_REFLECT)
        right = cv2.copyMakeBorder(right, 0, pad_y, 0, 0, cv2.BORDER_REFLECT)
        h = out_h
    if w < out_w:
        pad_x = out_w - w
        left = cv2.copyMakeBorder(left, 0, 0, 0, pad_x, cv2.BORDER_REFLECT)
        right = cv2.copyMakeBorder(right, 0, 0, 0, pad_x, cv2.BORDER_REFLECT)
        w = out_w
    y0 = min(max(0, (h - out_h) // 2), h - out_h)
    x0 = min(max(0, x_off), w - out_w)
    return left[y0 : y0 + out_h, x0 : x0 + out_w], right[y0 : y0 + out_h, x0 : x0 + out_w]


def _retinify_batches(images: list[np.ndarray]) -> tuple[list[dict[str, np.ndarray]], dict]:
    pairs = [(images[0], images[1]), (images[2], images[3]), (images[4], images[5]), (images[6], images[7])]
    batches = []
    for left, right in pairs:
        max_x = max(0, left.shape[1] - 544)
        offsets = sorted({0, max_x // 2, max_x})
        for gain in (0.85, 1.0, 1.15):
            # Include both native-aspect resized frame and 1:1 disparity-preserving crops.
            l_rsz = cv2.resize(left, (544, 640), interpolation=cv2.INTER_LINEAR)
            r_rsz = cv2.resize(right, (544, 640), interpolation=cv2.INTER_LINEAR)
            batches.append({
                "left": np.clip(l_rsz.astype(np.float32) * gain, 0.0, 255.0)[None, :, :, None],
                "right": np.clip(r_rsz.astype(np.float32) * gain, 0.0, 255.0)[None, :, :, None],
            })
            for x_off in offsets:
                lc, rc = _crop_or_pad_1to1(left, right, 640, 544, x_off)
                batches.append({
                    "left": np.clip(lc.astype(np.float32) * gain, 0.0, 255.0)[None, :, :, None],
                    "right": np.clip(rc.astype(np.float32) * gain, 0.0, 255.0)[None, :, :, None],
                })
    shapes = {
        "left": ((1, 480, 544, 1), (1, 640, 544, 1), (1, 640, 848, 1)),
        "right": ((1, 480, 544, 1), (1, 640, 544, 1), (1, 640, 848, 1)),
    }
    return batches, shapes


def build_calibration_cache(model_kind: str, onnx_path: Path, cache_path: Path, data_dir: Path) -> None:
    images = _load_images(data_dir)
    if model_kind == "superpoint":
        batches, shapes = _superpoint_batches(images)
    elif model_kind == "retinify":
        batches, shapes = _retinify_batches(images)
    else:
        raise ValueError(f"Unsupported model kind: {model_kind}")

    if cache_path.is_file():
        cache_path.unlink()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"Failed to parse {onnx_path}: {errors}")

    config = builder.create_builder_config()
    config.builder_optimization_level = 0
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)

    profile = builder.create_optimization_profile()
    for name, (min_s, opt_s, max_s) in shapes.items():
        profile.set_shape(name, min_s, opt_s, max_s)
    config.add_optimization_profile(profile)
    config.set_calibration_profile(profile)

    tmp_path = cache_path.with_suffix(".calib.tmp")
    calibrator = EntropyCalibrator(batches, tmp_path)
    try:
        config.int8_calibrator = calibrator
        plan = builder.build_serialized_network(network, config)
        if plan is None or not tmp_path.is_file():
            raise RuntimeError(f"INT8 calibration failed for {onnx_path}")
        tmp_path.replace(cache_path)
    finally:
        calibrator.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=("superpoint", "retinify"))
    ap.add_argument("onnx", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    build_calibration_cache(args.model, args.onnx, args.output, args.data_dir)
    print(f"Wrote INT8 calibration cache: {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

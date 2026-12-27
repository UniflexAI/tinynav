"""Build TensorRT INT8 entropy calibration caches from tests/data/ images.

Usage: python3 calibrate_int8.py <superpoint|retinify> <in.onnx> <out.calib> [data_dir]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
from cuda import cudart as cu

DATA_DIR = Path(__file__).resolve().parents[2] / 'tests' / 'data'
IMAGE_FILES = (
    'looper/left.png', 'looper/right.png',
    'realsense/left.png', 'realsense/right.png',
    '000000.png', '000001.png',
    '000000_crop_gray.png', '000001_crop_gray.png',
)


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
    # Preserve 1:1 horizontal pixel disparities so wide stereo pairs (848 px) are not compressed.
    if left.shape[0] < out_h or left.shape[1] < out_w:
        py, px = max(0, out_h - left.shape[0]), max(0, out_w - left.shape[1])
        left = cv2.copyMakeBorder(left, 0, py, 0, px, cv2.BORDER_REFLECT)
        right = cv2.copyMakeBorder(right, 0, py, 0, px, cv2.BORDER_REFLECT)
    y0 = (left.shape[0] - out_h) // 2
    x0 = min(max(0, x0), left.shape[1] - out_w)
    return left[y0:y0 + out_h, x0:x0 + out_w], right[y0:y0 + out_h, x0:x0 + out_w]


def build_calibration_cache(kind, onnx_path, cache_path, data_dir=DATA_DIR):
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
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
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

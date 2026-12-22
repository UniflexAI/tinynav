"""FlexGlue v0.1 sparse TensorRT matcher for existing SuperPoint keypoints."""
import hashlib
import os
import platform
from collections import OrderedDict
from functools import cache
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / 'models'
#: The engine's own description, for this run only: the live keyframe and nav_temp.
LIVE_KEY = 'flexglue'
#: What a map stores: each of the 64x64 cells as 128 PCA components in INT8, 0.52 MB a keyframe
#: instead of 2.1. Written against one basis (MODEL_DIR/<key>.npz): another basis is another key.
MAP_KEY = 'flexglue_v0_1_pca128'
BASIS_ID = '330cbb0cb78c'


@cache
def load_basis():
    """MAP_KEY's PCA basis: mean (256,) and components (128, 256)."""
    path = MODEL_DIR / f'{MAP_KEY}.npz'
    with np.load(path) as z:
        mean, components = z['mean'], z['components']
    if hashlib.sha256(mean.tobytes() + components.tobytes()).hexdigest()[:12] != BASIS_ID:
        raise ValueError(f'{path} is not basis {BASIS_ID}')
    return mean, components


def compress_description(value) -> dict:
    """A describe() value as a map's record."""
    mean, components = load_basis()
    features = np.asarray(value['features'], dtype=np.float32)
    cells = features[0].reshape(features.shape[1], -1).T
    coords = (cells - mean) @ components.T
    exact = np.maximum(np.abs(coords).max(axis=0) / 127, 1e-6).astype(np.float32)
    scale = exact.astype(np.float16)
    # FP16 rounding down would push the largest coordinate past 127: round those up instead.
    scale = np.where(scale.astype(np.float32) < exact, np.nextafter(scale, np.float16(np.inf)), scale)
    q = np.clip(np.rint(coords / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return {'q': q, 'scale': scale, 'shape': features.shape, 'image_size': value['image_size'], 'basis': BASIS_ID}


def expand_description(record) -> dict:
    """The describe() value a map's record stands for."""
    if record['basis'] != BASIS_ID:
        raise ValueError(f"FlexGlue record of basis {record['basis']}, not {BASIS_ID}")
    mean, components = load_basis()
    cells = (record['q'].astype(np.float32) * record['scale'].astype(np.float32)) @ components + mean
    return {'features': cells.T.reshape(record['shape']), 'image_size': record['image_size']}


def check_map_features(features):
    """Refuse a map keyframe with another form of the description; one with none is described from its image."""
    if other := [key for key in features if key.startswith('flexglue') and key != MAP_KEY]:
        raise ValueError(f'The map stores {other[0]}, not {MAP_KEY}; run python -m tool.convert_flexglue')


class FlexGlueTRT:
    def __init__(self, model_dir=None):
        load_basis()  # a bad file stops the node here
        from tinynav.core.flexglue_trt import Session
        root = Path(model_dir or os.environ.get('TINYNAV_FLEXGLUE_MODEL_DIR', MODEL_DIR))
        arch = platform.machine()
        self.descriptor = Session(root / f'flexglue_descriptor_{arch}.plan')
        self.matcher = Session(root / f'flexglue_matcher_prescale_cuda_{arch}.plan')
        self._cache = OrderedDict()

    def describe(self, image):
        if image is None:
            raise ValueError('FlexGlue needs the infrared image or saved FlexGlue features')
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim not in (2, 3):
            raise ValueError('FlexGlue expects a uint8 grayscale or BGR image')
        key = (image.shape, hashlib.sha256(image.tobytes()).digest())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if image.ndim == 2:
            rgb = np.repeat(image[:, :, None], 3, axis=2)
        elif image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError('FlexGlue expects one grayscale plane or three BGR channels')
        h, w = self.descriptor.get_inputs()[0].shape[-2:]
        rgb = cv2.resize(rgb.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LINEAR)
        features, = self.descriptor.run(['features'], {'image': np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])})
        value = {'features': features, 'image_size': image.shape[1::-1]}
        self._cache[key] = value
        if len(self._cache) > 16:
            self._cache.popitem(last=False)
        return value

    def add_features(self, features, image):
        # Persist with scratch keyframes: their video encoder cannot be read yet.
        # FP16 engine output is usually exact in FP16, which halves nav_temp; keep FP32 otherwise.
        value = self.describe(image)
        half = value['features'].astype(np.float16)
        if np.array_equal(half.astype(np.float32), value['features']):
            value = {**value, 'features': half}
        return {**features, LIVE_KEY: value}

    def add_map_features(self, features, image):
        return {**features, MAP_KEY: compress_description(self.describe(image))}

    def _description(self, features, image):
        if LIVE_KEY in features:
            value = features[LIVE_KEY]
            return {**value, 'features': np.asarray(value['features'], dtype=np.float32)}
        if MAP_KEY in features:
            return expand_description(features[MAP_KEY])
        return self.describe(image() if callable(image) else image)

    def match_keypoints(self, feats0, feats1, image0=None, image1=None):
        points = [np.asarray(f['kpts'])[0] for f in (feats0, feats1)]
        indices = [np.flatnonzero(np.asarray(f['mask']).reshape(-1)) for f in (feats0, feats1)]
        if any(len(i) == 0 for i in indices):
            return points[0][:0], points[1][:0], np.empty((0, 2), dtype=np.int64)
        a, b = (self._description(f, im) for f, im in ((feats0, image0), (feats1, image1)))
        feeds = {
            'features0': a['features'], 'features1': b['features'],
            # ONNX uses pixel corners; SuperPoint/PnP use pixel centers.
            'kpts0': (points[0][indices[0]][None] + 0.5).astype(np.float32),
            'kpts1': (points[1][indices[1]][None] + 0.5).astype(np.float32),
            'image_size0': np.asarray([a['image_size']], dtype=np.float32),
            'image_size1': np.asarray([b['image_size']], dtype=np.float32),
            'filter_threshold': np.asarray(0.1, dtype=np.float32),
            'max_distance_px': np.asarray(3.0, dtype=np.float32),
            'min_covisibility': np.asarray(0.0, dtype=np.float32),
        }
        matches0, = self.matcher.run(['matches0'], feeds)
        valid = np.flatnonzero(matches0[0] >= 0)
        matches = np.column_stack((indices[0][valid], indices[1][matches0[0, valid]])).astype(np.int64)
        return points[0][matches[:, 0]], points[1][matches[:, 1]], matches

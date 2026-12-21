"""FlexGlue v0.1 sparse TensorRT matcher for existing SuperPoint keypoints."""
import hashlib
import logging
import os
import platform
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / 'models'
FEATURE_KEY = 'flexglue_v0_1'
#: The same description stored compactly: the 256 channels of each of the 64x64 cells
#: projected on 128 components of a fixed PCA basis, then INT8 per component -- 524 KB a
#: keyframe instead of FEATURE_KEY's 2.1 MB (FP16). The matcher still gets the full grid,
#: rebuilt per match.
COMPACT_KEY = 'flexglue_v0_1_pca128'
#: The basis COMPACT_KEY records are written against (made by fit_flexglue_basis.py); a record
#: names its basis by id. Maps are written with it: another basis is another file and key.
BASIS_FILE = MODEL_DIR / f'{COMPACT_KEY}.npz'

log = logging.getLogger(__name__)


class Basis(NamedTuple):
    id: str
    mean: np.ndarray        # (C,)
    components: np.ndarray  # (k, C), orthonormal rows


def basis_path(model_dir=None) -> Path:
    """TINYNAV_FLEXGLUE_BASIS, else the basis beside the engines in model_dir (by default
    TINYNAV_FLEXGLUE_MODEL_DIR), else the package's."""
    if os.environ.get('TINYNAV_FLEXGLUE_BASIS'):
        return Path(os.environ['TINYNAV_FLEXGLUE_BASIS'])
    model_dir = model_dir or os.environ.get('TINYNAV_FLEXGLUE_MODEL_DIR')
    beside = Path(model_dir) / BASIS_FILE.name if model_dir else None
    return beside if beside is not None and beside.is_file() else BASIS_FILE


def load_basis(path=None) -> Basis:
    with np.load(path or basis_path()) as z:
        mean = np.ascontiguousarray(z['mean'], dtype=np.float32)
        components = np.ascontiguousarray(z['components'], dtype=np.float32)
    if mean.ndim != 1 or components.ndim != 2 or components.shape[1] != len(mean) or len(components) > len(mean):
        raise ValueError(f'a basis is mean (C,) and components (k <= C, C); got {mean.shape} and {components.shape}')
    digest = hashlib.sha256(mean.tobytes() + components.tobytes()).hexdigest()[:12]
    return Basis(digest, mean, components)


def compress_description(value, basis: Basis) -> dict:
    """A describe() value as a COMPACT_KEY record: per cell, the channels' coordinates on
    the basis, each component scaled to INT8 by its largest magnitude over the cells."""
    features = np.asarray(value['features'], dtype=np.float32)
    cells = features[0].reshape(features.shape[1], -1).T
    coords = (cells - basis.mean) @ basis.components.T
    exact = np.maximum(np.abs(coords).max(axis=0) / 127, 1e-6).astype(np.float32)
    scale = exact.astype(np.float16)
    # FP16 rounding down would push the largest coordinate past 127: round those up instead.
    scale = np.where(scale.astype(np.float32) < exact, np.nextafter(scale, np.float16(np.inf)), scale)
    q = np.clip(np.rint(coords / scale.astype(np.float32)), -127, 127).astype(np.int8)
    return {'q': q, 'scale': scale, 'shape': tuple(features.shape),
            'image_size': tuple(value['image_size']), 'basis': basis.id}


def expand_description(record, basis: Basis) -> dict:
    """The describe()-shaped value a COMPACT_KEY record stands for (FP32)."""
    if record['basis'] != basis.id:
        raise ValueError(f"FlexGlue record written against basis {record['basis']}, have {basis.id}")
    cells = (record['q'].astype(np.float32) * record['scale'].astype(np.float32)) @ basis.components
    cells += basis.mean
    return {'features': np.ascontiguousarray(cells.T.reshape(record['shape'])),
            'image_size': record['image_size']}


class FlexGlueTRT:
    def __init__(self, model_dir=None):
        from tinynav.core.flexglue_trt import Session
        root = Path(model_dir or os.environ.get('TINYNAV_FLEXGLUE_MODEL_DIR', MODEL_DIR))
        arch = platform.machine()
        self.descriptor = Session(root / f'flexglue_descriptor_{arch}.plan')
        self.matcher = Session(root / f'flexglue_matcher_prescale_cuda_{arch}.plan')
        self._cache = OrderedDict()
        self._basis_path = basis_path(root)
        self._basis = None  # a Basis once loaded; why not, if it would not load
        self._warned_basis = False

    @property
    def basis(self) -> Basis:
        """The shipped PCA basis; raises (every time, without rereading) if it would not load."""
        if self._basis is None:
            try:
                self._basis = load_basis(self._basis_path)
            except Exception as e:  # noqa: BLE001 -- a missing, cut-short or malformed file alike
                self._basis = f'FlexGlue basis {self._basis_path} is unusable: {e!r}'
        if isinstance(self._basis, str):
            # A new exception each time: one kept and raised again would hold on to its last
            # raiser's frames, and the features they read.
            raise RuntimeError(self._basis)
        return self._basis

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

    def add_features(self, features, image, compact=False):
        # Persist with scratch keyframes: their video encoder cannot be read yet.
        # `compact` stores COMPACT_KEY (a map's keyframes); otherwise FP16, which the engine's
        # output usually is exactly and halves the size; FP32 when it is not.
        value = self.describe(image)
        if compact:
            return {**features, COMPACT_KEY: compress_description(value, self.basis)}
        half = value['features'].astype(np.float16)
        if np.array_equal(half.astype(np.float32), value['features']):
            value = {**value, 'features': half}
        return {**features, FEATURE_KEY: value}

    def _description(self, features, image):
        if FEATURE_KEY in features:
            value = features[FEATURE_KEY]
            return {**value, 'features': np.asarray(value['features'], dtype=np.float32)}
        from tinynav.core import flexglue_pca32  # the older maps' form, read only
        unusable = None
        for key, expand in ((COMPACT_KEY, lambda record: expand_description(record, self.basis)),
                            (flexglue_pca32.KEY, flexglue_pca32.expand)):
            if key in features:
                try:
                    return expand(features[key])
                except Exception as e:  # noqa: BLE001 -- no usable basis, or another basis than the record's
                    unusable = f'{key}: {e}'
        if unusable and not self._warned_basis:
            # Describe the image as a map with no stored description would: slower, and the
            # exact description rather than the compact one.
            log.warning('FlexGlue: stored compact description unusable (%s); describing images', unusable)
            self._warned_basis = True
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

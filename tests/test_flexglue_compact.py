"""The compact FlexGlue map description: its round trip, and which description a match uses.
No TensorRT: the engines are never built, describe() is stubbed."""
import os
import tempfile
import unittest

import numpy as np

from tinynav.core import flexglue
from tinynav.core.flexglue import (COMPACT_KEY, FEATURE_KEY, FlexGlueTRT, compress_description,
                                   expand_description, load_basis)


def _basis_file(directory, k=32, channels=256, seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(channels, k)))
    path = os.path.join(directory, f'basis{seed}.npz')
    np.savez(path, mean=rng.normal(size=channels).astype(np.float32) * 0.1,
             components=q.T.astype(np.float32))
    return path


def _features_in_span(basis, seed=1, hw=(64, 64), noise=0.0):
    """A (1, C, H, W) description whose cells lie in the basis's span (+ noise)."""
    rng = np.random.default_rng(seed)
    coords = rng.normal(size=(hw[0] * hw[1], len(basis.components))).astype(np.float32)
    cells = coords @ basis.components + basis.mean
    cells += noise * rng.normal(size=cells.shape).astype(np.float32)
    return cells.T.reshape(1, -1, *hw).astype(np.float32)


class _Stub(FlexGlueTRT):
    """FlexGlueTRT without engines: describe() returns a fixed value and counts calls."""

    def __init__(self, value, basis_path):
        self._cache = {}
        self._basis = None
        self._warned_basis = False
        self.value = value
        self.described = 0
        self.basis_path = basis_path

    @property
    def basis(self):
        if self._basis is None:
            self._basis = load_basis(self.basis_path)
        return self._basis

    def describe(self, image):
        self.described += 1
        return self.value


class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.basis = load_basis(_basis_file(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def test_a_description_in_the_basis_span_comes_back_within_int8_rounding(self):
        F = _features_in_span(self.basis)
        record = compress_description({'features': F, 'image_size': (544, 640)}, self.basis)
        back = expand_description(record, self.basis)
        self.assertEqual(back['features'].shape, F.shape)
        self.assertEqual(back['features'].dtype, np.float32)
        self.assertEqual(tuple(back['image_size']), (544, 640))
        rel = np.linalg.norm(back['features'] - F) / np.linalg.norm(F)
        self.assertLess(rel, 0.02)

    def test_the_record_is_int8_per_cell_and_component_plus_one_fp16_scale_each(self):
        F = _features_in_span(self.basis, noise=0.5)
        record = compress_description({'features': F.astype(np.float16), 'image_size': (544, 640)}, self.basis)
        self.assertEqual(record['q'].dtype, np.int8)
        self.assertEqual(record['q'].shape, (64 * 64, 32))
        self.assertLessEqual(int(np.abs(record['q'].astype(np.int16)).max()), 127)
        self.assertEqual(record['scale'].dtype, np.float16)
        self.assertEqual(record['scale'].shape, (32,))
        self.assertEqual(record['basis'], self.basis.id)
        self.assertLess(record['q'].nbytes + record['scale'].nbytes, 132 * 1024)

    def test_a_constant_component_does_not_divide_by_zero(self):
        F = np.broadcast_to(self.basis.mean[None, :, None, None], (1, 256, 64, 64)).astype(np.float32)
        record = compress_description({'features': F, 'image_size': (544, 640)}, self.basis)
        self.assertTrue(np.isfinite(expand_description(record, self.basis)['features']).all())

    def test_another_basis_refuses_the_record(self):
        other = load_basis(_basis_file(self.dir.name, seed=7))
        record = compress_description({'features': _features_in_span(self.basis), 'image_size': (1, 1)}, self.basis)
        self.assertNotEqual(other.id, self.basis.id)
        with self.assertRaises(ValueError):
            expand_description(record, other)


class WhichDescription(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = _basis_file(self.dir.name)
        self.basis = load_basis(self.path)
        self.F = _features_in_span(self.basis)
        self.value = {'features': self.F, 'image_size': (544, 640)}

    def tearDown(self):
        self.dir.cleanup()

    def _image_never_read(self):
        raise AssertionError('the image was read although the features carry a description')

    def test_a_compact_record_is_expanded_without_reading_the_image(self):
        fg = _Stub(self.value, self.path)
        features = {'kpts': None, COMPACT_KEY: compress_description(self.value, self.basis)}
        out = fg._description(features, self._image_never_read)
        self.assertEqual(fg.described, 0)
        np.testing.assert_allclose(out['features'], self.F, atol=0.05 * np.abs(self.F).max())

    def test_the_full_key_wins_over_the_compact_one(self):
        fg = _Stub(self.value, self.path)
        full = {'features': np.zeros((1, 256, 64, 64), np.float16), 'image_size': (544, 640)}
        features = {FEATURE_KEY: full, COMPACT_KEY: compress_description(self.value, self.basis)}
        out = fg._description(features, self._image_never_read)
        self.assertEqual(out['features'].dtype, np.float32)
        self.assertFalse(out['features'].any())

    def test_no_stored_description_describes_the_image_from_its_loader(self):
        fg = _Stub(self.value, self.path)
        out = fg._description({'kpts': None}, lambda: np.zeros((4, 4), np.uint8))
        self.assertEqual(fg.described, 1)
        self.assertIs(out, self.value)

    def test_a_record_of_another_basis_falls_back_to_the_image(self):
        other = load_basis(_basis_file(self.dir.name, seed=9))
        record = compress_description(self.value, other)
        fg = _Stub(self.value, self.path)
        with self.assertLogs(flexglue.log, 'WARNING'):
            out = fg._description({COMPACT_KEY: record}, np.zeros((4, 4), np.uint8))
        self.assertIs(out, self.value)
        self.assertEqual(fg.described, 1)

    def test_a_missing_basis_file_falls_back_to_the_image(self):
        fg = _Stub(self.value, os.path.join(self.dir.name, 'missing.npz'))
        record = compress_description(self.value, self.basis)
        with self.assertLogs(flexglue.log, 'WARNING'):
            fg._description({COMPACT_KEY: record}, np.zeros((4, 4), np.uint8))
        self.assertEqual(fg.described, 1)

    def test_add_features_compact_stores_only_the_compact_key(self):
        fg = _Stub(self.value, self.path)
        out = fg.add_features({'kpts': 1}, np.zeros((4, 4), np.uint8), compact=True)
        self.assertIn(COMPACT_KEY, out)
        self.assertNotIn(FEATURE_KEY, out)
        self.assertEqual(out['kpts'], 1)
        self.assertEqual(out[COMPACT_KEY]['basis'], self.basis.id)

    def test_add_features_by_default_still_stores_the_full_key(self):
        fg = _Stub({'features': self.F.astype(np.float16).astype(np.float32), 'image_size': (544, 640)}, self.path)
        out = fg.add_features({}, np.zeros((4, 4), np.uint8))
        self.assertIn(FEATURE_KEY, out)
        self.assertNotIn(COMPACT_KEY, out)
        self.assertEqual(out[FEATURE_KEY]['features'].dtype, np.float16)


if __name__ == '__main__':
    unittest.main()

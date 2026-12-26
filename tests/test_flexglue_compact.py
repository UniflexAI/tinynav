"""The compact FlexGlue map description: its round trip, and which description a match uses.
No TensorRT: the engines are never built, describe() is stubbed."""
import gc
import os
import tempfile
import unittest
import weakref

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
        self._basis_path = basis_path
        self._basis = None
        self._warned_basis = False
        self.value = value
        self.described = 0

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

    def test_the_fp16_scale_never_clips_the_largest_coordinate(self):
        for seed in range(1, 6):
            F = _features_in_span(self.basis, seed=seed, noise=0.3)
            record = compress_description({'features': F, 'image_size': (544, 640)}, self.basis)
            cells = F[0].reshape(F.shape[1], -1).T
            coords = (cells - self.basis.mean) @ self.basis.components.T
            reach = 127 * record['scale'].astype(np.float32)
            self.assertTrue((np.abs(coords).max(axis=0) <= reach * (1 + 1e-6)).all())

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


class BasisPath(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.env = os.environ.pop('TINYNAV_FLEXGLUE_BASIS', None)

    def tearDown(self):
        self.dir.cleanup()
        os.environ.pop('TINYNAV_FLEXGLUE_BASIS', None)
        if self.env is not None:
            os.environ['TINYNAV_FLEXGLUE_BASIS'] = self.env

    def test_the_basis_beside_the_engines_wins_over_the_packaged_one(self):
        beside = os.path.join(self.dir.name, flexglue.BASIS_FILE.name)
        open(beside, 'wb').close()
        self.assertEqual(str(flexglue.basis_path(self.dir.name)), beside)

    def test_no_basis_beside_the_engines_uses_the_packaged_one(self):
        self.assertEqual(flexglue.basis_path(self.dir.name), flexglue.BASIS_FILE)
        self.assertEqual(flexglue.basis_path(None), flexglue.BASIS_FILE)

    def test_the_environment_overrides_both(self):
        os.environ['TINYNAV_FLEXGLUE_BASIS'] = '/somewhere/else.npz'
        self.assertEqual(str(flexglue.basis_path(self.dir.name)), '/somewhere/else.npz')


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

    def test_a_damaged_basis_file_falls_back_and_is_read_only_once(self):
        broken = os.path.join(self.dir.name, 'broken.npz')
        with open(broken, 'wb') as f:
            f.write(b'PK\x03\x04 cut short')
        fg = _Stub(self.value, broken)
        record = compress_description(self.value, self.basis)
        loads = []
        real = flexglue.load_basis
        flexglue.load_basis = lambda path=None: loads.append(path) or real(path)
        try:
            with self.assertLogs(flexglue.log, 'WARNING'):
                fg._description({COMPACT_KEY: record}, np.zeros((4, 4), np.uint8))
            fg._description({COMPACT_KEY: record}, np.zeros((4, 4), np.uint8))
        finally:
            flexglue.load_basis = real
        self.assertEqual(fg.described, 2)
        self.assertEqual(len(loads), 1)

    def test_a_remembered_basis_failure_raises_a_new_exception_each_time(self):
        fg = _Stub(self.value, os.path.join(self.dir.name, 'missing.npz'))
        raised = []
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, 'missing.npz') as caught:
                fg.basis
            raised.append(caught.exception)
        self.assertIsNot(raised[0], raised[1])

    def test_a_missing_basis_keeps_no_record_alive(self):
        """One exception raised again for every record would hold each raiser's frame, and
        the features in it, for as long as the matcher lives."""
        class Features(dict):  # a dict that a weakref can point at
            pass

        fg = _Stub(self.value, os.path.join(self.dir.name, 'missing.npz'))
        records = []
        with self.assertLogs(flexglue.log, 'WARNING'):  # and not a capture that keeps the log's records
            for _ in range(3):
                features = Features({COMPACT_KEY: compress_description(self.value, self.basis)})
                records.append(weakref.ref(features))
                fg._description(features, np.zeros((4, 4), np.uint8))
                del features
        gc.collect()
        self.assertEqual([r() for r in records], [None] * 3)

    def test_a_basis_of_the_wrong_shape_does_not_load(self):
        bad = os.path.join(self.dir.name, 'bad.npz')
        np.savez(bad, mean=np.zeros(256, np.float32), components=np.zeros((32, 128), np.float32))
        with self.assertRaises(ValueError):
            load_basis(bad)
        fg = _Stub(self.value, bad)
        with self.assertLogs(flexglue.log, 'WARNING'):
            out = fg._description({COMPACT_KEY: compress_description(self.value, self.basis)}, np.zeros((4, 4), np.uint8))
        self.assertIs(out, self.value)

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

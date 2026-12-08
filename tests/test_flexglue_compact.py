"""The compact FlexGlue map description: its round trip, the basis it ships with, which
description a match uses, and a map copied with it (tool/convert_flexglue.py).
No TensorRT: the engines are never built, describe() is stubbed."""
import contextlib
import io
import os
import shelve
import tempfile
import unittest
from unittest import mock

import numpy as np

from tinynav.core import flexglue
from tinynav.core.flexglue import (COMPACT_KEY, FEATURE_KEY, FlexGlueTRT, compress_description,
                                   expand_description, load_basis)
from tool.convert_flexglue import convert, main
from tool.video_db import VideoDB


def _basis_file(directory, k=128, channels=256, seed=0):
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
        self.assertEqual(record['q'].shape, (64 * 64, 128))
        self.assertLessEqual(int(np.abs(record['q'].astype(np.int16)).max()), 127)
        self.assertEqual(record['scale'].dtype, np.float16)
        self.assertEqual(record['scale'].shape, (128,))
        self.assertEqual(record['basis'], self.basis.id)
        self.assertLess(record['q'].nbytes + record['scale'].nbytes, 513 * 1024)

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


class ShippedBasis(unittest.TestCase):
    def test_it_is_the_one_maps_are_written_with(self):
        """A map names its basis by id: another file under this key makes every map written
        with it fall back to its video."""
        basis = load_basis(flexglue.BASIS_FILE)
        self.assertEqual(basis.id, '330cbb0cb78c')
        self.assertEqual(basis.components.shape, (128, 256))
        np.testing.assert_allclose(basis.components @ basis.components.T, np.eye(128), atol=1e-5)


class BasisPath(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        env = {k: v for k, v in os.environ.items() if k not in ('TINYNAV_FLEXGLUE_BASIS', 'TINYNAV_FLEXGLUE_MODEL_DIR')}
        patch = mock.patch.dict(os.environ, env, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_basis_beside_the_engines_wins_over_the_packaged_one(self):
        beside = os.path.join(self.dir.name, flexglue.BASIS_FILE.name)
        open(beside, 'wb').close()
        self.assertEqual(str(flexglue.basis_path(self.dir.name)), beside)

    def test_no_basis_beside_the_engines_uses_the_packaged_one(self):
        self.assertEqual(flexglue.basis_path(self.dir.name), flexglue.BASIS_FILE)
        self.assertEqual(flexglue.basis_path(None), flexglue.BASIS_FILE)

    def test_the_engines_folder_of_the_environment_is_looked_in_by_default(self):
        """So that a tool without engines reads the basis the matcher reads."""
        beside = os.path.join(self.dir.name, flexglue.BASIS_FILE.name)
        open(beside, 'wb').close()
        with mock.patch.dict(os.environ, {'TINYNAV_FLEXGLUE_MODEL_DIR': self.dir.name}):
            self.assertEqual(str(flexglue.basis_path()), beside)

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

    def test_an_unknown_form_is_left_alone_and_the_image_described(self):
        """Such as the 32-component records of earlier maps: same layout, another basis and key."""
        fg = _Stub(self.value, self.path)
        record = compress_description(self.value, load_basis(_basis_file(self.dir.name, k=32, seed=3)))
        out = fg._description({'kpts': None, 'flexglue_v0_1_pca32': record}, lambda: np.zeros((4, 4), np.uint8))
        self.assertIs(out, self.value)
        self.assertEqual(fg.described, 1)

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
        self.assertIsNot(*raised)
        self.assertIsInstance(fg._basis, str)  # what is kept is why, not an exception and its frames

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


class _Glue:
    """The engines' part of the tool: what it describes from the video."""

    built = 0

    def __init__(self):
        type(self).built += 1
        self.basis = load_basis()

    def add_features(self, features, image, compact=False):
        value = {'features': np.full((1, 256, 64, 64), image.mean(), np.float32), 'image_size': image.shape[1::-1]}
        return ({**features, COMPACT_KEY: compress_description(value, self.basis)} if compact else
                {**features, FEATURE_KEY: {**value, 'features': value['features'].astype(np.float16)}})


class ConvertedCopy(unittest.TestCase):
    """tool/convert_flexglue.py on a map whose keyframes are: 10 without a description, 20 with
    the full one, 30 with the compact one, 40 with an unknown form."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src, self.dst = os.path.join(tmp.name, 'map'), os.path.join(tmp.name, 'map128')
        self.basis = load_basis()
        self.full = {'features': _features_in_span(self.basis).astype(np.float16), 'image_size': (64, 48)}
        self.compact = compress_description(self.full, self.basis)
        extra = {10: {}, 20: {FEATURE_KEY: self.full}, 30: {COMPACT_KEY: self.compact},
                 40: {'flexglue_v0_1_pca32': {'basis': 'a21a8ada7ba2'}}}
        video = VideoDB(os.path.join(self.src, 'infra1_images_db'), 'write')
        with shelve.open(os.path.join(self.src, 'features')) as db:
            for ts, more in extra.items():
                video.write(ts, np.full((48, 64), ts, np.uint8))
                db[str(ts)] = {'kpts': np.full((1, 4, 2), ts), **more}
        video.close()
        np.save(os.path.join(self.src, 'poses.npy'), {ts: np.eye(4) for ts in extra})
        os.makedirs(os.path.join(self.src, 'plugin'))
        with open(os.path.join(self.src, 'plugin', 'features.json'), 'w') as f:
            f.write('{}')
        with open(os.path.join(self.src, 'features_old.db'), 'w') as f:
            f.write('a store something kept beside the one in use')
        _Glue.built = 0
        self.before = self._files(self.src)

    def _files(self, path):
        return {os.path.relpath(os.path.join(d, f), path): open(os.path.join(d, f), 'rb').read()
                for d, _, files in os.walk(path) for f in files}

    def _records(self, path):
        with shelve.open(os.path.join(path, 'features'), flag='r') as db:
            return {int(k): db[k] for k in db}

    def test_every_keyframe_gets_the_compact_form_alone_and_the_source_is_untouched(self):
        self.assertEqual(convert(self.src, self.dst, make_glue=_Glue), (4, 2))
        records = self._records(self.dst)
        for ts, record in records.items():
            self.assertEqual(set(record), {'kpts', COMPACT_KEY})
            np.testing.assert_array_equal(record['kpts'], np.full((1, 4, 2), ts))
            self.assertEqual(record[COMPACT_KEY]['basis'], self.basis.id)
        for ts in (20, 30):
            np.testing.assert_array_equal(records[ts][COMPACT_KEY]['q'], self.compact['q'])
        self.assertEqual(_Glue.built, 1)
        self.assertEqual(self._files(self.src), self.before)
        self.assertFalse(os.path.exists(os.path.join(self.dst, 'features_old.db')))
        others = {f: b for f, b in self._files(self.dst).items() if not f.startswith('features')}
        self.assertEqual(others, {f: b for f, b in self.before.items() if not f.startswith('features')})

    def test_full_keeps_the_full_form_and_describes_the_rest(self):
        self.assertEqual(convert(self.src, self.dst, full=True, make_glue=_Glue), (4, 3))
        records = self._records(self.dst)
        for record in records.values():
            self.assertEqual(set(record), {'kpts', FEATURE_KEY})
        np.testing.assert_array_equal(records[20][FEATURE_KEY]['features'], self.full['features'])

    def test_a_failure_leaves_no_copy(self):
        with self.assertRaises(OSError):
            convert(self.src, self.dst, make_glue=mock.Mock(side_effect=OSError('no engines')))
        self.assertEqual(os.listdir(os.path.dirname(self.src)), ['map'])
        self.assertEqual(self._files(self.src), self.before)

    def test_the_command_says_why_it_stopped(self):
        with mock.patch('tool.convert_flexglue.convert', side_effect=OSError('no engines')), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            self.assertEqual(main([self.src, self.dst]), 1)
        self.assertIn('no engines', said.getvalue())

    def test_a_keyframe_with_neither_a_description_nor_an_image_is_named(self):
        with shelve.open(os.path.join(self.src, 'features')) as db:
            db['50'] = {'kpts': np.zeros((1, 4, 2))}
        with self.assertRaisesRegex(RuntimeError, 'keyframe 50 '):
            convert(self.src, self.dst, make_glue=_Glue)

    def test_the_copy_does_not_load_as_a_map_before_it_is_whole(self):
        seen = []

        class Glue(_Glue):
            def add_features(glue, *a, **k):  # noqa: N805 -- `self` is the test
                seen.append(os.path.exists(os.path.join(self.dst + '.partial', 'poses.npy')))
                return super().add_features(*a, **k)
        convert(self.src, self.dst, make_glue=Glue)
        self.assertEqual(seen, [False, False])
        self.assertTrue(os.path.exists(os.path.join(self.dst, 'poses.npy')))

    def test_a_full_map_needs_no_room_for_the_descriptions_it_drops(self):
        with shelve.open(os.path.join(self.src, 'features')) as db:
            for k in db:
                db[k] = {'kpts': np.zeros((1, 4, 2)), FEATURE_KEY: self.full}
        room = 4 * 600_000 + 1.1e9
        with mock.patch('tool.convert_flexglue.shutil.disk_usage', return_value=mock.Mock(free=room)):
            self.assertEqual(convert(self.src, self.dst), (4, 0))
            with self.assertRaisesRegex(RuntimeError, 'not enough free disk'):
                with mock.patch('tool.convert_flexglue.shutil.disk_usage', return_value=mock.Mock(free=1.001e9)):
                    convert(self.src, self.dst + '2')

    def test_it_refuses_an_existing_target_a_folder_that_is_no_map_and_a_copy_inside_it(self):
        with self.assertRaisesRegex(RuntimeError, 'exists'):
            convert(self.src, self.src, make_glue=_Glue)
        with self.assertRaisesRegex(RuntimeError, 'not a built map'):
            convert(os.path.dirname(self.src), self.dst, make_glue=_Glue)
        with self.assertRaisesRegex(RuntimeError, 'inside the map'):
            convert(self.src, os.path.join(self.src, 'copy'), make_glue=_Glue)
        self.assertEqual(os.listdir(os.path.dirname(self.src)), ['map'])


if __name__ == '__main__':
    unittest.main()

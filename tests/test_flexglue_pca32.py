"""The 32-component form older maps hold (flexglue_pca32): read as it was, beside the current
one, and never written. No TensorRT: describe() is stubbed."""
import unittest
from unittest import mock

import numpy as np

from tinynav.core import flexglue, flexglue_pca32
from tinynav.core.flexglue import (COMPACT_KEY, FEATURE_KEY, FlexGlueTRT, compress_description,
                                   expand_description, load_basis)


class _Stub(FlexGlueTRT):
    """FlexGlueTRT without engines: describe() returns a fixed value and counts calls."""

    def __init__(self, value):
        self._cache, self._basis_path, self._basis, self._warned_basis = {}, flexglue.BASIS_FILE, None, False
        self.value, self.described = value, 0

    def describe(self, image):
        self.described += 1
        return self.value


class OlderForm(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.value = {'features': rng.normal(size=(1, 256, 64, 64)).astype(np.float32), 'image_size': (544, 640)}
        self.old = compress_description(self.value, flexglue_pca32.basis())
        self.new = compress_description(self.value, load_basis())
        self.glue = _Stub(self.value)

    def _read(self, features):
        return self.glue._description(features, lambda: np.zeros((4, 4), np.uint8))['features']

    def test_the_basis_is_the_one_the_maps_name(self):
        self.assertEqual(flexglue_pca32.basis().id, 'a21a8ada7ba2')
        self.assertEqual(flexglue_pca32.basis().components.shape, (32, 256))

    def test_each_keyframe_of_a_map_is_read_in_the_form_it_holds(self):
        """A map part-way between the forms, or an older map with a newer layer."""
        want = {'old': expand_description(self.old, flexglue_pca32.basis())['features'],
                'new': expand_description(self.new, load_basis())['features']}
        self.assertFalse(np.array_equal(want['old'], want['new']))
        np.testing.assert_array_equal(self._read({flexglue_pca32.KEY: self.old}), want['old'])
        np.testing.assert_array_equal(self._read({COMPACT_KEY: self.new}), want['new'])
        np.testing.assert_array_equal(self._read({flexglue_pca32.KEY: self.old, COMPACT_KEY: self.new}), want['new'])
        self.assertEqual(self.glue.described, 0)

    def test_a_current_record_that_does_not_read_leaves_the_older_one(self):
        with mock.patch.object(flexglue.log, 'warning') as warned:  # no image is described, so nothing to say
            out = self._read({flexglue_pca32.KEY: self.old, COMPACT_KEY: {**self.new, 'basis': 'another'}})
        warned.assert_not_called()
        np.testing.assert_array_equal(out, expand_description(self.old, flexglue_pca32.basis())['features'])
        self.assertEqual(self.glue.described, 0)

    def test_without_its_basis_the_image_is_described(self):
        with mock.patch.object(flexglue_pca32, 'basis', side_effect=OSError('gone')):
            with self.assertLogs(flexglue.log, 'WARNING'):
                self.assertIs(self._read({flexglue_pca32.KEY: self.old}), self.value['features'])
        self.assertEqual(self.glue.described, 1)

    def test_it_is_never_written(self):
        out = self.glue.add_features({'kpts': 1}, np.zeros((4, 4), np.uint8), compact=True)
        self.assertEqual(set(out), {'kpts', COMPACT_KEY})
        self.assertEqual(out[COMPACT_KEY]['q'].shape, (4096, 128))
        self.assertNotIn(FEATURE_KEY, out)


if __name__ == '__main__':
    unittest.main()

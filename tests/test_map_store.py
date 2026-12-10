import os
import shelve
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tinynav.core.build_map_node import TinyNavDB



def _looper_depth(rng, shape=(48, 64)):
    """What looper_bridge_node publishes: the camera's uint16 mm over 1000, some of it
    saturated (65.535 m, just over 65535 when float32 multiplies it back)."""
    mm = rng.integers(0, 20000, size=shape).astype(np.uint16)
    mm[0, :3] = np.iinfo(np.uint16).max
    return mm.astype(np.float32) / 1000.0


def _round_trip(depth):
    """(what TinyNavDB stores for `depth`, what it reads back)."""
    with tempfile.TemporaryDirectory() as directory:
        db = TinyNavDB(directory, save_rgb=False)
        try:
            db.set_entry(1, depth=depth, embedding=np.ones(1), features={})
            stored = db.depths[1]
            restored, *_ = db.get_depth_embedding_features_images(1)
        finally:
            db.close()
    return stored, restored


def test_depth_on_a_mm_grid_comes_back_bit_identical():
    depth = _looper_depth(np.random.default_rng(0))
    stored, decoded = _round_trip(depth)
    assert stored.dtype == np.uint16 and stored.nbytes * 2 == depth.nbytes
    assert decoded.dtype == np.float32
    assert np.array_equal(decoded, depth)


def test_other_depth_within_half_a_millimetre():
    depth = np.random.default_rng(1).uniform(0.2, 30.0, size=(48, 64)).astype(np.float32)
    _, decoded = _round_trip(depth)
    assert np.abs(decoded - depth).max() <= 0.0005 + 1e-6


def test_unusable_depth_is_stored_as_none():
    depth = np.array([[np.nan, np.inf, -np.inf], [0.0, -1.0, 70.0], [65.535, 65.536, 1.0]], dtype=np.float32)
    _, decoded = _round_trip(depth)
    expected = np.array([[0, 0, 0], [0, 0, 0], [65.535, 0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(decoded, expected, atol=1e-6)


def test_descriptors_are_stored_as_fp16():
    values = np.array([0.5, -0.25], dtype=np.float32)
    with tempfile.TemporaryDirectory() as directory:
        db = TinyNavDB(directory, save_rgb=False)
        for key, dtype in enumerate((np.float32, np.float16)):
            db.set_entry(key, features={'descps': values.astype(dtype), 'scores': values})
        db.close()
        with shelve.open(os.path.join(directory, 'features'), flag='r') as raw:
            for key in range(2):
                assert raw[str(key)]['descps'].dtype == np.float16
                np.testing.assert_array_equal(raw[str(key)]['descps'], values)
                assert raw[str(key)]['scores'].dtype == np.float32


def test_float32_depth_of_an_older_map_is_refused():
    with tempfile.TemporaryDirectory() as directory:
        with shelve.open(os.path.join(directory, 'depths')) as raw:
            raw['1'] = np.ones((4, 4), dtype=np.float32)
        db = TinyNavDB(directory, is_scratch=False)
        try:
            db.set_entry(1, embedding=np.ones(1), features={})
            with pytest.raises(ValueError, match='rebuild the map'):
                db.get_depth_embedding_features_images(1)
        finally:
            db.close()


def test_a_reader_has_no_patch_tokens():
    with tempfile.TemporaryDirectory() as directory:
        reader = TinyNavDB(directory, is_scratch=False)
        assert reader.patch_tokens is None
        reader.close()
        assert not list(Path(directory).glob('patch_tokens*'))


def test_a_map_built_without_rgb_has_no_rgb_video():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as map_dir:
        stale = os.path.join(map_dir, 'rgb_images_db')
        os.makedirs(stale)
        db = TinyNavDB(map_dir, save_rgb=False)
        db.set_entry(1, rgb_image=frame, infra1_image=frame[..., 0])
        db.close()
        assert not os.path.exists(stale)


def test_a_map_built_with_rgb_keeps_it():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as map_dir:
        db = TinyNavDB(map_dir, save_rgb=True)
        db.set_entry(1, rgb_image=frame)
        db.close()
        assert os.path.exists(os.path.join(map_dir, 'rgb_images_db', 'video.mp4'))


def test_a_map_without_rgb_opens_for_reading():
    with tempfile.TemporaryDirectory() as map_dir:
        writer = TinyNavDB(map_dir, save_rgb=False)
        depth = _looper_depth(np.random.default_rng(7))
        writer.set_entry(1, depth=depth, embedding=np.ones(8), features={})
        writer.close()
        reader = TinyNavDB(map_dir, is_scratch=False)
        stored_depth, _, _, rgb_loader, _ = reader.get_depth_embedding_features_images(1)
        np.testing.assert_array_equal(stored_depth, depth)
        assert rgb_loader() is None
        reader.close()
        assert not os.path.exists(os.path.join(map_dir, "rgb_images_db"))


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'{name}: ok')

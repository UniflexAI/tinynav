import dbm
import os
import shelve
import sys
import tempfile
from pathlib import Path
from unittest import mock

import lz4.frame
import numpy as np
import pytest

from tinynav.core.build_map_node import TinyNavDB, decode_depth



def _looper_depth(rng, shape=(48, 64)):
    """What looper_bridge_node publishes: the camera's uint16 mm over 1000, some of it
    saturated (65.535 m, just over 65535 when float32 multiplies it back)."""
    mm = rng.integers(0, 20000, size=shape).astype(np.uint16)
    mm[0, :3] = np.iinfo(np.uint16).max
    return mm.astype(np.float32) / 1000.0


def _colmap_depth(map_dir, key):
    """The depth tool/convert_to_colmap_format.py builds its point cloud from."""
    with mock.patch.object(sys, 'path', [str(Path(__file__).parents[1] / 'tool'), *sys.path]):
        from convert_to_colmap_format import TinynavToColmapConverter
    np.save(f'{map_dir}/poses.npy', {key: np.eye(4)}, allow_pickle=True)
    for name, value in (('intrinsics', np.eye(3)), ('rgb_camera_intrinsics', np.eye(3)),
                        ('baseline', 0.05), ('T_rgb_to_infra1', np.eye(4))):
        np.save(f'{map_dir}/{name}.npy', value)
    converter = TinynavToColmapConverter(map_dir, f'{map_dir}/colmap')
    seen = []
    converter._depth_to_points3d = lambda depth, *_: seen.append(depth) or []
    try:
        converter._generate_points3d_from_depth([(0, key, 'image', np.eye(4), np.eye(4))], None, None)
    finally:
        converter.depths.close()
        converter.rgb_images.close()
    return seen[0]


def _round_trip(depth):
    """What TinyNavDB stores for `depth` reads back as: (through the getter, in the COLMAP export)."""
    with tempfile.TemporaryDirectory() as directory:
        db = TinyNavDB(directory, save_rgb=False)
        try:
            db.set_entry(1, depth=depth, embedding=np.ones(1), features={})
            restored, *_ = db.get_depth_embedding_features_images(1)
        finally:
            db.close()
        return restored, _colmap_depth(directory, 1)


def test_depth_on_a_mm_grid_comes_back_bit_identical():
    depth = _looper_depth(np.random.default_rng(0))
    for decoded in _round_trip(depth):
        assert decoded.dtype == np.float32
        assert np.array_equal(decoded, depth)


def test_other_depth_within_half_a_millimetre():
    depth = np.random.default_rng(1).uniform(0.2, 30.0, size=(48, 64)).astype(np.float32)
    for decoded in _round_trip(depth):
        assert np.abs(decoded - depth).max() <= 0.0005 + 1e-6


def test_unusable_depth_is_stored_as_none():
    depth = np.array([[np.nan, np.inf, -np.inf], [0.0, -1.0, 70.0], [65.535, 65.536, 1.0]], dtype=np.float32)
    expected = np.array([[0, 0, 0], [0, 0, 0], [65.535, 0, 1.0]], dtype=np.float32)
    for decoded in _round_trip(depth):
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


def _pack_as_273(depth):
    """What #273's encoder (TinyNavDB.pack_depth on hitomi/nav-tuning) stores: the depth of
    the maps on our robots."""
    mm = np.rint(np.asarray(depth, dtype=np.float64) * 1000.0)
    mm = np.where(np.isfinite(mm) & (mm > 0) & (mm <= np.iinfo(np.uint16).max), mm, 0)
    mm = mm.astype(np.uint16)
    return {'codec': 'u16mm-lz4', 'shape': mm.shape, 'data': lz4.frame.compress(np.ascontiguousarray(mm))}


#: A depth and what #273's encoder stored for it (hitomi/nav-tuning at bd39029c).
_TINY = np.array([[np.nan, np.inf, -1.0, 0.0, 0.0004], [0.0015, 1.0, 9.9995, 65.535, 70.0]], dtype=np.float32)
_TINY_BY_273 = {'codec': 'u16mm-lz4', 'shape': (2, 5), 'data': bytes.fromhex(
    '04224d1868401400000000000000a30f00000015000100a00200e8031027ffff000000000000')}


def test_stored_bytes_are_those_of_the_robots_maps():
    rng = np.random.default_rng(2)
    realsense = rng.uniform(0.2, 30.0, size=(544, 640)).astype(np.float32)
    realsense[::7, ::5] = 0.0
    realsense[1, :4] = [np.nan, np.inf, -1.0, 70.0]
    depths = [_looper_depth(rng, (544, 640)), realsense, np.asfortranarray(realsense), _TINY]
    with tempfile.TemporaryDirectory() as directory:
        db = TinyNavDB(directory, save_rgb=False)
        for key, depth in enumerate(depths):
            db.set_entry(key, depth=depth)
        db.close()
        with shelve.open(os.path.join(directory, 'reference')) as reference:
            for key, depth in enumerate(depths):
                reference[str(key)] = _pack_as_273(depth)
        with dbm.open(os.path.join(directory, 'depths'), 'r') as ours, \
                dbm.open(os.path.join(directory, 'reference'), 'r') as theirs:
            for key in range(len(depths)):
                assert ours[str(key)] == theirs[str(key)], key
        with shelve.open(os.path.join(directory, 'depths'), 'r') as raw:
            assert raw[str(len(depths) - 1)] == _TINY_BY_273
    expected = np.float32([[0, 0, 0, 0, 0], [2, 1000, 10000, 65535, 0]]) / np.float32(1000)
    assert np.array_equal(decode_depth(_TINY_BY_273, 'tiny'), expected)


def test_without_lz4_plain_uint16_reads_and_writers_and_packed_reads_name_lz4(monkeypatch):
    """Plain uint16 mm, as main + #272 stored it, reads with or without lz4."""
    depth = _looper_depth(np.random.default_rng(4))
    with tempfile.TemporaryDirectory() as directory:
        db = TinyNavDB(directory, save_rgb=False)
        db.set_entry(1, depth=depth, embedding=np.ones(1), features={})
        db.depths[2] = np.rint(depth.astype(np.float64) * 1000).astype(np.uint16)
        db.set_entry(2, embedding=np.ones(1), features={})
        db.close()
        monkeypatch.setitem(sys.modules, 'lz4', None)
        monkeypatch.setitem(sys.modules, 'lz4.frame', None)
        with tempfile.TemporaryDirectory() as empty, pytest.raises(ImportError, match='lz4'):
            TinyNavDB(empty, save_rgb=False)
        db = TinyNavDB(directory, is_scratch=False)
        try:
            assert np.array_equal(db.get_depth_embedding_features_images(2)[0], depth)
            with pytest.raises(ImportError, match='lz4'):
                db.get_depth_embedding_features_images(1)
        finally:
            db.close()
        assert np.array_equal(_colmap_depth(directory, 2), depth)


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
        with pytest.raises(ValueError, match='rebuild the map'):
            _colmap_depth(directory, 1)
    with pytest.raises(ValueError, match="codec 'other'"):
        decode_depth({'codec': 'other'}, directory)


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
    raise SystemExit(pytest.main([__file__, '-q']))

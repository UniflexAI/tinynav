import asyncio
import os
import shelve
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tinynav.core.build_map_node import TinyNavDB
from tool.slim_map import half_descriptors

TOOL = os.path.join(os.path.dirname(__file__), '..', 'tool', 'slim_map.py')


def _looper_depth(rng, shape=(48, 64)):
    """What looper_bridge_node publishes: the camera's uint16 mm over 1000, some of it
    saturated (65.535 m, just over 65535 when float32 multiplies it back)."""
    mm = rng.integers(0, 20000, size=shape).astype(np.uint16)
    mm[0, :3] = np.iinfo(np.uint16).max
    return mm.astype(np.float32) / 1000.0


def _superpoint(rng, n=32):
    descps = rng.standard_normal((1, n, 256)).astype(np.float16).astype(np.float32)
    return {'kpts': rng.random((1, n, 2), dtype=np.float32) * 100, 'descps': descps,
            'scores': rng.random((1, n), dtype=np.float32), 'mask': np.ones((1, n, 1), dtype=bool)}


def test_depth_on_a_mm_grid_comes_back_bit_identical():
    depth = _looper_depth(np.random.default_rng(0))
    stored = TinyNavDB.encode_depth(depth)
    assert stored.dtype == np.uint16 and stored.nbytes * 2 == depth.nbytes
    decoded = TinyNavDB.decode_depth(stored)
    assert decoded.dtype == np.float32
    assert np.array_equal(decoded, depth)


def test_other_depth_within_half_a_millimetre():
    depth = np.random.default_rng(1).uniform(0.2, 30.0, size=(48, 64)).astype(np.float32)
    assert np.abs(TinyNavDB.decode_depth(TinyNavDB.encode_depth(depth)) - depth).max() <= 0.0005 + 1e-6


def test_unusable_depth_is_stored_as_none():
    depth = np.array([[np.nan, np.inf, -np.inf], [0.0, -1.0, 70.0], [65.535, 65.536, 1.0]], dtype=np.float32)
    decoded = TinyNavDB.decode_depth(TinyNavDB.encode_depth(depth))
    expected = np.array([[0, 0, 0], [0, 0, 0], [65.535, 0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(decoded, expected, atol=1e-6)


def test_the_depths_shelf_reads_every_form_back_in_metres():
    """Packed, plain uint16 mm and legacy float32 alike, so a direct `db.depths[k]` reader
    (pilot's reloop) gets metres without decoding anything itself."""
    depth = _looper_depth(np.random.default_rng(13))
    with tempfile.TemporaryDirectory() as directory:
        TinyNavDB(directory, is_scratch=True).close()
        with shelve.open(os.path.join(directory, 'depths')) as raw:
            raw['1'] = TinyNavDB.pack_depth(depth)
            raw['2'] = TinyNavDB.encode_depth(depth)
            raw['3'] = depth
        db = TinyNavDB(directory, is_scratch=False)
        try:
            for key in (1, 2, 3):
                got = db.depths[key]
                assert got.dtype == np.float32 and np.array_equal(got.view(np.uint32), depth.view(np.uint32)), key
                assert TinyNavDB.decode_depth(got) is got, 'decode_depth must leave metres as they are'
        finally:
            db.close()


def test_code_that_predates_the_packing_fails_on_a_packed_depth_instead_of_misreading_it():
    packed = TinyNavDB.pack_depth(_looper_depth(np.random.default_rng(14)))
    v, u = np.array([1, 2]), np.array([3, 4])
    with pytest.raises((KeyError, TypeError)):
        packed[v, u]                               # pilot's pnp.unproject: depth[v, u]
    with pytest.raises(TypeError):
        np.asarray(packed, dtype=np.float32)
    with pytest.raises(TypeError):
        packed * 1.0


def test_depth_is_stored_lz4_packed_and_comes_back_bit_identical():
    # A scene, not noise: a floor receding to the top, a wall, and no depth where the sky is.
    mm = (np.add.outer(np.arange(544)[::-1] * 30, np.zeros(640, int)) + 400).astype(np.uint16)
    mm[:, 500:] = 2500
    mm[:120, :] = 0
    depth = mm.astype(np.float32) / 1000.0
    with tempfile.TemporaryDirectory() as directory:
        db = TinyNavDB(directory, is_scratch=True)
        db.set_entry(1, depth=depth, embedding=np.ones(1), features={})
        db.close()
        with shelve.open(os.path.join(directory, 'depths'), flag='r') as raw:
            stored = raw['1']
        assert isinstance(stored, dict) and len(stored['data']) < depth.nbytes // 2
        db = TinyNavDB(directory, is_scratch=False)
        try:
            restored, *_ = db.get_depth_embedding_features_images(1)
        finally:
            db.close()
        assert restored.dtype == np.float32 and np.array_equal(restored.view(np.uint32), depth.view(np.uint32))


def test_uint16_depth_written_unpacked_still_reads():
    depth = _looper_depth(np.random.default_rng(11))
    with tempfile.TemporaryDirectory() as directory:
        with shelve.open(os.path.join(directory, 'depths')) as raw:
            raw['1'] = TinyNavDB.encode_depth(depth)
        db = TinyNavDB(directory, is_scratch=False)
        try:
            db.set_entry(1, embedding=np.ones(1), features={})
            restored, *_ = db.get_depth_embedding_features_images(1)
        finally:
            db.close()
        assert np.array_equal(restored, depth)


def test_float32_depth_of_an_older_map_comes_back_as_it_is():
    depth = np.random.default_rng(2).uniform(0.2, 30.0, size=(4, 4)).astype(np.float32)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'depths')
        with shelve.open(path) as raw:
            raw['1'] = depth
        db = TinyNavDB(directory, is_scratch=False)
        try:
            db.set_entry(1, embedding=np.ones(1), features={})
            restored, *_ = db.get_depth_embedding_features_images(1)
            np.testing.assert_array_equal(restored, depth)
            db.set_entry(2, depth=depth)
        finally:
            db.close()
        with shelve.open(path, flag='r') as raw:
            assert TinyNavDB.unpack_depth(raw['2']).dtype == np.uint16
            np.testing.assert_array_equal(TinyNavDB.unpack_depth(raw['2']), TinyNavDB.encode_depth(depth))


def test_depth_off_the_mm_grid_reads_back_within_half_a_millimetre_the_ways_nav_reads_it():
    """Depth that is not on a mm grid (RealSense's), written as build_map_node writes a keyframe and
    read back as map_node and pilot's pnp read it (the getter) and as pilot's reloop does (db.depths)."""
    depth = np.random.default_rng(15).uniform(0.2, 40.0, size=(48, 64)).astype(np.float32)
    depth[0, :4] = (0.0, np.nan, -1.0, 70.0)         # no depth, and depth beyond uint16 mm: stored as 0
    usable = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
    with tempfile.TemporaryDirectory() as directory:
        writer = TinyNavDB(directory, save_rgb=False)
        writer.set_entry(7, depth=depth, embedding=np.ones(8), features={})
        writer.close()
        reader = TinyNavDB(directory, is_scratch=False)
        try:
            for got in (reader.get_depth_embedding_features_images(7)[0], reader.depths[7]):
                assert got.dtype == np.float32 and got.shape == depth.shape
                assert np.abs(got[usable] - depth[usable]).max() <= 0.0005 + 1e-6
                assert not got[~usable].any()
        finally:
            reader.close()


def test_without_lz4_an_older_map_reads_and_anything_packed_fails_saying_why(monkeypatch):
    depth = _looper_depth(np.random.default_rng(16))
    with tempfile.TemporaryDirectory() as directory:
        with shelve.open(os.path.join(directory, 'depths')) as raw:
            raw['1'], raw['2'], raw['3'] = depth, TinyNavDB.encode_depth(depth), TinyNavDB.pack_depth(depth)
        monkeypatch.setitem(sys.modules, 'lz4', None)
        monkeypatch.setitem(sys.modules, 'lz4.frame', None)
        reader = TinyNavDB(directory, is_scratch=False)
        try:
            assert np.array_equal(reader.depths[1], depth) and np.array_equal(reader.depths[2], depth)
            with pytest.raises(ImportError, match='lz4'):
                reader.depths[3]
            with pytest.raises(ImportError, match='lz4'):
                reader.set_entry(4, depth=depth)
        finally:
            reader.close()
        with pytest.raises(ImportError, match='lz4'):
            TinyNavDB(os.path.join(directory, 'scratch'))   # a writer (build_map_node, map_node's scratch db)
        assert not os.path.exists(os.path.join(directory, 'scratch'))


@pytest.mark.parametrize('stored, plan_io', [(np.float16, np.float32), (np.float32, np.float16)])
def test_descriptors_reach_lightglue_whatever_the_dtype_of_its_plan(stored, plan_io):
    """A new map's FP16 descriptors into a LightGlue plan built before FP16 I/O, and an older map's
    FP32 ones into one built with it (tinynav/models/Makefile): LightGlueTRT copies both into
    its bindings. No engine here, only that copy."""
    from tinynav.core.models_trt import LightGlueTRT
    n = 8
    descps = np.random.default_rng(17).standard_normal((1, n, 256)).astype(np.float16)
    kpts, mask, size = np.zeros((1, n, 2), np.float32), np.ones((1, n, 1), bool), np.array([64, 48])
    lightglue = LightGlueTRT.__new__(LightGlueTRT)
    bindings = [(kpts.shape, np.float32)] * 2 + [(descps.shape, plan_io)] * 2 + [(mask.shape, np.bool_)] * 2 + \
        [((2,), np.int32)] * 2 + [((1, 1), np.float32)]
    lightglue.inputs = [{'host': np.zeros(shape, dtype)} for shape, dtype in bindings]

    async def run_graph():
        return {'desc0': lightglue.inputs[2]['host'].copy()}
    lightglue.run_graph = run_graph
    desc = descps.astype(stored)
    out = asyncio.run(lightglue.infer(kpts, kpts, desc, desc, mask, mask, size, size))
    assert out['desc0'].dtype == plan_io
    np.testing.assert_array_equal(out['desc0'].astype(np.float32), descps.astype(np.float32))


def test_db_stores_the_descriptor_dtype_returned_by_the_model():
    with tempfile.TemporaryDirectory() as directory:
        db = TinyNavDB(directory, save_rgb=False)
        values = np.array([0.5, -0.25], dtype=np.float32)
        for key, dtype in enumerate((np.float32, np.float16)):
            db.set_entry(key, features={'descps': values.astype(dtype)})
        db.close()
        with shelve.open(os.path.join(directory, 'features'), flag='r') as raw:
            for key, dtype in enumerate((np.float32, np.float16)):
                descps = raw[str(key)]['descps']
                assert descps.dtype == dtype
                np.testing.assert_array_equal(descps, values)


def test_descriptors_exact_in_fp16_are_halved():
    features = _superpoint(np.random.default_rng(3))
    half = half_descriptors(features)
    assert half['descps'].dtype == np.float16
    assert np.array_equal(half['descps'].astype(np.float32), features['descps'])
    assert all(half[k] is features[k] for k in ('kpts', 'scores', 'mask'))


def test_descriptors_not_exact_in_fp16_stay_float32():
    features = _superpoint(np.random.default_rng(4))
    features['descps'] = features['descps'] + np.float32(1e-6)
    assert half_descriptors(features) is features


def test_halved_descriptors_are_left_alone():
    half = half_descriptors(_superpoint(np.random.default_rng(5)))
    assert half_descriptors(half) is half


def _write_old_map(map_dir, rng, n=5):
    np.save(os.path.join(map_dir, 'poses.npy'), {}, allow_pickle=True)
    depths, features = {}, {}
    with shelve.open(os.path.join(map_dir, 'depths')) as d, shelve.open(os.path.join(map_dir, 'features')) as f, \
            shelve.open(os.path.join(map_dir, 'embeddings')) as e:
        for i in range(n):
            key = str(1000 + i)
            depths[key] = d[key] = _looper_depth(rng)
            features[key] = f[key] = {**_superpoint(rng), 'flexglue_v0_1': {
                'features': rng.standard_normal((1, 8, 4, 4)).astype(np.float16), 'image_size': (64, 48)}}
            e[key] = rng.standard_normal(8).astype(np.float32)
    return depths, features


def _slim(map_dir, *args):
    # No pilot here, and a test container cannot see other containers' processes.
    return subprocess.run([sys.executable, TOOL, map_dir, '--pilot', 'none', '--no-open-check', *args],
                          check=True, capture_output=True, text=True).stdout


def test_slim_map_rewrites_a_map_and_keeps_what_it_holds():
    with tempfile.TemporaryDirectory() as map_dir:
        depths, features = _write_old_map(map_dir, np.random.default_rng(6))
        before = {f: os.path.getmtime(os.path.join(map_dir, f)) for f in os.listdir(map_dir)}

        _slim(map_dir, '--dry-run')
        assert {f: os.path.getmtime(os.path.join(map_dir, f)) for f in os.listdir(map_dir)} == before

        _slim(map_dir)
        assert sorted(os.listdir(map_dir)) == sorted([*before, 'depths_slim_prev.db', 'features_slim_prev.db']), \
            'files other than the two backups were added or left behind'
        with shelve.open(os.path.join(map_dir, 'depths'), flag='r') as d:
            assert sorted(d.keys()) == sorted(depths)
            for key, depth in depths.items():
                assert TinyNavDB.unpack_depth(d[key]).dtype == np.uint16
                assert np.array_equal(TinyNavDB.decode_depth(d[key]), depth)
        with shelve.open(os.path.join(map_dir, 'features'), flag='r') as f:
            for key, original in features.items():
                stored = f[key]
                assert stored['descps'].dtype == np.float16
                assert np.array_equal(stored['descps'].astype(np.float32), original['descps'])
                for k in ('kpts', 'scores', 'mask'):
                    assert np.array_equal(stored[k], original[k])
                assert np.array_equal(stored['flexglue_v0_1']['features'], original['flexglue_v0_1']['features'])
        assert 'read back right' in _slim(map_dir, '--drop-backups')
        assert sorted(os.listdir(map_dir)) == sorted(before), 'files were added or left behind'
        written = {f: os.path.getmtime(os.path.join(map_dir, f)) for f in os.listdir(map_dir)}

        assert '0/5 entries to re-encode' in _slim(map_dir)
        assert {f: os.path.getmtime(os.path.join(map_dir, f)) for f in os.listdir(map_dir)} == written


def test_slim_map_packs_a_map_slimmed_to_plain_uint16():
    with tempfile.TemporaryDirectory() as map_dir:
        depths, _ = _write_old_map(map_dir, np.random.default_rng(12))
        with shelve.open(os.path.join(map_dir, 'depths')) as d:
            for key, depth in depths.items():
                d[key] = TinyNavDB.encode_depth(depth)
        assert '5/5 entries to re-encode' in _slim(map_dir)
        with shelve.open(os.path.join(map_dir, 'depths'), flag='r') as d:
            for key, depth in depths.items():
                assert isinstance(d[key], dict)
                assert np.array_equal(TinyNavDB.decode_depth(d[key]), depth)


def test_discard_patch_tokens_survives_reopening():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        tokens = np.ones((2, 4), dtype=np.float32)
        writer = TinyNavDB(directory)
        writer.set_entry(1, patch_tokens=tokens)
        writer.close()
        reader = TinyNavDB(directory, is_scratch=False)
        np.testing.assert_array_equal(reader.patch_tokens[1], tokens)
        unrelated = path / 'patch_tokens.notes'
        unrelated.touch()
        assert reader.discard_patch_tokens() > 0
        assert reader.discard_patch_tokens() == 0
        reader.close()
        reopened = TinyNavDB(directory, is_scratch=False)
        assert 1 not in reopened.patch_tokens
        assert reopened.patch_tokens.keys() == []
        reopened.close()
        assert list(path.glob('patch_tokens*')) == [unrelated]
        backfill = TinyNavDB(directory, is_scratch=False)
        backfill.set_entry(2, patch_tokens=tokens)
        backfill.close()
        reader = TinyNavDB(directory, is_scratch=False)
        np.testing.assert_array_equal(reader.patch_tokens[2], tokens)
        reader.close()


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

"""The FlexGlue description a map stores, and tool/convert_flexglue.py. describe() is stubbed: no engines."""
import shelve

import numpy as np
import pytest

from tinynav.core import flexglue
from tinynav.core.flexglue import (LIVE_KEY, MAP_KEY, FlexGlueTRT, check_map_features, compress_description,
                                   expand_description, load_basis)
from tool import convert_flexglue
from tool.video_db import VideoDB

MEAN, COMPONENTS = load_basis()
# A record as maps hold it, of a 2x2 grid, and the description it stands for.
Q = (np.arange(4 * 128).reshape(4, 128) * 37 % 255 - 127).astype(np.int8)
Q[0] = 127
SCALE = ((1 + np.arange(128) % 7) / 1024).astype(np.float16)
RECORD = {'q': Q, 'scale': SCALE, 'shape': (1, 256, 2, 2), 'image_size': (544, 640), 'basis': '330cbb0cb78c'}
VALUE = {'features': (MEAN + (Q * SCALE.astype(np.float32)) @ COMPONENTS).T.reshape(1, 256, 2, 2), 'image_size': (544, 640)}


class Glue(FlexGlueTRT):
    def __init__(self):
        pass

    def describe(self, image):
        return {'features': np.full((1, 256, 2, 2), np.mean(image), np.float32), 'image_size': image.shape[1::-1]}


def test_the_record_maps_hold_is_written_and_read():
    record = compress_description(VALUE)
    assert list(record) == list(RECORD)
    np.testing.assert_array_equal(record['q'], Q, strict=True)
    np.testing.assert_allclose(record['scale'], SCALE, rtol=2e-3)  # FP16, rounded up
    assert record['scale'].dtype == np.float16
    assert [record[k] for k in ('shape', 'image_size', 'basis')] == [RECORD[k] for k in ('shape', 'image_size', 'basis')]
    restored = expand_description(RECORD)
    np.testing.assert_allclose(restored['features'], VALUE['features'], atol=1e-6)
    assert restored['features'].dtype == np.float32 and restored['image_size'] == (544, 640)


def test_a_full_grid_loses_only_the_int8_rounding_and_what_the_basis_leaves_out():
    coords = np.random.default_rng(1).normal(size=(4096, 128)).astype(np.float32)
    features = (MEAN + coords @ COMPONENTS).T.reshape(1, 256, 64, 64)
    record = compress_description({'features': features, 'image_size': (544, 640)})
    assert record['q'].nbytes + record['scale'].nbytes == 4096 * 128 + 256
    restored = expand_description(record)['features'][0].reshape(256, -1).T
    error = np.abs((restored - MEAN) @ COMPONENTS.T - coords)
    assert (error <= record['scale'].astype(np.float32) / 2 + 1e-5).all()


def test_which_description_a_match_uses():
    glue, image = Glue(), np.full((4, 6), 7, np.uint8)
    live = glue.add_features({'kpts': 0}, image)
    assert set(live) == {'kpts', LIVE_KEY}
    assert (glue._description(live, None)['features'] == 7).all()
    np.testing.assert_array_equal(glue._description({MAP_KEY: RECORD}, None)['features'],
                                  expand_description(RECORD)['features'])
    assert (glue._description({'kpts': 0}, lambda: image)['features'] == 7).all()  # a map built with LightGlue
    with pytest.raises(ValueError, match='basis other'):
        glue._description({MAP_KEY: {**RECORD, 'basis': 'other'}}, image)


def test_a_map_with_another_form_is_refused():
    check_map_features({'kpts': 0})
    check_map_features({'kpts': 0, MAP_KEY: RECORD})
    for other in ('flexglue_v0_1', 'flexglue_v0_1_pca32'):
        with pytest.raises(ValueError, match=f'{other}, .*tool.convert_flexglue'):
            check_map_features({'kpts': 0, other: {}})


def test_the_matcher_does_not_start_on_another_basis(tmp_path, monkeypatch):
    np.savez(tmp_path / f'{MAP_KEY}.npz', mean=MEAN, components=COMPONENTS[::-1])
    monkeypatch.setattr(flexglue, 'MODEL_DIR', tmp_path)
    monkeypatch.setattr(flexglue, 'load_basis', load_basis.__wrapped__)
    with pytest.raises(ValueError, match='is not basis'):
        FlexGlueTRT()


@pytest.fixture
def source(tmp_path):
    """Keyframes with no description, the full one, today's, and an earlier compact one."""
    source = tmp_path / 'map'
    video = VideoDB(str(source / 'infra1_images_db'), 'write')
    with shelve.open(str(source / 'features')) as store:
        for key, more in {9: {}, 20: {'flexglue_v0_1': VALUE}, 30: {MAP_KEY: RECORD}, 100: {'flexglue_v0_1_pca32': {}}}.items():
            video.write(key, np.full((48, 64), key, np.uint8))
            store[str(key)] = {'kpts': key, **more}
    video.close()
    (source / 'plugin').mkdir()
    (source / 'plugin' / 'features.json').write_text('kept')
    return source


def _files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob('*') if p.is_file()}


def test_convert(source, tmp_path, monkeypatch):
    monkeypatch.setattr(convert_flexglue, 'FlexGlueTRT', Glue)
    before = _files(source)
    convert_flexglue.convert(source, tmp_path / 'converted')
    with shelve.open(str(tmp_path / 'converted' / 'features'), 'r') as store:
        records = {int(key): store[key] for key in store}
    assert all(set(record) == {'kpts', MAP_KEY} and record['kpts'] == key for key, record in records.items())
    for key in (20, 30):
        np.testing.assert_array_equal(records[key][MAP_KEY]['q'], Q)
    for key in (9, 100):
        expected = compress_description(Glue().describe(np.full((48, 64), key, np.uint8)))
        restored = expand_description(records[key][MAP_KEY])['features']
        np.testing.assert_allclose(restored, expand_description(expected)['features'], atol=0.2 * key)
    assert _files(source) == before
    assert _files(tmp_path / 'converted')['plugin/features.json'] == b'kept'
    for bad in (tmp_path / 'converted', source / 'nested'):
        with pytest.raises(ValueError, match='output'):
            convert_flexglue.convert(source, bad)


def test_a_failed_conversion_publishes_nothing(source, tmp_path, monkeypatch):
    def no_engines():
        raise FileNotFoundError('no engines')
    monkeypatch.setattr(convert_flexglue, 'FlexGlueTRT', no_engines)
    with pytest.raises(FileNotFoundError):
        convert_flexglue.convert(source, tmp_path / 'converted')
    assert [p.name for p in tmp_path.iterdir()] == ['map']

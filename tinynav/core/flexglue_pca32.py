"""The compact form maps stored before flexglue.COMPACT_KEY kept 128 components: 32 of them,
~131 KB a keyframe. Only read, never written.

To drop it once no map holds it: delete this file, its basis in models/, its use in
flexglue._description, `map.flexglue_pca32` in pilot-nav.json (pilot imports this file where that is
declared), the README's sentence and tests/test_flexglue_pca32.py. Those maps' keyframes are then
described from their video, as any form flexglue does not know.
"""
from functools import lru_cache

from tinynav.core.flexglue import MODEL_DIR, expand_description, load_basis

KEY = 'flexglue_v0_1_pca32'
BASIS_FILE = MODEL_DIR / f'{KEY}.npz'


@lru_cache(maxsize=1)
def basis():
    return load_basis(BASIS_FILE)


def expand(record: dict) -> dict:
    """The describe()-shaped value a KEY record stands for (FP32)."""
    return expand_description(record, basis())

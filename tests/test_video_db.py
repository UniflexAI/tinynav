"""VideoDB returns the image that was written for a timestamp, whatever the read order."""
import random

import numpy as np
import pytest

from tool.video_db import VideoDB

SIZE = 64
FRAMES = 240
# Scene cuts. 45 and 130 follow the previous cut so closely that x264 writes an I-frame there that
# a seek does not land on. decord on FFmpeg 6 returned earlier frames after such a frame.
SCENES = (0, 30, 45, 110, 130, 190)
ORDERS = {
    "forward": range(FRAMES),
    "backward": range(FRAMES - 1, -1, -1),
    "every 7th": range(0, FRAMES, 7),
    "random": random.Random(0).sample(range(FRAMES), FRAMES),
}


def draw(i, gray):
    """Noise of the scene frame `i` belongs to, with `i` as eight black or white blocks on top."""
    scene = sum(cut <= i for cut in SCENES)
    image = np.random.default_rng(scene).integers(60, 200, (SIZE, SIZE), dtype=np.uint8)
    for bit in range(8):
        image[:16, 8 * bit:8 * bit + 8] = 255 if i >> bit & 1 else 0
    return image if gray else np.dstack([image, image, 255 - image])


def frame_number(image):
    image = image if image.ndim == 2 else image[..., 0]
    return sum(int(image[4:12, 8 * bit + 2:8 * bit + 6].mean() > 127) << bit for bit in range(8))


@pytest.fixture(params=[True, False], ids=["gray", "color"])
def video(tmp_path, request):
    writer = VideoDB(str(tmp_path / "video"), mode="write")
    for i in range(FRAMES):
        writer.write(1000 + i, draw(i, gray=request.param))
    writer.close()
    reader = VideoDB(str(tmp_path / "video"), mode="read")
    yield reader
    reader.close()


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS)
def test_read_returns_the_frame_written(video, order):
    assert [frame_number(video.read(1000 + i)) for i in order] == list(order)

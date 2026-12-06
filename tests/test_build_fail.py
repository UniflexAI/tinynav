"""A build that cannot make a map says why and saves nothing, rather than exiting 0 with an
empty map (no camera_info in the bag) or dying in VLAD on a TypeError (no colour stream)."""
import os
import types

import numpy as np
import pytest

from tinynav.core.atomic_write import fsync_tree
from tinynav.core.build_map_node import MapBuildError, check_buildable
from tinynav.core.vlad import train_vocabulary_streaming


def test_no_intrinsics_is_a_failure_that_names_the_camera_info():
    with pytest.raises(MapBuildError, match="no camera intrinsics.*camera_info"):
        check_buildable(None, 0)


def test_no_keyframe_is_a_failure_that_names_the_colour_stream():
    with pytest.raises(MapBuildError, match="0 keyframes.*colour"):
        check_buildable(np.eye(3), 0)


def test_intrinsics_and_a_keyframe_build():
    check_buildable(np.eye(3), 1)


def test_vlad_with_no_keyframe_says_so():
    with pytest.raises(ValueError, match="no keyframes"):
        train_vocabulary_streaming(lambda: iter(()))


def test_vlad_still_trains_on_tokens():
    rng = np.random.default_rng(0)
    frames = [rng.standard_normal((64, 8)).astype(np.float32) for _ in range(3)]
    centres = train_vocabulary_streaming(lambda: iter(frames), vocab_size=4, epochs=2)
    assert centres.shape == (4, 8)
    assert np.allclose(np.linalg.norm(centres, axis=1), 1.0, atol=1e-5)


def test_fsync_tree_syncs_every_file_and_directory(tmp_path, monkeypatch):
    (tmp_path / "infra1_images_db").mkdir()
    for name in ("poses.npy", "features.db", "infra1_images_db/video.mp4"):
        (tmp_path / name).write_bytes(b"x")
    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(os.readlink(f"/proc/self/fd/{fd}"))
                        or real_fsync(fd))
    (tmp_path / "gone.npy").symlink_to(tmp_path / "nowhere")    # not the build's: skipped
    fsync_tree(str(tmp_path))
    want = [os.path.normpath(tmp_path / p) for p in
            ("poses.npy", "features.db", "infra1_images_db/video.mp4", "infra1_images_db", "")]
    up = str(tmp_path)
    while os.path.dirname(up) != up:     # every directory above: pilot makes the map anew
        up = os.path.dirname(up)
        want.append(up)
    assert sorted(synced) == sorted(want)
    assert synced[-1] == "/"


def _unbuilt_node():
    """A BuildMapNode with no ROS behind it: only what save_mapping reads before it
    finds there is nothing to save."""
    from tinynav.core.build_map_node import BuildMapNode
    node = BuildMapNode.__new__(BuildMapNode)
    node.__dict__.update(_save_completed=False, _failure_said=False, K=None,
                         pose_graph_used_pose={})
    said = []
    node.get_logger = lambda: types.SimpleNamespace(error=said.append, info=lambda *_: None)
    return node, said


def test_a_build_that_cannot_make_a_map_says_why_once(monkeypatch):
    """The __main__ path and destroy_node both save: one "Map build failed" line."""
    from rclpy.node import Node
    monkeypatch.setattr(Node, "destroy_node", lambda self: None)
    node, said = _unbuilt_node()
    with pytest.raises(MapBuildError):
        node.save_mapping()
    node.destroy_node()
    assert said == ["Map build failed: " + str(_no_intrinsics())]


def test_destroy_node_lets_another_error_through_and_still_destroys(monkeypatch):
    from rclpy.node import Node
    destroyed = []
    monkeypatch.setattr(Node, "destroy_node", lambda self: destroyed.append(self))
    node, said = _unbuilt_node()

    def broken():
        raise OSError("disk full")
    node.save_mapping = broken
    with pytest.raises(OSError, match="disk full"):
        node.destroy_node()
    assert destroyed == [node] and said == []


def _no_intrinsics():
    with pytest.raises(MapBuildError) as e:
        check_buildable(None, 3)
    return e.value

"""Offline SuperPoint export checks. No ROS, TensorRT, CUDA or network required."""
import hashlib
import importlib.util
import os
import platform
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import onnx

from tinynav.models import quantize_superpoint as sp


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tinynav/models/superpoint_fp16_dynamic.onnx"


class SuperPointExport(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("tensorrt"), "TensorRT bindings not installed")
    def test_selection(self):
        from tinynav.core.models_trt import SuperPointTRT, TRTBase

        def capture(self, path):
            self.inputs = [{"shape": (1, 1, 320, 424)}]
            self.selected = path

        arch = platform.machine()
        name = "TINYNAV_SUPERPOINT_PRECISION"
        with patch.dict(os.environ), patch.object(TRTBase, "__init__", capture):
            os.environ.pop(name, None)
            self.assertEqual(SuperPointTRT().selected, f"/tinynav/tinynav/models/superpoint_fp16_dynamic_{arch}.plan")
            os.environ[name] = "int8"
            with patch.object(Path, "is_file", return_value=True):
                self.assertEqual(SuperPointTRT().selected, f"/tinynav/tinynav/models/superpoint_int8_{arch}.plan")
            with patch.object(Path, "is_file", return_value=False), self.assertRaises(FileNotFoundError):
                SuperPointTRT()
            os.environ[name] = "unsupported"
            with self.assertRaises(ValueError):
                SuperPointTRT()
            self.assertEqual(SuperPointTRT("custom.plan").selected, "custom.plan")

    def test_source_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "model.onnx"
            src.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
            with self.assertRaisesRegex(ValueError, "separate"):
                sp.export(src, folder, src, 0)
            with self.assertRaisesRegex(ValueError, "Git LFS"):
                sp.export(src, folder, folder / "out.onnx", 0)
            with self.assertRaisesRegex(ValueError, "No calibration"):
                sp.frames(folder)

    @unittest.skipUnless(SOURCE.is_file() and SOURCE.stat().st_size > 1000, "fetch the SuperPoint LFS file")
    def test_export_contract(self):
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime is optional")

        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "int8.onnx"
            sp.export(SOURCE, ROOT / "tests/data/realsense", result, steps=0)
            self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), sp.SOURCE_SHA256)
            graph = onnx.load(result).graph
            q = [n for n in graph.node if n.op_type == "QuantizeLinear"]
            self.assertEqual(len(q), 19)  # 10 per-channel kernels, 9 distinct inputs
            self.assertEqual(sum(any(a.name == "axis" and a.i == 0 for a in n.attribute) for n in q), 10)
            self.assertFalse(any(n.op_type == "ScatterND" for n in graph.node))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            session = ort.InferenceSession(str(result), opts, providers=["CPUExecutionProvider"])
            self.assertEqual([o.name for o in session.get_outputs()], ["kpts", "scores", "descps", "mask"])
            image = cv2.imread(str(ROOT / "tests/data/looper/left.png"), 0)
            for h, w in ((240, 272), (320, 424), (240, 424), (320, 272)):
                feed = {"image": cv2.resize(image, (w, h))[None, None],
                        "keypoint_threshold": np.array([[.0005]], np.float32)}
                xy, scores, desc, valid = session.run(None, feed)
                self.assertEqual((xy.shape, scores.shape, desc.shape, valid.shape),
                                 ((1, 512, 2), (1, 512), (1, 512, 256), (1, 512)))
                self.assertEqual(valid.dtype, np.bool_)
                self.assertTrue(all(np.isfinite(a).all() for a in (xy, scores, desc)))
                self.assertTrue(valid.any())
                self.assertTrue(np.all((xy[valid] >= 4) & (xy[valid] < [w - 4, h - 4])))
                np.testing.assert_allclose(np.linalg.norm(desc[valid], axis=-1), 1, atol=1e-4)
                feed["keypoint_threshold"].fill(2)
                self.assertFalse(session.run(["mask"], feed)[0].any())


if __name__ == "__main__":
    unittest.main()

"""Check a TensorRT 8.5 LightGlue plan against saved input tensors on its target Jetson."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


INPUT_NAMES = ("kpts0", "kpts1", "desc0", "desc1", "mask0", "mask1", "img_shape0", "img_shape1", "threshold")


def infer(trtexec, engine, fixture, output):
    inputs = [fixture / f"{name}.bin" for name in INPUT_NAMES]
    missing = [path for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing tensor files: {missing}")
    bindings = ",".join(f"{name}:{path}" for name, path in zip(INPUT_NAMES, inputs))
    result = subprocess.run(
        [
            trtexec, f"--loadEngine={engine}", f"--loadInputs={bindings}",
            "--warmUp=200", "--duration=0", "--iterations=20", f"--exportOutput={output}",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout)
    for line in result.stdout.splitlines():
        if "GPU Compute Time:" in line:
            print(line)

    tensors = {entry["name"]: entry["values"] for entry in json.loads(output.read_text())}
    return np.asarray(tensors["match_indices"]), np.asarray(tensors["score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--fixture", required=True, type=Path, help="Folder of LightGlue input .bin tensors")
    parser.add_argument("--masked-fixture", required=True, type=Path, help="Input folder with at least one empty mask")
    parser.add_argument("--reference", required=True, type=Path, help="NPZ of original ONNX match_indices and score")
    parser.add_argument("--trtexec", default="/usr/src/tensorrt/bin/trtexec")
    args = parser.parse_args()
    with np.load(args.reference) as reference:
        expected_indices = reference["match_indices"].reshape(512)
        expected_scores = reference["score"].reshape(512)
    if not np.any(expected_indices >= 0) or not np.isfinite(expected_scores).all():
        parser.error("The reference must contain at least one match and finite scores.")
    masks = [np.fromfile(args.masked_fixture / f"mask{i}.bin", dtype=np.bool_) for i in (0, 1)]
    if any(mask.size != 512 for mask in masks) or all(mask.any() for mask in masks):
        parser.error("The masked fixture must supply two 512-element masks with at least one all false.")

    with TemporaryDirectory(prefix="tinynav-lightglue-") as directory:
        indices, scores = infer(args.trtexec, args.engine, args.fixture, Path(directory) / "pair.json")
        masked_indices, masked_scores = infer(
            args.trtexec, args.engine, args.masked_fixture, Path(directory) / "masked.json"
        )

    changes = np.count_nonzero(indices.reshape(512) != expected_indices)
    print(f"Saved pair: {np.count_nonzero(indices >= 0)} matches, {changes} index differences, "
          f"max score error {np.max(np.abs(scores.reshape(512) - expected_scores)):.6g}")
    masked_matches = np.count_nonzero(masked_indices.reshape(512) >= 0)
    print(f"Masked pair: {masked_matches} matches, max score {np.max(np.abs(masked_scores.reshape(512))):.6g}")
    if changes or masked_matches or not np.isfinite(scores).all() or not np.isfinite(masked_scores).all():
        raise SystemExit("LightGlue regression check failed.")


if __name__ == "__main__":
    main()

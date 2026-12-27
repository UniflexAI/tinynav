"""Compare two Dinov2TRT plans on the same frames and time their CUDA graphs."""

import argparse
import asyncio

import cv2
import numpy as np
from cuda import cudart

from tinynav.core.models_trt import Dinov2TRT


def check(result):
    if result[0] != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(result[0])
    if len(result) == 2:
        return result[1]


def measure(model, count):
    start = check(cudart.cudaEventCreate())
    end = check(cudart.cudaEventCreate())
    try:
        check(cudart.cudaEventRecord(start, model.stream))
        for _ in range(count):
            check(cudart.cudaGraphLaunch(model.graph_exec, model.stream))
        check(cudart.cudaEventRecord(end, model.stream))
        check(cudart.cudaEventSynchronize(end))
        return check(cudart.cudaEventElapsedTime(start, end)) / count
    finally:
        check(cudart.cudaEventDestroy(start))
        check(cudart.cudaEventDestroy(end))


async def compare(reference, candidate, paths):
    models = [Dinov2TRT(reference), Dinov2TRT(candidate)]
    for path in paths:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read frame: {path}")
        (a, patches_a), (b, patches_b) = [await m.infer_global_and_patch_tokens(image) for m in models]
        cls = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        patches = np.sum(patches_a * patches_b, axis=1)
        if not np.isfinite(cls) or not np.isfinite(patches).all():
            raise ValueError(f"Invalid descriptor: {path}")
        print(f"{path}: CLS cosine {cls:.4f}, patch cosine mean {patches.mean():.4f}, min {patches.min():.4f}")

    # The last frame is already on the device. Alternate the order to reduce clock drift.
    for model in models:
        measure(model, 200)
    timings = [[], []]
    for i in range(60):
        for idx in (i % 2, 1 - i % 2):
            timings[idx].append(measure(models[idx], 100))
    for name, samples in zip((reference, candidate), timings):
        print(f"{name}: {np.median(samples):.4f} ms per inference (median of 60 x 100 CUDA graph launches)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("frames", nargs="+")
    args = parser.parse_args()
    asyncio.run(compare(args.reference, args.candidate, args.frames))

"""Fit the PCA basis flexglue.COMPACT_KEY records are written against, on maps' infrared images.

Every cell of the FlexGlue description (64x64 cells of 256 channels) of `--frames` images spread
over each map counts once: the mean, and the components that keep the most variance about it.
A map is written with its basis, so a shipped one is never refitted in place: a new one needs a
new key and file.

    python3 tinynav/models/fit_flexglue_basis.py OUT.npz MAP [MAP ...] [--frames 120]
"""
import argparse

import numpy as np

from tinynav.core.flexglue import FlexGlueTRT
from tool.video_db import VideoDB


def moments(glue, map_dir: str, frames: int):
    """(cells, their sum, their sum of outer products) over `frames` images of the map."""
    video = VideoDB(f'{map_dir}/infra1_images_db', 'read')
    stamps = sorted(video.ts_to_idx)
    n, total, outer = 0, 0.0, 0.0
    for i in np.linspace(0, len(stamps) - 1, min(frames, len(stamps))).astype(int):
        grid = glue.describe(video.read(stamps[i]))['features'][0]
        cells = grid.reshape(len(grid), -1).T.astype(np.float64)
        n, total, outer = n + len(cells), total + cells.sum(0), outer + cells.T @ cells
    video.close()
    return n, total, outer


def fit(stats, k: int):
    """(mean, the `k` components as rows, the share of the variance they keep) of summed moments."""
    n, total, outer = (sum(s) for s in zip(*stats))
    mean = total / n
    values, vectors = np.linalg.eigh(outer / n - np.outer(mean, mean))
    order = np.argsort(values)[::-1]
    components = vectors[:, order[:k]].T
    # An eigenvector's sign is arbitrary: its largest entry is positive here.
    components *= np.sign(components[np.arange(k), np.abs(components).argmax(axis=1)])[:, None]
    return mean, components, float(values[order[:k]].sum() / values.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out')
    parser.add_argument('maps', nargs='+')
    parser.add_argument('--frames', type=int, default=120, help='images taken from each map')
    parser.add_argument('--components', type=int, default=128)
    args = parser.parse_args()
    glue = FlexGlueTRT()
    stats = []
    for map_dir in args.maps:
        stats.append(moments(glue, map_dir, args.frames))
        print(f'{map_dir}: {stats[-1][0]} cells', flush=True)
    mean, components, kept = fit(stats, args.components)
    np.savez(args.out, mean=mean.astype(np.float32), components=components.astype(np.float32))
    print(f'{args.out}: {args.components} components keep {kept:.2%} of the variance')


if __name__ == '__main__':
    main()

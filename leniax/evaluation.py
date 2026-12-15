"""Shared evaluation grid for Lenia behavior clips, independent of the search axes."""

import numpy as np
from scipy.ndimage import label as label_components


def components(frame):
    """8-connected bright areas, including diagonal joins across the two seams."""
    labels, _ = label_components(frame > .5, structure=np.ones((3, 3)))
    for view in (labels, labels.T):
        for offset in (-1, 0, 1):
            top, bottom = view[0], np.roll(view[-1], offset)
            for i in np.flatnonzero((top != 0) & (bottom != 0) & (top != bottom)):
                a, b = view[0, i], view[-1, (i - offset) % view.shape[1]]
                if a != b:
                    labels[labels == b] = a
    sizes = np.bincount(labels.ravel())[1:]
    return (sizes >= 10).sum(), sizes.max(initial=0) / max(1, sizes.sum())


def evaluation_cell(clip, radius):
    """Use the 021 bright contours and 64-step change measure on samples four steps apart.

    Eight bins per axis give 4,096 cells. Map area in [0, 10 R²] by square
    root and perimeter²/area in [16, 1024] logarithmically, clipping outliers.
    Relative change and the largest connected area's share both span [0, 1].
    """
    x = clip[::2].astype(np.float32) / 255
    mask = x > .5
    area = mask.sum((1, 2))
    perimeter = sum(np.count_nonzero(mask != np.roll(mask, 1, axis=k), axis=(1, 2)) for k in (1, 2))
    roughness = np.mean(perimeter**2 / np.maximum(area, 1))
    change = np.abs(x[16:] - x[:-16]).sum((1, 2)) / np.maximum((x[16:] + x[:-16]).sum((1, 2)), 1e-12)
    bodies, largest = zip(*(components(frame) for frame in x[::8]))
    coords = [np.sqrt(area.mean() / (10 * radius**2)), np.log2(max(roughness, 16) / 16) / 6,
              change.mean(), np.mean(largest)]
    cell = tuple(np.clip(np.asarray(coords) * 8, 0, 7).astype(int))
    return cell, bodies[len(bodies) // 2] >= 2

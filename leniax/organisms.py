"""Extract interacting regions and follow their lineages on periodic Lenia worlds."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, sqrt

import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(eq=False)
class Region:
    """A component's sparse, unquantized state in source-world coordinates (y, x)."""

    shape: tuple[int, int]
    radius: float
    pixels: np.ndarray
    values: np.ndarray
    origin: np.ndarray
    extent: tuple[int, int]
    center: np.ndarray
    mass: float

    @property
    def area(self) -> int:
        return len(self.pixels)

    def crop_size(self, sizes: tuple[int, ...] = (128, 256, 512)) -> int | None:
        """Require a clear radius across each cut and on every side of the crop."""
        margin = ceil(self.radius)
        if any(length - span < margin for span, length in zip(self.extent, self.shape, strict=True)):
            return None
        needed = max(self.extent) + 2 * margin
        return min((s for s in sizes if s >= needed), default=None)

    def isolate(self, sizes: tuple[int, ...] = (128, 256, 512)) -> np.ndarray | None:
        """Center this component alone in the smallest suitable empty world."""
        side = self.crop_size(sizes)
        if side is None:
            return None
        y, x = ((self.pixels - self.origin) % self.shape + (side - np.asarray(self.extent)) // 2).T
        crop = np.zeros((len(self.values), side, side), dtype=self.values.dtype)
        crop[:, y, x] = self.values
        return crop


def _region(frame: np.ndarray, radius: float, pixels: np.ndarray) -> Region:
    shape = (frame.shape[1], frame.shape[2])
    origin = np.empty(2, dtype=int)
    for axis, length in enumerate(shape):
        # Cutting the largest empty interval also handles corners on rectangular tori.
        sites = np.flatnonzero(np.bincount(pixels[:, axis]))
        gap = np.argmax(np.diff(sites, append=sites[0] + length))
        origin[axis] = sites[(gap + 1) % len(sites)]
    local = (pixels - origin) % shape
    extent = local.max(axis=0) + 1
    values = frame[:, pixels[:, 0], pixels[:, 1]]
    weights = values.sum(axis=0, dtype=np.float64)
    center = (np.average(local, weights=weights, axis=0) + origin) % shape
    return Region(shape, radius, pixels, values, origin, (int(extent[0]), int(extent[1])), center, float(weights.sum()))


def _groups(pixels: np.ndarray, shape: tuple[int, int], radius: float, p: float) -> np.ndarray:
    """Label all connected components of the periodic radius graph without building its dense edges."""
    # Any sites in touching tiles are guaranteed neighbors, even at opposite
    # corners. Labeling these tiles first avoids quadratic work within dense blobs.
    limit = floor(radius) if p == np.inf else ceil(radius / sqrt(2)) - 1
    tile = max(1, (limit + 1) // 2)
    if radius < 1 or (radius == 1 and p == 2):
        return np.arange(len(pixels))
    grid = np.zeros(tuple(ceil(n / tile) for n in shape), dtype=bool)
    y, x = (pixels // tile).T
    grid[y, x] = True
    labels, count = label(grid, structure=np.ones((3, 3)) if limit else None)
    ids = labels[y, x] - 1
    if count == 1:
        return ids

    # Check the remaining edges (including seams) at exact site resolution.
    # Tile centers can differ from the sites by a half diagonal each.
    tiles = np.argwhere(grid)
    centers = np.minimum(tiles * tile + (tile - 1) / 2, np.asarray(shape) - 1)
    neighbors = cKDTree(centers, boxsize=shape).query_pairs(radius + (tile - 1) * sqrt(2), p=p, output_type="ndarray")
    pairs = labels[grid][neighbors] - 1
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if not len(pairs):
        return ids
    sites = np.split(pixels[np.argsort(ids, kind="stable")], np.cumsum(np.bincount(ids))[:-1])
    trees: dict[int, cKDTree] = {}
    edges = []
    for a, b in np.unique(np.sort(pairs), axis=0):
        if len(sites[a]) < len(sites[b]):
            a, b = b, a
        if a not in trees:
            trees[a] = cKDTree(sites[a], boxsize=shape)
        distance = trees[a].query(sites[b], p=p)[0].min()
        if distance < radius or (p == np.inf and distance == radius):
            edges.append((a, b))
    if not edges:
        return ids
    graph = coo_matrix((np.ones(len(edges)), np.asarray(edges).T), shape=(count, count))
    return connected_components(graph, directed=False)[1][ids]


def find_regions(
    frame: np.ndarray, radius: float, *, metric: str = "euclidean", threshold: float = 1e-7, min_area: int = 1
) -> list[Region]:
    """Group [channel, height, width] state by reach of the interaction kernel.

    Euclidean reach is strictly inside the kernel disk. The square baseline
    includes its boundary. Each faint site within reach of a detected core is
    assigned to its nearest core once, without bridging distinct components.
    """
    if frame.ndim != 3 or min(frame.shape) < 1:
        raise ValueError("Expected a nonempty [channel, height, width] frame")
    if metric not in ("euclidean", "square") or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected metric 'euclidean' or 'square' and a finite positive radius")
    if not np.isfinite(threshold) or threshold < 0 or min_area < 1:
        raise ValueError("Expected a nonnegative threshold and positive min_area")
    signal = frame[0] if len(frame) == 1 else frame.max(axis=0)
    if signal.max() <= threshold:
        return []
    pixels = np.argwhere(signal > 0)
    core = signal[pixels[:, 0], pixels[:, 1]] > threshold
    if len(pixels) < min_area or not core.any():
        return []
    p = np.inf if metric == "square" else 2.0
    shape = signal.shape
    if core.all():
        ids = _groups(pixels, shape, radius, p)
    else:
        seeds = pixels[core]
        ids = _groups(seeds, shape, radius, p)
        faint = pixels[~core]
        distance, nearest = cKDTree(seeds, boxsize=shape).query(faint, p=p)
        keep = distance <= radius if metric == "square" else distance < radius
        pixels = np.concatenate((seeds, faint[keep]))
        ids = np.concatenate((ids, ids[nearest[keep]]))
    counts = np.bincount(ids)
    if len(counts) == 1:
        return [_region(frame, radius, pixels)] if len(pixels) >= min_area else []
    parts = np.split(pixels[np.argsort(ids, kind="stable")], counts.cumsum()[:-1])
    return [_region(frame, radius, part) for part in parts if len(part) >= min_area]


@dataclass(frozen=True)
class Event:
    """Track IDs on each side of an ambiguous interaction."""

    step: int
    kind: str
    parents: tuple[int, ...]
    children: tuple[int, ...]


@dataclass(frozen=True)
class Proposal:
    """One representative state for validation, including its source identity."""

    track_id: int
    parents: tuple[int, ...]
    step: int
    region: Region
    frames: int


@dataclass
class _Track:
    proposal: Proposal
    latest: Region
    velocity: np.ndarray
    stability: float = -1.0

    def advance(self, step: int, elapsed: int, region: Region) -> None:
        shape = np.asarray(region.shape)
        self.velocity = ((region.center - self.latest.center + shape / 2) % shape - shape / 2) / elapsed
        # Prefer isolatable states, then similar mass in adjacent observations,
        # then the latest frame. Store at most two sparse states per track.
        stability = min(region.mass, self.latest.mass) / max(region.mass, self.latest.mass)
        self.latest = region
        prev = self.proposal
        if (region.crop_size() is not None, stability) >= (prev.region.crop_size() is not None, self.stability):
            self.stability = stability
            self.proposal = Proposal(prev.track_id, prev.parents, step, region, prev.frames + 1)
        else:
            self.proposal = Proposal(prev.track_id, prev.parents, prev.step, prev.region, prev.frames + 1)


def _links(previous: list[_Track], regions: list[Region], elapsed: int, shape: np.ndarray, radius: float) -> np.ndarray:
    """Propose links in both directions so that splits and merges remain visible."""
    if not previous or not regions:
        return np.zeros((len(previous), len(regions)), dtype=bool)
    shifts = np.array([t.velocity * elapsed for t in previous])
    old = [t.latest for t in previous]
    predicted = np.array([r.center for r in old]) + shifts
    delta = (np.array([r.center for r in regions]) - predicted[:, None] + shape / 2) % shape - shape / 2
    distance = np.linalg.norm(delta, axis=-1)
    # Intersect wrapped bounding boxes translated by the same prediction.
    a = np.array([r.extent for r in old])[:, None]
    b = np.array([r.extent for r in regions])
    start = (np.array([r.origin for r in old]) + shifts)[:, None]
    offset = (np.array([r.origin for r in regions]) - start) % shape
    overlap = np.minimum(b, np.maximum(a - offset, 0)) + np.minimum(a, np.maximum(offset + b - shape, 0))
    intersection = overlap.prod(axis=-1)
    iou = intersection / (a.prod(axis=-1) + b.prod(axis=-1) - intersection)
    mass = np.array([r.mass for r in old])[:, None] / np.array([r.mass for r in regions])
    similarity = np.minimum(mass, 1 / mass)
    gate = radius + (a + b).max(axis=-1) / 2
    # Keep the best credible edge of every parent AND every child. Ties
    # retain ambiguity rather than assigning by order of first active site.
    score = iou + similarity + np.maximum(1 - distance / gate, 0)
    score[(distance > gate) & (intersection == 0)] = 0
    return (score > 0) & ((score == score.max(axis=0)) | (score == score.max(axis=1, keepdims=True)))


class Tracker:
    """Follow one source world. A split or merger starts fresh child tracks.

    A merged group and its separated offspring can therefore be validated
    independently, even when the group fails its isolation test.
    """

    def __init__(self, shape: tuple[int, int], radius: float):
        if len(shape) != 2 or min(shape) < 1 or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Expected two positive dimensions and a positive radius")
        self.shape = shape
        self.radius = radius
        self.events: list[Event] = []
        self._step: int | None = None
        self._active: list[_Track] = []
        self._finished: list[Proposal] = []
        self._next_id = 0

    def update(self, step: int, regions: list[Region]) -> list[int]:
        """Observe one frame, including empty frames. Return IDs in input order."""
        if self._step is not None and step <= self._step:
            raise ValueError("Steps must increase strictly")
        if any(region.shape != self.shape for region in regions):
            raise ValueError("Region belongs to a different world shape")
        elapsed = step - self._step if self._step is not None else 0
        links = _links(self._active, regions, elapsed, np.asarray(self.shape), self.radius)
        continuing = links & (links.sum(axis=0) == 1) & (links.sum(axis=1, keepdims=True) == 1)
        new = []
        for j, region in enumerate(regions):
            parents = [self._active[i].proposal.track_id for i in np.flatnonzero(links[:, j])]
            if continuing[:, j].any():
                track = self._active[continuing[:, j].argmax()]
                track.advance(step, elapsed, region)
            else:
                track = _Track(Proposal(self._next_id, tuple(parents), step, region, 1), region, np.zeros(2))
                self._next_id += 1
            new.append(track)
        ids = [track.proposal.track_id for track in new]
        for i, old in enumerate(self._active):
            if not continuing[i].any():
                self._finished.append(old.proposal)
            children = tuple(ids[j] for j in np.flatnonzero(links[i]))
            if len(children) > 1:
                self.events.append(Event(step, "split", (old.proposal.track_id,), children))
                if len(old.proposal.parents) > 1:
                    self.events.append(Event(step, "collision", old.proposal.parents, children))
        for track in new:
            prop = track.proposal
            if prop.frames == 1 and len(prop.parents) > 1:
                self.events.append(Event(step, "merge", prop.parents, (prop.track_id,)))
        self._active = new
        self._step = step
        return ids

    def proposals(self, min_frames: int = 2) -> list[Proposal]:
        """Return a representative of each persistent lineage, including terminated tracks."""
        if min_frames < 1:
            raise ValueError("Expected at least one frame")
        all_tracks = self._finished + [t.proposal for t in self._active]
        return sorted((p for p in all_tracks if p.frames >= min_frames), key=lambda p: p.track_id)

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from leniax.organisms import Event, Tracker, find_regions


def test_square_baseline_and_strict_kernel_disk():
    frame = np.zeros((1, 48, 72), np.float32)
    # Distances from the origin on this torus are 5, sqrt(32), and sqrt(13).
    frame[0, 0, 0] = frame[0, -3, -4] = frame[0, -4, 4] = frame[0, 3, -2] = 1
    assert sorted(r.area for r in find_regions(frame, 5)) == [1, 1, 2]
    assert len(find_regions(frame, 5, metric="square")) == 1
    frame.fill(0)
    frame[0, 0, -5] = frame[0, 0, 0] = frame[0, 0, 5] = 1
    assert len(find_regions(frame, 5)) == 3
    assert len(find_regions(frame, 5, metric="square")) == 1


@pytest.mark.parametrize("metric", ["square", "euclidean"])
@pytest.mark.parametrize("radius", [1, 1.1, np.sqrt(2), 2, 4.5, 9, 13])
def test_tile_groups_match_exhaustive_periodic_graph(metric, radius):
    rng = np.random.default_rng(53)
    for shape in [(11, 23), (35, 27), (51, 103)]:
        frame = np.zeros((1, *shape), np.float32)
        frame.ravel()[rng.choice(frame.size, 60, replace=False)] = 1
        sites = np.argwhere(frame[0])
        d = np.abs(sites[:, None] - sites)
        d = np.minimum(d, shape - d)
        graph = (d.max(axis=-1) <= radius) if metric == "square" else (np.linalg.norm(d, axis=-1) < radius)
        count, labels = connected_components(graph, directed=False)
        expected = [sites[labels == k].tolist() for k in range(count)]
        actual = [r.pixels.tolist() for r in find_regions(frame, radius, metric=metric)]
        assert sorted(actual) == sorted(expected)


def test_recover_channels_and_exact_state_across_both_seams():
    rng = np.random.default_rng(24)
    blob = rng.random((3, 5, 7), dtype=np.float32)
    blob[:, 0, 0] = [0, 1e-12, 0.8]
    frame = np.zeros((3, 64, 117), np.float32)
    frame[:, :5, :7] = blob
    frame[1, 12, 14] = 0.9  # A separate component inside the eventual crop.
    expected = np.zeros((3, 32, 32), np.float32)
    expected[:, 13:18, 12:19] = blob
    for shift in [(0, 0), (-2, 0), (0, -4), (-2, -4), (31, 52)]:
        moved = np.roll(frame, shift, axis=(1, 2))
        regions = find_regions(moved, 7)
        moved.fill(0)
        assert len(regions) == 2
        region = max(regions, key=lambda r: r.area)
        assert region.extent == (5, 7)
        assert region.area == 35
        assert region.mass == pytest.approx(blob.sum(dtype=np.float64))
        mean = np.average(np.indices((5, 7)).reshape(2, -1), axis=1, weights=blob.sum(axis=0).ravel())
        np.testing.assert_allclose(region.center, (mean + shift) % frame.shape[1:])
        crop = region.isolate((32,))
        assert crop is not None and crop.dtype == np.float32
        np.testing.assert_array_equal(crop, expected)


def test_restore_faint_support_once_without_joining_bright_cores():
    frame = np.zeros((2, 32, 41), np.float32)
    frame[0, 7, -1] = frame[1, 7, 6] = 0.4
    frame[0, 7, 2:4] = 0.05  # A bridge closer to one or the other core.
    frame[1, 7, 0] = 1e-8  # Even this faint support is retained near a detected core.
    frame[0, 7, 16] = 0.04
    assert sorted(r.area for r in find_regions(frame, 5)) == [1, 5]
    regions = find_regions(frame, 5, threshold=0.1)
    assert sorted(r.area for r in regions) == [2, 3]
    assert sum(r.mass for r in regions) == pytest.approx(0.9)
    assert {tuple(p) for r in regions for p in r.pixels} == {(7, x) for x in (0, 2, 3, 6, 40)}
    assert [r.area for r in find_regions(frame, 5, threshold=0.1, min_area=3)] == [3]
    assert find_regions(frame, 5, threshold=0.5) == []


@pytest.mark.parametrize("width,size", [(102, 128), (103, 256), (230, 256), (231, 512), (486, 512), (487, None)])
def test_grow_crop_or_report_oversize(width, size):
    frame = np.zeros((1, 48, 710), np.float32)
    frame[0, 0, :width] = 0.25
    region, = find_regions(frame, 13)
    assert region.crop_size() == size
    crop = region.isolate()
    if size is None:
        assert crop is None
    else:
        assert crop is not None and crop.shape == (1, size, size)
        assert np.count_nonzero(crop[:, 13:-13, 13:-13]) == width


def test_empty_and_nonlocal_world():
    frame = np.zeros((1, 24, 36), np.float32)
    assert find_regions(frame, 5) == []
    frame[0, 0, :-5] = 1
    region, = find_regions(frame, 5)
    assert region.isolate((55, 42, 10)) is not None
    assert region.crop_size((55, 42, 10)) == 42
    frame[0, 0, -5] = 1
    region, = find_regions(frame, 5)
    assert region.isolate() is None
    frame.fill(1)
    region, = find_regions(frame, 5)
    assert region.isolate() is None


def _points(*points, radius=6):
    frame = np.zeros((1, 48, 72), np.float32)
    for y, x, value in points:
        frame[0, y, x] = value
    return find_regions(frame, radius)


def test_prediction_keeps_identity_through_seams_and_a_close_pass():
    tracker = Tracker((48, 72), 6)
    assert tracker.update(0, _points((2, 10, 1), (2, 32, 1))) == [0, 1]
    assert tracker.update(16, _points((2, 17, 1), (2, 25, 1))) == [0, 1]
    assert tracker.update(32, _points((2, 18, 1), (2, 24, 1))) == [1, 0]
    assert tracker.update(80, _points((2, 45, 1), (2, 69, 1))) == [0, 1]
    assert tracker.events == []
    assert [p.frames for p in tracker.proposals()] == [4, 4]
    tracker.update(96, [])
    assert tracker.update(112, _points((2, 45, 1))) == [2]
    assert len(tracker.proposals()) == 2
    assert len(tracker.proposals(min_frames=1)) == 3


def test_mass_resolves_equidistant_matches():
    tracker = Tracker((48, 72), 6)
    assert tracker.update(0, _points((10, 6, 1), (10, 14, 0.1))) == [0, 1]
    assert tracker.update(16, _points((6, 10, 0.1), (14, 10, 1))) == [1, 0]
    assert tracker.events == []


def test_track_contact_and_retry_after_separation():
    tracker = Tracker((48, 72), 6)
    ids = []
    for step, offset in enumerate((4, 3, 2, 2, 3, 4)):
        ids.append(tracker.update(step, _points((7, 20 - offset, 1), (7, 20 + offset, 1))))
    assert ids == [[0, 1], [0, 1], [2], [2], [3, 4], [3, 4]]
    assert tracker.events == [
        Event(2, "merge", (0, 1), (2,)),
        Event(4, "split", (2,), (3, 4)),
        Event(4, "collision", (0, 1), (3, 4)),
    ]
    proposals = tracker.proposals()
    assert [(p.step, p.parents) for p in proposals] == [(1, ()), (1, ()), (3, (0, 1)), (5, (2,)), (5, (2,))]
    assert [p.region.area for p in proposals] == [1, 1, 2, 1, 1]


def test_choose_stable_representative_and_retain_earlier_isolatable_frame():
    tracker = Tracker((48, 72), 6)
    for step, value in enumerate((0.3, 0.4, 0.4, 0.1)):
        tracker.update(step, _points((0, 0, value)))
    assert tracker.proposals()[0].step == 2
    for step in (4, 5):
        tracker.update(step, _points(*[(0, x, 1) for x in range(72)]))
    proposal, = tracker.proposals()
    assert proposal.frames == 6
    assert proposal.step == 2


def test_reject_invalid_parameters_and_inconsistent_observations():
    frame = np.zeros((1, 32, 32), np.float32)
    with pytest.raises(ValueError):
        find_regions(frame[0], 5)
    for kwargs in (dict(metric="bad"), dict(min_area=0), dict(threshold=-1)):
        with pytest.raises(ValueError):
            find_regions(frame, 5, **kwargs)
    with pytest.raises(ValueError):
        Tracker((48, 72), 0)
    tracker = Tracker((72, 48), 6)
    tracker.update(1, [])
    with pytest.raises(ValueError):
        tracker.update(1, [])
    with pytest.raises(ValueError):
        tracker.update(2, _points((0, 1, 1)))
    with pytest.raises(ValueError):
        tracker.proposals(min_frames=0)

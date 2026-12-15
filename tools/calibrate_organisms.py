"""Check organism extraction against previously frozen single-channel v1 controls."""

import argparse
import csv
import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from leniax.organisms import Tracker, find_regions

REFERENCE = Path("experiments/023_organism_discovery/reference")
R = 13
CADENCE = 16
CLASSES = ("stationary", "moving", "deforming", "multipart")
PLACEMENTS = ("center", "horizontal", "vertical", "corner", "pair")
METHODS = [(metric, threshold) for metric in ("euclidean", "square") for threshold in (1e-7, 0.1)]


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source_class(row):
    """Stratify by pilot measurements, before any new replay or extraction."""
    if row["multipart"] == "True":
        return "multipart"
    if not row["speed"]:
        return "deforming"
    return "moving" if float(row["speed"]) > 0 else "stationary"


def candidates(pilot_rows):
    """Alternate source rules within each category to favor a variety of rules."""
    pool = defaultdict(lambda: defaultdict(list))
    rng = np.random.default_rng(2301)
    for row in pilot_rows:
        if row["cell"]:
            split = "evaluation" if int(row["rule"]) % 2 else "tuning"
            pool[split, source_class(row)][row["rule"]].append(row)
    for (split, category), rules in sorted(pool.items()):
        for items in rules.values():
            rng.shuffle(items)
        rows = []
        while len(rows) < 24 and any(rules.values()):
            for rule in rng.permutation(sorted(rules)):
                if rules[rule]:
                    rows.append(rules[rule].pop())
        for row in rows[:24]:
            yield dict(split=split, category=category, **{key: row[key] for key in ("seed", "mode", "id", "rule", "m", "s")})


def parameters(rows):
    return np.array([[row["m"], row["s"]] for row in rows], dtype=np.float32)


def trajectory(states, params, steps, cadence):
    from leniax.discovery import observe

    _, frames = observe(states[:, None, None], params, steps, cadence)
    return np.asarray(frames[:, :, 0, 0]).swapaxes(0, 1)


def validate(states, params):
    """Check the same two replay milestones as the screening experiment."""
    from leniax.discovery import localized, replay

    x = states[:, None]
    results = []
    for steps in (1024, 3072):
        x, _ = replay(x, params, steps)
        results.append(np.array([localized(frame) for frame in np.asarray(x)]))
    return np.stack(results, axis=1)


def build(pilot, out):
    """Optional regeneration from the original, unquantized pilot states."""
    from leniax.discovery import localized

    observed = read_csv(pilot / "objects.csv")
    rows = list(candidates(observed))
    states = []
    for row in rows:
        with np.load(pilot / "states" / f"{row['seed']}_{row['mode']}.npz") as files:
            states.append(files[f"state_{row['id']}"])
    states = np.stack(states)
    params = parameters(rows)
    passed = validate(states, params).all(axis=1)
    clips = trajectory(states, params, 512, CADENCE)
    counts = Counter()
    keep = []
    for i, row in enumerate(rows):
        key = (row["split"], row["category"])
        if counts[key] < 8 and passed[i] and all(map(localized, clips[i])):
            keep.append(i)
            counts[key] += 1
    if len(keep) != 64:
        raise RuntimeError(f"Not enough localized pilot controls {counts}")
    rows = [rows[i] for i in keep]
    states, clips = states[keep], clips[keep]
    ids, contacts = make_contacts(states, clips, rows)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sources.csv", rows)
    np.savez_compressed(out / "controls.npz", states=states, clips=clips, contact_ids=ids, contacts=contacts)
    with np.load(pilot / "example_worlds.npz") as worlds:
        large = [next(row for row in observed if row["rule"] == name.split("_rule")[1]) for name in worlds.files]
        np.savez_compressed(out / "large.npz", names=worlds.files, frames=np.stack(list(worlds.values())), params=parameters(large))


def center(frame):
    y, x = np.nonzero(frame > 1e-7)
    return np.average([y, x], axis=1, weights=frame[y, x])


def shift(frame, target):
    return np.roll(frame, np.rint(target - center(frame)).astype(int), axis=(0, 1))


def make_contacts(states, clips, rows):
    """Aim pairs of identical movers at each other with varying impact parameters."""
    pairs = []
    for i, row in enumerate(rows):
        if row["category"] != "moving":
            continue
        delta = center(clips[i, 0]) - center(states[i])
        if np.linalg.norm(delta) < 4:
            continue
        direction = delta / np.linalg.norm(delta)
        normal = np.array([direction[1], -direction[0]])
        for offset in (0, 10, 20, 24):
            offset_xy = -42 * direction + offset / 2 * normal
            a = shift(states[i], 64 + offset_xy)
            b = shift(states[i, ::-1, ::-1], 64 - offset_xy)
            pairs.append((i, a + b))
    np.random.default_rng(2302).shuffle(pairs)
    ids, sources = zip(*pairs[:24])
    x = np.stack(sources)
    trajectories = trajectory(x, parameters(rows)[list(ids)], 128, 8)
    return ids, np.concatenate((x[:, None], trajectories), axis=1)


def contact_sheets(directory, clips):
    """Export raw clips without source labels, thresholds or tracker overlays."""
    import matplotlib.pyplot as plt

    directory.mkdir(exist_ok=True, parents=True)
    for i in range(0, len(clips), 8):
        fig, axes = plt.subplots(8, 13, figsize=(15, 9.5))
        for j, axis in enumerate(axes):
            for k, ax in enumerate(axis):
                ax.set_xticks([])
                ax.set_yticks([])
                if i + j < len(clips):
                    ax.imshow(clips[i + j, k + 4], vmin=0, vmax=1, cmap="gray", interpolation="nearest")
                if k == 0:
                    ax.set_ylabel(i + j, rotation=0, labelpad=14)
                if j == 0:
                    ax.set_title((k + 4) * 8)
        fig.subplots_adjust(left=0.03, right=0.996, bottom=0.006, top=0.96, wspace=0.035, hspace=0.035)
        fig.savefig(directory / f"sheet-{i}.png")
        plt.close(fig)


def scene(clip, name):
    """Translate the entire torus to put its step-256 peak on the requested seam.

    The two-copy tiling is an exact solution on a double-width torus. The
    empty interval at least 2R wide ensures independence at every observation.
    Label sites by following the middle of the occupied interval on the ring.
    """
    h, w = clip.shape[-2:]
    pivot = clip[256 // CADENCE - 1]
    peak = pivot * np.roll(pivot, 1, axis=0) * np.roll(pivot, 1, axis=1)
    anchor = np.unravel_index(peak.argmax(), (h, w))
    target = np.array([0 if name in ("corner", "horizontal") else h // 2, 0 if name in ("corner", "vertical") else w // 2])
    previous = w // 2
    for frame in np.roll(clip, target - anchor, axis=(1, 2)):
        if name == "pair":
            occupied = np.flatnonzero(frame.max(axis=0) > 0)
            gaps = np.diff(occupied, append=occupied[0] + w)
            gap = gaps.argmax()
            width = w + 1 - gaps[gap]
            if width > w - 2 * R:
                raise ValueError("The copies are not cleanly separated")
            midpoint = occupied[(gap + 1) % len(occupied)] + (width - 1) / 2
            previous += (midpoint - previous + w / 2) % w - w / 2
            frame = np.tile(frame, (1, 2))
            copy = ((np.arange(2 * w) - previous + w / 2) % (2 * w) >= w).astype(np.uint8)
            labels = (frame > 0) * (1 + copy)
        else:
            labels = (frame > 0).astype(np.uint8)
        yield frame, labels


def score_scene(clip, placement, metric, threshold):
    """A recovery needs one pure region retaining all original active sites."""
    n = 2 if placement == "pair" else 1
    tracker = Tracker((clip.shape[-2], clip.shape[-1] * n), R)
    matches = {}
    ids = defaultdict(set)
    split, merge = False, False
    for index, (frame, labels) in enumerate(scene(clip, placement), start=1):
        step = index * CADENCE
        regions = find_regions(frame[None], R, metric=metric, threshold=threshold)
        tracks = tracker.update(step, regions)
        pieces = Counter()
        sizes = np.bincount(labels.ravel())
        for region, tid in zip(regions, tracks):
            owners = np.unique(labels[tuple(region.pixels.T)])
            pieces.update(owners)
            if len(owners) > 1:
                merge = True
                continue
            owner = int(owners[0])
            if region.area == sizes[owner]:
                matches[step, tid] = owner
                ids[tid].add(owner)
        split |= any(count > 1 for count in pieces.values())
    proposals = tracker.proposals()
    selected = {}
    for p in proposals:
        owner = matches.get((p.step, p.track_id))
        if owner and len(ids[p.track_id]) == 1:
            crop = p.region.isolate()
            if crop is not None:
                selected.setdefault(owner, (p.step, crop[0]))

    def hits(steps):
        return len({owner for (step, _), owner in matches.items() if step in steps})

    return dict(
        planted=n,
        step256=hits((256,)),
        snapshots=hits((64, 128, 256, 512)),
        proposals=len(selected),
        split=int(split),
        merge=int(merge),
        switched=int(any(len(x) > 1 for x in ids.values())),
    ), selected


def score_pattern(task):
    idx, row, clip, metric, threshold = task
    records, crops = [], {}
    for placement in PLACEMENTS:
        result, selected = score_scene(clip, placement, metric, threshold)
        records.append(result)
        for step, crop in selected.values():
            # Equivalent translations must isolate exactly the same float pixels.
            if (idx, step) in crops:
                np.testing.assert_array_equal(crops[idx, step], crop)
            crops[idx, step] = crop
    totals = {key: sum(r[key] for r in records) for key in ("planted", "step256", "snapshots", "proposals")}
    issues = {key: max(r[key] for r in records) for key in ("split", "merge", "switched")}
    record = dict(index=idx, panel=row["split"], category=row["category"], metric=metric, threshold=threshold, **totals, **issues)
    return record, crops


def interaction(clip, metric, threshold):
    """Score event transitions at the same 16-step sampling used on plants."""
    tracker = Tracker(clip.shape[-2:], R)
    for i, frame in enumerate(clip[::2]):
        regions = find_regions(frame[None], R, metric=metric, threshold=threshold)
        tracker.update(i * CADENCE, regions)
    return tracker, len(regions)


def compare_contacts(reference, out, ids, clips, params):
    labels = read_csv(reference / "labels.csv")
    predictions, tracks = [], []
    for metric, threshold in METHODS:
        for i, (row, source, clip) in enumerate(zip(labels, ids, clips, strict=True)):
            if int(row["scene"]) != i:
                raise ValueError("Contact labels and clips differ in order")
            tracker, count = interaction(clip, metric, threshold)
            events = Counter(e.kind for e in tracker.events)
            expected = int(row["outcome"] == "separate")
            scored = row["outcome"] != "ambiguous"
            predictions.append(
                dict(
                    scene=i,
                    source=source,
                    metric=metric,
                    threshold=threshold,
                    groups=count,
                    merges=events["merge"],
                    splits=events["split"],
                    collisions=events["collision"],
                    match=int(events["merge"] == 1 and events["split"] == events["collision"] == expected and count == int(row["groups_at_128"]))
                    if scored
                    else "",
                )
            )
            if (metric, threshold) == METHODS[0]:
                tracks.extend((dict(scene=i, source=source), p) for p in tracker.proposals())
    replay_tracks(tracks, params, "source", out / "contact_tracks.csv")
    write_csv(out / "contacts.csv", predictions)
    return predictions


def replay_tracks(tracks, params, key, path):
    if not tracks:
        return
    crops = np.stack([p.region.isolate()[0] for _, p in tracks])
    checks = validate(crops, params[[row[key] for row, _ in tracks]])
    records = []
    for (row, p), (early, late) in zip(tracks, checks):
        records.append(
            dict(**row, track=p.track_id, step=p.step, parents=" ".join(map(str, p.parents)), frames=p.frames, live1024=int(early), live4096=int(late))
        )
    write_csv(path, records)


def split_audit(indices, clips, params, out):
    """Replay both sides of apparent fragmentation without changing the planted labels."""
    tracks = []
    for i in indices:
        tracker = Tracker(clips.shape[-2:], R)
        for j, (frame, _) in enumerate(scene(clips[i], "center"), start=1):
            tracker.update(j * CADENCE, find_regions(frame[None], R))
        tracks.extend((dict(index=i), p) for p in tracker.proposals())
    replay_tracks(tracks, params, "index", out / "split_tracks.csv")


def stress_cases(reference):
    """Keep expanding fields and oversize groups separate from known positives."""
    negatives = np.zeros((3, 128, 128), np.float32)
    negatives[1, 64, 64] = 1
    negatives[2, 57:72, 57:72] = 0.6
    params = np.array([[0.17, 0.015], [0.17, 0.015], [0.1, 0.08]], np.float32)
    for name, state, p in zip(("empty", "decay", "growth"), negatives, params):
        yield name, state, p
    with np.load(reference / "large.npz") as data:
        for name, world, p in zip(data["names"], data["frames"], data["params"]):
            for region in find_regions(world[None], R):
                if max(region.extent) + 2 * R > 128:
                    yield name, region.isolate()[0], p


def stress(reference, out):
    rows = []
    for name, state, params in stress_cases(reference):
        early, late = validate(state[None], params[None])[0]
        rows.append(dict(case=name, crop=state.shape[0], sites=np.count_nonzero(state), live1024=int(early), live4096=int(late)))
    # Synthetic group exceeds the largest supported crop, with clear margins in the source world.
    line = np.zeros((1, 128, 1024), np.float32)
    line[0, 64, :487] = 1
    (region,) = find_regions(line, R)
    if region.isolate() is not None:
        raise AssertionError("Oversize group was silently truncated")
    rows.append(dict(case="oversize", crop="", sites=region.area, live1024="", live4096=""))
    write_csv(out / "stress.csv", rows)
    return all(not r["live4096"] for r in rows[:3])


def confirm(crops, states, params, out):
    """Deduplicate identical placements and verify every selected crop in isolation."""
    initial = validate(states, params)
    larger = validate(np.pad(states, ((0, 0), (64, 64), (64, 64))), params)
    metrics = [dict(index=i, live1024=int(a), live4096=int(b), larger1024=int(c), larger4096=int(d)) for i, ((a, b), (c, d)) in enumerate(zip(initial, larger))]
    write_csv(out / "persistence.csv", metrics)
    checks = validate(np.stack(list(crops.values())), params[[k[0] for k in crops]])
    write_csv(out / "proposals.csv", [dict(index=i, step=step, live1024=int(a), live4096=int(b)) for (i, step), (a, b) in zip(crops, checks)])
    # The frozen float frames are identical across machines. Keep backend-specific
    # replay sensitivity separate from detection against these known positives.
    for name, trial in (("controls", initial), ("larger controls", larger), ("selected crops", checks)):
        early, late = trial.sum(axis=0)
        print(f"{name} localized at 1024 and 4096 steps = {early}/{len(trial)}, {late}/{len(trial)}", flush=True)
        if not trial.all():
            misses = np.flatnonzero(~trial.all(axis=1))
            keys = list(crops) if name == "selected crops" else list(range(len(trial)))
            print("Replay failures", [keys[i] for i in misses], flush=True)
    return all(trial.all(axis=1).mean() >= .95 for trial in (initial, checks))


def summarize(records):
    results = []
    for metric, threshold in METHODS:
        for panel in ("tuning", "evaluation"):
            for category in ("all", *CLASSES):
                group = [
                    r
                    for r in records
                    if r["metric"] == metric and r["threshold"] == threshold and r["panel"] == panel and (category == "all" or r["category"] == category)
                ]
                totals = {key: sum(row[key] for row in group) for key in ("planted", "step256", "snapshots", "proposals", "split", "merge", "switched")}
                complete = sum(row["planted"] == row["proposals"] for row in group)
                results.append(dict(metric=metric, threshold=threshold, panel=panel, category=category, patterns=len(group), complete=complete, **totals))
    return results


def gates(summary, predictions):
    """Wilson intervals are descriptive. Apply thresholds to observed proportions."""
    from scipy.stats import binomtest

    held = next(r for r in summary if (r["metric"], r["threshold"]) == METHODS[0] and r["panel"] == "evaluation" and r["category"] == "all")
    scored = [r for r in predictions if (r["metric"], r["threshold"]) == METHODS[0] and r["match"] != ""]
    cases = [
        ("recovered_all_placements", held["complete"], held["patterns"], True),
        ("apparent_split", held["split"], held["patterns"], False),
        ("distant_merge", held["merge"], held["patterns"], False),
        ("contact_agreement", sum(r["match"] for r in scored), len(scored), True),
    ]
    for name, count, total, positive in cases:
        ci = binomtest(count, total).proportion_ci(method="wilson")
        passed = count >= 0.95 * total if positive else count <= 0.05 * total
        yield dict(
            measure=name,
            count=count,
            total=total,
            lower95=round(ci.low, 4),
            upper95=round(ci.high, 4),
            criterion=">=0.95" if positive else "<=0.05",
            passed=int(passed),
        )


def benchmark(reference, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    sources = read_csv(reference / "sources.csv")
    params = parameters(sources)
    with np.load(reference / "controls.npz") as data:
        states, clips = data["states"], data["clips"]
        ids, contacts = data["contact_ids"], data["contacts"]
    records, crops = [], {}
    tasks = ((i, row, clips[i], *method) for method in METHODS for i, row in enumerate(sources))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for record, selected in pool.map(score_pattern, tasks):
            records.append(record)
            for key, crop in selected.items():
                np.testing.assert_array_equal(crops.setdefault(key, crop), crop)
    write_csv(out / "planted.csv", records)
    summary = summarize(records)
    write_csv(out / "summary.csv", summary)
    print("Replaying selected crops and controls", flush=True)
    verified = confirm(crops, states, params, out)
    split_audit([r["index"] for r in records if r["split"] and (r["metric"], r["threshold"]) == METHODS[0]], clips, params, out)
    negatives = stress(reference, out)
    predictions = compare_contacts(reference, out, ids, contacts, params)
    results = list(gates(summary, predictions))
    write_csv(out / "gates.csv", results)
    for result in results:
        print(result)
    if not verified or not negatives or not all(row["passed"] for row in results):
        raise SystemExit("Planted control, contact or isolation check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=Path("outputs/organism-calibration"))
    parser.add_argument("--workers", type=int, default=4)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--pilot", type=Path, help="Regenerate fixtures only, using the original pilot directory")
    actions.add_argument("--blind", type=Path, help="Export blinded contact sheets only, to this directory")
    args = parser.parse_args()
    if args.pilot:
        build(args.pilot, args.reference)
    elif args.blind:
        with np.load(args.reference / "controls.npz") as data:
            contact_sheets(args.blind, data["contacts"])
    else:
        benchmark(args.reference, args.output, args.workers)


if __name__ == "__main__":
    main()

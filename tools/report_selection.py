"""Report equal-time and equal-area discovery on the five selection seeds."""

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from tools import select_organisms as selection

PHASES = ("gains", "starts", "extraction")
METRICS = tuple(selection.stats(selection.Collection(), 0., 0))
CUTS = tuple(f"{cut}_{name}" for cut in ("timed", "area") for name in METRICS)
DIFFS = ("missed_cells", "gained_cells", "missed_pairs", "gained_pairs")


def check_timeline(data, shard, budget):
    if data["budget"] != budget or data["shard"] != shard:
        raise ValueError("Mismatched budget or shard")
    previous = 0.
    for i, cut in enumerate(data["checkpoints"], 1):
        if cut["evaluations"] != i * selection.BATCH or not previous < cut["seconds"] < math.inf:
            raise ValueError("Missing or invalid batch checkpoint")
        previous = cut["seconds"]
    if not previous or previous < budget:
        raise ValueError("Trial ended before the time budget")


def calibration(root, shards):
    rows = []
    for shard in range(shards):
        data = json.loads((root / f"calibration-{shard}.json").read_text())
        check_timeline(data, shard, 0.)
        if selection.stored_recipe(data) != selection.REFERENCE:
            raise ValueError("Expected pilot calibration")
        times = {f"seconds_{cut['evaluations']}": cut["seconds"] for cut in data["checkpoints"]}
        rows.append(dict(shard=shard, seed=data["seed"], warm_seconds=data["warm_seconds"], **times))
    # The runner checks for seed 600 and a complete 512-rule panel on each shard.
    return rows, selection.time_budget(root, shards)


def collect(root, shards):
    timings, budget = calibration(root, shards)
    baselines, runs = {}, []
    for phase in PHASES:
        designs = selection.recipes(phase, root)
        for i, (recipe, seed) in enumerate(selection.trial_order(designs)):
            data = selection.read_trial(root, recipe, seed)
            check_timeline(data, i % shards, budget)
            try:
                timed, area = selection.cutpoints(data)
            except StopIteration as error:
                raise ValueError("Missing equal-area checkpoint") from error
            row = dict(id=selection.identifier(recipe), phase=phase, width=recipe.shape[1], height=recipe.shape[0],
                       starts=recipe.starts, initializer=recipe.initializer, schedule=recipe.schedule, extraction=recipe.extraction,
                       seed=seed, shard=data["shard"], budget=budget, warm_seconds=data["warm_seconds"])
            for cut, metrics in (("timed", timed), ("area", area)):
                row.update({f"{cut}_{k}": metrics[k] for k in METRICS})
            pairs = {(rule, cell) for count, rule, cell, _ in data["visits"] if count <= area["evaluations"]}
            cells = {cell for _, cell in pairs}
            if (len(cells), len(pairs)) != (area["cells"], area["pairs"]):
                raise ValueError(f"Incomplete visit log for {row['id']} seed {seed}")
            row.update(dict.fromkeys(DIFFS))
            if recipe.extraction == "track":
                baselines[recipe, seed] = cells, pairs
            else:
                old_cells, old_pairs = baselines[replace(recipe, extraction="track"), seed]
                row.update(missed_cells=len(old_cells - cells), gained_cells=len(cells - old_cells),
                           missed_pairs=len(old_pairs - pairs), gained_pairs=len(pairs - old_pairs))
            runs.append(row)
    return timings, runs


def check_designs(designs):
    """Check the phase structure on CSV replay without reselecting finalists."""
    gains = set(selection.recipes("gains", None))
    if set(designs) != set(PHASES) or designs["gains"] != gains:
        raise ValueError("Incomplete selection panel")
    small = {replace(r, starts=32) for r in designs["starts"]}
    allowed = {replace(selection.LAYOUTS[0], schedule=g) for g in selection.GAINS}
    if len(small) != 1 or not small <= allowed or designs["starts"] != {replace(r, starts=n) for r in small for n in (8, 16)}:
        raise ValueError("Expected eight and sixteen starts on one small-world recipe")
    paired = {replace(r, extraction="track") for r in designs["extraction"]}
    expected = {replace(r, extraction=e) for r in paired for e in ("early", "four")}
    if len(paired) != 2 or not paired <= (gains | designs["starts"]) - {selection.REFERENCE} or designs["extraction"] != expected:
        raise ValueError("Expected paired extraction controls for both finalists")


def summarize(runs):
    """Verify the panel again on CSV replay, then average across paired seeds."""
    groups = defaultdict(dict)
    designs = defaultdict(set)
    if len({row["budget"] for row in runs}) != 1:
        raise ValueError("Missing runs or inconsistent budgets")
    for row in runs:
        recipe = selection.Recipe((row["height"], row["width"]), row["starts"], row["initializer"], row["schedule"], row["extraction"])
        if row["id"] != selection.identifier(recipe) or row["seed"] in groups[recipe]:
            raise ValueError("Mismatched or duplicate trial")
        required = ("budget", "warm_seconds", *CUTS) + (DIFFS if recipe.extraction != "track" else ())
        if any(row[k] is None or not 0 <= row[k] < math.inf for k in required):
            raise ValueError("Missing or invalid measurement")
        if row["area_evaluations"] * recipe.sites != 512 * selection.REFERENCE.sites:
            raise ValueError("Incorrect source area")
        if not 0 <= row["timed_seconds"] <= row["budget"] < math.inf:
            raise ValueError("Incorrect time cut")
        designs[row["phase"]].add(recipe)
        groups[recipe][row["seed"]] = row
    check_designs(designs)
    results = []
    for recipe, seeds in groups.items():
        if set(seeds) != set(selection.SEEDS):
            raise ValueError(f"Incomplete seeds for {selection.identifier(recipe)}")
        first = seeds[selection.SEEDS[0]]
        summary = {k: first[k] for k in ("id", "phase", "width", "height", "starts", "initializer", "schedule", "extraction", "budget")}
        for name in ("warm_seconds", *CUTS, *DIFFS):
            value = None if name in DIFFS and recipe.extraction == "track" else round(mean(row[name] for row in seeds.values()), 4)
            summary[f"mean_{name}"] = value
        results.append(summary)
    return results


def choose(rows):
    """Freeze a tracked recipe within 5% of peak coverage, favoring fresh rules."""
    tracked = [row for row in rows if row["extraction"] != "four"]
    peak = max(row["mean_timed_cells"] for row in tracked)
    eligible = [row for row in tracked if 100 * row["mean_timed_cells"] >= 95 * peak]
    return min(eligible, key=lambda row: (-row["mean_timed_fresh_rules"], row["mean_area_seconds"]))


def read_runs(path):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for name in ("width", "height", "starts", "seed", "shard", "budget", "warm_seconds", *CUTS, *DIFFS):
            convert = float if name == "budget" or name.endswith("_seconds") else int
            row[name] = convert(row[name]) if row[name] else None
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, path):
    """Compare coverage at both cuts and the cost of reaching equal area."""
    rows = sorted(rows, key=lambda r: r["extraction"] == "four")
    budget = rows[0]["budget"]
    ink, blue, rust, gray = "#183041", "#006994", "#BA501F", "#506476"
    fig = Figure(figsize=(12.5, 8.8))
    fig.text(.025, .948, "Behavioral coverage by source budget", color=ink, fontsize=21, weight="bold")
    fig.text(.025, .907, "Mean distinct cells over five seeds", fontsize=12, color=gray)
    fig.text(.36, .907, f"●  Equal time  ({budget:.2f} s)", fontsize=12, color=blue, weight="bold")
    fig.text(.60, .907, "◆  Equal area  (268,435,456 sites)", fontsize=12, color=rust, weight="bold")
    for x, title in zip((.025, .14, .225, .305, .41, .687, .736, .80),
                        ("Worlds", "Texture", "Gains", "Tracking", "Confirmed cells", "Time", "Area", "Equal-area seconds")):
        fig.text(x, .85, title, fontsize=11, color=ink, weight="bold")

    cells = fig.add_axes((.41, .144, .255, .685))
    cost = fig.add_axes((.80, .144, .133, .685))
    for ax in (cells, cost):
        ax.set_ylim(len(rows) + .5, -.5)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.tick_params(length=0, labelcolor=gray, labelsize=10)
        ax.grid(axis="x", color="#e5eaee")
        ax.set_axisbelow(True)
    cost.axvline(budget, ls="--", lw=1.3, color=blue, zorder=3)
    cost.set_xlim(0, max(budget, max(row["mean_area_seconds"] for row in rows)) * 1.03)

    for i, row in enumerate(rows):
        y = i + int(row["extraction"] == "four")
        fy = .829 - (y + .5) * .685 / (len(rows) + 1)
        if i == len(rows) - 2:
            fig.text(.025, fy + .685 / (len(rows) + 1), "Four snapshots without lineage", va="center", color=rust, weight="bold", fontsize=11)
        size = f"{row['width']}²" if row["width"] == row["height"] else f"{row['width']} × {row['height']}"
        labels = (f"{row['starts']} × {size}", row["initializer"].capitalize(), row["schedule"].capitalize(),
                  {"track": "512 steps", "early": "256 steps", "four": "None"}[row["extraction"]])
        for x, title in zip((.025, .14, .225, .305), labels):
            fig.text(x, fy, title, fontsize=10, color=ink, va="center")
        t, a = row["mean_timed_cells"], row["mean_area_cells"]
        cells.plot([t, a], [y, y], lw=2, color="#a7bbc4")
        cells.plot(t, y, "o", color=blue, ms=9)
        cells.plot(a, y, "D", color=rust, ms=6, mec="white", mew=.7)
        for x, value, color in ((.716, t, blue), (.765, a, rust)):
            fig.text(x, fy, f"{value:.1f}", ha="right", va="center", fontsize=11, color=color, weight="bold")
        seconds = row["mean_area_seconds"]
        cost.barh(y, seconds, height=.48, color="#9ac0c7")
        fig.text(.977, fy, f"{seconds:.1f}", ha="right", va="center", color=ink, fontsize=10)
    fig.text(.025, .058, "The dashed line marks the time budget. Timed coverage includes only batches completed within it.", color=gray, fontsize=11)
    fig.text(.025, .029, "Four-snapshot controls cannot distinguish prior mergers or track repeated observations.", color=gray, fontsize=11)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Selection output directory or runs.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("Expected a positive number of shards")
    if args.root.is_file():
        timings, runs = [], read_runs(args.root)
    else:
        timings, runs = collect(args.root, args.shards)
    rows = summarize(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    if timings:
        write_csv(args.out / "calibration.csv", timings)
    if args.root.resolve() != (args.out / "runs.csv").resolve():
        write_csv(args.out / "runs.csv", runs)
    write_csv(args.out / "summary.csv", rows)
    plot(rows, args.out / "summary.png")
    print("Selected", choose(rows)["id"])


if __name__ == "__main__":
    main()

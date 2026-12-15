"""Summarize the matched-area initialization screen from run folders or runs.csv.

Ranks use mean confirmed cell counts at equal area. The CSV's mean_seconds
includes compilation and warmup costs from the end-to-end run.
"""

import argparse
import csv
import json
import math
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

SCREEN = Path(__file__).resolve().parents[1] / "experiments/023_organism_discovery/screen.csv"
METRICS = (
    "rules", "proposals", "confirmed", "groups", "successful_rules", "cells", "rule_cells", "archive_bins",
    "stationary", "moving", "multipart", "multi_cell_worlds", "archived_cells", "fresh_cells",
    "archived_successful_rules", "fresh_successful_rules", "audited_rules", "audit_cells",
    "audit_extra", "snapshot_cells", "four_cells", "dense_cells", "audit_pairs", "dense_pairs", "extra_pairs",
    "missed_pairs", "archive_cells", "archive_bins_64", "changed", "same_cell_coverage", "multi_worlds",
    "large", "faint_confirmed", "same_step_worlds", "nonadjacent_worlds", "seconds",
)


def read_run(root, trial, records):
    """Retain the rule count of a shortened run, excluding its outcomes from comparison."""
    try:
        if records is None:
            data = json.loads((root / trial["id"] / "summary.json").read_text())
        else:
            if trial["id"] not in records:
                return {}
            data = records[trial["id"]]
        rules = int(str(data["rules"]))
        if rules != int(trial["known_rules"]) + int(trial["new_rules"]):
            return {"rules": rules}
        for name, value in trial.items():
            if str(data[name]) != value:
                raise ValueError(f"Expected {name}={value}, got {data[name]}")
        for name in METRICS:
            data[name] = float(data[name]) if name == "seconds" else int(str(data[name]))
            if not math.isfinite(data[name]) or data[name] < 0:
                raise ValueError(f"Invalid {name}")
    except FileNotFoundError:
        return {}
    except (ValueError, TypeError, KeyError) as error:
        warnings.warn(f"Ignoring incomplete or incompatible {trial['id']} ({error})", stacklevel=2)
        return {}
    return data


def aggregate(root):
    """Return all settings, including incomplete ones, and the validated per-seed runs."""
    records = None
    if root.is_file():
        records = {}
        with root.open(newline="") as source:
            for record in csv.DictReader(source):
                if record["id"] in records:
                    raise ValueError(f"Duplicate trial {record['id']}")
                records[record["id"]] = record
    groups = defaultdict(dict)
    valid = []
    with SCREEN.open(newline="") as source:
        for trial in csv.DictReader(source):
            key = trial["width"], trial["height"], trial["starts"], trial["initializer"], trial["spacing_R"]
            run = read_run(root, trial, records)
            groups[key][trial["seed"]] = run
            if "cells" in run:
                valid.append(run)
    rows = []
    for (width, height, starts, initializer, spacing), runs in groups.items():
        done = [run for run in runs.values() if "cells" in run]
        complete = len(done) == len(runs)
        row = dict(width=width, height=height, starts=starts, initializer=initializer, spacing_R=spacing,
                   status="complete" if complete else "incomplete", complete_seeds=len(done), rank=None, layout_rank=None)
        for seed, run in runs.items():
            row[f"rules_{seed}"] = run.get("rules")
            row[f"cells_{seed}"] = run.get("cells")
        for name in METRICS:
            row[f"mean_{name}"] = round(mean(run[name] for run in done), 4) if complete else None
        rows.append(row)
    ranked = [row for row in rows if row["status"] == "complete"]
    for row in ranked:
        better = [other for other in ranked if other["mean_cells"] > row["mean_cells"]]
        row["rank"] = 1 + len(better)
        row["layout_rank"] = 1 + sum(other["width"] == row["width"] for other in better)
    return rows, valid


def plot(rows, path):
    """Show the mean and individual seeds together, leaving incomplete settings uncolored."""
    seeds = [key.removeprefix("cells_") for key in rows[0] if key.startswith("cells_")]
    layouts = list(dict.fromkeys((r["starts"], r["width"], r["height"]) for r in rows))
    recipes = list(dict.fromkeys((r["initializer"], r["spacing_R"]) for r in rows))
    peak = max(1, *(row["mean_cells"] or 0 for row in rows))
    palette = LinearSegmentedColormap.from_list("coverage", ["#edf6fa", "#98d4cd", "#237d7b", "#064b53"])
    ink = "#142f43"
    fig = Figure(figsize=(10, 8.6), facecolor="white")
    ax = fig.add_axes((0.195, 0.106, 0.78, 0.723), xlim=(0, len(layouts)), ylim=(len(recipes), 0))
    ax.set_axis_off()
    fig.text(.025, .94, "Confirmed behavior cells per seed", fontsize=21, weight="bold", color=ink)
    fig.text(.025, .9, "Mean over three seeds with individual counts below in seed order " + ", ".join(seeds), fontsize=12, color=ink)
    for i, (starts, width, height) in enumerate(layouts):
        size = f"{width}²" if width == height else f"{width} × {height}"
        ax.text(i + .5, -.28, f"{starts} × {size}", ha="center", va="center", fontsize=13, weight="bold", color=ink)
    for j, (recipe, spacing) in enumerate(recipes):
        label = "Pilot" if recipe == "pilot" else f"{recipe.capitalize()}   {spacing}R"
        ax.text(-.09, j + .5, label, ha="right", va="center", fontsize=12, color=ink)
    for row in rows:
        x = layouts.index((row["starts"], row["width"], row["height"]))
        y = recipes.index((row["initializer"], row["spacing_R"]))
        value = row["mean_cells"]
        fill = "#f2f3f5" if value is None else palette(value / peak)
        color = "#65717e" if value is None else ("white" if value / peak > .62 else "#081e2e")
        title = f"{row['complete_seeds']}/{len(seeds)} complete" if value is None else f"{value:.1f}"
        counts = [row[f"cells_{seed}"] for seed in seeds]
        detail = "    ".join("–" if count is None else str(count) for count in counts)
        ax.add_patch(Rectangle((x + .01, y + .03), .98, .94, fc=fill))
        ax.text(x + .5, y + .34, title, ha="center", va="center", fontsize=12 if value is None else 15, weight="bold", color=color)
        ax.text(x + .5, y + .73, detail, ha="center", va="center", fontsize=11, color=color)
    complete = sum(r["status"] == "complete" for r in rows)
    progress = f"{complete} of {len(rows)} settings complete."
    if complete < len(rows):
        progress += " Gray entries lack a full panel and are unranked."
    else:
        progress += " Each cell is credited once even if several organisms reach it."
    fig.text(.025, .055, progress, fontsize=11, color=ink)
    fig.text(.025, .026, "Each seed covers 512 rules at 524,288 source sites per rule. R = 13 pixels. Darker tiles mean more cells.", fontsize=10, color=ink)
    fig.savefig(path, dpi=160)


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    if not rows:
        with SCREEN.open(newline="") as source:
            columns = [*next(csv.reader(source)), *METRICS]
    with path.open("w", newline="") as table:
        writer = csv.DictWriter(table, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="Destination for runs.csv, summary.csv and summary.png")
    args = parser.parse_args()
    if not args.root.exists():
        parser.error(f"Missing input {args.root}")
    rows, runs = aggregate(args.root)
    dest = args.out or (args.root.parent if args.root.is_file() else args.root)
    dest.mkdir(parents=True, exist_ok=True)
    if args.root.resolve() != (dest / "runs.csv").resolve():
        write_csv(dest / "runs.csv", runs)
    write_csv(dest / "summary.csv", rows)
    plot(rows, dest / "summary.png")


if __name__ == "__main__":
    main()

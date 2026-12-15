"""Experiment 025. Run matched evolutionary searches and audit the final archives."""

import argparse
import csv
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ALGORITHMS = {"map_elites": "qd_map_elites.py", "cma_me": "qd_cmame.py"}
SEEDS = (701, 702, 703, 704, 705)
BUDGET = 256
BATCH_SIZE = 16


def trials():
    for i, seed in enumerate(SEEDS):
        for algorithm in (reversed(ALGORITHMS) if i % 2 else ALGORITHMS):
            yield algorithm, seed


def run_searches(source, output, version):
    """Time the same CLI a user runs, including compilation, without atlas generation."""
    for algorithm, seed in trials():
        target = output / version / f"{algorithm}-{seed}"
        timing = target / "timing.json"
        if timing.exists():
            saved = json.loads(timing.read_text())
            if (saved["version"], saved["algorithm"], saved["seed"], saved["budget"], saved["batch_size"]) != (
                    version, algorithm, seed, BUDGET, BATCH_SIZE):
                raise ValueError(f"Unmatched trial at {timing}")
            continue
        target.mkdir(exist_ok=True, parents=True)
        args = [sys.executable, str(source / "examples" / ALGORITHMS[algorithm]),
                f"algo.budget={BUDGET}", f"algo.batch_size={BATCH_SIZE}", f"run_params.seed={seed}",
                "++algo.device=gpu", "other.atlas=false", "hydra.job.chdir=true", f"hydra.run.dir={target}"]
        if version == "after":
            args.append(f"++algo.workers={BATCH_SIZE}")
        with (target / "console.log").open("w") as log:
            start = perf_counter()
            subprocess.run(args, cwd=source, env={**os.environ, "PYTHONPATH": str(source)},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            seconds = perf_counter() - start
        timing.write_text(json.dumps(dict(algorithm=algorithm, seed=seed, version=version, budget=BUDGET,
                                          batch_size=BATCH_SIZE, seconds=seconds)) + "\n")
        print(version, target.name, round(seconds, 2), "seconds", flush=True)


def source_proposals(root):
    """Replay every final baseline entry's first winning start using its recorded RNG key."""
    import jax.numpy as jnp
    from leniax import discovery, initializations, organism_replay

    result = json.loads((root / "final.json").read_text())
    config = result["config"]
    if (config["run_params"]["nb_init_search"], config["render_params"]["world_size"],
            config["world_params"]["R"]) != (32, [128, 128], 13):
        raise ValueError("Expected the base v1 benchmark")
    entries = result["elites"]
    rows = [e["metadata"] for e in entries]
    raw = [r["kernels_params"][0]["gf_params"] for r in rows]
    params = np.asarray(raw, np.float32)
    candidates = []
    for offset in range(0, len(rows), BATCH_SIZE):
        batch = rows[offset:offset+BATCH_SIZE]
        keys = jnp.asarray([r["algo"]["init_rng_key"] for r in batch], dtype=jnp.uint32)
        ids = [r["algo"]["best_init_idxs"][0] for r in batch]
        # Recreate all 32 starts before selecting the displayed winner. The
        # historical Perlin schedule uses Python precision for m before casting.
        _, starts = initializations.initialize_batch(initializations.perlin, keys, 32, [128, 128], 13, raw[offset:offset+BATCH_SIZE])
        worlds = starts[jnp.arange(len(batch)), jnp.asarray(ids)][:, None]
        _, frames = discovery.observe(worlds, params[offset:offset+BATCH_SIZE], 256, 16)
        for i, trajectory in enumerate(np.asarray(frames).swapaxes(0, 1)):
            found, _, _ = organism_replay.extract(trajectory[:, 0], offset+i, ids[i], dense=False, schedule="early")
            candidates.extend(found)
    return params, candidates


def saved_proposals(root, manifest="discovery.json"):
    """Replay only actual bin winners, excluding groups and discarded observations."""
    result = json.loads((root / manifest).read_text())
    rows = {r["id"]: r for r in result["individuals"]}
    selected = [rows[key] for key in result["archive"].values()]
    if any(row["archive_bin"] != name for name, row in zip(result["archive"], selected, strict=True)):
        raise ValueError("Winner recorded in the wrong bin")
    params = np.asarray([[r["m"], r["s"]] for r in selected], np.float32)
    with np.load(root / "states.npz", allow_pickle=False) as states:
        candidates = [dict(rule=i, state=states[r["id"]], side=r["side"], tracks=r["tracks"]) for i, r in enumerate(selected)]
    return params, candidates


def audit_archive(target, version, timing, manifest="discovery.json"):
    """Recompute isolated persistence and clip metrics after search has stopped."""
    from leniax.organism_replay import independent, validate

    params, candidates = source_proposals(target) if version == "before" else saved_proposals(target, manifest)
    validate(candidates, params, batch=4)
    accepted = [r for r in candidates if independent(r, "standard")]
    entries = {r["rule"] for r in accepted}
    cells = sorted({r["cell"] for r in accepted})
    bins = sorted({r["archive_bin"] for r in accepted})
    return dict(**timing, native_bins=len(params), verified_entries=len(entries), isolates=len(accepted),
                rules=len({tuple(params[i]) for i in entries}), cells=len(cells), bins=len(bins),
                moving=sum((r["coherent_speed"] or 0) > 0 for r in accepted),
                multipart=sum(r["multipart"] for r in accepted),
                cell_ids=" ".join(cells), bin_ids=" ".join(bins))


def audit(output, version):
    """A fresh independent test on the final archive, outside the timed CLI run."""
    for algorithm, seed in trials():
        target = output / version / f"{algorithm}-{seed}"
        timing = json.loads((target / "timing.json").read_text())
        row = audit_archive(target, version, timing)
        (target / "audit.json").write_text(json.dumps(row, allow_nan=False) + "\n")
        print(version, target.name, row["native_bins"], "entries,", row["verified_entries"], "verified,",
              row["cells"], "cells,", row["bins"], "bins", flush=True)


METRICS = ("native_bins", "verified_entries", "isolates", "rules", "cells", "bins", "moving", "multipart", "seconds")


def summarize(runs):
    """Enumerate all paired seed resamples. Intervals describe this five-seed panel."""
    expected = set(product(("before", "after"), ALGORITHMS, SEEDS))
    pairs = {}
    for row in runs:
        key = row["version"], row["algorithm"], int(row["seed"])
        if key not in expected or key in pairs or (int(row["budget"]), int(row["batch_size"])) != (BUDGET, BATCH_SIZE):
            raise ValueError("Expected matched trials with equal budgets")
        if not (0 <= int(row["rules"]) <= int(row["verified_entries"]) <= int(row["native_bins"]) <= 256
                and int(row["verified_entries"]) <= int(row["isolates"])):
            raise ValueError("Inconsistent retained entry counts")
        for metric in ("cell", "bin"):
            ids = row[f"{metric}_ids"].split()
            if not len(set(ids)) == len(ids) == int(row[metric + "s"]) <= int(row["isolates"]):
                raise ValueError("Coverage does not match the recorded IDs")
        pairs[key] = row
    if set(pairs) != expected:
        raise ValueError("Missing trials in paired comparison")
    draws = np.array(list(product(range(len(SEEDS)), repeat=len(SEEDS))))
    results = []
    for algorithm in ALGORITHMS:
        for metric in METRICS:
            before, after = np.asarray([[pairs[v, algorithm, seed][metric] for seed in SEEDS]
                                         for v in ("before", "after")], float)
            if not np.isfinite([before, after]).all() or min(before.min(), after.min()) < 0:
                raise ValueError("Invalid measurement")
            changes = after - before
            lo, hi = np.quantile(changes[draws].mean(axis=1), [.025, .975])
            results.append(dict(algorithm=algorithm, metric=metric, before=round(before.mean(), 4),
                                after=round(after.mean(), 4), delta=round(changes.mean(), 4),
                                low=round(lo, 4), high=round(hi, 4), increases=int((changes > 0).sum())))
    return results


def plot(runs, path):
    """Each line joins two final archives with the same optimizer and seed."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    ink, muted, before, after = "#113645", "#4d6572", "#b65324", "#006f77"
    fig = Figure(figsize=(12, 6.9))
    fig.text(.035, .92, "Behavioral coverage and search time", color=ink, fontsize=21, weight="bold")
    fig.text(.035, .867, "Each pair used 256 rule proposals and the same optimizer seed.", fontsize=11, color=muted)
    fig.text(.698, .867, "●  Before", fontsize=12, color=before, weight="bold")
    fig.text(.82, .867, "◆  After", fontsize=12, color=after, weight="bold")
    ids = [(algo, seed) for algo in ALGORITHMS for seed in SEEDS]
    data = {(row["algorithm"], int(row["seed"]), row["version"]): row for row in runs}
    y = np.arange(len(ids)) + np.repeat([0, 1], len(SEEDS))
    for x, metric, label in ((.193, "cells", "Distinct cells after independent replay"), (.61, "seconds", "Elapsed search time (seconds)")):
        ax = fig.add_axes((x, .15, .35, .625))
        ax.set_title(label, color=ink, loc="left", pad=10, weight="bold", fontsize=13)
        values = np.array([[float(data[a, s, v][metric]) for a, s in ids] for v in ("before", "after")])
        ax.set_xlim(0, max(1., values.max() * 1.09))
        ax.set_ylim(y[-1] + .7, -.7)
        ax.spines[:].set_visible(False)
        if metric == "cells":
            ax.set_yticks(y, [str(s) for _, s in ids])
            ax.text(-.03, 1.026, "Seed", ha="right", color=muted, fontsize=11, transform=ax.transAxes)
            for level, algo in zip((2, 8), ("MAP-Elites", "CMA-ME")):
                ax.text(-.44, level, algo, transform=ax.get_yaxis_transform(), va="center", color=ink, weight="bold", fontsize=12)
        else:
            ax.set_yticks([])
        ax.tick_params(length=0, labelcolor=muted, labelsize=11, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.grid(axis="x", color="#e1e9eb")
        ax.axhline(5, color="#ccd8dd")
        ax.hlines(y, values[0], values[1], color="#adbdc4", lw=2)
        ax.scatter(values[0], y, marker="o", color=before, s=np.where(values[0] == values[1], 176, 78), zorder=3)
        ax.scatter(values[1], y, marker="D", color=after, s=58, zorder=3)
    fig.text(.035, .032, "Search time includes compilation and saving. Both runs exclude gallery generation and the independent archive audit.",
             color=muted, fontsize=11)
    fig.savefig(path, dpi=140)


def report(source, output):
    if source.is_file():
        with source.open(newline="") as file:
            runs = list(csv.DictReader(file))
    else:
        runs = [json.loads((source / version / f"{a}-{seed}" / "audit.json").read_text())
                for version in ("before", "after") for a, seed in trials()]
    means = summarize(runs)
    output.mkdir(parents=True, exist_ok=True)
    plot(runs, output / "comparison.png")
    for name, rows in (("runs.csv", runs), ("summary.csv", means)):
        if (output / name).resolve() == source.resolve():
            continue
        with (output / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("before", "after", "report"))
    parser.add_argument("--source", type=Path, required=True, help="Search checkout, or raw runs directory or runs.csv for report")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if args.action == "report":
        report(source, output)
    else:
        run_searches(source, output, args.action)
        audit(output, args.action)


if __name__ == "__main__":
    main()

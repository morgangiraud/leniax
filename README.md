# Leniax

Leniax uses JAX to simulate [Lenia](https://chakazul.github.io/lenia.html),
search for creatures and explore their behavior in a browser. It also supports
differentiable simulations and gradient-based training.

See the [0.4.0 release notes](CHANGELOG.md) for the new search format and upgrade instructions.

## Quick start

Use a terminal with Git, Bash, Make and [uv](https://docs.astral.sh/uv/getting-started/installation/).
On Windows, use WSL. The CPU demo needs no GPU, FFmpeg executable or web server.

```sh
git clone https://github.com/morgangiraud/leniax.git
cd leniax
make demo
```

The first run uses uv to set up Python 3.12 and the locked packages in `.venv`.
It searches eight rules each with CMA-ME and MAP-Elites. **Open
`outputs/index.html` in a browser** and click a thumbnail to play a creature.
Try **Relief** or **Trails**, then choose a format and click **Export**.

![An isolated CMA-ME archive winner from seed 702 playing in the organism atlas](experiments/025_evolution_search/explorer.png)

On a remote machine, run `make explore`, forward port 8000 through your IDE
or SSH and visit [localhost:8000](http://127.0.0.1:8000/). Press Ctrl+C to stop.
Use `make explore PORT=8080` if the default port is busy.

For the same demo on Linux with an NVIDIA GPU, run
`CUDA_VISIBLE_DEVICES=0 make demo DEVICE=gpu`. This uses a separate `.venv-gpu`.
See [larger searches](#cma-me-and-map-elites-search) for full runs and
[installation](docs/installation.md) for GPU setup and troubleshooting.

## Development installation

Leniax requires Python 3.12. Run these commands from the repository root.

```sh
uv sync --locked --python 3.12
uv run --no-sync make test
```

Install the FFmpeg executable for the standalone video examples and run
`uv run --no-sync make ci` to include all examples.

## Usage

### Examples
We provide multiple commented examples that you can explore in the [examples](examples) folder.

### Tutorials
You can also find multiple tutorials mirroring the examples as notebooks. Check the `Tutorials` section in the [documentation](https://leniax.readthedocs.io).

## Documentation
See here for the documentation: https://leniax.readthedocs.io

To serve the documentation locally, run the following commands:
```
pip install -r docs/requirements.txt
make docs
```
Then use your favorite browser to access the localhost URL of the `docs/_build/html` folder.

## Search and training

### Finding multiple organisms in one world

Use `leniax.organism_search` to find zero, one or many independent organisms
per source. It accepts raw growth parameters `(m, s)` for single-channel Lenia
v1 with radius 13 and time constant 10. Each rule gets 32 independent 128²
worlds of full-field Perlin noise with nominal spacing 2R and a bias toward
lower amplitudes. The tracker samples every 16 steps through step 256.
The same recipe works from a checkout or an installed package.

```sh
python -m leniax.organism_search --rule 0.3689554 0.069171744 --seed 601 \
  --output outputs/organism-example
```

Use a new output directory for each run. For a batch, repeat `--rule` or
supply `--rules rules.csv` with columns `m,s`. The seed and row order determine
the initial worlds. Set `--workers` to parallelize extraction and `--scratch`
to place its temporary files on a fast volume. In Python, use

```python
from leniax.organism_search import discover

found = discover([[0.3689554, 0.069171744]], seed=601)
for cell, organism in found.archive.items():
    print(cell, organism["rule"], organism["start"], organism["state"].shape)
```

Each crop is replayed in isolation to steps 1,024 and 4,096. The output
`discovery.json` records individual organisms, source interactions, groups
and the first individual in each 16 × 16 compactness × deformation bin.
Each record ID indexes its original float32 crop in `states.npz` and its
scoring clip in `clips.npz`. Run `make explore` to build the gallery.
Behavior descriptors come from the end of replay. Unresolved mergers and
multiple terminal regions stay outside the archive. Persistence at two
endpoints allows stationary survivors and does not prove indefinite stability
or species identity.

See the [world-size screen](experiments/023_organism_discovery/README.md)
and [recipe selection](experiments/024_discovery_selection/README.md).
The evolutionary searches below use the same extraction, replay and gallery format.

### CMA-ME and MAP-Elites search

Both optimizers evolve **rules**. One proposal can produce zero, one or many
independently viable organisms. Each organism can compete for a bin in the
same 16 × 16 compactness × deformation grid. The search saves the isolated
state and the exact recorded clip used for scoring.

Start in the repository root. Each command creates a new run directory.

```sh
make demo
make discover DEVICE=cpu ALGORITHM=map_elites BUDGET=32
CUDA_VISIBLE_DEVICES=6,7 make discover DEVICE=gpu BUDGET=256 SEED=701
make explore
```

`make discover` defaults to both algorithms on the base preset with 256 rules
each. Set `ALGORITHM=cmame` or `ALGORITHM=map_elites` to run just one.
Use GPU indices available to you. A CPU run validates the same isolates,
so allow time for the full 4,096 steps. The first generation also compiles
the simulator.

- **MAP-Elites** samples rules uniformly until it has a parent. Then it
  samples occupied bins uniformly and mutates their generating rules.
- **CMA-ME** combines Gaussian mutations with fitness, random-direction and
  improvement emitters. Each proposed rule gets one update regardless of how
  many organisms it produces. Fitness uses the strongest recovery rate,
  direction uses the best accepted projection, and improvement ranks new
  bins, replacements and total score gain in that order.

#### From one rule to multiple bins

1. Generate 32 independent 128² full-field Perlin worlds per rule with nominal
   spacing 2R and the low-gain schedule. The run seed and global proposal
   index determine each rule's starts, independent of device assignment.
2. Follow regions on the torus every 16 steps through step 256. Track splits,
   mergers and collisions. Isolate representative float32 crops with padding.
3. Require localized survival at steps 1,024 and 4,096 in isolation.
   Unresolved mergers and isolates ending with several regions remain in
   the group records. They earn no search credit. Stationary survivors qualify.
4. Measure **compactness** (effective area relative to spatial spread) and
   **deformation** (one minus the peak correlation after translation) from
   the late clip. Missing motion occupies a separate bin from measured zero.
5. For each rule and bin, **fitness is the number of distinct starts that
   reached that bin divided by 32**. Three copies in one start count once.
   A rule that reaches two bins competes in both. Higher fitness replaces
   the occupant and the first winner keeps exact ties. Failed rules never
   create a placeholder bin.

The recovery rate measures repeatability under the selected initializer.
It is estimated from one set of starts. The shared evaluation grid used in
[the before/after study](experiments/025_evolution_search/README.md)
measures diversity independently of the two search axes. Neither grid
counts species.

#### Configure a run

Use `PRESET=base` for the single-channel v1 recipe tested in
[Experiment C](experiments/024_discovery_selection/README.md).
`with_T` evolves the time constant, `behaviours` uses two kernels,
`3c6k` uses three channels and six kernels, and `v2` changes the update
rule. All use the same extraction and validation schedule. The five-seed comparison
covers the base preset. Each input channel
uses its first outgoing filter's growth mean for initialization.
Multichannel replay keeps the channels separate until a maximum-intensity
projection for measurement and display.

For full control use the launcher or a Hydra entry point. The launcher
sets up `.venv` for CPU or `.venv-gpu` for GPU.

```sh
CUDA_VISIBLE_DEVICES=6 bash scripts/search.sh gpu cmame base \
    algo.budget=512 algo.batch_size=16 ++algo.workers=8 ++algo.scratch=/dev/shm
uv run python examples/qd_map_elites.py algo.budget=8 algo.batch_size=4
uv run python examples/qd_cmame.py algo.budget=8 algo.batch_size=4 other.atlas=false
```

- `algo.budget` counts proposed rules. `algo.batch_size` counts rules across all
  emitters in one generation. A partial final batch spends the remaining budget.
  Choose at least four rules per generation to run all four CMA-ME emitters.
- `algo.mut_sigma0` controls Gaussian mutations. `algo.sigma0` sets the initial
  step size of each CMA distribution.
- `++algo.device=cpu` or `++algo.device=gpu` selects the backend for a direct
  invocation. `++algo.devices=all` splits a generation across visible devices.
  Archive updates always follow proposal order.
- `++algo.chunk_size=16` limits the number of rules per device at once.
  `++algo.workers=8` parallelizes CPU extraction. Set it to zero for serial
  extraction without shared files. With workers, allow 32 MiB of scratch per
  rule per channel per device chunk. Set `++algo.scratch` to a fast directory.
- `++algo.log_freq=1` writes cumulative metrics each generation. The manifest
  appears once both array files are complete.

#### Output files

| File | Contents |
| --- | --- |
| `discovery.json` | Rules, individuals, groups, lineage events, and a map from bin to winning ID |
| `states.npz` | Float32 source crops keyed by ID, shaped `[channels, height, width]` |
| `clips.npz` | The exact 64 sampled frames per ID for measurement and playback |
| `metrics.json` | Evolutionary progress by generation, including successful rules, archive occupancy and summed fitness |
| `config.yaml` | Resolved evolutionary configuration |
| `atlas.html`, `atlas.json` | Interactive explorer and comparison summary |

For the base preset, `rules[i]` contains growth mean and width. Other
families store growth pairs in input-channel order, followed by the mixing
weights in the same order and the time constant. All rule and start indices
are zero-based. To load a winner from a completed search, set `RUN` to its
directory, then run

```python
import json
import os
from pathlib import Path
import numpy as np

run = Path(os.environ["RUN"])
data = json.loads((run / "discovery.json").read_text())
with np.load(run / "states.npz", allow_pickle=False) as states:
    for cell, key in data["archive"].items():
        print(cell, key, states[key].shape)
```

### Explore the results

Open `outputs/index.html` or run `make explore` and forward port 8000 to
[localhost:8000](http://127.0.0.1:8000/). Each run also has a self-contained
`atlas.html`. Click a thumbnail to inspect that organism. Playback uses the
64 recorded frames at isolated steps 3,969, 3,971, …, 4,095. The browser
shows exactly the samples used for scoring, including the maximum intensity
across channels for multichannel rules. Building galleries needs no GPU.

- **Source and lineage** shows the rule, start, source step, track, parents
  and crop ID in `states.npz`. Follow **Same source world** links to compare
  organisms extracted from the same start, including split and collision
  histories. The start count above an evolutionary
  winner shows how many independent starts of that rule reached its bin.
- **Search grid** colors each compactness × deformation bin by the number
  of independent individuals it received. Click a bin, then **View clip**.
  **Project clips** lets you choose other axes for the current selection.
  **Next in bin** cycles through clips that share a projected cell.
- Use **Follow** or **Full field**, drag to pan, and zoom with **+** and **−**.
  Try **Density**, **Relief** or **Trails**, then export a PNG, GIF or WebM.
  Star specimens to download a **Shortlist CSV** with rule parameters and
  original state IDs. The exact float32 states stay in the run directory.

The comparison page reports **Winner cells** on the shared evaluation grid
for the retained archive. It also reports the number of shared cells reached
across all individuals, including those that lost a bin to another organism.

The default gallery displays one winner per occupied bin. To include all
individuals and groups, use `make explore RUNS="$RUN" ALL=1` or build
a separate page with `--all`. Filter it by rule
to compare several organisms produced by one proposal. Specimen numbers
are one-based positions in `discovery.json`, counting individuals first
and groups second. They stay fixed across selections.

```sh
uv run python -m leniax.atlas outputs
uv run python -m leniax.atlas "$RUN/discovery.json" --all --out "$RUN/all.html"
uv run python -m leniax.atlas "$RUN/discovery.json" --ids 1 3 --out "$RUN/picks.html"
```

The first command rebuilds galleries and the comparison index. Use
`--limit 24` to sample a spread of behaviors, or `--index-only` to link
existing galleries. The comparison always counts the full run.

To explore one batch of runs separately, use `make explore RUNS=outputs/search-…`.
To start with a clean output tree after stopping active searches, use
`make clean-outputs`. It moves the existing directory into a new
`tmp/previous-runs.*/outputs` backup and creates an empty `outputs/`.
The backup is local and ignored by Git.

### Gradient training

The [kernel optimization](examples/optimization.py), [neural cellular automaton](examples/neural_ca.py)
and [neural Lenia](examples/neural_lenia.py) examples use JAX for gradients and
Adam or AdamW updates. They write `train/loss.csv`, PNG previews and the two
latest `checkpoint_*.npz` files. The neural examples also render videos.

```python
from leniax.training import load_checkpoint

params, optimizer_state = load_checkpoint("checkpoint_00000001.npz")
```

Checkpoints hold the weights, update count and optimizer moments. They omit the
random keys, live cell pool and batch order. Existing Flax checkpoints and
TensorBoard logs use different formats. The neural CA now applies all three
perception filters (identity and two Sobel filters) to every channel.

## Research
The [experiments](experiments) folder contains research reports and reproduction commands.

## About Lenia
In Lenia we have 3 things interacting with each other:
- A state is usually represented as a multi-layer grid (A generic metric space with a notion of distance and direction is sufficient).
- A non-local rule is applied to the state with kernels used by convolutions.
- A continuous function is applied to compute the changes.

The original Lenia aims to be a generalization of Conway's game of life and so, is a 2d world with only 1 channel to which is applied 1 kernel.
Rapidly, multi-channel, multi-kernel, and multi-dimensional Lenia as been introduced (C>=1, D>=2, K>=1).

Notes:
- A state contains `C > 0` channels and `D > 0` dimensions `(1D, 2D, ...)`
- Kernels are applied per channel, they don't have access to other channel information.
- The convolution is a depthwise convolution `feature_count=C` so the number of kernels `K` must satisfy `K = n*C`.
- The continuous function is applied to all channels. This is where cross-channel interactions happen.
- The Lenia state is in `[0, 1]`
For more information about Lenia, please check the [open science Lenia website](https://openlenia.github.io/).

### Limitations
This library aims to be fully generic. For now, it can handle any kind of simulation but can't render more than 3 dimensions. How to perceive/understand and or interact with more dimensions is still an open challenge.

**The API is not stabilized yet. This library is a work in progress.**

## About Quality-diversity algorithms
As one can read on the main website about QD algorithms:

```
A fascinating aspect of natural evolution is its ability to
produce a diversity of organisms that are all high performing in
their niche.

Quality-Diversity optimization (or illumination) is a new type of
evolutionary algorithms that aim at generating large collections
of diverse solutions that are all high-performing. 
```

QD algorithms are an absolutely perfect match to explore and discover stable patterns in the Lenia world.  We can consider stability as a measurement of quality and use any other Lenia statistics to ensure diversity.

Check the [website](https://quality-diversity.github.io/) for more information about those fantastic algorithms!

## References
- [Differentiable Quality Diversity](https://arxiv.org/abs/2106.03894)
- [Quality-Diversity Optimization: a novel branch of stochastic optimization](https://arxiv.org/abs/2012.04322)
- [Lenia - Biology of Artificial Life](https://arxiv.org/abs/1812.05433)
- [Lenia and Expanded Universe](https://arxiv.org/abs/2005.03742)
- [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/)

# Citing Leniax
To cite this repository:
```
@software{leniax2022github,
  author = {Morgan Giraud},
  title = {{Leniax}: efficient and differentiable Lenia simulator},
  url = {http://github.com/morgangiraud/leniax},
  version = {0.4.0},
  year = {2022},
}
```

In the above BibTeX entry, the version number is intended to be that from pyproject.toml, and the year corresponds to the project's open-source release.

# Contributing
Leniax has been built thanks to the [lenia research](https://lenia.world) initiative. 

To contribute you can directly interact with issues in this repository and come discuss with us in our [discord](https://discord.gg/4TFNnCkJta)

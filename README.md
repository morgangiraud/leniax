# Leniax

Leniax uses JAX to simulate [Lenia](https://chakazul.github.io/lenia.html),
search for creatures and explore their behavior in a browser. It also supports
differentiable simulations and gradient-based training.

## Quick start

Use a terminal with Git, Bash, Make and [uv](https://docs.astral.sh/uv/getting-started/installation/).
On Windows, use WSL. The CPU demo needs no GPU, FFmpeg executable or web server.

```sh
git clone https://github.com/morgangiraud/leniax.git
cd leniax
make demo
```

The first run uses uv to set up Python 3.12 and the locked packages in `.venv`.
It searches 128 candidates each with CMA-ME and MAP-Elites. **Open
`outputs/index.html` in a browser** and click a thumbnail to play a creature.
Try **Relief** or **Trails**, then choose a format and click **Export**.

On a remote machine, run `make explore`, forward port 8000 through your IDE
or SSH and visit [localhost:8000](http://127.0.0.1:8000/). Press Ctrl+C to stop.
Use `make explore PORT=8080` if the default port is busy.

For the same demo on Linux with an NVIDIA GPU, run
`CUDA_VISIBLE_DEVICES=0 make demo DEVICE=gpu`. This uses a separate `.venv-gpu`.
See [larger searches](#explore-and-compare-searches) for full runs and
[installation](docs/installation.md) for GPU setup and troubleshooting.

## Development installation

For the library and test tools, use Python 3.11 or 3.12 from the repository root.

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
Each record ID indexes its original float32 crop in `states.npz`.
Behavior descriptors come from the end of replay. Unresolved mergers and
multiple terminal regions stay outside the archive. Persistence at two
endpoints allows stationary survivors and does not prove indefinite stability
or species identity.

See the [world-size screen](experiments/023_organism_discovery/README.md)
and [recipe selection](experiments/024_discovery_selection/README.md).
This pipeline has a separate output format and leaves optimizer feedback unchanged.

### CMA-ME and MAP-Elites search

Both searches use the same Lenia evaluator and archive. Each behavior bin keeps
the solution with the highest fitness. On ties, the first winner stays in the bin.
All five presets use [open-ended discovery](#behavioral-signals) by default.
The archive separates patterns by spatial compactness and how much they change
after accounting for translation. The optimizers use NumPy and SciPy from the
standard Leniax environment.

| Command | How it generates candidates |
| --- | --- |
| [CMA-ME](examples/qd_cmame.py) | One group mutates archive winners with Gaussian noise. Three independent CMA-ES distributions adapt to fitness, progress along a random behavior direction and archive improvements. |
| [MAP-Elites](examples/qd_map_elites.py) | The first population is uniform. Later generations mutate parents sampled uniformly from occupied bins. |

Try either two-generation search. Each one builds an interactive gallery automatically, with no FFmpeg installation or browser dependencies.

```sh
uv run python examples/qd_cmame.py algo.budget=16 algo.batch_size=8 run_params.nb_init_search=3 run_params.max_run_iter=64
uv run python examples/qd_map_elites.py algo.budget=16 algo.batch_size=8 run_params.nb_init_search=3 run_params.max_run_iter=64
```

The example filename selects the search. In Python, `leniax.qd.build_optimizer(config)`
reads `algo.algorithm`. The shipped `config_qd_cmame*` presets select `cma_me`.
Configurations without a selector default to `map_elites`.

- `algo.budget` counts individual candidates. The last batch can be smaller.
- `algo.batch_size` counts **all candidates per generation**. For CMA-ME, use
  16 to reproduce the original four groups of four. If a batch cannot split
  evenly, the groups receive one extra candidate each in the order listed above
  until the remainder runs out.
- `algo.mut_sigma0` controls Gaussian mutation. `algo.sigma0` sets the initial
  step size of each CMA-ES distribution and defaults to 0.15.

Both examples write a portable `final.json` archive, `metrics.json`, `config.yaml`,
`atlas.html` and a small `atlas.json` comparison summary to the Hydra output directory.
Load results with `leniax.qd.load_qd_grid_and_config(path)`.
Each elite stores its parameters, fitness, descriptors and replay configuration.
The archive supports replaying individuals. Resuming the optimizer also requires
the random streams and CMA state, which are not saved. Use the
[earlier version](https://github.com/morgangiraud/leniax/tree/8c0a19a) for old `final.p` archives.

#### Explore and compare searches

These commands run a full 4,096-candidate base search. The launcher sets up the
environment, saves each run in its own directory and refreshes `outputs/index.html`
with all available galleries. Pick a command for your machine.

```sh
bash scripts/search.sh cpu cmame base
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/search.sh gpu cmame base algo.batch_size=256 ++algo.chunk_size=64
```

You can substitute `map_elites` or `both` for `cmame` and choose `base`, `with_T`,
`behaviours`, `3c6k`, `v2` or `all` as a preset. Select idle GPUs before running the
GPU command. The launcher uses GPU 0 by default. Omitting both the algorithm and
preset runs ten searches, one for each combination.

Open `outputs/index.html` in a browser. To refresh the comparison and serve
the local results, run the command below. On a remote machine, forward
port 8000 through your IDE or SSH. Visit
[localhost:8000](http://127.0.0.1:8000/). You can also copy any individual
`atlas.html` to a laptop and open it offline.

```sh
make explore
```

The index compares full-length winners on identical density × speed and
density × volume grids. Each uses 64 × 64 bins. The original search coverage
depends on the selected axes and bounds. A filled bin can contain a visually
similar creature to its neighbors. The preview strip shows examples ordered by speed.

- **Project clips** onto any pair of available measures. Use **Next in bin**
  to see examples that overlap, then **Search grid** to return to the
  original archive. Projections count only clips with both measurements.
- **Browse** the overview, sort by speed, volume, density, lifetime or visible
  change, or pick a bin on the behavior map. Visible change is the mean
  absolute pixel difference across consecutive samples.
- **Inspect** with Mono, Density and Full field to see the 8-bit values in
  world coordinates. Multi-channel displays take the maximum across channels.
  Density, volume and centroid speed use the floating-point replay.
  **Clip estimates** use sampled 8-bit frames.
- **Compose** with Follow, Relief or Trails. Drag to reframe, zoom with + and −,
  and scrub to select a frame. Export a 2048 px PNG with a solid or transparent
  background, a 384 px GIF, or a 1024 px WebM in a browser with WebCodecs.
  Video and GIF use the sampled sequence and playback speed. Export resolution
  changes display size, leaving simulation resolution unchanged.
- **Shortlist** favorites and export them before reloading the page. This saves
  a new JSON archive with the original rules and replay keys. Pass it to
  `python -m leniax.atlas` to generate a separate gallery.

#### Build galleries for existing archives

Use the same backend as the original search. The first command processes
every `final.json` below a directory and builds its index. The second only
refreshes the index, using existing summaries without initializing a device.

```sh
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/python -m leniax.atlas outputs --device gpu
uv run python -m leniax.atlas outputs --index-only
```

For CPU results use `uv run python -m leniax.atlas outputs --device cpu`.
Pass a single archive to target specific one-based IDs, including shorter
survivors from the map. For example, set `ARCHIVE` to a saved `final.json` path.

```sh
uv run python -m leniax.atlas "$ARCHIVE" --ids 1 3 --frames 256 --stride 1 --out picks.html
```

The atlas replays the first winning start for every full-length bin. If none
survive, it takes up to 24 of the longest positive lifetimes. It retains
64 frames spaced two simulation steps apart, ending at the last valid state.
A lifetime mismatch skips the clip and is reported. Use `--min-steps` to
include shorter runs, `--limit` for a smaller preview, and `--batch-size` to
control replay memory. The adjacent `.atlas-cache` contains regenerable
grayscale data. `--refresh` bypasses it. Recoloring and exporting run entirely
in the browser. Set `other.atlas=false` on a search to save only its numerical results.

#### Behavioral signals

**Open-ended discovery** uses compactness × deformation. In the
[base CMA-ME study](experiments/022_behavioral_signals/README.md), this pair
found a mix of moving and changing patterns. On the one seed shared with
density × volume at 131,072 candidates, it found 225 coherent movers versus
117 and covered 90 shared evaluation cells versus 98. Larger comparisons
across rule families and optimizers remain open.

Choose the archive independently of the algorithm and rule preset.

| Hydra option | Archive axes | When to use it |
| --- | --- | --- |
| `archive=discovery` (default) | Compactness × deformation | Explore spatial organization and change together. |
| `archive=coverage` | Density × volume | Explore intensity and size, or skip the motion replay. |
| `archive=locomotion` | Compactness × coherent speed | Look for patterns that translate together. |
| `archive=legacy` | Density × centroid speed | Reproduce the previous base, `with_T`, `behaviours` and `3c6k` axes. |
| `archive=parameters` | First kernel's growth parameters m × s | Reproduce the previous `v2` grid. |

```sh
bash scripts/search.sh cpu both base archive=coverage
uv run python examples/qd_cmame.py archive=locomotion algo.budget=128
uv run python examples/qd_map_elites.py -cn config_qd_cmame_v2 archive=parameters
```

For a custom pair, pass `'phenotype=[behaviours.mass_density,behaviours.compactness]'`.
The three new modes use `grid.signal_bounds=auto` to scale both axes to [0, 1].
Leniax saves the resolved bounds in the archive. To use native units, set
`grid.signal_bounds=null` and supply `grid.features_domain`. A non-unit domain
also disables automatic scaling. Previously saved grids keep their coordinates.

| Measure after `behaviours.` | Interpretation |
| --- | --- |
| `compactness` | Effective area relative to spatial spread. A small filled disk scores close to one. Long bands and separated bodies score lower. |
| `anisotropy` | Contrast between the main spatial variances. Values near one indicate a strong preferred axis. |
| `coherent_speed` | Best common translation in kernel radii per unit of time, when the match is strong. |
| `deformation` | One minus the peak correlation after translation. Rotation, shape change and inconsistent movement can all increase it. |
| `motion_confidence` | Peak normalized correlation. This is complementary to deformation. |

Shape measures use periodic 2D coordinates. Search sums channels before
measuring each valid frame and averages the last 128. Atlas estimates use
the displayed maximum across channels. Temporal measures replay the first
longest-lived start with a deterministic 2D update. The default comparison
uses pairs 32 steps apart, sampled every four steps. Short or uniform clips
can have no usable pair. A correlation at or below 0.8 leaves speed unknown.
The atlas shows a dash for missing measurements. Automatic scaling reserves
the first bin for missing motion (−1). A measured zero goes in the next bin.
For very short runs or custom stochastic updates, use `archive=coverage`.

Fitness and stopping rules are unchanged. The [failed measurements README](experiments/failed_measurements/README.md)
records the six retired statistics, the evidence and migration options.

#### Scaling a search on one machine

Both examples use the first device on JAX's default backend. On CPU they
run independent starts on up to 32 available logical CPUs. On GPU they
screen batches and replay survivors. These commands skip gallery generation for benchmarking.

```sh
# CPU
uv run python examples/qd_cmame.py ++algo.device=cpu ++algo.workers=16 ++algo.log_freq=16 other.atlas=false

# In a GPU-enabled environment, select one GPU or all local GPUs
python examples/qd_cmame.py ++algo.device=gpu ++algo.devices=1 other.atlas=false
python examples/qd_cmame.py ++algo.device=gpu ++algo.devices=all other.atlas=false
```

Use `++algo.chunk_size=4` to prepare at most four candidates at once on
each device. This preserves the population, random keys and optimizer update
order. Each candidate still initializes all of its starts together. For more
GPU parallelism, give each device multiple candidates. Changing
`algo.batch_size` changes the search itself.

Set `++algo.workers=1` to use batched CPU evaluation. The batched path
accepts `++algo.screening_steps=144` or `++algo.staged=false` for a full
simulation. The optional `++algo.fft=real` uses smaller spectra and can change
which creatures survive. See [GPU setup](docs/installation.md) and
[benchmarking and profiling](benchmarks/README.md) before comparing runs.

#### Replaying earlier searches

The Python and compiled runners count valid pre-update frames, including the last
frame at the iteration limit. The first failed frame and every later frame are
excluded. Motion statistics use each candidate's time step. Archive descriptors
average up to the last 128 valid frames of the first winning start, independent
of fitness scaling. A run with no valid frames has zero-valued behavior
descriptors. All tied indices are saved with the initialization key for replay.

These corrections, FFT alignment for asymmetric or odd kernels, and fixes to
discrete gene sampling can change archive scores and cell assignments. To compare
an older archive with new results, evaluate both sets of parameters using the
same version and seeds. The `last-human-updated` tag preserves the original code.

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
To know more about past and present research, check the [experiments](experiments) folder and its `README`.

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
  version = {0.2.1},
  year = {2022},
}
```

In the above BibTeX entry, the version number is intended to be that from pyproject.toml, and the year corresponds to the project's open-source release.

# Contributing
Leniax has been built thanks to the [lenia research](https://lenia.world) initiative. 

To contribute you can directly interact with issues in this repository and come discuss with us in our [discord](https://discord.gg/4TFNnCkJta)

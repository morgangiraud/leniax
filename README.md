# Leniax

Leniax is a [Lenia](https://chakazul.github.io/lenia.html) simulation library powered by JAX.
It can efficiently simulate, render Lenia worlds and compute statistics.

It can also be used to search for creatures, initial conditions, kernels, and growth functions using Quality-Diversity algorithms and/or gradient optimization as the simulation engine is also fully differentiable.

## Installation

Use Python 3.11 or 3.12 with [uv](https://docs.astral.sh/uv/). The default environment targets CPU.

```sh
git clone https://github.com/morgangiraud/leniax
cd leniax
uv sync --locked --python 3.12
uv run --no-sync make test
```

For the training and rendering examples, install FFmpeg and run `make install` followed by `uv run --no-sync make ci`. See [installation](docs/installation.md) for other environments.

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

## APIs

**Remarks**
This library intends to provide an optimized way to search for creatures either by using quality-diversity algorithms or gradient-based algorithms.

Those require different tradeoffs and that's why 2 APIs are built. Instead of cramming everything into a single complicated API, we decided to make 2 simpler APIs. 

This also means it is not currently straightforward to mix the two.

### Search API
The goal of the non-differentiable search API is to provide an optimized way to search among a lot of variations.
In this setting, Lenia is considered as a black-box function and we want to query the simulation as fast as possible for as many as possible inputs.

For more information about how the experiments and limitations check the [experiments](experiments) folder.

The CMA-ME example screens starts for 144 steps and replays survivors. See
[search benchmarks](benchmarks/README.md) for the reference evaluator, controls
and reproducible comparisons.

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

### Gradient API
The gradient API does not allow one to explore multiple solutions nor multiple initializations at the same time but it allows one to compute the gradient related to any function parameters.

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
# Installation

The CPU environment supports Python 3.11 and 3.12. Install [uv](https://docs.astral.sh/uv/) and use the repository lockfile for reproducible searches.

```sh
git clone https://github.com/morgangiraud/leniax
cd leniax
uv sync --locked --python 3.12
uv run --no-sync make test
```

For the complete example suite, first install the FFmpeg executable using your system package manager. The optional training dependencies include TensorFlow, Flax and Optax.

```sh
uv sync --locked --extra optim
uv run --no-sync make ci
```

The CPU lock does not require CUDA. For accelerator runs use a separate environment, install the appropriate JAX build matching the locked JAX version and verify the selected device with `python -c "import jax; print(jax.devices())"`.

For a library-only install in an existing virtual environment use `python -m pip install .`. This resolves compatible versions and does not enforce the development lockfile. Leniax retains pyribs 0.4.0 for compatibility with the original optimizer and archives.

# Installation

The CPU environment supports Python 3.11 and 3.12. Install [uv](https://docs.astral.sh/uv/) and use the repository lockfile for reproducible searches.

```sh
git clone https://github.com/morgangiraud/leniax
cd leniax
uv sync --locked --python 3.12
uv run --no-sync make test
```

For the complete example suite, first install the FFmpeg executable using your system package manager. The default JAX environment includes the training examples and both CMA-ME and MAP-Elites search.

```sh
uv sync --locked
uv run --no-sync make ci
```

For a library-only install in an existing virtual environment use `python -m pip install .`. This resolves compatible versions and does not enforce the development lockfile.

## GPU search

The CPU environment has no CUDA requirement. On a Linux machine with a
compatible NVIDIA driver, use a separate environment with the CUDA 12 extra
provided by the repository's pinned JAX release. Run from the repository root.

```sh
uv venv --python 3.12 .venv-gpu
source .venv-gpu/bin/activate
uv export --locked --no-emit-project --no-hashes -o .venv-gpu/requirements.txt
uv pip install -r .venv-gpu/requirements.txt -e . 'jax[cuda12]==0.6.2'
uv pip check
# On a shared host, select available GPU indices before starting JAX.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax; print(jax.local_devices(backend='gpu'))"
python -m benchmarks.search --device gpu --devices all --staged --steps 32 --starts 2 --repetitions 1
```

Use the activated environment's `python` for GPU commands. An explicit
`++algo.device=gpu` or `--device gpu` fails if JAX cannot find a GPU.
Replace `0,1` with the indices you intend to use from `nvidia-smi`. JAX
numbers visible devices from zero. `--devices all` uses every visible GPU.
The optimizer and archive stay in one process on the host. See the
[scaling benchmarks](../benchmarks/README.md#local-gpus-and-profiling)
for single-GPU and multi-GPU checks.

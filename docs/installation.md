# Installation and first search

## Run the CPU demo

Install Git, Bash, Make and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Use a Linux or macOS terminal, or WSL on Windows. The first run needs internet
access to download missing packages and Python 3.12 if needed.

```sh
git clone https://github.com/morgangiraud/leniax.git
cd leniax
make demo
```

The launcher creates `.venv` and runs two small searches. Each evaluates 128
candidates with eight starts for up to 160 steps. Open `outputs/index.html`
in your browser to compare the two algorithms. Click **Explore** to browse a
run, or choose a thumbnail to play that creature. Each `atlas.html` also works
on its own, so you can copy one gallery to another machine.

For a remote checkout, run `make explore` in the repository root. Forward port
8000 through your editor or SSH, then open [localhost:8000](http://127.0.0.1:8000/).
Press Ctrl+C to stop serving. Use `make explore PORT=8080` to change the port.

If Make is unavailable, run the same demo directly with Bash and open
`outputs/index.html`.

```sh
bash scripts/search.sh cpu both base algo.budget=128 algo.batch_size=16 \
    run_params.nb_init_search=8 run_params.max_run_iter=160
```

## Development and tests

The CPU environment supports Python 3.11 and 3.12. Run these commands from
the checkout for the development tools and unit tests.

```sh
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

On Linux with a compatible NVIDIA driver, use `nvidia-smi` to find an available
GPU. Replace `0` below with its index. The launcher installs the CUDA 12 extra
in `.venv-gpu` and generates the same comparison page as the CPU demo.

```sh
CUDA_VISIBLE_DEVICES=0 make demo DEVICE=gpu
```

If no GPU appears, check `nvidia-smi` and `CUDA_VISIBLE_DEVICES`. An explicit
GPU request fails when no GPU is available. You can still run `make demo` on CPU.

For a larger search with two GPUs, run the following from the repository root.

```sh
CUDA_VISIBLE_DEVICES=0,1 bash scripts/search.sh gpu cmame base algo.batch_size=128 ++algo.chunk_size=64
```

To benchmark the GPU setup after running the launcher, activate its environment.

```sh
source .venv-gpu/bin/activate
uv pip check
# On a shared host, select available GPU indices before starting JAX.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -c "import jax; print(jax.local_devices(backend='gpu'))"
python -m benchmarks.search --device gpu --devices all --staged --steps 32 --starts 2 --repetitions 1
```

Use the activated environment's `python` for GPU commands.
Replace `0,1` with the indices you intend to use from `nvidia-smi`. JAX
numbers visible devices from zero. `--devices all` uses every visible GPU.
The optimizer and archive stay in one process on the host. See the
[scaling benchmarks](../benchmarks/README.md#local-gpus-and-profiling)
for single-GPU and multi-GPU checks.

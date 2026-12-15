#!/usr/bin/env bash
# Run from the root of the Leniax checkout. The defaults run both algorithms on single-channel v1.
set -euo pipefail

usage() {
    echo "Usage: bash $0 cpu|gpu [both|cmame|map_elites] [all|base|with_T|behaviours|3c6k|v2] [Hydra overrides...]" >&2
    exit 2
}
[[ -f uv.lock && -f examples/qd_cmame.py ]] || { echo "Run from the root of the Leniax checkout." >&2; exit 2; }
command -v uv >/dev/null || { echo "Install uv first using https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 2; }
backend=${1:-}
case "$backend" in
    cpu) env_dir=.venv; devices=1; workers=0; export JAX_PLATFORMS=cpu ;;
    gpu)
        env_dir=.venv-gpu
        devices=all
        workers=8
        export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
        export CUDA_DEVICE_ORDER=PCI_BUS_ID
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
        export XLA_PYTHON_CLIENT_PREALLOCATE=false
        echo "Selected GPU indices: $CUDA_VISIBLE_DEVICES"
        ;;
    *) usage ;;
esac
shift
case "${1:-both}" in
    both) algorithms=(cmame map_elites) ;;
    cmame|map_elites) algorithms=("$1") ;;
    *) usage ;;
esac
if (( $# )); then shift; fi
case "${1:-base}" in
    all) presets=(base with_T behaviours 3c6k v2) ;;
    base|with_T|behaviours|3c6k|v2) presets=("$1") ;;
    *) usage ;;
esac
if (( $# )); then shift; fi

UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --locked --python 3.12 --no-dev --inexact
python_bin="$env_dir/bin/python"
if [[ "$backend" == gpu ]]; then
    uv pip install --python "$python_bin" 'jax[cuda12]==0.6.2'
    "$python_bin" -c 'import jax; print(jax.local_devices(backend="gpu"))'
fi

mkdir -p outputs
root=$(mktemp -d "$PWD/outputs/search-$backend-XXXXXXXX")
echo "Search results: $root"
gallery=false
for algorithm in "${algorithms[@]}"; do
    for preset in "${presets[@]}"; do
        config=config_qd_cmame
        if [[ "$preset" != base ]]; then config="${config}_$preset"; fi
        run="$root/$algorithm/$preset"
        echo "Running $algorithm / $preset"
        "$python_bin" "examples/qd_$algorithm.py" -cn "$config" \
            "++algo.device=$backend" "++algo.devices=$devices" "++algo.workers=$workers" ++algo.log_freq=1 \
            hydra.job.chdir=true "hydra.run.dir=$run" "$@"
        for result in discovery.json states.npz clips.npz metrics.json config.yaml; do
            [[ -s "$run/$result" ]] || { echo "Missing $run/$result" >&2; exit 1; }
        done
        if [[ -s "$run/atlas.html" ]]; then
            gallery=true
            echo "Explore: $run/atlas.html"
        fi
    done
done
echo "Completed. Search results: $root"
if [[ $gallery == true ]]; then
    "$python_bin" -m leniax.atlas outputs --index-only
    echo "Compare searches: $PWD/outputs/index.html"
    echo "Open that file in a browser or run 'make explore' to serve it locally."
fi

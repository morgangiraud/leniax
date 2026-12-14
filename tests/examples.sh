#!/bin/bash
# Runs minimal examples to make sure they are working properly. Intended to be
# run from the root directory of the repo. This script takes a few minutes to
# run.
#
# Usage:
#   uv sync --locked
#   bash tests/examples.sh
CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
FIXTURES_DIR=$CURRENT_DIR/fixtures

set -e  # Exit if any of the commands fail.
OUTPUT_DIR=$(mktemp -d)
trap 'rm -rf -- "$OUTPUT_DIR"' EXIT
set -x  # Print out commands as they are run.

python examples/cgol.py  render_params.pixel_size=1 render_params.world_size='[64, 64]' run_params.max_run_iter=8 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/cgol"
python examples/run.py -cp "$FIXTURES_DIR" -cn orbium-test render_params.pixel_size=1 render_params.size_power2=6 run_params.max_run_iter=8 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/run"
python examples/search_for_init.py -cp "$FIXTURES_DIR" -cn orbium-test render_params.pixel_size=1 render_params.size_power2=6 run_params.max_run_iter=8 ++run_params.nb_init_search=3 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/search_for_init"
python examples/search_for_init_mem_optimized.py -cp "$FIXTURES_DIR" -cn orbium-test render_params.pixel_size=1 run_params.max_run_iter=8 ++run_params.nb_init_search=3 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/search_for_init_mem_optimized"
python examples/search_for_mutation.py -cp "$FIXTURES_DIR" -cn orbium-mut render_params.pixel_size=1 run_params.max_run_iter=8 ++run_params.nb_mut_search=3 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/search_for_mutation"
for command in qd_map_elites qd_cmame; do
    python "examples/$command.py" -cp "$FIXTURES_DIR" -cn qd_config-test run_params.max_run_iter=20 algo.budget=16 algo.batch_size=8 "hydra.run.dir=$OUTPUT_DIR/$command"
    for result in final.json metrics.json config.yaml atlas.html atlas.json; do
        test -s "$OUTPUT_DIR/$command/$result"
    done
done
python -m leniax.atlas "$OUTPUT_DIR" --index-only
for command in qd_map_elites qd_cmame; do
    grep -Fq "$command/atlas.html" "$OUTPUT_DIR/index.html"
done
python examples/optimization.py -cp "$FIXTURES_DIR" -cn orbium-test render_params.pixel_size=1 run_params.max_run_iter=8 ++run_params.nb_init_search=2 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/optimization"
python examples/neural_ca.py -cp "$FIXTURES_DIR" -cn nca-test render_params.pixel_size=1 run_params.max_run_iter=8 ++run_params.nb_init_search=2 ++run_params.nb_epochs=1 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/neural_ca"
python examples/neural_lenia.py -cp "$FIXTURES_DIR" -cn nca-test render_params.pixel_size=1 run_params.max_run_iter=8 ++run_params.nb_init_search=2 ++run_params.nb_epochs=1 ++other.log_level=30 "hydra.run.dir=$OUTPUT_DIR/neural_lenia"

for example in optimization neural_ca neural_lenia; do
    test -s "$OUTPUT_DIR/$example/train/loss.csv"
    test -s "$OUTPUT_DIR/$example/checkpoint_00000001.npz"
done

# Cleanup.
set +x
echo "Tests done in $SECONDS seconds"

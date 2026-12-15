"""Pairing, timing and decision rules for the discovery selection."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tools import report_selection, search_organisms, select_organisms as selection


def test_selection_rules_are_unique_and_disjoint_from_screen_at_simulation_precision():
    rules = selection.panel()
    screen = search_organisms.read(search_organisms.PANEL / 'rules.csv')
    prior = np.array([[r['m'], r['s']] for r in screen], np.float32)
    assert rules.shape == (512, 2) and rules.dtype == np.float32
    assert len(np.unique(np.concatenate([prior, rules]), axis=0)) == 1024
    assert np.isfinite(rules).all() and (rules[:, 1] > 0).all()


def test_paired_batches_balance_cohorts_and_rotate_gpus():
    designs = selection.recipes('gains', None)
    assert len(designs) == 10 and all(r.sites == 524288 for r in designs)
    tasks = selection.trial_order(designs)
    assert set(tasks) == {(r, s) for r in designs for s in selection.SEEDS}
    for shard in (0, 1):
        assert {r for r, _ in tasks[shard::2]} == set(designs)
    for seed in selection.SEEDS:
        ids = selection.order(seed)
        assert sorted(ids) == list(range(512))
        assert (ids[::2] < 256).all() and (ids[1::2] >= 256).all()
        assert not np.array_equal(ids, selection.order(seed + 1000))


@pytest.mark.parametrize('starts, budget, timed, area', [(8, 2.5, 128, 2048), (16, 0.9, 0, 1024), (32, 9., 576, 512)])
def test_cuts_use_only_finished_batches_and_repeat_with_new_seeds(monkeypatch, starts, budget, timed, area):
    clock = iter(range(100))
    monkeypatch.setattr(selection, 'time', SimpleNamespace(perf_counter=lambda: next(clock)))
    batches = []

    def evaluate(recipe, params, ids, seed, collection, **kwargs):
        batches.append((seed, ids))
        collection.individuals.extend(dict(rule=int(i), cell='a', archive_bin='0-0', multipart=False,
                                           coherent_speed=0.) for i in ids)

    monkeypatch.setattr(selection, 'evaluate_batch', evaluate)
    recipe = replace(selection.LAYOUTS[0], starts=starts)
    trial = selection.trial(recipe, 601, budget, selection.panel(), None, None)
    t, a = selection.cutpoints(trial)
    assert t['evaluations'] == timed and a['evaluations'] == area
    assert a['cells'] == 1 and a['pairs'] == 512 and a['fresh_rules'] == 256
    assert len(batches) * selection.BATCH == max(timed, area)
    for i, (seed, ids) in enumerate(batches):
        assert seed == 601 + 1000 * (i // 8)
        np.testing.assert_array_equal(ids, selection.order(seed).reshape(8, 64)[i % 8])


def test_decision_preserves_lineage_and_prefers_fresh_rules_inside_tolerance():
    def score(mode, cells, fresh, seconds):
        return dict(extraction=mode, mean_timed_cells=cells, mean_timed_fresh_rules=fresh, mean_area_seconds=seconds)

    winner = score('early', 19., 15, 25.)
    rows = [score('track', 20., 14, 20.), score('track', 18.8, 17, 10.), score('four', 23., 18, 5.),
            score('track', 19.2, 15, 30.), winner]
    assert report_selection.choose(rows) is winner


def test_installed_recipe_matches_selection_on_all_five_seeds():
    from leniax.organism_search import DISCOVERY

    runs = report_selection.read_runs(selection.PANEL / 'runs.csv')
    summary = report_selection.summarize(runs)
    assert len(runs) == 80 and len(summary) == 16
    assert report_selection.choose(summary)['id'] == selection.identifier(DISCOVERY)
    assert DISCOVERY == selection.Recipe((128, 128), 32, 'full', 'low', 'early')

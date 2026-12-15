"""Public discovery pipeline and replayable output."""

import json
import sys

import numpy as np
import pytest

from leniax import organism_search as search


def test_discover_keeps_each_independent_crop_and_separates_groups(monkeypatch, tmp_path):
    # Use two separate regions, including one across the periodic seam.
    def source(recipe, params, indices, seed, family):
        assert recipe is search.DISCOVERY and seed == 41
        assert params.dtype == np.float32
        frames = np.zeros((2, len(indices), 1, 1, 64, 96), np.float32)
        frames[:, :, 0, 0, 0, [0, 95]] = .12345678
        frames[:, :, 0, 0, 0, 48] = .456789
        return frames

    def replay(rows, params, batch, **options):
        for r in rows:
            r.update(clip=np.ones((64, 8, 8), np.uint8), status='confirmed', terminal_groups=1 if r['rule'] != 1 else 2, archive_bin='4-3')
            if r['rule'] == 2:
                r['status'] = 'extinct'

    monkeypatch.setattr(search, '_observe', source)
    monkeypatch.setattr(search, 'validate', replay)
    rules = [[.123456789, .04], [.2, .05], [.3, .06]]
    output = tmp_path / 'results'
    found = search.discover(rules, 41, batch_size=1, output=output)
    assert found.proposals == 6 and len(found.individuals) == len(found.groups) == 2
    assert set(found.archive) == {'4-3'} and found.archive['4-3'] is found.individuals[0]
    assert [r['rule'] for r in found.groups] == [1, 1]
    assert found.individuals[0]['m'] == float(np.float32(rules[0][0]))
    metadata = json.loads((output / 'discovery.json').read_text())
    assert metadata['rules'] == np.asarray(rules, np.float32).tolist()
    assert metadata['seed'] == 41 and metadata['archive'] == {'4-3': 'individuals_0'}
    assert search.Recipe(**{**metadata['recipe'], 'shape': tuple(metadata['recipe']['shape'])}) == search.DISCOVERY
    with np.load(output / 'states.npz', allow_pickle=False) as states:
        assert len(states) == 4
        for name in ('individuals', 'groups'):
            for row, record in zip(getattr(found, name), metadata[name], strict=True):
                crop = states[record['id']]
                assert crop.dtype == np.float32
                assert (crop == np.float32(.456789)).any() or (crop == np.float32(.12345678)).sum() == 2
                np.testing.assert_array_equal(crop, row['state'])
    with pytest.raises(FileExistsError):
        search.discover(rules, 42, output=output)


def test_csv_preserves_global_indices_across_batches_and_empty_result(monkeypatch, tmp_path):
    source = tmp_path / 'rules.csv'
    source.write_text('id,m,s\na,0.2,0.01\nb,0.3,0.02\nc,0.4,0.03\n')
    output = tmp_path / 'empty'
    calls = []

    def evaluate(recipe, params, indices, seed, found, **kwargs):
        calls.append((indices.tolist(), seed))
        assert len(params) == 3

    monkeypatch.setattr(search, 'evaluate_batch', evaluate)
    monkeypatch.setattr(sys, 'argv', ['search', '--rules', str(source), '--output', str(output), '--batch-size', '2', '--seed', '7'])
    search.main()
    assert calls == [([0, 1], 7), ([2], 7)]
    metadata = json.loads((output / 'discovery.json').read_text())
    assert not metadata['individuals'] and not metadata['groups'] and not metadata['archive']
    with np.load(output / 'states.npz', allow_pickle=False) as states:
        assert not states.files


@pytest.mark.parametrize('rules', [[], [.2, .03], [[.2, 0]], [[.2, -.03]], [[np.nan, .02]], [[.2, np.inf]]])
def test_validate_rules_before_simulating(rules):
    with pytest.raises(ValueError):
        search.discover(rules, 0)


@pytest.mark.parametrize('ids', [[], [-1], [1], [[0]], [0.5]])
def test_rule_indices_must_name_real_rows(ids):
    with pytest.raises(ValueError, match='rule indices'):
        search.evaluate_batch(search.DISCOVERY, np.array([[.2, .03]]), np.array(ids), 0, search.Collection())

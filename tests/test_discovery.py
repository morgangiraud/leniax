"""Observation, independent replay and scoring of the matched discovery screen."""

import json
from collections import Counter

import numpy as np
import pytest

from leniax import discovery
from tools import search_organisms as screen


def test_panel_is_paired_and_excludes_future_selection_rules():
    rows = screen.read(screen.PANEL / 'rules.csv')
    assert [(r['panel'], r['cohort'], int(r['index'])) for r in rows] == [
        ('screen', group, i) for group in ('archived', 'fresh') for i in range(256)]
    params = np.array([[r['m'], r['s']] for r in rows], np.float32)
    assert len(np.unique(params, axis=0)) == 512
    arms = screen.read(screen.PANEL / 'screen.csv')
    assert len(arms) == len({r['id'] for r in arms}) == 120
    recipes = Counter((r['width'], r['height'], r['starts'], r['initializer'], r['spacing_R']) for r in arms)
    assert len(recipes) == 40 and set(recipes.values()) == {3}
    for r in arms:
        assert int(r['width']) * int(r['height']) * int(r['starts']) == 524288
        assert (r['source_steps'], r['isolation_steps'], r['confirmation_steps']) == ('512', '1024', '4096')
    for seed in [501, 502, 503]:
        audit = screen.audit_indices(seed, 256)
        assert len(audit) == 52 and sum(i < 256 for i in audit) == 26
        assert audit == screen.audit_indices(seed, 256)


def test_localized_requires_space_and_living_support_on_both_axes():
    state = np.zeros((2, 64, 80), np.float32)
    assert not discovery.localized(state)
    state[1, 0:38, 0:54] = .7
    assert discovery.localized(np.roll(state, (-8, -10), axis=(1, 2)))
    state[0, 38, 0] = 1e-5
    assert not discovery.localized(state)
    state[0, 38, 0] = 1e-8
    assert discovery.localized(state)
    state[0, 38, 0] = np.nan
    assert not discovery.localized(state)
    with pytest.raises(ValueError):
        discovery.localized(state[None])


def test_float32_observation_and_replay_when_jax_x64_is_enabled():
    from jax.experimental import enable_x64

    states = np.random.default_rng(6).random((1, 1, 32, 40), dtype=np.float32)
    params = np.array([[.4, .08]], np.float64)
    with enable_x64():
        stats, frames = discovery.observe(states[:, None], params, 1, 1)
        final, clips = discovery.replay(states, params, 128)
    assert stats['growth'].dtype == frames.dtype == final.dtype == np.float32
    assert clips.dtype == np.uint8
    np.testing.assert_allclose(clips[:, 0], np.rint(np.asarray(frames[0, :, 0, 0]) * 255), atol=1)


def test_replay_uses_exact_state_and_odd_frames_without_leaking_across_rules():
    with np.load(screen.PANEL / 'reference/controls.npz') as data:
        state = data['states'][0]
    source = screen.read(screen.PANEL / 'reference/sources.csv')[0]
    params = np.array([[source['m'], source['s']], [.6, .0001]], np.float32)
    states = np.tile(state, (2, 1, 1, 1))
    worlds = np.stack((states, np.zeros_like(states)), axis=1)
    stats, frames = discovery.observe(worlds, params, 128, 1)
    assert frames.shape == (128, 2, 2, 1, 128, 128)
    np.testing.assert_allclose(stats['intensity'], worlds.mean(axis=(2, 3, 4)), atol=1e-6)
    assert frames.dtype == np.float32 and not np.any(frames[:, :, 1])
    assert discovery.localized(np.asarray(frames[-1, 0, 0])) and not np.any(frames[-1, 1, 0])
    final, clips = discovery.replay(states, params, 128)
    np.testing.assert_allclose(final, frames[-1, :, 0], atol=1e-5)
    expected = np.rint(255 * np.asarray(frames[::2, :, 0, 0])).swapaxes(0, 1)
    np.testing.assert_allclose(clips, expected, atol=1)
    assert final.dtype == np.float32 and clips.dtype == np.uint8
    with pytest.raises(ValueError):
        discovery.observe(worlds, params, 65, 16)
    with pytest.raises(ValueError):
        discovery.replay(states, params, 127)


def test_audits_share_snapshots_and_preserve_both_isolates():
    states = np.zeros((128, 1, 64, 128), np.float32)
    states[:, 0, 0, [0, 64]] = .456789
    proposals, events, info = screen.extract(states, 7, 9, True)
    assert not events and info['oversize'] == 0
    assert len(proposals) == 10  # 4 snapshots and a dense endpoint for each organism
    assert Counter(row['step'] for row in proposals) == {64: 2, 128: 2, 256: 2, 512: 2, 1024: 2}
    for row in proposals:
        assert row['state'].dtype == np.float32
        assert row['state'].sum() == np.float32(.456789)
        assert ('standard' in row['tracks']) == (row['step'] == 512)
        assert ('snapshot' in row['tracks']) == (row['step'] == 256)
        assert ('dense' in row['tracks']) == (row['step'] == 1024)


def test_replay_and_archive_retain_distinct_records_but_count_one_visit(tmp_path, monkeypatch):
    def fake_replay(states, params, steps, *, family=None):
        assert steps in (1024, 3072)
        assert np.all(params == [.25, .0625])
        if steps == 3072:
            assert np.all(states[:, 0, 30, 30] == .875)
        else:
            states[states[:, 0, 30, 30] > 0, 0, 30, 30] = .875
        return states, np.repeat(np.rint(states * 255).astype(np.uint8), 64, axis=1)

    monkeypatch.setattr(discovery, 'replay', fake_replay)
    x = np.zeros((1, 128, 128), np.float32)
    x[0, 28:34, 28:34] = .734527
    rows = [dict(id=i, rule=0, start=i, step=16, side=128, faint=False, tracks={'standard': dict(id=i, parents=())}, state=x.copy()) for i in range(5)]
    rows[2]['tracks']['standard']['parents'] = (0, 1)
    rows[3]['state'][:, 0:6, 0:6] = .6
    rows[4]['state'].fill(0)
    screen.validate(rows, np.array([[.25, .0625]], np.float32), 1)
    assert rows[4]['horizon'] == 1024 and rows[4]['status'] == 'extinct'
    metrics, archive = screen.summarize(rows, {0})
    assert metrics['groups'] == 2 and metrics['confirmed'] == 2
    assert metrics['stationary'] == 2 and metrics['moving'] == 0
    assert metrics['rule_cells'] == metrics['archive_bins'] == metrics['cells'] == metrics['successful_rules'] == 1
    assert list(archive.values()) == [0]
    assert rows[0]['archive_bin'].endswith('-1')
    screen.save(tmp_path, rows, [], [dict(rule=0)], archive)
    records = screen.read(tmp_path / 'candidates.csv')
    assert [r['individual'] for r in records] == ['True', 'True', 'False', 'False', 'False']
    assert json.loads(records[2]['tracks'])['standard']['parents'] == [0, 1]
    with np.load(tmp_path / 'states.npz') as saved:
        assert set(saved) == {'0', '1', '2', '3', '4'}
        np.testing.assert_array_equal(saved['0'], x)


def test_audit_does_not_credit_a_known_merger_as_an_independent_organism():
    states = np.zeros((128, 1, 128, 128), np.float32)
    for i, frame in enumerate(states):
        d = max(5, 12 - i)
        frame[0, 64, [64 - d, 64 + d]] = .5
    rows, events, _ = screen.extract(states, 3, 4, True)
    screen.link_snapshots(rows, events)
    row = next(r for r in rows if 'snapshot' in r['tracks'])
    row.update(status='confirmed', terminal_groups=1)
    for name in ('four', 'snapshot'):
        assert len(row['tracks'][name]['parents']) == 2
        assert not screen.independent(row, name)


def test_motion_bin_distinguishes_zero_from_missing():
    assert screen.archive_bin(dict(compactness=1.05, deformation=None)) == '15-0'
    assert screen.archive_bin(dict(compactness=1.05, deformation=0.)) == '15-1'
    assert screen.archive_bin(dict(compactness=.0, deformation=1.)) == '0-15'


def test_same_step_counts_cannot_combine_different_times_or_repeat_a_world():
    rows = [dict(rule=1, step=step, start=0, cell=f'0-0-{z}-0') for step, z in [(32, 0), (48, 3)]]
    assert screen.same_step_counts(rows) == dict(same_step_worlds=0, nonadjacent_worlds=0)
    rows.extend([dict(rule=1, step=step, start=0, cell='0-0-1-0') for step in (32, 48)])
    assert screen.same_step_counts(rows) == dict(same_step_worlds=1, nonadjacent_worlds=1)
    rows.extend([dict(rule=1, step=48, start=1, cell=f'1-2-3-{x}') for x in (5, 6, 6)])
    assert screen.same_step_counts(rows) == dict(same_step_worlds=2, nonadjacent_worlds=1)


def test_stationarity_audit_separates_monotone_mass_from_unchanging_state():
    import jax.numpy as jnp
    from tools.audit_stationary import build_audit

    def step(x, params):
        return jnp.where(params[:, 0, None, None, None, None] > 0, jnp.roll(x, 1, axis=-1), x), jnp.zeros_like(x)

    states = np.zeros((2, 1, 128, 128), np.float32)
    states[:, 0, 64, 64] = 1
    _, final, kept, monotone, delta = build_audit(step)(states, np.array([[0, 0], [1, 0]], np.float32))
    assert all(discovery.localized(np.asarray(s)) for s in final)
    np.testing.assert_array_equal(kept, [128, 128])
    np.testing.assert_array_equal(monotone, kept)
    np.testing.assert_array_equal(delta, [0, 1])


def test_same_frame_example_is_exact_and_distinct_at_both_checkpoints():
    from leniax.organisms import find_regions

    with np.load(screen.PANEL / 'reference/pair.npz') as data:
        regions = find_regions(data['world'], discovery.RADIUS)
        crops = [r.isolate() for r in regions if r.crop_size() == 128]
        for state in data['states']:
            assert sum(np.array_equal(state, crop) for crop in crops) == 1
        for clips in (data['early'], data['late']):
            assert [screen.measure(c, False)['early_cell'] for c in clips] == ['2-1-0-7', '3-2-7-7']

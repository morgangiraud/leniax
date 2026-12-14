"""Archive selection, lossless display data, caching and comparable grids."""

import base64
import io
import json
import sys

import jax
import numpy as np
import pytest
from PIL import Image

from leniax import atlas
from leniax.map_elites import Elite, GridArchive


def _grid():
    config = {
        'algo': {'algorithm': 'cma_me', 'budget': 20},
        'grid': {'shape': [8, 8], 'features_domain': [[0, 1], [0, 10]]},
        'phenotype': ['behaviours.mass_density', 'behaviours.mass_volume'],
        'world_params': {'R': 2, 'T': 10, 'nb_channels': 1},
        'run_params': {'max_run_iter': 8, 'nb_init_search': 3, 'seed': 1},
        'render_params': {'world_size': [8, 8]},
        'main_path': '/private/path',
        'note': '</script><script>untrusted()</script>',
    }
    grid = GridArchive(config)
    for t, v in [(8, 1), (8, 4), (7, 6), (0, 10)]:
        meta = {'main_path': '/private/path', 'algo': {'init_rng_key': [v, 1]}, 'world_params': dict(config['world_params'], T=v)}
        grid.add(Elite([v], t, [.4, v], meta))
    return grid


def _payload(path):
    html = path.read_text()
    assert '{{' not in html and '/private/path' not in html
    assert '<script>untrusted()' not in html
    return json.loads(html.split('id="data">')[1].split('</script>')[0])


def test_selection_and_periodic_camera():
    grid = _grid()
    assert atlas._select(grid, None, None, None) == [1, 2]
    assert atlas._select(grid, [3, 3, 2], None, 1) == [3, 2]
    assert len(set(atlas._select(grid, None, 1, 2))) == 2
    for invalid in (0, 4, 5):
        with pytest.raises(ValueError, match='archive IDs'):
            atlas._select(grid, [invalid], None, None)
    grid.qd_config['run_params']['max_run_iter'] = 9
    assert atlas._select(grid, None, None, None) == [1, 2, 3]
    assert atlas._select(grid, None, 9, None) == []
    assert atlas._center(np.array([255, 0, 0, 0, 255])) == (0, 2)


def test_pack_tiled_pixels_round_trip():
    clip = np.random.default_rng(0).integers(0, 256, (7, 8, 8), dtype=np.uint8)
    packed = atlas._pack(clip, 4, {})
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(packed['png']))))
    assert packed['cols'] == 3
    restored = sheet.reshape(3, 8, 3, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    np.testing.assert_array_equal(restored[:7], clip)


def test_gallery_cache_and_shared_metrics(tmp_path, monkeypatch):
    run = tmp_path / 'run #1'
    run.mkdir()
    archive = run / 'final.json'
    _grid().save(archive)
    original = archive.read_bytes()
    calls = []

    def fake_replay(config, elites, **options):
        for elite in elites:
            calls.append(elite.solution)
            clip = np.full((4, 8, 8), 128, np.uint8)
            v = elite.features[1]
            yield elite, clip, 1, 8, dict(mass_density=.4, mass_volume=v, mass_speed=.2)

    monkeypatch.setattr(atlas.atlas_replay, 'replay', fake_replay)
    page = atlas.build_atlas(archive)
    assert page == run / 'atlas.html'
    data = _payload(page)
    assert len(data['bins']) == 4
    assert len(data['specimens']) == len(calls) == 2
    for entry in data['specimens']:
        assert entry['signals']['coherent_speed'] is None
        assert 'compactness' in entry['signals']
        assert set(entry['stats']) == {'mass_speed', 'mass_volume', 'mass_density'}
    assert data['config']['note'] == _grid().qd_config['note']
    atlas.build_atlas(archive)
    assert len(calls) == 2
    (tmp_path / 'atlas.html').write_text('older gallery with no report')
    shortlist = run / 'shortlist.json'
    shortlist.write_bytes(original)
    assert atlas.build_atlas(shortlist) == run / 'shortlist.html'
    assert atlas.build_atlas(archive, ids=[1]) == run / 'selection.html'
    assert len(_payload(page)['specimens']) == 2
    monkeypatch.setattr(sys, 'argv', ['atlas', str(tmp_path), '--index-only'])
    monkeypatch.setattr(atlas.qd, 'search_devices', lambda *a: pytest.fail('index accessed a device'))
    atlas.main()
    report, = _payload(tmp_path / 'index.html')
    assert report['link'] == 'run%20%231/atlas.html'
    assert report['occupied'] == 4 and report['verified'] == report['survivors'] == 2
    assert report['shared']['mass_speed'] == {'bins': 1, 'median': .2}
    assert report['shared']['mass_volume'] == {'bins': 2, 'median': 2.5}
    atlas.build_atlas(archive, device=jax.devices()[0], frames=4, ids=[1], output=run / 'pick.html')
    assert len(calls) == 3
    assert archive.read_bytes() == original


def test_clip_signals_use_individual_time_scale(tmp_path, monkeypatch):
    archive = tmp_path / 'final.json'
    _grid().save(archive)

    def fake_replay(config, elites, **options):
        for elite in elites:
            yield elite, np.zeros((4, 8, 8), np.uint8), 0, 8, dict(mass_density=.4, mass_volume=elite.features[1], mass_speed=.2)

    def signals(clip, stride, radius, time_scale):
        assert clip.shape == (4, 8, 8) and clip.dtype == np.uint8
        assert (stride, radius) == (1, 2)
        return {'coherent_speed': time_scale}

    monkeypatch.setattr(atlas.atlas_replay, 'replay', fake_replay)
    monkeypatch.setattr(atlas, 'clip_signals', signals)
    data = _payload(atlas.build_atlas(archive, stride=1))
    assert {s['id']: s['signals']['coherent_speed'] for s in data['specimens']} == {1: 1, 2: 4}


def test_drift_keeps_map_but_excludes_clip(tmp_path, monkeypatch):
    archive = tmp_path / 'final.json'
    _grid().save(archive)

    def drift(config, elites, **options):
        for elite in elites:
            yield elite, [], 1, 5, {}

    monkeypatch.setattr(atlas.atlas_replay, 'replay', drift)
    data = _payload(atlas.build_atlas(archive))
    assert data['skipped'] == [1, 2] and data['specimens'] == []
    assert len(data['bins']) == 4
    with pytest.raises(ValueError, match='output'):
        atlas.build_atlas(archive, output=archive)

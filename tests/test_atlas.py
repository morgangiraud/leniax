"""Organism archive selection, exact validation clips, map counts and run summaries."""

import base64
import io
import json
import sys

import numpy as np
import pytest
from PIL import Image

from leniax import atlas


def _run(root, *, empty=False):
    root.mkdir()
    individuals, groups, clips = [], [], {}
    rows = [(0, '4-3', 'a', 8), (0, '4-3', 'b', 8), (0, '2-0', 'b', 16), (1, '4-3', 'c', 8)]
    for i, (rule, cell, shared, side) in enumerate([] if empty else rows):
        uid = f'individuals_{i}' if i < 3 else 'groups_0'
        record = dict(id=uid, rule=rule, seed=1, start=i, step=64, side=side, horizon=4096, m=.25, s=.04,
                      archive_bin=cell, cell=shared, multipart=i == 2, compactness=.28, coherent_speed=.6 if i == 1 else None,
                      deformation=.15 if cell == '4-3' else None,
                      tracks={'standard': dict(id=2, parents=[], frames=2)})
        (individuals if i < 3 else groups).append(record)
        clips[uid] = np.random.default_rng(i).integers(0, 256, size=(64, side, side), dtype=np.uint8)
    archive = {} if empty else {'4-3': 'individuals_1', '2-0': 'individuals_2'}
    run = dict(algorithm='map_elites', seed=1, recipe=dict(starts=32, shape=[128, 128]), events=[],
               individuals=individuals, groups=groups, rules=[[.25, .04], [.25, .04]], archive=archive)
    path = root / 'discovery.json'
    path.write_text(json.dumps(run))
    np.savez_compressed(root / 'clips.npz', **clips)
    return path


def _payload(path):
    html = path.read_text()
    assert '{{' not in html and '<script>untrusted()' not in html
    return json.loads(html.split('id="data">')[1].split('</script>')[0])


def _decode(specimen):
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(specimen['png']))))
    side, cols = specimen['row']['side'], specimen['cols']
    return sheet.reshape(-1, side, cols, side).transpose(0, 2, 1, 3).reshape(-1, side, side)


def test_gallery_preserves_ids_and_exact_validation_frames(tmp_path):
    # The first crop and the winning crop have identical genes and archive bins.
    # Only the original identifier ties a winner to the correct frames.
    archive = _run(tmp_path / 'run')
    original = archive.read_bytes()
    page = atlas.build_atlas(archive)
    assert page.name == 'atlas.html'
    data = _payload(page)
    assert data['winners'] == [[2, 4, 3, 2, .28, .15], [3, 2, 0, 1, .28, None]]
    assert {s['id'] for s in data['specimens']} == {2, 3}
    with np.load(archive.with_name('clips.npz'), allow_pickle=False) as bank:
        for item in data['specimens']:
            assert item['kind'] == 'winner'
            np.testing.assert_array_equal(_decode(item), bank[item['row']['id']])
    assert atlas._center(np.array([255, 0, 0, 0, 255])) == (0, 2)
    assert archive.read_bytes() == original


def test_all_and_manual_selection_include_groups_outside_the_grid(tmp_path):
    archive = _run(tmp_path / 'A')
    overview = _payload(atlas.build_atlas(archive, include_all=True))
    assert {s['id']: s['kind'] for s in overview['specimens']} == {1: 'individual', 2: 'winner', 3: 'winner', 4: 'group'}
    assert len(overview['winners']) == 2
    assert overview['run']['individuals'] == 3 and overview['run']['groups'] == 1
    assert overview['run']['cells'] == 2 and overview['run']['successful'] == 1
    assert overview['run']['moving'] == 1 and overview['run']['multipart'] == 1
    page = atlas.build_atlas(archive, ids=[1, 1, 4])
    assert page.name == 'selection.html'
    assert {s['id'] for s in _payload(page)['specimens']} == {1, 4}
    assert _payload(archive.with_name('atlas.html')) == overview
    for invalid in (0, -1, 5):
        with pytest.raises(ValueError, match='specimen IDs'):
            atlas.build_atlas(archive, ids=[invalid])
    with pytest.raises(ValueError, match='output'):
        atlas.build_atlas(archive, output=archive)


def test_lineage_links_are_scoped_to_the_same_rule_and_start(tmp_path):
    archive = _run(tmp_path / 'family')
    data = json.loads(archive.read_text())
    data['family'] = dict(version='v2', channels=3, filters='[{},{}]')
    data['rules'][0] += [.3, .02, 1, .7, 10]
    data['individuals'][1]['start'] = data['groups'][0]['start'] = 0
    data['individuals'][1]['tracks']['standard']['id'] = 4
    event = dict(rule=0, start=0, step=32, kind='split', parents=[3], children=[4, 5])
    data['events'] = [event, dict(event, rule=1), dict(event, start=1)]
    archive.write_text(json.dumps(data))
    page = _payload(atlas.build_atlas(archive, ids=[2]))
    assert page['run']['channels'] == 3 and page['run']['kernels'] == 2
    specimen, = page['specimens']
    assert specimen['rule'] == data['rules'][0]
    assert specimen['source'] == [1, 2]
    assert specimen['events'] == [event]


def test_cli_and_comparison_include_empty_runs_and_skip_unrelated_files(tmp_path, monkeypatch):
    archive = _run(tmp_path / 'run #1')
    _run(tmp_path / 'empty', empty=True)
    (tmp_path / 'old').mkdir()
    (tmp_path / 'old/atlas.html').write_text('unrelated gallery')
    (tmp_path / 'old/atlas.json').write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['atlas', str(tmp_path), '--limit', '1'])
    atlas.main()
    before = _payload(tmp_path / 'index.html')
    empty, report = before
    assert report['link'] == 'run%20%231/atlas.html'
    assert report['occupied'] == report['cells'] == 2 and report['clips'] == 1
    assert report['winner_cells'] == 1 and empty['winner_cells'] == 0
    assert report['preview'][0]['side'] in (8, 16)
    assert empty['occupied'] == empty['clips'] == 0 and not empty['preview']
    assert _payload(tmp_path / 'empty/atlas.html')['specimens'] == []
    monkeypatch.setattr(sys, 'argv', ['atlas', str(tmp_path), '--index-only'])
    monkeypatch.setattr(atlas, 'build_atlas', lambda *a, **kw: pytest.fail('index should read only reports'))
    archive.unlink()
    atlas.main()
    assert _payload(tmp_path / 'index.html') == before


def test_reject_invalid_clip_and_winner_references(tmp_path):
    archive = _run(tmp_path / 'organisms')
    run = json.loads(archive.read_text())
    run['individuals'][1]['note'] = '</script><script>untrusted()</script>'
    archive.write_text(json.dumps(run))
    assert _payload(atlas.build_atlas(archive, ids=[2]))['specimens'][0]['row']['note'] == run['individuals'][1]['note']
    np.savez(archive.with_name('clips.npz'), individuals_1=np.zeros((64, 8, 8), np.float32))
    with pytest.raises(ValueError, match='clip'):
        atlas.build_atlas(archive)
    run['archive']['4-3'] = 'groups_0'
    archive.write_text(json.dumps(run))
    with pytest.raises(ValueError, match='reference an individual'):
        atlas.build_atlas(archive)

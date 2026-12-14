"""Re-bin saved Leniax winners and check what the archive coordinates preserve.

Run from the project root with python -m tools.analyze_archive_axes --help.
The defaults and the illustrative specimen IDs are for experiment 021.
"""

import argparse
import base64
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import irfft2, rfft2
from scipy.ndimage import label as label_components
from scipy.stats import rankdata, spearmanr

from leniax.map_elites import GridArchive
from leniax import atlas
from leniax.behavior import clip_signals
from tools.replay_archive_axes import replay_checks


AXES = {
    'd': ('mass_density', 0, 1), 'D': ('mass_density', .25, 1),
    'S': ('mass_speed', 0, 1), 'V': ('mass_volume', 0, 10),
    'C': ('compactness', 0, 1.05), 'G': ('growth_density', .5, .75),
    'M': ('mass', 0, 10), 'A': ('mass_growth_dist', 0, 1),
}
PAIRS = ('dS', 'DS', 'dV', 'DV', 'dC', 'DC', 'VC', 'VS')
REFERENCES = ('largest', 'roughness', 'area50', 'peak32', 'shift32', 'change64')


def components(frame):
    """8-connected bright areas, including diagonal joins across the two seams."""
    labels, _ = label_components(frame > .5, structure=np.ones((3, 3)))
    for view in (labels, labels.T):
        for offset in (-1, 0, 1):
            top, bottom = view[0], np.roll(view[-1], offset)
            for i in np.flatnonzero((top != 0) & (bottom != 0) & (top != bottom)):
                a, b = view[0, i], view[-1, (i - offset) % view.shape[1]]
                if a != b:
                    labels[labels == b] = a
    sizes = np.bincount(labels.ravel())[1:]
    return (sizes >= 10).sum(), sizes.max(initial=0) / max(1, sizes.sum())


def decode(item):
    image = Image.open(io.BytesIO(base64.b64decode(item['png'])))
    tiles = np.asarray(image).reshape(8, 128, 8, 128)
    return tiles.transpose(0, 2, 1, 3).reshape(64, 128, 128).astype(np.float32) / 255


def measure(item):
    elite = item['elite']
    meta = elite['metadata']
    rule = tuple(meta['kernels_params'][0]['gf_params'])
    key = (rule, tuple(meta['algo']['init_rng_key']), meta['algo']['best_init_idxs'][0])
    clip = decode(item)
    out = dict(id=item['id'], rule=str(rule), key=str(key), **item['stats'])
    world = meta['world_params']
    item['signals'] = clip_signals(clip, 2, world['R'], world['T'])
    out.update(item['signals'])

    # Use every fourth simulation step. Each lag has one common best translation
    # over all available frame pairs, using normalized circular cross-correlation.
    x = clip[::2]
    spectrum = rfft2(x)
    spectrum[:, 0, 0] = 0
    norm = np.maximum(np.sqrt(x.var(axis=(1, 2)) * 128**2), 1e-12)
    for lag in (16, 32, 64):
        j = lag // 4
        cross = spectrum[j:] * spectrum[:-j].conj() / (norm[j:] * norm[:-j])[:, None, None]
        corr = irfft2(cross.mean(axis=0))
        offset = np.array(np.unravel_index(corr.argmax(), corr.shape))
        out[f'peak{lag}'] = corr.max()
        out[f'shift{lag}'] = np.linalg.norm((offset + 64) % 128 - 64)
    counts, fractions = zip(*(components(x[i]) for i in (0, 8, 16, 24)))
    out['parts'] = counts[2]
    out['min_parts'] = min(counts)
    out['largest'] = np.mean(fractions)
    mask = x > .5
    area = mask.sum((1, 2))
    perimeter = sum(np.count_nonzero(mask != np.roll(mask, 1, axis=a), axis=(1, 2)) for a in (1, 2))
    out['roughness'] = np.mean(perimeter**2 / np.maximum(1, area))
    out['area50'] = area.mean()
    out['change64'] = (np.abs(x[16:] - x[:-16]).sum((1, 2)) / (x[16:] + x[:-16]).sum((1, 2))).mean()
    return out


def read_atlas(path, axis, output=None):
    html = (path / 'atlas.html').read_text()
    doc = json.loads(html.split('<script type="application/json" id="data">')[1].split('</script>')[0])
    cfg = doc['config']
    items = sorted(doc['specimens'], key=lambda s: s['id'])
    if (cfg['phenotype'] != ['behaviours.mass_density', f'behaviours.mass_{axis}']
            or cfg['render_params']['world_size'] != [128, 128] or cfg['world_params']['nb_channels'] != 1
            or cfg['run_params']['max_run_iter'] != 1024 or doc['stride'] != 2
            or [i['id'] for i in items] != [row[0] for row in doc['bins'] if row[3] == 1024]
            or any(i['first'] != 897 or i['cols'] != 8 for i in items)):
        raise ValueError(f'Expected the complete 64-frame density × {axis} atlas for the base run')
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(measure, items))
    print(axis, '| occupied', len(doc['bins']), '| density below .25', sum(row[4] < .25 for row in doc['bins']))
    names = [k.removeprefix('behaviours.') for k in cfg['phenotype']]
    if any([s['stats'][k] for k in names] != s['elite']['features'] for s in items):
        raise ValueError('The atlas replay changed an archived coordinate')
    if output:
        atlas._write(output / f'{axis}.html', atlas._page('atlas', doc, 'render', 'export', 'viewer'))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}, {i['id']: i for i in items}


def coordinates(data, pair):
    names, low, high = zip(*(AXES[a] for a in pair))
    raw = np.column_stack([data[name] for name in names])
    return np.clip((raw - low) / np.subtract(high, low), 0, 1)


def cells(data, pair, size=64):
    names, low, high = zip(*(AXES[a] for a in pair))
    grid = GridArchive({'algo': {'algorithm': 'cma_me'}, 'grid': {'shape': [size, size], 'features_domain': list(zip(low, high))}})
    return np.array([grid.get_index(values) for values in zip(*(data[name] for name in names))])


def occupancy(data, pair, size=64):
    return len(np.unique(cells(data, pair, size), axis=0))


def neighbor_error(x, y, pair):
    """Mean absolute percentile gap to five neighbors from the other run."""
    a, b = coordinates(x, pair), coordinates(y, pair)
    distances = ((a[:, None] - b[None, :])**2).sum(-1)
    distances[x['rule'][:, None] == y['rule'][None, :]] = np.inf
    nearest = distances.argpartition(4, axis=0)[:5]
    ranks = rankdata(np.vstack([np.r_[x[k], y[k]] for k in REFERENCES]), axis=1) * 100 / (len(a) + len(b))
    return np.abs(ranks[:, nearest] - ranks[:, None, len(a):]).mean(axis=(1, 2))


def report(volume, speed, pooled):
    for data in (volume, speed, pooled):
        high = data['mass_speed'] > .25
        fixed = high.copy()
        for lag in (16, 32, 64):
            fixed &= (data[f'peak{lag}'] > .8) & (data[f'shift{lag}'] == 0)
        low = data['compactness'] < .2
        multi = data['parts'] >= 2
        print('Winners', len(high), '| fast', high.sum(), '| zero shift', fixed.sum(), '| of those multipart', (fixed & multi).sum())
        print('Low compactness', low.sum(), '| multipart at all four times', (low & (data['min_parts'] >= 2)).sum(), '| multipart at midpoint', multi.sum())
        print('Density correlations with S, V and C', [round(spearmanr(data['mass_density'], data[AXES[a][0]]).statistic, 3) for a in 'SVC'])
    print('Pair | volume | speed | pooled | pooled 32 | neighbor error | excluding area |', *REFERENCES)
    for pair in PAIRS:
        errors = (neighbor_error(volume, speed, pair) + neighbor_error(speed, volume, pair)) / 2
        no_area = np.delete(errors, REFERENCES.index('area50')).mean()
        print(pair, *(occupancy(d, pair) for d in (volume, speed, pooled)), occupancy(pooled, pair, 32),
              round(errors.mean(), 2), round(no_area, 2), errors.round(2))


def report_cpu(windows, scores):
    success = scores['N'] == 1024
    rows = np.flatnonzero(success.any(1))
    print('Fresh starts', success.size, '| successes', success.sum(), '| rules', len(rows), 'of', len(success))
    first = {k: x[rows, success[rows].argmax(1)] for k, x in scores.items()}
    i, left, right = np.where(success[:, :, None] & success[:, None, :] & np.triu(np.ones((32, 32), bool), 1))
    starts = [{k: x[i, j] for k, x in scores.items()} for j in (left, right)]
    print('Spearman correlations per run with previous window, density, volume and speed')
    for name in windows[0][0]:
        print(name, *[np.round([spearmanr(b[name], v).statistic for v in (a[name], b['mass_density'], b['mass_volume'], b['mass_speed'])], 3)
                      for a, b in windows])
    print('Pair | fresh bins | % same cell for adjacent windows per run | % same cell over', len(i), 'pairs of fresh starts')
    for pair in (*PAIRS, 'DM', 'DA', 'DG', 'VG', 'GC'):
        print(pair, occupancy(first, pair), *[round(100 * np.mean((cells(a, pair) == cells(b, pair)).all(1)), 1) for a, b in [*windows, starts]])


def plot(path, data, v_items, s_items):
    import matplotlib.pyplot as plt

    ink, muted = '#172c42', '#4b6277'
    fig = plt.figure(figsize=(13, 8.4), facecolor='white')
    fig.text(.055, .935, 'What separates long-lived Lenia patterns?', fontsize=22, weight='bold', color=ink)
    multi = data['parts'] >= 2
    fig.text(.056, .892, f'{len(multi):,} distinct winning starts   /   1,024 steps', fontsize=12, color=muted)
    groups = [(~multi, '#167e96', 'One body'), (multi, '#d96221', 'Multiple bodies')]
    panels = fig.add_gridspec(1, 3, left=.06, right=.975, bottom=.515, top=.80, wspace=.21)
    for i, (name, label, hi) in enumerate([('mass_speed', 'Centroid speed', 1), ('mass_volume', 'Volume', 10), ('compactness', 'Compactness', 1.05)]):
        ax = fig.add_subplot(panels[i])
        ax.axvspan(0, .25, color='#f0f3f6')
        for mask, color, legend in groups:
            ax.scatter(data['mass_density'][mask], np.minimum(data[name][mask], hi), s=10, color=color, alpha=.66, lw=0, label=legend)
        ax.set(xlim=(0, 1.015), ylim=(-hi * .025, hi * 1.035), xticks=np.arange(5) / 4)
        ax.set_title(label, loc='left', color=ink, weight='bold', pad=10, fontsize=14)
        ax.set_xlabel('Mass density', color=muted)
        ax.tick_params(length=0, colors=muted, pad=5)
        ax.set_axisbelow(True)
        ax.grid(color='#e2e8ed')
        ax.spines[:].set_visible(False)
    ax.legend(loc='upper right', bbox_to_anchor=(1, .935), bbox_transform=fig.transFigure,
              frameon=False, labelcolor=ink, markerscale=2.6, ncol=2, fontsize=12, handletextpad=.2)
    fig.text(.055, .38, 'Similar speeds, different motion', color=ink, weight='bold', fontsize=14)
    fig.text(.437, .38, 'Three patterns in the same density × speed cell', color=ink, weight='bold', fontsize=14)
    tiles = fig.add_gridspec(1, 5, left=.053, right=.976, bottom=.14, top=.358, wspace=.18)
    examples = [(s_items, 1862, 'Two bodies'), (s_items, 2221, 'Glider'), (v_items, 75, 'Disk'), (v_items, 26, 'Band'), (v_items, 2399, 'Pair')]
    for i, (items, idx, label) in enumerate(examples):
        ax = fig.add_subplot(tiles[i])
        clip = decode(items[idx])
        a, b = clip[16], clip[32]
        # Overlay two fixed world coordinates. Unchanged pixels appear white.
        ax.imshow(np.stack([b, .65 * a + .35 * b, a], axis=-1), interpolation='nearest')
        ax.axis('off')
        source = 'S' if items is s_items else 'V'
        stat = items[idx]['stats']
        value = f"Speed {stat['mass_speed']:.3f}" if i < 2 else f"Compactness {items[idx]['signals']['compactness']:.2f}"
        ax.text(.5, -.13, f'{label} · {source} #{idx}', transform=ax.transAxes, ha='center', fontsize=11, weight='bold', color=ink)
        ax.text(.5, -.245, value, transform=ax.transAxes, ha='center', fontsize=10, color=muted)
    fig.text(.055, .025, 'Blue and orange show frames 32 steps apart. White shows overlap.    S = speed run    V = volume run', color=muted, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--volume', type=Path, default=Path('outputs/search-gpu-U8GrCwgL/cmame/base'))
    parser.add_argument('--speed', type=Path, default=Path('outputs/search-gpu-fFBxGmrf/cmame/base'))
    parser.add_argument('--replay', action='store_true', help='Also run the CPU checks using both final.json files')
    parser.add_argument('--atlas-dir', type=Path, help='Write updated volume.html and speed.html from the saved clips')
    parser.add_argument('--csv', type=Path, help='Write all clip measurements with one row per atlas ID')
    parser.add_argument('--figure', type=Path, help='Plot the two original runs and selected atlas IDs')
    args = parser.parse_args()
    volume, v_items = read_atlas(args.volume, 'volume', args.atlas_dir)
    speed, s_items = read_atlas(args.speed, 'speed', args.atlas_dir)
    keep = ~np.isin(speed['key'], volume['key'])
    pooled = {k: np.r_[v, speed[k][keep]] for k, v in volume.items()}
    report(volume, speed, pooled)
    if args.csv:
        with args.csv.open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['run', *volume])
            for name, data in [('volume', volume), ('speed', speed)]:
                writer.writerows((name, *row) for row in zip(*(data[k] for k in volume)))
    if args.figure:
        plot(args.figure, pooled, v_items, s_items)
    if args.replay:
        report_cpu(*replay_checks([args.volume, args.speed]))


if __name__ == '__main__':
    main()

"""Build offline galleries from Leniax search archives and compare completed runs."""

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.parse import quote

import jax
import numpy as np
from PIL import Image

from . import atlas_replay, qd
from .behavior import clip_signals
from .map_elites import GridArchive

ASSETS = Path(__file__).with_name('assets')
LOGGER = logging.getLogger(__name__)
CLIP_VERSION = 2  # Bump when the encoding, framing or derived clip data changes.


def _json(data) -> str:
    # Archive strings must never close a script element or create markup.
    return json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')


def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def _png(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format='PNG', compress_level=2)
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _center(axis):
    """Find the shortest arc containing the pattern, including across a seam."""
    idx = np.flatnonzero(axis > 1)
    if not len(idx):
        return len(axis) / 2, len(axis)
    gaps = np.diff(idx, append=idx[0] + len(axis))
    cut = gaps.argmax()
    span = len(axis) - gaps[cut] + 1
    return float((idx[cut] + 1 - span / 2) % len(axis)), int(span)


def _pack(clip, first, descriptors):
    """Tile grayscale samples into one lossless image for native browser decoding."""
    n, h, w = clip.shape
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * cols, h, w), dtype=np.uint8)
    sheet[:n] = clip
    sheet = sheet.reshape(rows, cols, h, w).transpose(0, 2, 1, 3).reshape(rows * h, cols * w)
    path, span = [], 0
    for plane in clip:
        x, sx = _center(plane.max(axis=0))
        y, sy = _center(plane.max(axis=1))
        path.append([x, y])
        span = max(span, sx, sy)
    # Use a fixed scale for the clip. Fall back to the world if the shortest
    # arc is ambiguous and switches between distant components.
    size = min(w, math.ceil(span * 1.36))
    jumps = np.abs(np.diff(path, axis=0))
    if size == w or (np.minimum(jumps, w - jumps) > w / 4).any():
        size, path = w, [[w / 2, h / 2]] * n
    change = float(np.abs(np.diff(clip.astype(np.int16), axis=0)).mean()) if n > 1 else 0
    return dict(png=_png(sheet), poster=_png(clip[n // 2]), path=path, size=size, first=first,
                cols=cols, change=change, stats=descriptors)


def _spread(items, coords, limit, start):
    """Select widely spaced items in normalized behavior coordinates."""
    dist = np.full(len(items), np.inf)
    pos = start
    result = []
    for _ in range(min(limit, len(items))):
        result.append(items[pos])
        dist = np.minimum(dist, np.square(coords - coords[pos]).sum(axis=1))
        dist[pos] = -1
        pos = int(dist.argmax())
    return result


def _select(grid, ids, min_steps, limit):
    """Keep all survivors by default, or the longest 24 if none reach the horizon."""
    entries = list(grid.elites.values())
    if ids:
        if any(i < 1 or i > len(entries) or entries[i - 1].fitness < 1 for i in ids):
            raise ValueError('Choose one-based archive IDs with at least one valid step')
        return list(dict.fromkeys(ids))
    horizon = grid.qd_config['run_params']['max_run_iter']
    selected = [i for i, e in enumerate(entries, 1) if e.fitness >= (min_steps or horizon)]
    if not selected and min_steps is None:
        selected = [i for i, e in enumerate(entries, 1) if e.fitness > 0]
        selected.sort(key=lambda i: -entries[i - 1].fitness)
        return selected[:limit or 24]
    if limit is None or limit >= len(selected):
        return selected
    # Farthest-first sampling covers the grid even in a small preview.
    coords = np.asarray(list(grid.elites))[np.array(selected) - 1] / np.asarray(grid.shape)
    return _spread(selected, coords, limit, int(coords[:, -1].argmax()))


def _overview(specimens, width):
    """Lead with a moving, well-framed clip and a variety of behaviors."""
    if not specimens:
        return []
    ranked = sorted(specimens, key=lambda s: -s['change'])
    start = next((i for i, s in enumerate(ranked) if s['size'] < width), 0)
    coords = np.array([[s['stats'][key] for key in atlas_replay.DESCRIPTORS] for s in ranked]) / [1, 1, 10]
    front = _spread(ranked, coords, 18, start)
    shown = {s['id'] for s in front}
    return front + [s for s in ranked if s['id'] not in shown]


def _clips(grid, selected, directory, device, frames, stride, batch_size, refresh):
    """Cache density separately from styling. Invalidate on data or replay changes."""
    cfg = grid.qd_config
    entries = list(grid.elites.values())
    digest = hashlib.sha256(_json([CLIP_VERSION, jax.__version__, device.platform, device.device_kind, frames, stride, cfg]).encode())
    for source in sorted(Path(__file__).parent.glob('*.py')):
        if source.name == 'atlas.py':
            continue
        digest.update(source.read_bytes())
    paths = {}
    for i in selected:
        key = digest.copy()
        key.update(_json(asdict(entries[i - 1])).encode())
        paths[i] = directory / (key.hexdigest() + '.json')
    missing = [i for i, path in paths.items() if refresh or not path.exists()]
    LOGGER.info('%s, %d cached clips, %d to replay', device.device_kind, len(selected) - len(missing), len(missing))
    skipped = []
    with jax.default_device(device):
        runs = atlas_replay.replay(cfg, [entries[i - 1] for i in missing], frames=frames, stride=stride, batch_size=batch_size)
        for i, (e, clip, first, actual, descriptors) in zip(missing, runs, strict=True):
            if not len(clip):
                skipped.append(i)
                LOGGER.warning('Skipping #%d, replay lasted %d steps, archive recorded %g', i, actual, e.fitness)
                continue
            packed = _pack(clip, first, descriptors)
            # These estimates use the sampled, quantized display frames. Keep
            # them separate from replay means and the original search axes.
            world = e.metadata['world_params']
            packed['signals'] = clip_signals(clip, stride, world['R'], world['T'])
            _write(paths[i], _json(packed))
    specimens = []
    for i in selected:
        if i not in skipped:
            elite = asdict(entries[i - 1])
            elite['metadata'].pop('main_path', None)
            specimens.append(dict(id=i, elite=elite, **json.loads(paths[i].read_bytes())))
    return specimens, skipped


def _summary(grid, specimens, skipped):
    cfg = grid.qd_config
    horizon = cfg['run_params']['max_run_iter']
    scores = [e.fitness for e in grid.elites.values()]
    winners = [s for s in specimens if s['elite']['fitness'] == horizon]
    # Re-bin both sets on identical reference grids. Clip values outside the
    # range into edge bins, using the same boundary convention for every run.
    shared = {}
    for key, upper in [('mass_speed', 1), ('mass_volume', 10)]:
        values = np.array([[s['stats']['mass_density'], s['stats'][key]] for s in winners]).reshape(-1, 2)
        indices = np.clip((values + 1e-6) * 64 / [1, upper], 0, 63).astype(int)
        shared[key] = dict(bins=len(np.unique(indices, axis=0)), median=float(np.median(values[:, 1])) if len(values) else None)
    # Show a selection of different behaviors rather than six near-identical
    # examples from the most densely populated region of each search.
    ordered = sorted((winners or specimens)[:6], key=lambda s: s['stats']['mass_speed'])
    preview = []
    for s in ordered:
        preview.append(dict(id=s['id'], poster=s['poster'], size=s['size'], center=s['path'][len(s['path']) // 2]))
    return dict(axes=cfg['phenotype'], algorithm=grid.algorithm, budget=cfg['algo']['budget'], seed=cfg['run_params']['seed'],
                starts=cfg['run_params']['nb_init_search'], horizon=horizon, world=cfg['render_params']['world_size'][0],
                capacity=math.prod(grid.shape), occupied=len(scores), survivors=scores.count(horizon), verified=len(winners),
                skipped=skipped, shared=shared, preview=preview, clips=len(specimens))


def _page(name, data, *scripts):
    template = (ASSETS / f'{name}.html').read_text(encoding='utf-8')
    css = (ASSETS / 'atlas.css').read_text(encoding='utf-8')
    js = '\n'.join((ASSETS / f'{script}.js').read_text(encoding='utf-8') for script in scripts)
    return template.replace('{{CSS}}', css).replace('{{JS}}', js).replace('{{DATA}}', _json(data))


def build_atlas(archive: Path, *, device=None, frames=64, stride=2, batch_size=24, ids=None, limit=None,
                min_steps=None, output: Path | None = None, refresh=False) -> Path:
    """Create a self-contained HTML explorer and a small comparison summary."""
    start = perf_counter()
    archive = Path(archive)
    if output is None:
        if archive.name == 'final.json':
            output = archive.with_name('selection.html' if ids else 'atlas.html')
        else:
            output = archive.with_suffix('.html')
    if output.suffix != '.html' or output.resolve() == archive.resolve() or (
            output.name == 'atlas.html' and output.with_suffix('.json').resolve() == archive.resolve()):
        raise ValueError('Choose an HTML output separate from the archive')
    if min(frames, stride, batch_size, *[v for v in (limit, min_steps) if v is not None]) <= 0:
        raise ValueError('Frame count, stride, batch size, limit and minimum lifetime must be positive')
    grid = GridArchive.load(archive)
    cfg = grid.qd_config.copy()
    cfg.pop('main_path', None)
    size = cfg['render_params']['world_size']
    if len(size) != 2 or size[0] != size[1] or len(grid.shape) != 2:
        raise ValueError('The atlas requires a square 2D world with two behavior axes')
    selected = _select(grid, ids, min_steps, limit)
    if device is None:
        device = qd.search_devices()[0]
    specimens, skipped = _clips(grid, selected, archive.parent / '.atlas-cache', device, frames, stride, batch_size, refresh)
    specimens = _overview(specimens, size[0])
    report = _summary(grid, specimens, skipped)
    data = dict(config=cfg, stride=stride, specimens=specimens, skipped=skipped,
                bins=[[i, *key, int(e.fitness), *e.features] for i, (key, e) in enumerate(grid.elites.items(), 1)])
    _write(output, _page('atlas', data, 'render', 'export', 'viewer'))
    if output.name == 'atlas.html':
        _write(output.with_suffix('.json'), _json(report))
    LOGGER.info('%d clips in %.2fs, open %s', len(specimens), perf_counter() - start, output.resolve())
    return output


def compare(pages: list[Path], output: Path) -> None:
    """Link already generated galleries and compare full-length winners."""
    reports = []
    for page in pages:
        if not page.is_file() or not page.with_suffix('.json').is_file():
            LOGGER.warning('Skipping incomplete gallery %s', page)
            continue
        path = Path(os.path.relpath(page, output.parent))
        report = json.loads(page.with_suffix('.json').read_bytes())
        reports.append(dict(report, link=quote(path.as_posix()), name=path.parent.as_posix()))
    if not reports:
        raise ValueError(f'No complete galleries in {output.parent}')
    _write(output, _page('compare', reports, 'render', 'compare'))
    LOGGER.info('Open %s', output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='final.json or a directory containing one or more searches')
    parser.add_argument('--device', choices=('auto', 'cpu', 'gpu'), default='auto')
    parser.add_argument('--frames', type=int, default=64, help='Tail frames per clip (default 64)')
    parser.add_argument('--stride', type=int, default=2, help='Simulation steps per sampled frame (default 2)')
    parser.add_argument('--batch-size', type=int, default=24, help='Parallel replays (default 24)')
    parser.add_argument('--ids', type=int, nargs='+', help='One-based archive entry numbers, overriding filters')
    parser.add_argument('--limit', type=int, help='Limit previews to a spread of behaviors')
    parser.add_argument('--min-steps', type=int, help='Minimum lifetime (default full length)')
    parser.add_argument('--out', type=Path, help='Custom HTML filename for one archive')
    parser.add_argument('--refresh', action='store_true', help='Ignore cached clips')
    parser.add_argument('--index-only', action='store_true', help='Link existing atlases in a directory without replay')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    folder = args.path.is_dir()
    if folder and (args.out or args.ids):
        parser.error('Pass one archive file when using --ids or --out')
    if args.index_only and not folder:
        parser.error('Pass a directory with --index-only')
    try:
        if args.index_only:
            pages = sorted(args.path.rglob('atlas.html'))
        else:
            os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
            if args.device == 'cpu':
                jax.config.update('jax_platforms', 'cpu')
            device = qd.search_devices(args.device)[0]
            archives = sorted(args.path.rglob('final.json')) if folder else [args.path]
            pages = [build_atlas(path, device=device, frames=args.frames, stride=args.stride, batch_size=args.batch_size,
                                 ids=args.ids, limit=args.limit, min_steps=args.min_steps, output=args.out, refresh=args.refresh)
                     for path in archives]
        if not pages:
            parser.error(f'No search results in {args.path}')
        if folder:
            compare(pages, args.path / 'index.html')
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

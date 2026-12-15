"""Explore archived organisms using the exact clips recorded during isolated validation."""

import argparse
import base64
import io
import json
import logging
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np
from PIL import Image

from .organism_replay import BINS

ASSETS = Path(__file__).with_name('assets')
LOGGER = logging.getLogger(__name__)
REPORT_KIND = 'organism-atlas'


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


def _pack(clip):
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
    return dict(png=_png(sheet), poster=_png(clip[n // 2]), path=path, size=size,
                cols=cols, change=change)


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


def _page(name, data, *scripts):
    template = (ASSETS / f'{name}.html').read_text(encoding='utf-8')
    css = (ASSETS / 'atlas.css').read_text(encoding='utf-8')
    js = '\n'.join((ASSETS / f'{script}.js').read_text(encoding='utf-8') for script in scripts)
    return template.replace('{{CSS}}', css).replace('{{JS}}', js).replace('{{DATA}}', _json(data))


def _entries(run):
    """Give each crop a stable one-based viewer ID across selection and sorting."""
    archive = run['archive']
    keys = set()
    entries = {}
    winners = {}
    counts = Counter(r['archive_bin'] for r in run['individuals'])
    sources = defaultdict(list)
    events = defaultdict(list)
    for event in run['events']:
        for track in set(event['parents'] + event['children']):
            events[event['rule'], event['start'], track].append(event)
    for category in ('individuals', 'groups'):
        for row in run[category]:
            if row['id'] in keys:
                raise ValueError('Repeated organism state ID')
            keys.add(row['id'])
            i = len(entries) + 1
            cell = row['archive_bin']
            if category == 'groups':
                kind = 'group'
            elif archive.get(cell) == row['id']:
                kind = 'winner'
                x, y = map(int, cell.split('-'))
                if not (0 <= x < BINS and 0 <= y < BINS):
                    raise ValueError('Archive coordinates outside the discovery grid')
                winners[i] = [i, x, y, counts[cell], row['compactness'], row['deformation']]
            else:
                kind = 'individual'
            source = (row['rule'], row['start'])
            sources[source].append(i)
            track = row['tracks']['standard']['id']
            entries[i] = dict(id=i, kind=kind, row=row, rule=run['rules'][row['rule']],
                              source=sources[source], events=events[(*source, track)])
    if len(winners) != len(archive):
        raise ValueError('Each archive bin must reference an individual in that bin')
    return entries, winners


def _select(entries, winners, ids, include_all, limit):
    if ids:
        if any(i not in entries for i in ids):
            raise ValueError('Choose one-based specimen IDs from this run')
        return list(dict.fromkeys(ids))
    selected = list(entries if include_all else winners)
    if limit is None or limit >= len(selected):
        return selected
    coords = np.array([entries[i]['row']['archive_bin'].split('-') for i in selected], dtype=float)
    return _spread(selected, coords, limit, int(coords[:, -1].argmax()))


def _clips(bank, entries, selected):
    """Use saved tail frames, so the explorer and the optimizer see the same behavior."""
    specimens = []
    for i in selected:
        entry = entries[i]
        row = entry['row']
        clip = bank[row['id']]
        if clip.dtype != np.uint8 or clip.shape != (64, row['side'], row['side']):
            raise ValueError(f'Invalid saved clip for specimen {i}')
        specimens.append(dict(**entry, **_pack(clip)))
    if not specimens:
        return specimens
    # Lead with visible motion and offer a spread of behaviors on the first page.
    ranked = sorted(specimens, key=lambda s: -s['change'])
    start = next((i for i, s in enumerate(ranked) if s['size'] < s['row']['side']), 0)
    coords = np.array([s['row']['archive_bin'].split('-') for s in ranked], dtype=float)
    front = _spread(ranked, coords, 18, start)
    shown = {s['id'] for s in front}
    return front + [s for s in ranked if s['id'] not in shown]


def _summary(run, specimens):
    """Count all validated discoveries, independent of which clips the page displays."""
    rows = run['individuals']
    winner_ids = set(run['archive'].values())
    family = run.get('family')
    return dict(kind=REPORT_KIND, algorithm=run['algorithm'], seed=run['seed'], recipe=run['recipe'],
                version=family['version'] if family else 'v1', channels=family['channels'] if family else 1,
                kernels=len(json.loads(family['filters'])) if family else 1,
                evaluations=len(run['rules']), successful=len({r['rule'] for r in rows}),
                individuals=len(rows), groups=len(run['groups']), clips=len(specimens),
                occupied=len(run['archive']), bins=BINS, cells=len({r['cell'] for r in rows}),
                winner_cells=len({r['cell'] for r in rows if r['id'] in winner_ids}),
                moving=sum((r['coherent_speed'] or 0) > 0 for r in rows),
                multipart=sum(r['multipart'] for r in rows))


def build_atlas(archive: Path, *, ids=None, limit=None, include_all=False, output: Path | None = None) -> Path:
    """Create a self-contained HTML explorer and a small comparison summary."""
    archive = Path(archive)
    if output is None:
        output = archive.with_name('selection.html' if ids else 'atlas.html')
    if output.suffix != '.html' or output.resolve() == archive.resolve() or (
            output.name == 'atlas.html' and output.with_suffix('.json').resolve() == archive.resolve()):
        raise ValueError('Choose an HTML output separate from the archive')
    if limit is not None and limit < 1:
        raise ValueError('Limit must be positive')
    run = json.loads(archive.read_bytes())
    entries, winners = _entries(run)
    selected = _select(entries, winners, ids, include_all, limit)
    with np.load(archive.with_name('clips.npz'), allow_pickle=False) as bank:
        specimens = _clips(bank, entries, selected)
    report = _summary(run, specimens)
    data = dict(run=report, specimens=specimens, winners=list(winners.values()))
    _write(output, _page('atlas', data, 'render', 'export', 'viewer'))
    if output.name == 'atlas.html':
        preview = [dict(id=s['id'], poster=s['poster'], side=s['row']['side'],
                        size=s['size'], center=s['path'][len(s['path']) // 2]) for s in specimens[:6]]
        _write(output.with_suffix('.json'), _json(dict(report, preview=preview)))
    LOGGER.info('%d clips, open %s', len(specimens), output.resolve())
    return output


def compare(pages: list[Path], output: Path) -> None:
    """Link generated organism galleries and compare results at the run level."""
    reports = []
    for page in pages:
        if not page.is_file() or not page.with_suffix('.json').is_file():
            continue
        report = json.loads(page.with_suffix('.json').read_bytes())
        if report.get('kind') != REPORT_KIND:
            continue
        path = Path(os.path.relpath(page, output.parent))
        reports.append(dict(report, link=quote(path.as_posix()), name=path.parent.as_posix()))
    if not reports:
        raise ValueError(f'No organism galleries in {output.parent}. Run python -m leniax.atlas {output.parent} to build them.')
    _write(output, _page('compare', reports, 'render', 'compare'))
    LOGGER.info('Open %s', output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='discovery.json or a directory containing one or more searches')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--ids', type=int, nargs='+', help='One-based specimen numbers, individuals followed by groups')
    selection.add_argument('--all', action='store_true', help='Include every individual and group instead of just archive winners')
    selection.add_argument('--index-only', action='store_true', help='Link existing galleries in a directory')
    parser.add_argument('--limit', type=int, help='Select a spread of behaviors up to this many clips')
    parser.add_argument('--out', type=Path, help='Custom HTML filename for one run')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    folder = args.path.is_dir()
    if folder and (args.out or args.ids):
        parser.error('Pass a discovery.json file when using --ids or --out')
    if args.index_only and not folder:
        parser.error('Pass a directory with --index-only')
    if args.limit is not None and (args.ids or args.index_only):
        parser.error('--limit requires a gallery selection without explicit IDs')
    try:
        if args.index_only:
            pages = sorted(args.path.rglob('atlas.html'))
        else:
            archives = sorted(args.path.rglob('discovery.json')) if folder else [args.path]
            pages = [build_atlas(path, ids=args.ids, limit=args.limit, include_all=args.all, output=args.out)
                     for path in archives]
        if not pages:
            parser.error(f'No organism search results in {args.path}')
        if folder:
            compare(pages, args.path / 'index.html')
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

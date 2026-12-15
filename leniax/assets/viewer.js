const {run, specimens, winners} = JSON.parse($('data').textContent);
const clips = new Map(specimens.map(s => [s.id, s]));
const clipAxes = {
  compactness: ['Compactness', 1.05], deformation: ['Deformation', 1],
  anisotropy: ['Anisotropy', 1], coherent_speed: ['Coherent speed', 1],
  motion_confidence: ['Motion confidence', 1]
};
const kinds = {winner: 'Archive winner', individual: 'Individual', group: 'Group'};
const stride = 2;
const step = (s, i) => s.row.horizon + 1 - (s.path.length - i) * stride;
const value = x => Number.isFinite(x) ? x.toFixed(4) : '—';
let view;
const notes = {
  Density: 'One color per cell value, from 0 to 1. Mono shows the original 8-bit intensity.',
  Relief: 'Smooth shading brings out the edges. The apparent height is a lighting effect.',
  Trails: 'Fading traces show the most recent 12 samples in world coordinates.'
};
const short = new Set();
let active = specimens[0], frame = 0, playing = false, prevTime = 0, selectedBin;
let look = {palette: 'Lagoon', style: 'Relief', camera: 'Follow'};
function draw() {
  view.paint($('hero'), active, frame, look);
  $('timeline').value = frame;
  $('time').textContent = 't = ' + step(active, frame);
  const span = view.camera(active, frame, look)[2];
  $('scale').textContent = (active.row.side / span).toFixed(1) + '×';
  $('out').disabled = span >= active.row.side;
  $('in').disabled = span <= 8;
}
function play(on) {
  playing = on && active.path.length > 1;
  $('play').textContent = playing ? 'Pause' : 'Play';
  prevTime = performance.now();
}
function tick(now) {
  if (playing && now - prevTime >= Number($('rate').value) * 10) {
    frame = (frame + 1) % active.path.length;
    draw();
    prevTime = now;
  }
  requestAnimationFrame(tick);
}
function setupLook() {
  const canvas = $('hero');
  let drag;
  canvas.onpointerdown = event => {
    canvas.setPointerCapture(event.pointerId);
    const span = view.camera(active, frame, look)[2];
    drag = {
      x: event.clientX,
      y: event.clientY,
      scale: span / Math.min(canvas.clientHeight, canvas.clientWidth)
    };
  };
  canvas.onlostpointercapture = () => {
    drag = null
  };
  canvas.onpointermove = event => {
    if (!drag) return;
    look.x += (drag.x - event.clientX) * drag.scale;
    look.y += (drag.y - event.clientY) * drag.scale;
    drag.x = event.clientX;
    drag.y = event.clientY;
    draw();
  };
  $('in').onclick = () => {
    look.zoom *= 1.25;
    draw()
  };
  $('out').onclick = () => {
    look.zoom /= 1.25;
    draw()
  };
  $('reset').onclick = () => {
    resetFrame();
    draw()
  };
  for (const [name, stops] of Object.entries(colors)) {
    const button = document.createElement('button'), swatch = document.createElement('span');
    swatch.style.background = 'linear-gradient(100deg,' + stops.join(',') + ')';
    swatch.className = 'swatch';
    button.append(swatch, name);
    $('palettes').append(button);
  }
  for (const group of ['palette', 'style', 'camera']) {
    for (const button of $(group + 's').children)
      button.onclick = () => {
        look[group] = button.textContent;
        if (group === 'camera') resetFrame();
        updateLook();
      };
  }
}
function resetFrame() {
  Object.assign(look, {x: 0, y: 0, zoom: 1});
}
// The search grid counts independent individuals per bin. The projection
// groups visible clips by a pair of recorded signals without editing the archive.
let projected = false, rows = winners, peak = 0;
const controls = [$('xAxis'), $('yAxis')];
function updateMap(useClips) {
  projected = useClips;
  $('archive').setAttribute('aria-pressed', !projected);
  $('project').setAttribute('aria-pressed', projected);
  $('projection').hidden = !projected;
  const keys = projected ? controls.map(el => el.value) : ['compactness', 'deformation'];
  const axes = keys.map(key => clipAxes[key][0] + ' 0–' + clipAxes[key][1]);
  $('axes').textContent = '→ ' + axes[0] + '     /     ↑ ' + axes[1];
  rows = winners;
  if (projected) {
    rows = [];
    const counts = new Map();
    for (const s of order) {
      const values = keys.map(key => s.row[key]);
      if (!values.every(Number.isFinite)) continue;
      const xy = values.map((v, i) => {
        const index = Math.floor(v * run.bins / clipAxes[keys[i]][1]);
        return Math.max(0, Math.min(run.bins - 1, index));
      });
      const key = xy.join();
      counts.set(key, (counts.get(key) || 0) + 1);
      rows.push([s.id, ...xy, 0, ...values]);
    }
    for (const row of rows) row[3] = counts.get(row[1] + ',' + row[2]);
  }
  const occupied = new Set(rows.map(b => b[1] + ',' + b[2])).size;
  const size = run.bins ** 2;
  const subset = projected ? fmt(rows.length) + ' of ' + fmt(order.length) + ' clips · ' : '';
  $('coverage').textContent = subset + fmt(occupied) + ' of ' + fmt(size) + ' bins occupied · ' +
      (100 * occupied / size).toFixed(1) + '%';
  peak = rows.reduce((max, row) => Math.max(max, row[3]), 0);
  $('max').textContent = count(peak, projected ? 'clip' : 'individual');
  document.querySelector('.key').hidden = $('keylabels').hidden = peak < 2;
  $('mapNote').textContent = projected ?
      'Color shows clips per bin on a log scale for the current selection. Missing measurements are skipped and outliers land in edge bins.' :
      'Color shows individuals per bin on a log scale. The bottom row is reserved for unavailable deformation. Dots mark winners with clips on this page.';
  locate(selectedBin || active?.id);
}

function locate(id) {
  selectedBin = id;
  const clip = clips.get(id);
  const selected = rows.find(row => row[0] === id) ?? (!projected && clip && clip.kind !== 'group' ?
      winners.find(row => row[1] + '-' + row[2] === clip.row.archive_bin) : null);
  const ctx = $('map').getContext('2d'), n = run.bins;
  const dx = $('map').width / n, dy = $('map').height / n;
  const gap = Math.min(dx, dy) * .08;
  ctx.fillStyle = '#f8f7f2';
  ctx.fillRect(0, 0, $('map').width, $('map').height);
  ctx.fillStyle = '#e2e4de';
  for (let x = 0; x < n; x++)
    for (let y = 0; y < n; y++) ctx.fillRect(x * dx, y * dy, dx - gap, dy - gap);
  const shades = gradient(['#b6cfc3', '#075546']);
  for (const [i, x, y, score] of rows) {
    const r = (n - y - 1) * dy;
    const index = Math.round(Math.log1p(score) / Math.log1p(peak) * 255);
    ctx.fillStyle = 'rgb(' + shades[index].join(',') + ')';
    ctx.fillRect(x * dx, r, dx - gap, dy - gap);
    if (clips.has(i)) {
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(x * dx + (dx - gap) / 2, r + (dy - gap) / 2, Math.min(dx, dy) * .14, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  if (selected) {
    ctx.strokeStyle = '#ec6b25';
    ctx.lineWidth = Math.min(5, Math.min(dx, dy) / 4);
    ctx.strokeRect(selected[1] * dx + 1, (n - selected[2] - 1) * dy + 1, dx - gap - 2, dy - gap - 2);
  }
  const group = selected && projected ? rows.filter(row => row[1] === selected[1] && row[2] === selected[2]) : [];
  $('cycle').hidden = group.length < 2;
  $('cycle').textContent = 'Next in bin (' + group.length + ')';
  $('cycle').onclick = () => locate(group[(group.indexOf(selected) + 1) % group.length][0]);
  $('view').hidden = !clip;
  $('mapId').value = id ?? '';
  $('bin').textContent = selected ?
      number(selected[0]) + (projected ? ' · ' : ' winner · ') + count(selected[3], projected ? 'clip' : 'individual') +
      ' · ' + value(selected[4]) + ' / ' + value(selected[5]) :
      id ? number(id) + ' · Outside this map' : 'Empty bin';
  $('hint').textContent = id && !clip ?
      'Render this specimen using python -m leniax.atlas discovery.json --ids ' + id :
      selected && selected[0] !== id ? 'Specimen ' + number(id) + ' shares this winner’s bin.' : '';
}
function setupMap() {
  $('mode').hidden = !clips.size;
  $('archive').onclick = () => updateMap(false);
  $('project').onclick = () => updateMap(true);
  for (const [key, [name]] of Object.entries(clipAxes)) {
    const available = specimens.some(s => Number.isFinite(s.row[key]));
    for (const el of controls) {
      const opt = new Option(name, key);
      opt.disabled = !available;
      el.add(opt);
    }
    if (available) $('sort').add(new Option(name + ' ↓', key));
  }
  controls[1].value = 'deformation';
  controls.forEach((control, i) => {
    control.onchange = () => {
      const other = controls[1 - i];
      if (control.value === other.value) other.value = control.value === 'compactness' ? 'deformation' : 'compactness';
      updateMap(true);
    };
  });
  $('map').onclick = event => {
    const box = $('map').getBoundingClientRect();
    const x = Math.floor((event.clientX - box.left) / box.width * run.bins);
    const y = run.bins - 1 - Math.floor((event.clientY - box.top) / box.height * run.bins);
    locate(rows.find(b => b[1] === x && b[2] === y)?.[0]);
  };
  $('mapId').max = run.individuals + run.groups;
  $('mapId').disabled = $('lookup').disabled = !run.individuals && !run.groups;
  $('lookup').onclick = () => {
    if ($('mapId').reportValidity()) locate(Number($('mapId').value));
  };
  $('mapId').onkeydown = event => {
    if (event.key === 'Enter') $('lookup').click();
  };
  $('view').onclick = () => {
    selectClip(clips.get(selectedBin));
    $('hero').scrollIntoView({block: 'center'});
  };
  updateMap(false);
}

function download(blob, name) {
  const link = document.createElement('a');
  link.download = name;
  link.href = URL.createObjectURL(blob);
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}
function basename(s, style) {
  return ['leniax', s.id, style.palette, style.style, style.camera.replace(' ', '-')].join('-').toLowerCase();
}
function rate() {
  $('fps').textContent = (100 / Number($('rate').value)).toFixed(1) + ' fps · Δt ' + stride;
}

const pageSize = 18;
let page = 0, onlyStars = false, order = specimens, pending;

function reportError(error) {
  $('notice').hidden = false;
  $('notice').textContent = error.message;
  console.error(error);
}

function details(id, info) {
  const list = $(id);
  list.replaceChildren();
  for (const [name, value] of Object.entries(info)) {
    const box = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = name;
    dd.textContent = typeof value === 'string' ? value : Number.isFinite(value) ? String(Number(value.toPrecision(5))) : '—';
    if (Number.isFinite(value)) dd.title = String(value);
    box.append(dt, dd);
    list.append(box);
  }
}

function lineage(s) {
  $('events').textContent = s.events.map(e =>
      'Step ' + e.step + ' · ' + e.kind + ' · tracks ' + e.parents.join(', ') + ' → ' + e.children.join(', ')).join('\n');
  const related = $('related');
  related.replaceChildren();
  related.hidden = s.source.length === 1;
  if (related.hidden) return;
  related.append('Same source world');
  let missing = 0;
  for (const id of s.source) {
    if (id === s.id) continue;
    const peer = clips.get(id);
    if (!peer) {
      missing++;
      continue;
    }
    const link = document.createElement('button');
    link.textContent = number(id);
    link.title = kinds[peer.kind] + ' · Track ' + peer.row.tracks.standard.id;
    link.onclick = () => selectClip(peer);
    related.append(link);
  }
  if (missing) related.append(count(missing, 'more clip') + ' with --all');
}

// Decode only the current clip. A page of contact prints uses individual
// stills, so browsing hundreds of winners does not unpack their histories.
async function selectClip(s) {
  pending = s;
  try {
    const display = renderer(s.row.side);
    const frames = await display.decode(s.png, s.path.length, s.cols);
    if (pending !== s) return;
    view = display;
    active = {...s, frames};
    resetFrame();
    frame = 0;
    const r = s.row;
    $('title').textContent = 'Specimen ' + number(s.id);
    $('lifetime').textContent = kinds[s.kind] + ' · ' + fmt(r.horizon) + ' steps' +
        (r.recovered_starts ? ' · ' + r.recovered_starts + '/' + run.recipe.starts + ' starts' : '');
    $('hero').setAttribute('aria-label', 'Density replay for specimen ' + s.id);
    details('details', {
      Compactness: r.compactness,
      Deformation: r.deformation,
      'Coherent speed': r.coherent_speed,
      [run.kernels === 1 ? 'Mean m' : 'First mean m']: r.m,
      [run.kernels === 1 ? 'Width s' : 'First width s']: r.s,
      'Shared cell': r.cell
    });
    const track = r.tracks.standard;
    details('signals', {
      'Rule index': r.rule, 'Start index': r.start, 'Source step': r.step,
      'Track ID': track.id, Parents: track.parents.join(', ') || '—', 'Track frames': track.frames,
      'Crop side': r.side, Anisotropy: r.anisotropy, Confidence: r.motion_confidence,
      'Time T': s.rule.length === 2 ? 10 : s.rule.at(-1),
      'Multipart': r.multipart ? 'Yes' : 'No', 'Score': r.fitness
    });
    $('lineage').textContent = 'Crop ' + r.id + ' in states.npz. Rule and start indices begin at zero. ' +
        'A dash marks missing data. Coherent speed requires motion confidence above 0.8.' +
        (r.recovered_starts ? ' Score is the fraction of starts for this rule that reached this bin.' : '') +
        (run.channels > 1 ? ' The display uses the maximum intensity across channels.' : '');
    lineage(s);
    $('timeline').max = s.path.length - 1;
    $('play').disabled = $('timeline').disabled = s.path.length === 1;
    if (s.path.length === 1) play(false);
    if (!order.includes(s)) {
      $('subset').value = 'all';
      onlyStars = false;
      reorder();
    }
    const targetPage = Math.floor(order.indexOf(s) / pageSize);
    if (page !== targetPage) showPage(targetPage);
    stars();
    locate(s.id);
    draw();
    if (location.hash !== '#' + s.id) history.replaceState(null, '', '#' + s.id);
  } catch (error) {
    reportError(error)
  }
}

function stars() {
  const picked = short.has(active.id);
  $('star').setAttribute('aria-pressed', picked);
  $('star').textContent = picked ? '★ Shortlisted' : '☆ Shortlist';
  $('save').textContent = 'Shortlist CSV (' + short.size + ')';
  $('filter').disabled = $('save').disabled = !short.size;
  $('filter').setAttribute('aria-pressed', onlyStars);
  for (const button of $('tiles').children) {
    const id = Number(button.dataset.id);
    button.setAttribute('aria-pressed', id === active.id);
    button.lastElementChild.textContent = number(id) + (short.has(id) ? '  ★' : '');
  }
}

function showPage(n) {
  const total = Math.ceil(order.length / pageSize);
  page = Math.min(Math.max(n, 0), total - 1);
  $('prev').disabled = page === 0;
  $('next').disabled = page + 1 === total;
  $('page').textContent = (page + 1) + ' / ' + total;
  $('total').textContent = count(order.length, 'clip');
  $('tiles').replaceChildren();
  for (const s of order.slice(page * pageSize, (page + 1) * pageSize)) {
    const button = document.createElement('button');
    button.className = 'tile';
    button.dataset.id = s.id;
    button.setAttribute('aria-label', 'Select specimen ' + s.id);
    const thumb = document.createElement('canvas');
    thumb.width = thumb.height = 168;
    thumb.setAttribute('aria-hidden', 'true');
    const tag = document.createElement('span');
    tag.className = 'tag';
    button.append(thumb, tag);
    button.onclick = () => {
      selectClip(s);
      if ($('hero').getBoundingClientRect().top < -40) $('hero').scrollIntoView({block: 'center'});
    };
    $('tiles').append(button);
    renderer(s.row.side).poster(thumb, s, {palette: look.palette, style: 'Relief'}).catch(reportError);
  }
  stars();
}

function setupFilters() {
  const rules = new Map();
  for (const s of specimens) rules.set(s.row.rule, (rules.get(s.row.rule) || 0) + 1);
  const el = $('subset');
  for (const [kind, label] of Object.entries(kinds)) {
    const total = specimens.filter(s => s.kind === kind).length;
    const category = kind === 'individual' ? 'Other individuals' : label + 's';
    if (total && total < specimens.length) el.add(new Option(category + ' (' + total + ')', kind));
  }
  for (const [rule, total] of Array.from(rules).sort((a,b) => a[0] - b[0])) {
    if (total > 1) el.add(new Option('Rule ' + rule + ' (' + total + ')', 'rule-' + rule));
  }
  el.hidden = el.options.length === 1;
  el.onchange = () => {
    onlyStars = false;
    reorder();
  };
}

function reorder() {
  const key = $('sort').value, subset = $('subset').value;
  const rank = s => key === 'id' ? -s.id : key === 'change' ? s.change : s.row[key] ?? -Infinity;
  order = specimens.filter(s => onlyStars ? short.has(s.id) :
      subset === 'all' || subset === s.kind || subset === 'rule-' + s.row.rule);
  if (key !== 'overview') order.sort((a, b) => rank(b) - rank(a));
  showPage(0);
  if (projected) updateMap(true);
  if (!order.some(s => s.id === active.id)) selectClip(order[0]);
}

function updateLook() {
  const c = colors[look.palette];
  document.documentElement.style.setProperty('--dark', c[0]);
  document.documentElement.style.setProperty('--stage', look.palette === 'Ink' ? '#28416a' : '#d2e7e1');
  $('info').textContent = notes[look.style];
  for (const group of ['palette', 'style', 'camera']) {
    for (const button of $(group + 's').children)
      button.setAttribute('aria-pressed', button.textContent === look[group]);
  }
  draw();
  showPage(page);
}

async function saveArt() {
  const s = active, t = frame, settings = {...look}, display = view;
  const format = $('format').value;
  const still = format === 'png' || format === 'transparent';
  const size = still ? 2048 : format === 'gif' ? 384 : 1024;
  const count = still ? 1 : s.frames.length;
  const button = $('download');
  button.disabled = true;
  $('exportStatus').hidden = true;
  try {
    const blob = await exportClip({
      format,
      size,
      count,
      delay: Number($('rate').value),
      palette: tables[settings.palette],
      render: (i, n) => display.renderIndices(s, still ? t : i, n, settings),
      progress: i => {
        button.textContent = i + ' / ' + count
      }
    });
    const suffix = still ?
        '-t' + step(s, t) + (format === 'transparent' ? '-transparent' : '') + '.png' :
        '.' + format;
    download(blob, basename(s, settings) + suffix);
  } catch (error) {
    $('exportStatus').textContent = error.message;
    $('exportStatus').hidden = false;
  } finally {
    button.textContent = 'Export';
    button.disabled = false;
  }
}

async function init() {
  $('run').textContent = algorithm(run.algorithm) + '   /   ' + family(run) + '   /   Seed ' + run.seed;
  $('counts').textContent = count(run.individuals, 'individual') + ' · ' + count(run.groups, 'group') +
      ' · ' + count(run.occupied, 'occupied bin');
  setupMap();
  if (!clips.size) {
    $('notice').textContent = run.groups ?
        'No archive winners. Use --all to inspect the isolated groups.' :
        'No independently viable organisms found. Try another seed or a larger search budget.';
    $('collection').hidden = $('inspect').hidden = true;
    return;
  }
  setupFilters();
  $('prev').onclick = () => showPage(page - 1);
  $('next').onclick = () => showPage(page + 1);
  $('sort').onchange = reorder;
  $('filter').onclick = () => {
    $('subset').value = 'all';
    onlyStars = !onlyStars;
    reorder()
  };
  $('star').onclick = () => {
    if (short.has(active.id))
      short.delete(active.id);
    else
      short.add(active.id);
    if (onlyStars) {
      if (!short.size) onlyStars = false;
      reorder();
    }
    stars();
  };
  $('save').onclick = () => {
    const picks = Array.from(short, id => clips.get(id));
    const params = ['m', 's'];
    for (let k = 2; k <= run.kernels; k++) params.push('m' + k, 's' + k);
    if (picks[0].rule.length > 2) {
      for (let k = 1; k <= run.kernels; k++) params.push('h' + k);
      params.push('T');
    }
    const keys = ['id', 'seed', 'rule', 'start', 'step', 'compactness', 'deformation', 'archive_bin', 'cell'];
    const rows = picks.map(s => [...s.rule, ...keys.map(key => s.row[key])]);
    const csv = [[...params, ...keys], ...rows].map(row => row.join(',')).join('\n') + '\n';
    download(new Blob([csv], {type: 'text/csv'}), 'leniax-shortlist.csv');
  };
  $('download').onclick = saveArt;
  if (!videoSupported()) {
    const option = $('format').querySelector('[value="webm"]');
    option.disabled = true;
    option.textContent = 'WebM unavailable in this browser';
  }
  $('play').onclick = () => play(!playing);
  $('timeline').oninput = event => {
    play(false);
    frame = Number(event.target.value);
    draw()
  };
  $('rate').onchange = rate;
  rate();
  setupLook();
  await selectClip(clips.get(Number(location.hash.slice(1))) || active);
  if (!active.frames) return;
  updateLook();
  play(!matchMedia('(prefers-reduced-motion: reduce)').matches);
  requestAnimationFrame(tick);
  $('notice').hidden = true;
  window.onhashchange = () => {
    const s = clips.get(Number(location.hash.slice(1)));
    if (s) selectClip(s);
  };
}
init().catch(reportError);

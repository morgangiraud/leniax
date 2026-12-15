const {config, stride, specimens, bins, skipped} = JSON.parse($('data').textContent);
const width = config.render_params.world_size[0], horizon = config.run_params.max_run_iter;
const labels = config.phenotype.map(axisLabel);
const clips = new Map(specimens.map(s => [s.id, s]));
const clipAxes = {
  mass_density: ['Density', 1], mass_speed: ['Centroid speed', 1], mass_volume: ['Volume', 10],
  compactness: ['Compactness', 1.05], anisotropy: ['Anisotropy', 1], coherent_speed: ['Coherent speed', 1],
  deformation: ['Deformation', 1], motion_confidence: ['Motion confidence', 1]
};
const measure = (s, key) => s.stats[key] ?? s.signals?.[key];
const notes = {
  Density: 'One color per cell value, from 0 to 1. Mono shows the original 8-bit intensity.',
  Relief: 'Smooth shading brings out the edges. The apparent height is a lighting effect.',
  Trails: 'Fading traces show the most recent 12 samples in world coordinates.'
};
const short = new Set();
let active = specimens[0], frame = 0, playing = false, prevTime = 0, selectedBin;
let look = {palette: 'Lagoon', style: 'Relief', camera: 'Follow'};
function draw() {
  paint($('hero'), active, frame, look);
  $('timeline').value = frame;
  $('time').textContent = 't = ' + (active.first + frame * stride);
  const span = camera(active, frame, look)[2];
  $('scale').textContent = (width / span).toFixed(1) + '×';
  $('out').disabled = span >= width;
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
    const span = camera(active, frame, look)[2];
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
// Project only the saved clips. Keep every archive ID in a colliding bin
// so the viewer can step through examples without changing the archive.
let projected = false, rows = bins;
const controls = [$('xAxis'), $('yAxis')];
function updateMap(useClips) {
  projected = useClips;
  $('archive').setAttribute('aria-pressed', !projected);
  $('project').setAttribute('aria-pressed', projected);
  $('projection').hidden = !projected;
  const keys = controls.map(el => el.value);
  const axes = projected ? keys.map(key => clipAxes[key][0] + ' 0–' + clipAxes[key][1]) :
      labels.map((name, i) => name + ' ' + config.grid.features_domain[i].join('–'));
  $('axes').textContent = '→ ' + axes[0] + '     /     ↑ ' + axes[1];
  rows = bins;
  if (projected) {
    rows = [];
    for (const s of specimens) {
      const values = keys.map(key => measure(s, key));
      if (!values.every(Number.isFinite)) continue;
      const xy = values.map((v, i) => {
        const n = config.grid.shape[i];
        return Math.max(0, Math.min(n - 1, Math.floor((v + 1e-6) * n / clipAxes[keys[i]][1])));
      });
      rows.push([s.id, ...xy, s.elite.fitness, ...values]);
    }
    // The longest-lived example determines the cell's shade.
    rows.sort((a, b) => a[3] - b[3]);
  }
  const occupied = new Set(rows.map(b => b[1] + ',' + b[2])).size;
  const size = config.grid.shape[0] * config.grid.shape[1];
  const count = projected ? fmt(rows.length) + ' of ' + fmt(clips.size) + ' clips · ' : '';
  $('coverage').textContent = count + fmt(occupied) + ' of ' + fmt(size) + ' bins occupied · ' +
      (100 * occupied / size).toFixed(1) + '%';
  $('mapNote').textContent = projected ?
      'Density, volume and centroid speed use replay means. Other axes use clip estimates. Missing values are skipped and outliers land in edge bins. Color shows the longest lifetime.' :
      'Empty bins are gray. Dots mark available clips. The orange outline marks the selected bin.';
  if (!projected && config.grid.signal_bounds) {
    $('mapNote').textContent += ' Search coordinates are normalized. Original ranges ' +
        config.grid.signal_bounds.map(pair => pair.map(v => +v.toPrecision(4)).join(' to ')).join(' / ') + '.';
  }
  locate(selectedBin || bins[active?.id - 1]);
}

function locate(b) {
  const id = b?.[0];
  selectedBin = bins[id - 1];
  const selected = rows.find(row => row[0] === id);
  const [nx, ny] = config.grid.shape, ctx = $('map').getContext('2d');
  const dx = $('map').width / nx, dy = $('map').height / ny;
  const gap = Math.min(dx, dy) * .08;
  ctx.fillStyle = '#f8f7f2';
  ctx.fillRect(0, 0, $('map').width, $('map').height);
  ctx.fillStyle = '#e2e4de';
  for (let x = 0; x < nx; x++)
    for (let y = 0; y < ny; y++) ctx.fillRect(x * dx, y * dy, dx - gap, dy - gap);
  const shades = gradient(['#b6cfc3', '#075546']);
  for (const [i, x, y, score] of rows) {
    const r = (ny - y - 1) * dy;
    ctx.fillStyle = 'rgb(' + shades[Math.round(Math.min(1, score / horizon) * 255)].join(',') + ')';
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
    ctx.strokeRect(selected[1] * dx + 1, (ny - selected[2] - 1) * dy + 1, dx - gap - 2, dy - gap - 2);
  }
  const group = selected && projected ? rows.filter(row => row[1] === selected[1] && row[2] === selected[2]) : [];
  $('cycle').hidden = group.length < 2;
  $('cycle').textContent = 'Next in bin (' + group.length + ')';
  $('cycle').onclick = () => locate(group[(group.indexOf(selected) + 1) % group.length]);
  $('view').hidden = !clips.has(id);
  $('mapId').value = id ?? '';
  $('bin').textContent = selected ?
      number(id) + ' · ' + fmt(selected[3]) + ' steps · ' + selected[4].toFixed(4) + ' / ' + selected[5].toFixed(4) :
      b ? number(id) + ' · Unavailable for these axes' : 'Empty bin';
  $('hint').textContent = b && !clips.has(b[0]) ?
      (b[3] > 0 ? 'To render this entry, run the atlas command on final.json with --ids ' + b[0] +
               ' --out pick-' + b[0] + '.html' :
                  'There are no surviving frames for this entry.') :
      '';
}
function setupMap() {
  $('mode').hidden = !clips.size;
  $('archive').onclick = () => updateMap(false);
  $('project').onclick = () => updateMap(true);
  for (const [key, [name]] of Object.entries(clipAxes)) {
    const available = specimens.some(s => Number.isFinite(measure(s, key)));
    for (const el of controls) {
      const opt = new Option(name, key);
      opt.disabled = !available;
      el.add(opt);
    }
    if (available && !key.startsWith('mass_')) $('sort').add(new Option(name + ' ↓', key));
  }
  controls[1].value = 'compactness';
  controls.forEach((control, i) => {
    control.onchange = () => {
      const other = controls[1 - i];
      if (control.value === other.value) other.value = control.value === 'mass_density' ? 'compactness' : 'mass_density';
      updateMap(true);
    };
  });
  $('map').onclick = event => {
    const box = $('map').getBoundingClientRect(), [nx, ny] = config.grid.shape;
    const x = Math.floor((event.clientX - box.left) / box.width * nx);
    const y = ny - 1 - Math.floor((event.clientY - box.top) / box.height * ny);
    locate(rows.find(b => b[1] === x && b[2] === y));
  };
  $('mapId').max = bins.length;
  $('lookup').onclick = () => {
    if ($('mapId').reportValidity()) locate(bins[Number($('mapId').value) - 1]);
  };
  $('mapId').onkeydown = event => {
    if (event.key === 'Enter') $('lookup').click();
  };
  $('view').onclick = () => {
    selectClip(clips.get(selectedBin[0]));
    $('hero').scrollIntoView({block: 'center'});
  };
  $('max').textContent = fmt(horizon) + ' steps';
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

const {paint, camera, decode, renderIndices, poster} = renderer(width);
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
    dd.textContent = Number.isFinite(value) ? String(Number(value.toPrecision(5))) : '—';
    if (Number.isFinite(value)) dd.title = String(value);
    box.append(dt, dd);
    list.append(box);
  }
}

// Decode only the current clip. A page of contact prints uses individual
// stills, so browsing hundreds of winners does not unpack their histories.
async function selectClip(s) {
  pending = s;
  try {
    const frames = await decode(s.png, s.path.length, s.cols);
    if (pending !== s) return;
    active = {...s, frames};
    resetFrame();
    frame = 0;
    const e = s.elite;
    const meta = e.metadata;
    $('title').textContent = 'Specimen ' + number(s.id);
    $('lifetime').textContent = fmt(e.fitness) + ' steps · start ' + (meta.algo.best_init_idxs[0] + 1) +
        ' of ' + meta.run_params.nb_init_search;
    $('hero').setAttribute('aria-label', 'Density replay for specimen ' + s.id);
    const [m, sigma] = meta.kernels_params[0].gf_params;
    details('details', {
      Density: s.stats.mass_density,
      'Centroid speed': s.stats.mass_speed,
      Volume: s.stats.mass_volume,
      'Mean m': m,
      'Width s': sigma,
      'Time T': meta.world_params.T
    });
    details('signals', Object.fromEntries(Object.entries(s.signals).map(([key, value]) => [clipAxes[key]?.[0] ?? key, value])));
    $('timeline').max = s.path.length - 1;
    $('play').disabled = $('timeline').disabled = s.path.length === 1;
    if (s.path.length === 1) play(false);
    if (onlyStars && !short.has(s.id)) {
      onlyStars = false;
      reorder();
    }
    const targetPage = Math.floor(order.indexOf(s) / pageSize);
    if (page !== targetPage) showPage(targetPage);
    stars();
    locate(bins[s.id - 1]);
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
  $('save').textContent = 'Export shortlist (' + short.size + ')';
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
  $('total').textContent = fmt(order.length) + ' clips';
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
    poster(thumb, s, {palette: look.palette, style: 'Relief'}).catch(reportError);
  }
  stars();
}

function reorder() {
  const key = $('sort').value;
  const rank = s => key === 'id' ? -s.id :
      key === 'fitness'          ? s.elite.fitness :
      key === 'change'           ? s.change :
                                   measure(s, key) ?? -Infinity;
  order = specimens.filter(s => !onlyStars || short.has(s.id));
  if (key !== 'overview') order.sort((a, b) => rank(b) - rank(a));
  showPage(0);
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
  const s = active, t = frame, settings = {...look};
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
      render: (i, n) => renderIndices(s, still ? t : i, n, settings),
      progress: i => {
        button.textContent = i + ' / ' + count
      }
    });
    const suffix = still ?
        '-t' + (s.first + t * stride) + (format === 'transparent' ? '-transparent' : '') + '.png' :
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
  const survivors = bins.filter(b => b[3] === horizon).length;
  $('run').textContent = algorithm(config.algo.algorithm) + '   /   ' + labels.join(' × ') + '   /   Seed ' +
      config.run_params.seed;
  $('counts').textContent = fmt(survivors) + ' full-length winners in ' + fmt(bins.length) + ' occupied bins';
  const warnings = [];
  if (skipped.length) warnings.push(skipped.length + ' clips skipped because the replay lifetime differed.');
  if (config.world_params.nb_channels > 1)
    warnings.push('The display uses the maximum intensity across channels.');
  $('warning').hidden = !warnings.length;
  $('warning').textContent = warnings.join(' ');
  setupMap();
  if (!clips.size) {
    $('notice').textContent = 'No replayable clips for this selection. The archive map remains available.';
    $('collection').hidden = $('inspect').hidden = true;
    locate(bins[0]);
    return;
  }
  $('prev').onclick = () => showPage(page - 1);
  $('next').onclick = () => showPage(page + 1);
  $('sort').onchange = reorder;
  $('filter').onclick = () => {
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
    const data = {version: 1, config, elites: Array.from(short, id => clips.get(id).elite)};
    download(new Blob([JSON.stringify(data)], {type: 'application/json'}), 'leniax-shortlist.json');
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

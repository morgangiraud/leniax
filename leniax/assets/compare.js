const reports = JSON.parse($('data').textContent);
const palette = $('palette');
for (const name of Object.keys(colors)) palette.add(new Option(name, name));

function element(tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  return el;
}

function display() {
  const list = $('runs');
  list.replaceChildren();
  for (const run of reports) {
    const fragment = $('entry').content.cloneNode(true);
    const find = key => fragment.querySelector(key);
    const title = run.axes.map(axisLabel).join(' × ');
    find('h2').textContent = title.charAt(0).toUpperCase() + title.slice(1);
    find('.source').textContent = run.name;
    find('.open').href = run.link;
    find('.open').setAttribute('aria-label', 'Explore ' + title);
    find('.parameters').textContent = algorithm(run.algorithm) + ' · ' + fmt(run.budget) +
        ' candidates budgeted · ' + run.starts + ' starts · ' + fmt(run.horizon) + ' steps · seed ' +
        run.seed;
    const {poster} = renderer(run.world);
    for (const s of run.preview) {
      const link = document.createElement('a'), canvas = document.createElement('canvas');
      link.href = run.link + '#' + s.id;
      link.setAttribute('aria-label', 'Inspect specimen ' + s.id);
      canvas.width = canvas.height = 200;
      link.append(canvas, element('span', number(s.id)));
      find('.strip').append(link);
      poster(canvas, s, {style: 'Relief', palette: palette.value});
    }
    if (run.preview.length < 2) find('.bar.mini').hidden = true;
    const stats = {
      'Full length': fmt(run.survivors),
      'Filled bins': fmt(run.occupied) + ' / ' + fmt(run.capacity),
      Coverage: (100 * run.occupied / run.capacity).toFixed(1) + '%'
    };
    for (const [name, value] of Object.entries(stats)) {
      const cell = document.createElement('div');
      cell.append(element('dt', name), element('dd', value));
      find('dl').append(cell);
    }
    if (run.verified !== run.survivors) {
      find('.sample').textContent =
          'Partial comparison using ' + fmt(run.verified) + ' of ' + fmt(run.survivors) + ' winners.';
    }
    const grid = find('.metrics');
    for (const text of ['Behavior pair', 'Filled bins', 'Median']) grid.append(element('span', text));
    for (const [key, stats] of Object.entries(run.shared)) {
      const axis = axisLabel(key);
      grid.append(
          element('span', 'Density × ' + axis), element('strong', fmt(stats.bins)),
          element('span', stats.median == null ? '—' : stats.median.toFixed(3) + ' ' + axis));
    }
    list.append(fragment);
  }
}
palette.onchange = display;
display();

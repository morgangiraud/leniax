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
    const capacity = run.bins ** 2;
    find('h2').textContent = algorithm(run.algorithm);
    find('.source').textContent = run.name;
    find('.open').href = run.link;
    find('.open').setAttribute('aria-label', 'Explore ' + run.name);
    find('.parameters').textContent = family(run) + ' · ' + count(run.evaluations, 'rule evaluation') +
        ' · ' + run.recipe.starts + ' × ' + run.recipe.shape[0] + '² · Seed ' + run.seed;
    for (const s of run.preview) {
      const link = document.createElement('a'), canvas = document.createElement('canvas');
      link.href = run.link + '#' + s.id;
      link.setAttribute('aria-label', 'Inspect specimen ' + s.id);
      canvas.width = canvas.height = 200;
      link.append(canvas, element('span', number(s.id)));
      find('.strip').append(link);
      renderer(s.side).poster(canvas, s, {style: 'Relief', palette: palette.value});
    }
    if (!run.preview.length) {
      find('.strip').hidden = true;
      find('.empty').hidden = false;
    }
    const stats = {
      Individuals: fmt(run.individuals),
      'Filled bins': fmt(run.occupied) + ' / ' + fmt(capacity),
      Coverage: (100 * run.occupied / capacity).toFixed(1) + '%',
      'Successful rules': fmt(run.successful),
      'Winner cells': fmt(run.winner_cells),
      Movers: fmt(run.moving)
    };
    for (const [name, value] of Object.entries(stats)) {
      const cell = document.createElement('div');
      cell.append(element('dt', name), element('dd', value));
      find('dl').append(cell);
    }
    find('.sample').textContent = count(run.cells, 'shared cell') + ' across all individuals · ' +
        fmt(run.multipart) + ' multipart · ' + count(run.groups, 'group') +
        ' · ' + count(run.clips, 'clip') + ' in gallery';
    list.append(fragment);
  }
}
palette.onchange = display;
display();

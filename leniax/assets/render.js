const $ = id => document.getElementById(id);
const colors = {
  Lagoon: ['#05141e', '#0d3256', '#04597a', '#0b939b', '#29c5ae', '#8cede0', '#f4f8bc'],
  Solar: ['#180d22', '#482450', '#9d314c', '#e24837', '#fc8525', '#ffcd4e', '#fff8ce'],
  Iris: ['#100b29', '#292272', '#6243c8', '#ab6be4', '#ff91bb', '#ffc9af', '#fff9e9'],
  Ink: ['#fbf8ef', '#c5dfdb', '#8ec9ca', '#4e94ad', '#306496', '#1a3a6c', '#091531'],
  Mono: ['#000000', '#ffffff']
};
const number = id => '#' + String(id).padStart(3, '0');
const fmt = n => n.toLocaleString('en-US');
const rgb = hex => [1, 3, 5].map(p => parseInt(hex.slice(p, p + 2), 16));
function gradient(colors) {
  const a = colors.map(rgb);
  return Array.from({length: 256}, (_, i) => {
    const pos = i / 255 * (a.length - 1), j = Math.min(a.length - 2, Math.floor(pos));
    return a[j].map((v, k) => Math.round(v + (pos - j) * (a[j + 1][k] - v)));
  });
}
const tables = Object.fromEntries(Object.entries(colors).map(([name, c]) => [name, gradient(c)]));

function algorithm(name) {
  return {cma_me: 'CMA-ME', map_elites: 'MAP-Elites', discovery: 'Rule discovery'}[name] || name;
}
function count(n, label) {
  return fmt(n) + ' ' + label + (n === 1 ? '' : 's');
}
function family(run) {
  return run.version + ' · ' + count(run.channels, 'channel') + ' · ' + count(run.kernels, 'kernel');
}

function renderer(width) {
  const wrap = v => ((v % width) + width) % width;
  async function decode(png, count, cols) {
    const im = new Image();
    im.src = 'data:image/png;base64,' + png;
    await im.decode();
    const tmp = document.createElement('canvas');
    tmp.width = im.width;
    tmp.height = im.height;
    const ctx = tmp.getContext('2d', {willReadFrequently: true});
    ctx.drawImage(im, 0, 0);
    const data = ctx.getImageData(0, 0, im.width, im.height).data;
    return Array.from({length: count}, (_, i) => {
      const plane = new Uint8Array(width * width);
      const offset = (i % cols) * width + Math.floor(i / cols) * width * im.width;
      for (let y = 0; y < width; ++y) {
        const row = offset + y * im.width;
        for (let x = 0; x < width; ++x) plane[y * width + x] = data[4 * (row + x)];
      }
      return plane;
    });
  }
  async function poster(canvas, s, settings) {
    const center = s.center || s.path[Math.floor(s.path.length / 2)];
    const frames = await decode(s.poster, 1, 1);
    paint(canvas, {frames, path: [center], size: s.size}, 0, {...settings, camera: 'Follow'});
  }
  function autoFrame(s, t, look) {
    if (look.camera === 'Full field' || s.size === width) return [width / 2, width / 2, width];
    // Smooth subcell jitter with a symmetric five-sample window on the torus.
    const p = s.path[t];
    const center = p.map((v, k) => {
      let shift = 0;
      for (let i = -2; i <= 2; ++i) {
        const q = s.path[Math.max(0, Math.min(t + i, s.path.length - 1))][k];
        shift += (3 - Math.abs(i)) * (wrap(q - v + width / 2) - width / 2);
      }
      return v + shift / 9;
    });
    return [...center, Math.min(width, s.size * (look.style === 'Trails' ? 1.45 : 1))];
  }
  function camera(s, t, look) {
    const [x, y, span] = autoFrame(s, t, look);
    const zoom = look.zoom || 1;
    return [x + (look.x || 0), y + (look.y || 0), Math.min(width, span / zoom)];
  }

  // A separable cubic B-spline interpolates the display surface. The scientific
  // density view below uses raw cell values, without any of the smoothing.
  function spline(center, span, n) {
    const indices = new Int32Array(n * 4), weights = new Float32Array(n * 4);
    for (let i = 0; i < n; ++i) {
      const pos = center + ((i + .5) / n - .5) * span - .5;
      const a = Math.floor(pos), x = pos - a, y = 1 - x;
      for (let j = 0; j < 4; ++j) indices[i * 4 + j] = wrap(a + j - 1);
      weights[4 * i] = y * y * y / 6;
      weights[4 * i + 1] = (4 - 6 * x * x + 3 * x * x * x) / 6;
      weights[4 * i + 2] = (4 - 6 * y * y + 3 * y * y * y) / 6;
      weights[4 * i + 3] = x * x * x / 6;
    }
    return [indices, weights];
  }
  function renderIndices(s, t, n, look) {
    const [cx, cy, span] = camera(s, t, look), result = new Uint8Array(n * n);
    const raw = s.frames[t];
    if (look.style === 'Density') {
      const xs = Int32Array.from({length: n}, (_, x) => wrap(Math.floor(cx + ((x + .5) / n - .5) * span)));
      for (let y = 0; y < n; ++y) {
        const row = width * wrap(Math.floor(cy + ((y + .5) / n - .5) * span));
        for (let x = 0; x < n; ++x) result[y * n + x] = raw[row + xs[x]];
      }
      return result;
    }
    const trail = look.style === 'Trails';
    let field = raw;
    if (trail) {
      field = raw.slice();
      for (let ago = 1; ago <= Math.min(11, t); ++ago) {
        const prev = s.frames[t - ago], weight = Math.pow(.83, ago);
        for (let i = 0; i < field.length; i++) field[i] = Math.max(field[i], prev[i] * weight);
      }
    }
    const [xx, xw] = spline(cx, span, n), [yy, yw] = spline(cy, span, n);
    const tmp = new Float32Array(width * n), a = new Float32Array(n * n);
    for (let y = 0; y < width; y++) {
      const r = y * width;
      for (let x = 0, k = 0; x < n; x++, k += 4) {
        tmp[y * n + x] = (field[r + xx[k]] * xw[k] + field[r + xx[k + 1]] * xw[k + 1] +
                          field[r + xx[k + 2]] * xw[k + 2] + field[r + xx[k + 3]] * xw[k + 3]) /
            255;
      }
    }
    for (let y = 0, k = 0; y < n; y++, k += 4) {
      const r0 = yy[k] * n, r1 = yy[k + 1] * n, r2 = yy[k + 2] * n, r3 = yy[k + 3] * n;
      for (let x = 0; x < n; x++)
        a[y * n + x] =
            tmp[r0 + x] * yw[k] + tmp[r1 + x] * yw[k + 1] + tmp[r2 + x] * yw[k + 2] + tmp[r3 + x] * yw[k + 3];
    }
    // Use surface normals from neighboring samples to light the relief.
    const gain = n / span * 2.8;
    for (let y = 0, i = 0; y < n; y++) {
      const up = ((y + n - 1) % n) * n, down = ((y + 1) % n) * n;
      for (let x = 0; x < n; x++, i++) {
        const z = a[i];
        if (z < .0001) continue;
        if (trail) {
          result[i] = Math.round(Math.sqrt(z) * 255);
          continue;
        }
        const dx = (a[x + 1 < n ? i + 1 : i + 1 - n] - a[x ? i - 1 : i + n - 1]) * gain;
        const dy = (a[down + x] - a[up + x]) * gain;
        const len = 1 / Math.sqrt(1 + dx * dx + dy * dy);
        const diffuse = (dx * .47 + dy * .61 + .64) * len;
        const specular = Math.max(0, (dx * .285 + dy * .355 + .89) * len);
        const v =
            Math.sqrt(z) * (.5 + .42 * diffuse) + .22 * specular ** 18 * Math.min(1, 8 * z) + .17 * (1 - len);
        result[i] = Math.round(255 * Math.min(1, v));
      }
    }
    return result;
  }

  function paint(canvas, s, t, look) {
    const n = canvas.width, indices = renderIndices(s, t, n, look);
    const ctx = canvas.getContext('2d', {alpha: false}), im = ctx.createImageData(n, n);
    const lut = tables[look.palette];
    for (let i = 0, j = 0; i < indices.length; i++, j += 4) {
      const col = lut[indices[i]];
      im.data[j] = col[0];
      im.data[j + 1] = col[1];
      im.data[j + 2] = col[2];
      im.data[j + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }


  return {paint, camera, decode, renderIndices, poster};
}

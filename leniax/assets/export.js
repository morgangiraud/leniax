// Render from indexed frames on demand. Export resolution is independent of the preview.
function videoSupported() {
  return typeof VideoFrame === 'function' && typeof VideoEncoder === 'function';
}

async function exportClip({format, size, count, delay, palette, render, progress = () => {}}) {
  function indices(i) {
    const pixels = render(i, size);
    if (pixels.length !== size * size) throw new RangeError('Unexpected frame size');
    progress(i + 1);
    return pixels;
  }
  if (format === 'gif') return encodeGif(size, count, indices, palette, delay);

  // Use the same native byte order for the palette and the ImageData destination.
  const rgba = new Uint8ClampedArray(
      palette.flatMap((rgb, i) => [...rgb, format === 'transparent' ? Math.min(255, i * 8) : 255]));
  const table = new Uint32Array(rgba.buffer);
  const frame = new ImageData(size, size);
  const pixels = new Uint32Array(frame.data.buffer);
  function draw(i) {
    const values = indices(i);
    for (let j = 0; j < values.length; j++) pixels[j] = table[values[j]];
    return frame.data;
  }

  if (format === 'webm') return encodeWebM(size, count, draw, delay * 10);
  if (format !== 'png' && format !== 'transparent') throw new RangeError('Unknown export format');
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  draw(0);
  canvas.getContext('2d').putImageData(frame, 0, 0);
  const png = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
  if (!png) throw new Error('Could not encode the PNG');
  return png;
}

// Give each sample an explicit timestamp. Wall-clock capture can drop expensive
// frames or change playback speed when the browser throttles background tabs.
async function encodeWebM(size, count, draw, ms) {
  const unavailable = 'WebM encoding is unavailable here. Try GIF or open this file in Chrome.';
  if (!videoSupported()) throw new Error(unavailable);
  const settings = {width: size, height: size, bitrate: 8000000, framerate: 1000 / ms};
  let config;
  for (const codec of ['vp09.00.40.08', 'vp8']) {
    const option = {codec, ...settings};
    if ((await VideoEncoder.isConfigSupported(option)).supported) {
      config = option;
      break;
    }
  }
  if (!config) throw new Error(unavailable);

  const chunks = [];
  let failure;
  const encoder = new VideoEncoder({
    output: chunk => chunks.push(chunk),
    error: err => {
      failure = err;
    }
  });
  try {
    encoder.configure(config);
    const duration = ms * 1000;  // WebCodecs uses microseconds
    const interval = Math.max(1, Math.floor(2000 / ms));
    for (let i = 0; i < count; i++) {
      const frame = new VideoFrame(
          draw(i), {format: 'RGBA', codedWidth: size, codedHeight: size, timestamp: i * duration, duration});
      try {
        encoder.encode(frame, {keyFrame: i % interval === 0});
      } finally {
        frame.close();
      }
      // Bound the number of uncompressed frames waiting for the encoder.
      if (encoder.encodeQueueSize >= 6) await encoder.flush();
    }
    await encoder.flush();
    if (chunks.length !== count) throw new Error('Incomplete video export');
    return webmBlob(chunks, config.codec === 'vp8' ? 'V_VP8' : 'V_VP9', size, ms);
  } catch (error) {
    throw failure || error;
  } finally {
    if (encoder.state !== 'closed') encoder.close();
  }
}

// Minimal single-track WebM. EBML elements contain a numeric ID, variable
// length size with a leading marker bit, and a big-endian payload.
function webmBlob(chunks, codec, size, ms) {
  function uint(value) {
    let width = 1;
    while (value >= 256 ** width) width++;
    return Uint8Array.from({length: width}, (_, i) => Math.floor(value / 256 ** (width - i - 1)));
  }
  function element(id, ...parts) {
    const data = new Blob(parts.map(p => typeof p === 'number' ? uint(p) : p));
    let marker = 128;
    while (data.size >= marker - 1) marker *= 128;
    return new Blob([uint(id), uint(marker + data.size), data]);
  }
  const header = element(0x1a45dfa3, element(0x4282, 'webm'), element(0x4287, 4), element(0x4285, 2));
  const duration = new DataView(new ArrayBuffer(8));
  duration.setFloat64(0, chunks.length * ms);
  const info = element(
      0x1549a966, element(0x2ad7b1, 1000000), element(0x4489, duration), element(0x4d80, 'Leniax'),
      element(0x5741, 'Leniax'));
  const video = element(0xe0, element(0xb0, size), element(0xba, size));
  const tracks = element(
      0x1654ae6b,
      element(
          0xae, element(0xd7, 1), element(0x73c5, 1), element(0x83, 1), element(0x86, codec),
          element(0x23e383, ms * 1000000), video));

  // Start each cluster at a key frame. SimpleBlock stores a signed 16-bit
  // millisecond offset from this timestamp, preceded by track number 1.
  const clusters = [];
  let start, blocks;
  for (const chunk of chunks) {
    const time = chunk.timestamp / 1000;
    const key = chunk.type === 'key';
    if (key) {
      if (blocks) clusters.push(element(0x1f43b675, ...blocks));
      start = time;
      blocks = [element(0xe7, time)];
    }
    const dt = time - start;
    const data = new Uint8Array(chunk.byteLength);
    chunk.copyTo(data);
    blocks.push(element(0xa3, Uint8Array.of(0x81, dt >> 8, dt, key ? 0x80 : 0), data));
  }
  clusters.push(element(0x1f43b675, ...blocks));
  return new Blob([header, element(0x18538067, info, tracks, ...clusters)], {type: 'video/webm'});
}

// Full, opaque frames with a shared 256-color palette. Delay is in centiseconds.
async function encodeGif(width, count, getFrame, palette, delay) {
  if (![width, count].every(n => Number.isInteger(n) && n > 0) || width > 65535 || palette.length !== 256 ||
      !Number.isInteger(delay) || delay < 0 || delay > 65535) {
    throw new RangeError('Invalid GIF dimensions, frame count, palette, or delay');
  }
  const word = n => [n & 255, n >> 8];
  const size = [...word(width), ...word(width)];
  const parts = [
    'GIF89a', new Uint8Array([...size, 0xf7, 0, 0]), new Uint8ClampedArray(palette.flat()),
    new Uint8Array([0x21, 0xff, 11]), 'NETSCAPE2.0', new Uint8Array([3, 1, 0, 0, 0])
  ];
  const header = new Uint8Array([0x21, 0xf9, 4, 4, ...word(delay), 0, 0, 0x2c, 0, 0, 0, 0, ...size, 0, 8]);

  // GIF LZW codes use at most 12 bits, packed into blocks of up to 255 bytes.
  const buffer = new Uint8Array(2 * width * width + 32);
  function encode(pixels) {
    const dictionary = new Map();
    const clear = 256, end = 257;
    let next = 258, bits = 9, pending = 0, used = 0, block = 0, pos = 1;
    function writeByte(value) {
      if (pos - block === 256) {
        buffer[block] = 255;
        block = pos++;
      }
      buffer[pos++] = value;
    }
    function emit(code) {
      pending |= code << used;
      used += bits;
      while (used >= 8) {
        writeByte(pending);
        pending >>>= 8;
        used -= 8;
      }
      // The decoder adds its dictionary entry after reading this code.
      if (bits < 12 && next === (1 << bits)) bits++;
    }
    emit(clear);
    let prefix = pixels[0];
    for (let j = 1; j < pixels.length; j++) {
      const key = (prefix << 8) | pixels[j];
      const match = dictionary.get(key);
      if (match !== undefined) {
        prefix = match;
        continue;
      }
      emit(prefix);
      if (next < 4096) {
        dictionary.set(key, next++);
      } else {
        emit(clear);
        dictionary.clear();
        next = 258;
        bits = 9;
      }
      prefix = pixels[j];
    }
    emit(prefix);
    emit(end);
    if (used) writeByte(pending);
    buffer[block] = pos - block - 1;
    buffer[pos++] = 0;
    return buffer.slice(0, pos);
  }

  for (let i = 0; i < count; i++) {
    const pixels = getFrame(i);
    parts.push(header, encode(pixels));
    if (i % 3 === 2) await new Promise(resolve => setTimeout(resolve, 0));
  }
  parts.push(new Uint8Array([0x3b]));
  return new Blob(parts, {type: 'image/gif'});
}

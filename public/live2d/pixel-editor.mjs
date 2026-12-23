// MorphoGem • MIT • Straight RGBA layer retouching. No DOM access at module load.
import { LIVE2D_STUDIO_I18N, tr as translate } from '../i18n.mjs';

const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
const unit = n => clamp(n, 0, 1);

function checkBuffer(data, width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
      data?.length !== width * height * 4) throw new RangeError('Invalid RGBA dimensions');
}

/** In-place, simultaneous 8-neighbour waves. Never infer coverage from RGB or change alpha. */
export function dilateTransparentRgbBleed(imageDataLike, { passes = 4, alphaThreshold = 8 } = {}) {
  const { data, width, height } = imageDataLike;
  checkBuffer(data, width, height);
  const limit = Math.min(Math.floor(passes), Math.max(width, height));
  if (!(limit > 0)) return imageDataLike;
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < mask.length; i++) mask[i] = data[i * 4 + 3] > alphaThreshold ? 1 : 0;
  for (let pass = 0; pass < limit; pass++) {
    let changed = false;
    for (let i = 0; i < mask.length; i++) {
      if (mask[i]) continue;
      const x = i % width;
      const left = x === 0 ? 0 : -1;
      const right = x === width - 1 ? 0 : 1;
      let r = 0, g = 0, b = 0, count = 0;
      for (let row = Math.max(i - width, x); row <= Math.min(i + width, mask.length - width + x); row += width) {
        for (let j = row + left; j <= row + right; j++) {
          if (mask[j] !== 1) continue;
          r += data[4 * j];
          g += data[4 * j + 1];
          b += data[4 * j + 2];
          count++;
        }
      }
      if (!count) continue;
      data[4 * i] = Math.round(r / count);
      data[4 * i + 1] = Math.round(g / count);
      data[4 * i + 2] = Math.round(b / count);
      mask[i] = 2; // this pass must not feed itself, even on the same scan line
      changed = true;
    }
    if (!changed) break;
    for (let i = 0; i < mask.length; i++) if (mask[i] === 2) mask[i] = 1;
  }
  return imageDataLike;
}

function channels(color) {
  if (typeof color === 'string') {
    const hex = color.replace(/^#/, '');
    if (!/^[a-f\d]{6}([a-f\d]{2})?$/i.test(hex)) throw new TypeError('Expected RGB hex');
    return hex.match(/../g).map(v => parseInt(v, 16));
  }
  return color?.r != null ? [color.r, color.g, color.b, color.a] : color;
}

/**
 * Coordinates refer to pixel centres. Opacity/hardness are in [0,1], RGB(A) in bytes.
 * dx/dy describe the stroke since the last dab. Copy only the sampled neighbourhood
 * so a blur or a drag never reads a partially modified row. Returns the dirty bounds.
 */
export function applyBrushDab(rgba, width, height, {
  x, y, radius = 8, opacity = 1, hardness = 1, mode = 'brush', color = [0, 0, 0],
  dx = 0, dy = 0, source = null, cloneOffsetX = 0, cloneOffsetY = 0, alphaCutoff = 148,
  dabWeight = null,
} = {}) {
  checkBuffer(rgba, width, height);
  if (![x, y, radius, opacity, hardness, dx, dy].every(Number.isFinite) ||
      radius <= 0 || opacity <= 0) return null;
  const repair = mode === 'smudge' || mode === 'blur';
  const validMode = repair || mode === 'brush' || mode === 'erase' || mode === 'clone' || mode === 'alphaClean';
  if (!validMode) throw new TypeError('Unknown brush mode');
  if (mode === 'clone' && (!Number.isFinite(cloneOffsetX) || !Number.isFinite(cloneOffsetY))) return null;
  const left = Math.max(0, Math.ceil(x - radius)), top = Math.max(0, Math.ceil(y - radius));
  const right = Math.min(width - 1, Math.floor(x + radius)), bottom = Math.min(height - 1, Math.floor(y + radius));
  if (left > right || top > bottom) return null;
  const pigment = mode === 'brush' ? channels(color) : null;
  const strength = unit(opacity) * unit((pigment?.[3] ?? 255) / 255);
  const core = unit(hardness) * radius;
  const cutoff = clamp(Number.isFinite(alphaCutoff) ? alphaCutoff : 148, 16, 250);
  let samples, sx = 0, sy = 0, stride = width * 4, dragX = 0, dragY = 0;
  let cloneSrc = null;
  if (mode === 'clone') {
    if (source) {
      checkBuffer(source, width, height);
      cloneSrc = source;
    } else {
      cloneSrc = rgba.slice();
    }
  }
  if (repair || mode === 'alphaClean') {
    if (mode === 'alphaClean' && source) {
      checkBuffer(source, width, height);
      samples = source;
      sx = 0;
      sy = 0;
      stride = width * 4;
    } else {
      if (mode === 'smudge') {
        const dist = Math.hypot(dx, dy);
        if (dist) {
          const drag = clamp(dist, 1, Math.max(1, radius * 0.7));
          dragX = Math.round(dx / dist * drag);
          dragY = Math.round(dy / dist * drag);
        }
      }
      const pad = mode === 'alphaClean' ? 2 : Math.max(1, Math.abs(dragX), Math.abs(dragY));
      sx = Math.max(0, left - pad);
      sy = Math.max(0, top - pad);
      stride = (Math.min(width, right + pad + 1) - sx) * 4;
      const rows = Math.min(height, bottom + pad + 1) - sy;
      samples = new Uint8ClampedArray(stride * rows);
      for (let j = 0; j < rows; j++) {
        const start = ((sy + j) * width + sx) * 4;
        samples.set(rgba.subarray(start, start + stride), j * stride);
      }
    }
  }
  let touched = false;
  for (let py = top; py <= bottom; py++) {
    for (let px = left; px <= right; px++) {
      const d2 = (px - x) ** 2 + (py - y) ** 2;
      if (d2 > radius * radius) continue;
      const falloff = d2 <= core * core ? 1 : (radius - Math.sqrt(d2)) / (radius - core);
      const weight = strength * falloff * falloff * (3 - 2 * falloff);
      if (weight <= 0) continue;
      const i = (py * width + px) * 4;
      const alpha = rgba[i + 3];
      if (mode === 'brush') {
        const keep = alpha / 255 * (1 - weight);
        const out = keep + weight;
        for (let c = 0; c < 3; c++) rgba[i + c] = Math.round((pigment[c] * weight + rgba[i + c] * keep) / out);
        rgba[i + 3] = Math.round(out * 255);
      } else if (mode === 'erase') {
        rgba[i + 3] = Math.round(alpha * (1 - weight));
        if (!rgba[i + 3]) rgba[i] = rgba[i + 1] = rgba[i + 2] = 0;
      } else if (mode === 'clone') {
        const srcX = Math.round(px + cloneOffsetX);
        const srcY = Math.round(py + cloneOffsetY);
        if (srcX < 0 || srcX >= width || srcY < 0 || srcY >= height) continue;
        const j = (srcY * width + srcX) * 4;
        const sa = cloneSrc[j + 3];
        const wDst = alpha * (1 - weight);
        const wSrc = sa * weight;
        const outA = wDst + wSrc;
        if (outA < 0.5) {
          rgba[i] = rgba[i + 1] = rgba[i + 2] = rgba[i + 3] = 0;
        } else {
          for (let c = 0; c < 3; c++) {
            rgba[i + c] = Math.round((rgba[i + c] * wDst + cloneSrc[j + c] * wSrc) / outA);
          }
          rgba[i + 3] = Math.round(outA);
        }
      } else if (mode === 'alphaClean') {
        // Two-in-one outer-edge cleaner: only affects pixels within 2px of transparency (alpha == 0),
        // protecting interior white stripes/highlights; wipes low-alpha debris (< cutoff) and
        // converts bright white/gray outer-edge halos via White-to-Alpha against darker inner lineart.
        const pidx = py * width + px;
        const wByte = Math.round(weight * 255);
        if (dabWeight && dabWeight.length === width * height) {
          if (wByte <= dabWeight[pidx]) continue;
        }
        const curOff = (py - sy) * stride + (px - sx) * 4;
        const cr = samples[curOff], cg = samples[curOff + 1], cb = samples[curOff + 2], ca = samples[curOff + 3];
        if (!ca) continue;
        let isOuterEdge = false;
        let isStrict1pxEdge = false;
        const ny0 = Math.max(0, py - 2), ny1 = Math.min(height - 1, py + 2);
        const nx0 = Math.max(0, px - 2), nx1 = Math.min(width - 1, px + 2);
        for (let ny = ny0; ny <= ny1 && !(isOuterEdge && isStrict1pxEdge); ny++) {
          const dy2 = (ny - py) * (ny - py);
          const rowOff = (ny - sy) * stride;
          for (let nx = nx0; nx <= nx1; nx++) {
            const nd2 = dy2 + (nx - px) * (nx - px);
            if (!nd2 || nd2 > 4) continue;
            const na = samples[rowOff + (nx - sx) * 4 + 3];
            if (na <= 16) {
              isOuterEdge = true;
              if (nd2 <= 2 && na === 0) {
                isStrict1pxEdge = true;
                break;
              }
            }
          }
        }
        if (!isOuterEdge) continue;
        const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
        const sat = Math.max(cr, cg, cb) - Math.min(cr, cg, cb);
        const neutralFringe = lum > 140 && sat < 48;
        const tintedFringe = !neutralFringe && lum > 150 && sat < 85;
        // Strict outermost 1px dark-outline mid-gray burr tier (lum 65..140, sat < 95):
        // never expands to 2px depth so 2px thin lineart cannot be chewed into inner fills.
        const darkOutlineFringe = !neutralFringe && !tintedFringe && isStrict1pxEdge && lum > 65 && sat < 95;
        let er = 0, eg = 0, eb = 0, hasEdge = false;
        let darkEdgeLum = 0;
        if (neutralFringe || tintedFringe) {
          const minDarkDelta = tintedFringe ? 60 : 24;
          let wSum = 0;
          for (let ny = ny0; ny <= ny1; ny++) {
            const dy2 = (ny - py) * (ny - py);
            const rowOff = (ny - sy) * stride;
            for (let nx = nx0; nx <= nx1; nx++) {
              const nd2 = dy2 + (nx - px) * (nx - px);
              if (!nd2 || nd2 > 4) continue;
              const nOff = rowOff + (nx - sx) * 4;
              const na = samples[nOff + 3];
              if (na < 180) continue;
              const nr = samples[nOff], ng = samples[nOff + 1], nb = samples[nOff + 2];
              const nLum = 0.299 * nr + 0.587 * ng + 0.114 * nb;
              if (lum - nLum < minDarkDelta) continue;
              const nSat = Math.max(nr, ng, nb) - Math.min(nr, ng, nb);
              if (nLum > 140 && nSat < 48) continue;
              if (tintedFringe && nLum > 150 && nSat < 85) continue;
              const nw = (na / 255) * (lum - nLum) / nd2;
              er += nr * nw;
              eg += ng * nw;
              eb += nb * nw;
              wSum += nw;
            }
          }
          if (wSum > 0) {
            er /= wSum;
            eg /= wSum;
            eb /= wSum;
            hasEdge = true;
          }
        } else if (darkOutlineFringe) {
          const dNy0 = Math.max(0, py - 1), dNy1 = Math.min(height - 1, py + 1);
          const dNx0 = Math.max(0, px - 1), dNx1 = Math.min(width - 1, px + 1);
          let bestDist2 = Infinity;
          let bestNLum = Infinity;
          for (let ny = dNy0; ny <= dNy1; ny++) {
            const dy2 = (ny - py) * (ny - py);
            const rowOff = (ny - sy) * stride;
            for (let nx = dNx0; nx <= dNx1; nx++) {
              const nd2 = dy2 + (nx - px) * (nx - px);
              if (!nd2 || nd2 > 2) continue;
              const nOff = rowOff + (nx - sx) * 4;
              const na = samples[nOff + 3];
              if (na < 180) continue;
              const nr = samples[nOff], ng = samples[nOff + 1], nb = samples[nOff + 2];
              const nLum = 0.299 * nr + 0.587 * ng + 0.114 * nb;
              if (nLum >= 68 || (lum - nLum) < 28) continue;
              if (nd2 < bestDist2 || (nd2 === bestDist2 && nLum < bestNLum)) {
                bestDist2 = nd2;
                bestNLum = nLum;
                er = nr;
                eg = ng;
                eb = nb;
                darkEdgeLum = nLum;
                hasEdge = true;
              }
            }
          }
        }
        let outA = ca;
        if (ca < cutoff) {
          const ratio = ca / cutoff;
          const remove = clamp(weight * (1.28 - ratio * 0.92), 0, 1);
          outA = Math.round(ca * (1 - remove));
          if (outA === ca && !hasEdge) continue;
        } else {
          if (!hasEdge) continue;
          let targetA;
          if (darkOutlineFringe) {
            const tWhite = clamp((lum - darkEdgeLum) / Math.max(1, 255 - darkEdgeLum), 0, 0.96);
            targetA = Math.round(ca * (1 - tWhite));
          } else {
            const lumEdge = 0.299 * er + 0.587 * eg + 0.114 * eb;
            const cov = clamp((255 - lum) / Math.max(32, 255 - lumEdge), 0, 1);
            targetA = Math.round(ca * cov);
          }
          outA = Math.round(ca * (1 - weight) + targetA * weight);
        }
        if (dabWeight && dabWeight.length === width * height) dabWeight[pidx] = wByte;
        if (outA <= 0) {
          rgba[i] = rgba[i + 1] = rgba[i + 2] = rgba[i + 3] = 0;
        } else {
          rgba[i] = hasEdge ? Math.round(cr * (1 - weight) + er * weight) : cr;
          rgba[i + 1] = hasEdge ? Math.round(cg * (1 - weight) + eg * weight) : cg;
          rgba[i + 2] = hasEdge ? Math.round(cb * (1 - weight) + eb * weight) : cb;
          rgba[i + 3] = outA;
        }
      } else {
        if (!alpha) continue;
        // A stationary repair dab softens; moving smudge samples behind the cursor.
        const spread = dragX || dragY ? 0 : 1;
        let r = 0, g = 0, b = 0, sum = 0;
        for (let yy = py - dragY - spread; yy <= py - dragY + spread; yy++) {
          if (yy < 0 || yy >= height) continue;
          for (let xx = px - dragX - spread; xx <= px - dragX + spread; xx++) {
            if (xx < 0 || xx >= width) continue;
            const j = (yy - sy) * stride + (xx - sx) * 4;
            const a = samples[j + 3];
            r += a * samples[j];
            g += a * samples[j + 1];
            b += a * samples[j + 2];
            sum += a;
          }
        }
        if (!sum) continue;
        rgba[i] = Math.round(rgba[i] * (1 - weight) + r / sum * weight);
        rgba[i + 1] = Math.round(rgba[i + 1] * (1 - weight) + g / sum * weight);
        rgba[i + 2] = Math.round(rgba[i + 2] * (1 - weight) + b / sum * weight);
      }
      touched = true;
    }
  }
  return touched ? { x: left, y: top, width: right - left + 1, height: bottom - top + 1 } : null;
}

/** Push the initial snapshot, then one snapshot per completed stroke. Never expose stack storage. */
export function createPixelHistory(maxSteps = 20) {
  const limit = Number.isFinite(maxSteps) ? Math.max(1, Math.trunc(maxSteps)) : 20;
  const frames = [];
  let index = -1;
  const canUndo = () => index > 0;
  const canRedo = () => index + 1 < frames.length;
  return {
    push(pixels) {
      frames.length = index + 1;
      frames.push(new Uint8ClampedArray(pixels));
      if (frames.length > limit + 1) frames.shift();
      index = frames.length - 1;
    },
    undo: () => canUndo() ? frames[--index].slice() : null,
    redo: () => canRedo() ? frames[++index].slice() : null,
    canUndo, canRedo,
    clear() { frames.length = 0; index = -1; },
  };
}

// Canvas stores premultiplied pixels. Encoding its backing store would discard
// the new RGB values wherever alpha is zero. Write PNG type 6 from straight bytes.
const crcTable = Uint32Array.from({ length: 256 }, (_, v) => {
  for (let i = 0; i < 8; i++) v = (v >>> 1) ^ ((v & 1) ? 0xedb88320 : 0);
  return v;
});

function pngChunk(name, bytes) {
  const block = new Uint8Array(12 + bytes.length);
  const view = new DataView(block.buffer);
  view.setUint32(0, bytes.length);
  block.set(new TextEncoder().encode(name), 4);
  block.set(bytes, 8);
  let crc = 0xffffffff;
  for (let i = 4; i < block.length - 4; i++) crc = (crc >>> 8) ^ crcTable[(crc ^ block[i]) & 255];
  view.setUint32(block.length - 4, crc ^ 0xffffffff);
  return block;
}

export async function encodeStraightPng({ width, height, data }, signal) {
  checkBuffer(data, width, height);
  const header = new Uint8Array(13);
  const view = new DataView(header.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  header.set([8, 6], 8);
  const stride = width * 4;
  let row = 0;
  const scanlines = new ReadableStream({
    pull(controller) {
      const line = new Uint8Array(stride + 1);
      const base = row * stride;
      line[0] = 1; // Sub filter: fix horizontal redundancy including flat transparent runs
      line.set(data.subarray(base, base + 4), 1);
      for (let i = 4; i < stride; i++) line[i + 1] = data[base + i] - data[base + i - 4];
      controller.enqueue(line);
      if (++row === height) controller.close();
    },
  });
  const stream = scanlines.pipeThrough(new CompressionStream('deflate'), { signal });
  const compressed = await new Response(stream).arrayBuffer();
  return new Blob([
    new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk('IHDR', header), pngChunk('IDAT', new Uint8Array(compressed)), pngChunk('IEND', new Uint8Array()),
  ], { type: 'image/png' });
}

// Recreate the dialog per session so closing releases the undo stack, image and listeners.
export function createLayerPixelEditorModal({ tr = translate, onApply, onClose, onDownload } = {}) {
  let session = null;
  const label = key => {
    const { zh, en } = LIVE2D_STUDIO_I18N[key];
    return tr(zh, en);
  };

  function open({ layerId, layerName, image }) {
    if (session) return false;
    const width = image?.naturalWidth || image?.width;
    const height = image?.naturalHeight || image?.height;
    if (!width || !height) return false;
    const localized = [];
    function element(tag, parent, className, key) {
      const node = document.createElement(tag);
      if (className) node.className = className;
      if (key) {
        node.textContent = label(key);
        localized.push([node, key]);
      }
      parent?.appendChild(node);
      return node;
    }
    function button(parent, key, action, style = '') {
      const btn = element('button', parent, 'vp2d-btn ' + style, key);
      btn.type = 'button';
      btn.dataset.action = key;
      btn.addEventListener('click', action);
      return btn;
    }
    function pressed(btn, value) {
      btn.setAttribute('aria-pressed', String(value));
      btn.classList.toggle('active', value);
    }

    const dialog = element('dialog', null, 'vp2d-pixel-dialog');
    const lifetime = new AbortController();
    dialog.id = 'vp2dPixelEditor';
    dialog.setAttribute('aria-labelledby', 'vp2dPixelTitle');
    const head = element('header', dialog, 'vp2d-pixel-bar');
    element('strong', head, '', 'pixelTitle').id = 'vp2dPixelTitle';
    const name = element('span', head, 'vp2d-pixel-name');
    name.textContent = layerName || layerId;
    name.title = name.textContent;
    element('span', head, 'vp2d-pixel-metric').textContent = width + ' × ' + height;
    const zoomLabel = element('output', head, 'vp2d-pixel-metric');
    button(head, 'pixelFit', fit, 'sm');

    const toolbar = element('div', dialog, 'vp2d-pixel-bar');
    let mode = 'brush';
    const toolButtons = new Map();
    for (const [id, key] of [
      ['brush', 'pixelBrush'], ['erase', 'pixelEraser'], ['pick', 'pixelPicker'],
      ['clone', 'pixelClone'], ['alphaClean', 'pixelAlphaClean'],
      ['blur', 'pixelBlur'], ['smudge', 'pixelSmudge'],
    ]) {
      const btn = button(toolbar, key, () => selectTool(id));
      btn.dataset.tool = id;
      toolButtons.set(id, btn);
    }
    element('span', toolbar, 'vp2d-pixel-spacer');
    const undo = button(toolbar, 'pixelUndo', () => restore(false));
    const redo = button(toolbar, 'pixelRedo', () => restore(true));
    undo.title = 'Ctrl+Z';
    redo.title = 'Ctrl+Y / Ctrl+Shift+Z';
    const reset = button(toolbar, 'pixelReset', () => {
      if (busy || gesture) return;
      setCompare(false);
      working.data.set(original);
      ctx.putImageData(working, 0, 0);
      commit();
    });

    const options = element('div', dialog, 'vp2d-pixel-bar vp2d-pixel-options');
    function slider(key, min, max, value, suffix) {
      const field = element('label', options, 'vp2d-pixel-field');
      element('span', field, '', key);
      const input = element('input', field);
      input.type = 'range';
      input.min = String(min);
      input.max = String(max);
      input.value = String(value);
      input.dataset.setting = key;
      const output = element('output', field, 'vp2d-pixel-metric');
      const update = () => { output.textContent = input.value + suffix; };
      input.addEventListener('input', update);
      update();
      return input;
    }
    const size = slider('pixelSize', 1, 256, 20, 'px');
    const opacity = slider('pixelOpacity', 0, 100, 100, '%');
    const hardness = slider('pixelHardness', 0, 100, 72, '%');
    for (const [value, key] of [[0, 'pixelSoft'], [100, 'pixelHard']]) {
      button(options, key, () => {
        selectTool('brush');
        hardness.value = String(value);
        hardness.dispatchEvent(new Event('input'));
      }, 'sm');
    }
    const swatch = element('label', options, 'vp2d-pixel-swatch');
    element('span', swatch, '', 'pixelColor');
    const color = element('input', swatch);
    color.type = 'color';
    color.value = '#f3b29b';
    color.addEventListener('input', () => selectTool('brush'));

    const stage = element('div', dialog, 'vp2d-pixel-stage');
    stage.tabIndex = 0;
    const canvas = element('canvas', stage);
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error(label('pixelUnavailable'));
    ctx.drawImage(image, 0, 0, width, height);
    const working = ctx.getImageData(0, 0, width, height);
    const original = working.data.slice();
    const ring = element('div', stage, 'vp2d-pixel-ring');
    ring.hidden = true;
    const cloneMarker = element('div', stage, 'vp2d-pixel-clone-src');
    cloneMarker.hidden = true;
    // Keep full snapshots for exact undo but bound memory on high-resolution layers.
    const steps = Math.max(1, Math.floor(96 * 1024 * 1024 / original.byteLength) - 1);
    const history = createPixelHistory(Math.min(20, steps));
    element('div', dialog, 'vp2d-pixel-help', 'pixelHelp');
    const message = element('div', dialog, 'vp2d-pixel-error');
    message.setAttribute('role', 'alert');
    const footer = element('footer', dialog, 'vp2d-pixel-bar');
    const backgrounds = new Map();
    function background(id) {
      stage.dataset.background = id;
      for (const [key, btn] of backgrounds) pressed(btn, key === id);
    }
    for (const [id, key] of [['dark', 'pixelDark'], ['light', 'pixelLight'], ['checker', 'pixelChecker']]) {
      const btn = button(footer, key, () => background(id), 'sm');
      btn.dataset.background = id;
      backgrounds.set(id, btn);
    }
    const compare = button(footer, 'pixelCompare', () => setCompare(!comparing));
    element('span', footer, 'vp2d-pixel-spacer');
    const downloadBtn = onDownload && button(footer, 'pixelDownload', () => void output(true));
    button(footer, 'pixelCancel', () => close());
    const apply = button(footer, 'pixelApply', () => void output(false), 'primary');

    let busy = false, closed = false, comparing = false, space = false;
    let gesture = null, zoom = 1, panX = 0, panY = 0, fitted = true;
    let previousTool = 'brush', previewHeld = false;
    let cloneOrigin = null;
    function updateCloneMarker(activeImgPoint = null) {
      if (mode !== 'clone' || !cloneOrigin || comparing || busy) {
        cloneMarker.hidden = true;
        return;
      }
      const srcPt = gesture?.kind === 'paint' && gesture.brush?.mode === 'clone' && activeImgPoint
        ? { x: activeImgPoint.x + gesture.brush.cloneOffsetX, y: activeImgPoint.y + gesture.brush.cloneOffsetY }
        : cloneOrigin;
      cloneMarker.hidden = false;
      cloneMarker.style.left = (panX + srcPt.x * zoom) + 'px';
      cloneMarker.style.top = (panY + srcPt.y * zoom) + 'px';
    }
    function updateButtons() {
      undo.disabled = busy || !history.canUndo();
      redo.disabled = busy || !history.canRedo();
      reset.disabled = busy;
      if (downloadBtn) downloadBtn.disabled = busy;
      compare.disabled = busy;
      apply.disabled = busy;
    }
    function commit() {
      history.push(working.data);
      updateButtons();
    }
    function restore(forward) {
      if (busy || gesture) return;
      const snapshot = forward ? history.redo() : history.undo();
      if (!snapshot) return;
      setCompare(false);
      working.data.set(snapshot);
      ctx.putImageData(working, 0, 0);
      updateButtons();
    }
    function setCompare(show) {
      if (gesture?.kind === 'paint' || busy || comparing === show) return;
      comparing = show;
      pressed(compare, show);
      stage.classList.toggle('comparing', show);
      ctx.putImageData(show ? new ImageData(original, width, height) : working, 0, 0);
      updateCursor();
      updateCloneMarker();
    }
    function selectTool(next) {
      if (gesture || busy) return;
      setCompare(false);
      if (next === 'pick' && mode !== 'pick') previousTool = mode;
      mode = next;
      message.textContent = '';
      for (const [key, btn] of toolButtons) pressed(btn, key === mode);
      updateCursor();
      updateCloneMarker();
    }
    function sample(point) {
      const x = Math.floor(point.x), y = Math.floor(point.y);
      if (x < 0 || y < 0 || x >= width || y >= height) return;
      const offset = (y * width + x) * 4;
      const data = comparing ? original : working.data;
      color.value = '#' + Array.from(data.subarray(offset, offset + 3),
        v => v.toString(16).padStart(2, '0')).join('');
      if (mode === 'pick') selectTool(previousTool);
    }

    // Keep the canvas at the native image resolution. Only its view transform changes.
    function transform() {
      canvas.style.transform = 'translate(' + panX + 'px,' + panY + 'px) scale(' + zoom + ')';
      canvas.style.imageRendering = zoom >= 3 ? 'pixelated' : 'auto';
      zoomLabel.textContent = Math.round(zoom * 100) + '%';
      updateCloneMarker();
    }
    function fit() {
      fitted = true;
      const w = stage.clientWidth, h = stage.clientHeight;
      if (!w || !h) return;
      zoom = Math.min(16, 0.94 * Math.min(w / width, h / height));
      panX = (w - width * zoom) / 2;
      panY = (h - height * zoom) / 2;
      transform();
    }
    function local(ev) {
      const rect = stage.getBoundingClientRect();
      return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
    }
    function toImage(p) {
      return { x: (p.x - panX) / zoom, y: (p.y - panY) / zoom };
    }
    function updateCursor(ev) {
      const pan = gesture?.kind === 'pan';
      const picking = mode === 'pick' || ev?.altKey;
      stage.style.cursor = pan ? 'grabbing' : space ? 'grab' : picking ? 'crosshair' :
        comparing || busy ? 'default' : 'none';
      ring.hidden = !ev || pan || space || picking || comparing || busy;
      if (ring.hidden) return;
      const p = local(ev);
      const diameter = Math.max(3, Number(size.value) * zoom);
      ring.style.width = ring.style.height = diameter + 'px';
      ring.style.left = p.x + 'px';
      ring.style.top = p.y + 'px';
    }
    stage.addEventListener('wheel', ev => {
      ev.preventDefault();
      if (gesture || busy || !ev.deltaY) return;
      // Fit may be smaller than the manual 50% limit on a large image.
      // Scrolling out must never jump the view *in*.
      if (zoom <= 0.5 && ev.deltaY > 0) return;
      const p = local(ev), focus = toImage(p);
      fitted = false;
      zoom = clamp(zoom * (ev.deltaY > 0 ? 1 / 1.15 : 1.15), 0.5, 16);
      panX = p.x - focus.x * zoom;
      panY = p.y - focus.y * zoom;
      transform();
      updateCursor(ev);
    }, { passive: false });

    function paint(point, first = false) {
      const brush = gesture.brush;
      const prev = gesture.last;
      const dx = point.x - prev.x, dy = point.y - prev.y;
      if (!first && !dx && !dy) return;
      const count = Math.max(1, Math.ceil(Math.hypot(dx, dy) / Math.max(0.45, brush.radius * 0.25)));
      let x0 = width, y0 = height, x1 = 0, y1 = 0;
      for (let i = 1; i <= count; i++) {
        const x = prev.x + dx * i / count, y = prev.y + dy * i / count;
        const bounds = applyBrushDab(working.data, width, height, {
          ...brush, x: brush.radius <= 0.5 ? Math.floor(x) : x - 0.5,
          y: brush.radius <= 0.5 ? Math.floor(y) : y - 0.5, dx: dx / count, dy: dy / count,
        });
        if (!bounds) continue;
        x0 = Math.min(x0, bounds.x);
        y0 = Math.min(y0, bounds.y);
        x1 = Math.max(x1, bounds.x + bounds.width);
        y1 = Math.max(y1, bounds.y + bounds.height);
      }
      gesture.last = point;
      if (x1 > x0 && y1 > y0) {
        ctx.putImageData(working, 0, 0, x0, y0, x1 - x0, y1 - y0);
        gesture.changed = true;
      }
    }
    stage.addEventListener('pointerdown', ev => {
      if (gesture || busy || (ev.button !== 0 && ev.button !== 1)) return;
      ev.preventDefault();
      stage.focus({ preventScroll: true });
      const p = local(ev);
      const pan = ev.button === 1 || space;
      if (!pan && ev.altKey && mode === 'clone') {
        const pt = toImage(p);
        if (pt.x >= 0 && pt.x < width && pt.y >= 0 && pt.y < height) {
          cloneOrigin = { x: pt.x, y: pt.y };
          message.textContent = '';
          updateCloneMarker();
        }
        return;
      }
      if (!pan && (ev.altKey || mode === 'pick')) return sample(toImage(p));
      if (!pan && comparing) return;
      if (!pan && mode === 'clone' && !cloneOrigin) {
        message.textContent = label('pixelCloneHint');
        return;
      }
      stage.setPointerCapture(ev.pointerId);
      if (pan) {
        fitted = false;
        gesture = { id: ev.pointerId, kind: 'pan', last: p };
      } else {
        const startPt = toImage(p);
        const extra = mode === 'clone'
          ? {
            source: working.data.slice(),
            cloneOffsetX: cloneOrigin.x - startPt.x,
            cloneOffsetY: cloneOrigin.y - startPt.y,
          }
          : mode === 'alphaClean'
            ? {
              source: working.data.slice(),
              dabWeight: new Uint8Array(width * height),
            }
            : null;
        gesture = {
          id: ev.pointerId, kind: 'paint', last: startPt,
          brush: { mode, radius: Number(size.value) / 2, opacity: Number(opacity.value) / 100,
            hardness: Number(hardness.value) / 100, color: channels(color.value), ...(extra || {}) },
        };
        message.textContent = '';
        paint(gesture.last, true);
        updateCloneMarker(startPt);
      }
      updateCursor(ev);
    });
    function move(ev) {
      updateCursor(ev);
      if (!gesture || gesture.id !== ev.pointerId) return;
      const p = local(ev);
      if (gesture.kind === 'pan') {
        panX += p.x - gesture.last.x;
        panY += p.y - gesture.last.y;
        gesture.last = p;
        transform();
      } else {
        const imgPt = toImage(p);
        paint(imgPt);
        updateCloneMarker(imgPt);
      }
    }
    function finish(ev) {
      if (!gesture || (ev && gesture.id !== ev.pointerId)) return;
      if (ev?.type === 'pointerup') move(ev);
      if (gesture.changed) commit();
      gesture = null;
      updateCloneMarker();
      updateCursor(ev?.type === 'pointerup' ? ev : null);
    }
    stage.addEventListener('pointermove', move);
    stage.addEventListener('pointerleave', () => { ring.hidden = true; });
    for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) stage.addEventListener(event, finish);
    stage.addEventListener('auxclick', ev => ev.preventDefault());
    dialog.addEventListener('keydown', ev => {
      ev.stopPropagation();
      if (ev.code === 'Space') {
        ev.preventDefault();
        space = true;
        updateCursor();
      }
      if (ev.code === 'KeyC' && !ev.ctrlKey && !ev.metaKey && !ev.repeat && !comparing && !gesture && !busy) {
        previewHeld = true;
        setCompare(true);
      }
      if (!ev.ctrlKey && !ev.metaKey) return;
      const key = ev.key.toLowerCase();
      if (key === 'z' || key === 'y') {
        ev.preventDefault();
        restore(key === 'y' || ev.shiftKey);
      }
    });
    dialog.addEventListener('keyup', ev => {
      if (ev.code === 'KeyC') endPreview();
      if (ev.code === 'Space') {
        space = false;
        updateCursor();
      }
    });
    function endPreview() {
      if (previewHeld) setCompare(false);
      previewHeld = false;
    }
    function blur() {
      endPreview();
      space = false;
      finish();
      updateCursor();
    }
    dialog.addEventListener('cancel', ev => {
      ev.preventDefault();
      close();
    });
    dialog.addEventListener('close', () => close());

    async function output(download) {
      if (busy || gesture || closed) return;
      setCompare(false);
      busy = true;
      updateButtons();
      message.textContent = '';
      dialog.setAttribute('aria-busy', 'true');
      try {
        const result = new ImageData(working.data.slice(), width, height);
        dilateTransparentRgbBleed(result);
        const blob = await encodeStraightPng(result, lifetime.signal);
        if (closed) return;
        if (download) {
          onDownload({ layerId, blob });
          return;
        }
        const pngBytes = new Uint8Array(await blob.arrayBuffer());
        if (closed) return;
        ctx.putImageData(result, 0, 0);
        await onApply?.({ layerId, canvas, blob, pngBytes });
        close(true);
      } catch (error) {
        if (closed) return;
        ctx.putImageData(working, 0, 0);
        message.textContent = label('pixelFailure') + ' ' + (error?.message || '');
      } finally {
        busy = false;
        dialog.removeAttribute('aria-busy');
        updateButtons();
      }
    }

    const observer = new ResizeObserver(() => { if (fitted && !closed) fit(); });
    function close(applied = false) {
      if (closed) return;
      closed = true;
      lifetime.abort();
      observer.disconnect();
      window.removeEventListener('blur', blur);
      history.clear();
      gesture = null;
      if (!applied) canvas.width = canvas.height = 0;
      canvas.remove();
      dialog.close();
      dialog.remove();
      session = null;
      onClose?.({ layerId, applied });
    }
    session = {
      close,
      refreshLabels() {
        for (const [node, key] of localized) node.textContent = label(key);
      },
    };
    document.body.appendChild(dialog);
    try {
      dialog.showModal();
      window.addEventListener('blur', blur);
      observer.observe(stage);
      selectTool('brush');
      background('checker');
      pressed(compare, false);
      commit();
      fit();
      stage.focus({ preventScroll: true });
      return true;
    } catch (error) {
      close();
      throw error;
    }
  }

  return {
    open,
    close: () => session?.close(),
    refreshLabels: () => session?.refreshLabels(),
    get isOpen() { return Boolean(session); },
  };
}

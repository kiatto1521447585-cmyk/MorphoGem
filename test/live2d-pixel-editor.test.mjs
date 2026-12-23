// MorphoGem • MIT • Synthetic, offline pixel editor and project round-trip tests.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { inflateSync, crc32 } from 'node:zlib';
import {
  dilateTransparentRgbBleed, applyBrushDab, createPixelHistory, encodeStraightPng,
} from '../public/live2d/pixel-editor.mjs';
import { WebGL2Live2DRenderer } from '../public/live2d/renderer-webgl2.mjs';
import { writeRigEdits } from '../public/viewport-2d.mjs';
import { LIVE2D_STUDIO_I18N } from '../public/i18n.mjs';
import { createNewProject, packProject, unpackProject, sha256 } from '../public/mgem-project.mjs';
import { createTemplateGraph, pruneUnusedGraphDocuments } from '../public/node-graph.mjs';

const rgba = (...values) => new Uint8ClampedArray(values);
const pixel = (data, i) => Array.from(data.slice(4 * i, 4 * i + 4));
const alpha = data => Array.from(data.filter((_, i) => i % 4 === 3));

test('bleed advances one ring per pass, including diagonals, without touching alpha', () => {
  const data = new Uint8ClampedArray(5 * 5 * 4);
  data.set([200, 90, 7, 255], 12 * 4);
  data.set([255, 255, 255, 8], 6 * 4);
  const before = alpha(data);
  const img = { width: 5, height: 5, data };
  const tmp = { ...img, data: data.slice() };
  dilateTransparentRgbBleed(tmp, { passes: 1 });
  assert.deepEqual(pixel(tmp.data, 6), [200, 90, 7, 8]);
  for (const i of [0, 4, 20, 24]) assert.deepEqual(pixel(tmp.data, i), [0, 0, 0, 0]);
  assert.equal(dilateTransparentRgbBleed(img, { passes: 2 }), img);
  for (let i = 0; i < 25; i++) assert.deepEqual(pixel(data, i), [200, 90, 7, before[i]]);
});

test('bleed honours the inclusive threshold, averages neighbours, never wraps scanlines', () => {
  const data = rgba(200, 0, 0, 9, 0, 0, 0, 8, 0, 100, 40, 255);
  dilateTransparentRgbBleed({ width: 3, height: 1, data });
  assert.deepEqual(pixel(data, 1), [100, 50, 20, 8]);
  assert.deepEqual(pixel(data, 0), [200, 0, 0, 9]);
  const edge = new Uint8ClampedArray(4 * 2 * 4);
  edge.set([23, 12, 6, 255], 3 * 4);
  dilateTransparentRgbBleed({ width: 4, height: 2, data: edge }, { passes: 1 });
  assert.deepEqual(pixel(edge, 4), [0, 0, 0, 0]);
  const empty = rgba(255, 240, 5, 0, 6, 9, 19, 10);
  const original = empty.slice();
  dilateTransparentRgbBleed({ width: 1, height: 2, data: empty }, { alphaThreshold: 10 });
  dilateTransparentRgbBleed({ width: 1, height: 2, data: empty }, { passes: 0 });
  assert.deepEqual(empty, original);
});

test('hard brush composites in straight RGBA and clips at edges', () => {
  const data = rgba(0, 0, 255, 128, 1, 2, 3, 0, 1, 2, 3, 0);
  applyBrushDab(data, 3, 1, { x: 0, y: 0, radius: 1, hardness: 1, opacity: 0.5, color: '#ff0000' });
  assert.deepEqual(pixel(data, 0), [170, 0, 85, 192]);
  assert.deepEqual(pixel(data, 1), [255, 0, 0, 128]);
  assert.deepEqual(pixel(data, 2), [1, 2, 3, 0]);
  assert.equal(applyBrushDab(data, 3, 1, { x: -8, y: 0, radius: 2 }), null);
});

test('soft brush falls off smoothly and supports pigment alpha', () => {
  const data = new Uint8ClampedArray(20);
  applyBrushDab(data, 5, 1, { x: 2, y: 0, radius: 2, hardness: 0, mode: 'brush', color: [60, 80, 73, 128] });
  assert.deepEqual(alpha(data), [0, 64, 128, 64, 0]);
  assert.deepEqual(pixel(data, 1), [60, 80, 73, 64]);
});

test('eraser preserves straight color until fully transparent, then clears RGB', () => {
  const data = rgba(200, 100, 50, 220);
  const params = { x: 0, y: 0, radius: 1, mode: 'erase' };
  applyBrushDab(data, 1, 1, { ...params, opacity: 0.5 });
  assert.deepEqual([...data], [200, 100, 50, 110]);
  applyBrushDab(data, 1, 1, params);
  assert.deepEqual([...data], [0, 0, 0, 0]);
});

test('blur ignores transparent RGB and uses the same pre-dab samples across the stroke', () => {
  const data = rgba(0, 255, 255, 0, 200, 0, 0, 200, 0, 0, 0, 100, 200, 0, 0, 200);
  applyBrushDab(data, 4, 1, { x: 2, y: 0, radius: 3, mode: 'blur' });
  assert.deepEqual([...data], [0, 255, 255, 0, 133, 0, 0, 200, 160, 0, 0, 100, 133, 0, 0, 200]);
});

test('smudge drags color along the stroke without expanding coverage or reusing modified pixels', () => {
  const data = rgba(99, 0, 0, 255, 0, 0, 0, 90, 22, 0, 0, 255, 8, 8, 8, 0);
  applyBrushDab(data, 4, 1, { x: 1, y: 0, radius: 3, dx: 1, dy: 0, mode: 'smudge' });
  assert.deepEqual([...data], [99, 0, 0, 255, 99, 0, 0, 90, 0, 0, 0, 255, 8, 8, 8, 0]);
});

test('history copies snapshots, bounds undo depth, drops alternate futures and clears', () => {
  const history = createPixelHistory(2);
  const pixels = rgba(0, 20, 30, 255);
  assert.equal(history.undo(), null);
  for (let v = 0; v < 4; v++) {
    pixels[0] = v;
    history.push(pixels);
  }
  pixels[0] = 99;
  assert.equal(history.canUndo(), true);
  const prev = history.undo();
  assert.ok(prev instanceof Uint8ClampedArray);
  assert.equal(prev[0], 2);
  prev[0] = 88;
  assert.equal(history.undo()[0], 1);
  assert.equal(history.canUndo(), false);
  assert.equal(history.redo()[0], 2);
  assert.equal(history.redo()[0], 3);
  history.undo();
  history.push(pixels);
  assert.equal(history.canRedo(), false);
  assert.equal(history.redo(), null);
  history.clear();
  assert.equal(history.canUndo(), false);
  assert.equal(history.canRedo(), false);
});

// Inspect the encoded stream directly: drawing the PNG to another canvas would
// lose the very hidden RGB that this test is meant to verify.
test('PNG bytes are RGBA8 with valid CRCs and preserve bleed under zero and low alpha', async () => {
  const data = rgba(211, 7, 31, 255, 0, 0, 0, 0, 255, 255, 255, 3, 99, 30, 200, 180);
  const img = dilateTransparentRgbBleed({ width: 2, height: 2, data });
  const blob = await encodeStraightPng(img);
  assert.equal(blob.type, 'image/png');
  const bytes = Buffer.from(await blob.arrayBuffer());
  assert.equal(bytes.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
  const chunks = {};
  for (let i = 8; i < bytes.length;) {
    const n = bytes.readUInt32BE(i);
    const key = bytes.toString('ascii', i + 4, i + 8);
    assert.equal(crc32(bytes.subarray(i + 4, i + 8 + n)), bytes.readUInt32BE(i + 8 + n));
    chunks[key] = bytes.subarray(i + 8, i + 8 + n);
    i += n + 12;
  }
  assert.deepEqual(Object.keys(chunks), ['IHDR', 'IDAT', 'IEND']);
  assert.deepEqual([...chunks.IHDR], [0, 0, 0, 2, 0, 0, 0, 2, 8, 6, 0, 0, 0]);
  const raw = inflateSync(chunks.IDAT);
  const decoded = [];
  for (const row of [0, 9]) {
    assert.equal(raw[row], 1);
    for (let i = 1; i <= 8; i++) decoded.push((raw[row + i] + (i <= 4 ? 0 : decoded.at(-4))) & 255);
  }
  assert.deepEqual(decoded, [...data]);
  assert.deepEqual(pixel(decoded, 1), [155, 19, 116, 0]);
});

function rendererFixture() {
  const deleted = [], premultiply = [];
  const gl = {
    UNPACK_PREMULTIPLY_ALPHA_WEBGL: 1, UNPACK_FLIP_Y_WEBGL: 2,
    createTexture: () => ({}), bindTexture() {}, texImage2D() {}, texParameteri() {},
    pixelStorei(type, value) { if (type === 1) premultiply.push(value); },
    deleteTexture(tex) { deleted.push(tex); },
    mipmaps: 0, generateMipmap() { this.mipmaps++; },
  };
  const coords = new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]);
  const entry = {
    layer: { id: 'eye', bbox: { x: 2 }, zIndex: 11 }, tex: { old: true },
    positions: coords, mesh: { uvs: coords, indices: [0, 1, 2, 1, 2, 3] },
    lastVisible: true, lastAlpha: 1, cpuAlpha: { width: 2, height: 1, data: Uint8Array.of(255, 255) },
  };
  const renderer = Object.assign(Object.create(WebGL2Live2DRenderer.prototype), {
    gl, layerById: new Map([['eye', entry]]), layerEntries: [entry],
  });
  return { renderer, entry, deleted, premultiply, gl };
}

test('texture swap refreshes pixel hits, preserves geometry, and deletes each superseded texture once', t => {
  const { renderer, entry, deleted, premultiply, gl } = rendererFixture();
  const { mesh, layer, tex } = entry;
  const doc = globalThis.document;
  t.after(() => {
    if (doc === undefined) delete globalThis.document;
    else globalThis.document = doc;
  });
  const image = { width: 2, height: 1, data: rgba(0, 0, 0, 0, 8, 9, 1, 128) };
  globalThis.document = { createElement: () => ({
    getContext: () => ({ clearRect() {}, drawImage(img) { assert.equal(img, image); }, getImageData: () => image }),
  }) };
  assert.equal(renderer.pickLayersAtCanvasPoint(0.2, 0.5).length, 1);
  assert.equal(renderer.updateLayerTexture('missing', image), false);
  assert.equal(renderer.updateLayerTexture('eye', image), true);
  assert.deepEqual(renderer.pickLayersAtCanvasPoint(0.2, 0.5), []);
  assert.equal(renderer.pickLayersAtCanvasPoint(0.8, 0.5)[0].alpha, 0.502);
  assert.deepEqual(premultiply, [true, false]);
  assert.equal(gl.mipmaps, 1);
  const second = entry.tex;
  renderer.updateLayerTexture('eye', image);
  assert.equal(deleted.length, 2);
  assert.equal(deleted[0], tex);
  assert.equal(deleted[1], second);
  assert.notEqual(entry.tex, second);
  assert.equal(entry.mesh, mesh);
  assert.equal(entry.layer, layer);
  assert.equal(entry.layer.zIndex, 11);
  assert.deepEqual(entry.layer.bbox, { x: 2 });
});

test('upload failure releases only the new texture and restores pixel-store state', () => {
  const { renderer, entry, deleted, premultiply, gl } = rendererFixture();
  const { tex, cpuAlpha } = entry;
  gl.texImage2D = () => { throw new Error('upload failed'); };
  assert.throws(() => renderer.updateLayerTexture('eye', {}), /upload failed/);
  assert.equal(deleted.length, 1);
  assert.notEqual(deleted[0], tex);
  assert.equal(entry.tex, tex);
  assert.equal(entry.cpuAlpha, cpuAlpha);
  assert.deepEqual(premultiply, [true, false]);
});

async function projectFixture() {
  const project = createNewProject();
  project.nodeGraph = createTemplateGraph('live2d_25d_vtuber');
  const files = new Map();
  const nodes = project.nodeGraph.nodes;
  const layersNode = nodes.find(n => n.type === 'live2d_layers');
  const rigNode = nodes.find(n => n.type === 'live2d_rig');
  const rig = { layers: [{ id: 'A', src: 'a.png' }, { id: 'B', src: 'layers/b.png' }] };
  const add = async (path, bytes) => {
    files.set(path, bytes);
    const doc = { path, sha256: await sha256(bytes) };
    project.documents.push(doc);
    return { ...doc };
  };
  const png = async n => new Uint8Array(await (await encodeStraightPng({
    width: 1, height: 1, data: rgba(n, 0, 0, 255),
  })).arrayBuffer());
  const a = await add('documents/node-graph/A/a.png', await png(10));
  const b = await add('documents/node-graph/rig/layers/b.png', await png(20));
  const other = await add('documents/node-graph/other/a.png', await png(30));
  layersNode.data = { layers: [{ id: 'A', doc: a }, { id: 'B', doc: b }, { id: 'other', doc: other }] };
  const rigDoc = await add('documents/node-graph/rig/rig.json', new TextEncoder().encode(JSON.stringify(rig)));
  rigNode.data = { rigDoc };
  const source = {
    projectId: project.id, nodeId: rigNode.id, rigPath: rigDoc.path,
    layerPathById: new Map([['A', a.path]]),
  };
  const editedLayerPngs = new Map([['A', await png(40)], ['B', await png(50)]]);
  return { project, source, rig, files, editedLayerPngs, a, b, other, rigDoc, layersNode, rigNode };
}

test('mgem saves multiple exact PNG paths and rig metadata, survives document pruning and hash-checked unpack', async () => {
  const f = await projectFixture();
  const { files, project, editedLayerPngs, a, b, other, rigDoc, rig } = f;
  const original = files.get(other.path);
  const initialCount = files.size;
  const oldDigest = rigDoc.sha256;
  rig.layers[0].depth = 0.4;
  const updated = await writeRigEdits(f);
  assert.ok(updated.stamp.includes(rigDoc.sha256));
  assert.notEqual(oldDigest, rigDoc.sha256);
  assert.equal(JSON.parse(new TextDecoder().decode(files.get(rigDoc.path))).layers[0].depth, 0.4);
  pruneUnusedGraphDocuments(project, files);
  assert.equal(files.size, initialCount);
  assert.equal(project.documents.length, initialCount);
  assert.equal(files.get(other.path), original);
  for (const [id, doc] of [['A', a], ['B', b]]) {
    assert.equal(files.get(doc.path), editedLayerPngs.get(id));
    assert.equal(doc.sha256, await sha256(editedLayerPngs.get(id)));
    assert.equal(project.documents.find(d => d.path === doc.path).sha256, doc.sha256);
  }
  const packed = await packProject(project, files);
  const reopened = await unpackProject(packed.bytes);
  assert.deepEqual([...reopened.files.get(a.path)], [...editedLayerPngs.get('A')]);
  assert.deepEqual([...reopened.files.get(b.path)], [...editedLayerPngs.get('B')]);
});

test('pixel-only saves advance the layer stamp without replacing another character’s relative reference', async () => {
  const f = await projectFixture();
  const other = { id: 'B', src: 'layers/b.png' };
  f.project.nodeGraph.nodes.push({ id: 'separate', type: 'live2d_layers', data: { layers: [other] } });
  f.layersNode.data.layers[1] = { id: 'B', src: 'layers/b.png' };
  const initial = await writeRigEdits(f);
  assert.equal(f.layersNode.data.layers[1].doc.path, f.b.path);
  assert.deepEqual(other, { id: 'B', src: 'layers/b.png' });
  f.source.stamp = initial.stamp;
  f.editedLayerPngs = new Map([['B', f.editedLayerPngs.get('A')]]);
  const next = await writeRigEdits(f);
  assert.notEqual(initial.stamp, next.stamp);
  assert.equal(next.rigPath, initial.rigPath);
  assert.equal(await sha256(next.rigBytes), await sha256(initial.rigBytes));
  await assert.rejects(writeRigEdits(f)); // the old source stamp may not write again
});

test('inline rig is registered once and subsequent writes replace the same graph document', async () => {
  const f = await projectFixture();
  f.rigNode.data = { rig: structuredClone(f.rig) };
  f.source.rigPath = '';
  f.source.layerPathById.set('B', f.b.path);
  f.rig.layers[0].depth = 0.6;
  const first = await writeRigEdits(f);
  const count = f.files.size;
  assert.equal(f.rigNode.data.rig.layers[0].depth, 0.6);
  assert.equal(f.rigNode.data.rigDoc.path, first.rigPath);
  f.source.rigPath = first.rigPath;
  f.source.stamp = first.stamp;
  f.rig.layers[0].depth = 0.3;
  const next = await writeRigEdits(f);
  assert.equal(next.rigPath, first.rigPath);
  assert.equal(f.files.size, count);
  assert.equal(f.rigNode.data.rigDoc.sha256, await sha256(next.rigBytes));
});

test('missing, conflicting, stale or unsafe paths cannot partially commit edits', async () => {
  for (const change of [
    f => { f.source.layerPathById.set('A', 'gone/a.png'); },
    f => { f.source.layerPathById.set('A', '../a.png'); },
    f => { f.source.layerPathById.set('A', f.b.path); },
    f => { f.source.projectId = 'different'; },
    f => { f.isCurrent = () => false; },
  ]) {
    const f = await projectFixture();
    change(f);
    const before = structuredClone([f.project, f.files]);
    await assert.rejects(writeRigEdits(f));
    assert.deepEqual([f.project, f.files], before);
    assert.equal(f.editedLayerPngs.size, 2);
  }
});

test('layers-only preview writes its existing document and refreshes the synchronization stamp', async () => {
  const f = await projectFixture();
  f.rigNode.data = {};
  f.source.nodeId = f.layersNode.id;
  f.source.rigPath = '';
  f.editedLayerPngs.delete('B');
  f.rig.layers[0].depth = 0.25;
  const updated = await writeRigEdits(f);
  assert.equal(updated.nodeId, f.layersNode.id);
  assert.ok(updated.stamp.includes(f.a.sha256));
  assert.equal(f.layersNode.data.layers[0].depth, 0.25);
  assert.equal(f.files.get(f.a.path), f.editedLayerPngs.get('A'));
});

test('clone stamp copies intact straight RGBA texture across gaps without dark halos or self-contamination', () => {
  const w = 12, h = 6;
  const buf = new Uint8ClampedArray(w * h * 4);
  // Intact lineart stripe at x=2, y=1..4 (warm ink) + skin next to it at x=3
  for (let y = 1; y <= 4; y++) {
    const iInk = (y * w + 2) * 4;
    buf.set([72, 48, 44, 255], iInk);
    const iSkin = (y * w + 3) * 4;
    buf.set([240, 198, 176, 255], iSkin);
  }
  const frozen = buf.slice();
  // Stamp onto transparent gap at x=7, y=2 with offset dx=-5 (samples x=2) at partial opacity 0.5
  const b1 = applyBrushDab(buf, w, h, {
    x: 7, y: 2, radius: 0.6, opacity: 0.5, hardness: 1, mode: 'clone',
    source: frozen, cloneOffsetX: -5, cloneOffsetY: 0,
  });
  assert.ok(b1);
  const dst1 = Array.from(buf.subarray((2 * w + 7) * 4, (2 * w + 7) * 4 + 4));
  // Straight RGB must match intact ink verbatim (zero dark halo from transparent 0,0,0), alpha ~128
  assert.deepEqual(dst1.slice(0, 3), [72, 48, 44]);
  assert.ok(dst1[3] >= 126 && dst1[3] <= 129, `expected ~128 alpha, got ${dst1[3]}`);

  // Full-opacity clone of skin at x=8, y=2 (offset -5 -> samples x=3)
  applyBrushDab(buf, w, h, {
    x: 8, y: 2, radius: 0.6, opacity: 1, hardness: 1, mode: 'clone',
    source: frozen, cloneOffsetX: -5, cloneOffsetY: 0,
  });
  assert.deepEqual(Array.from(buf.subarray((2 * w + 8) * 4, (2 * w + 8) * 4 + 4)), [240, 198, 176, 255]);

  // Out-of-bounds source (offset -50) safely skips without throwing or mutating destination
  const before = buf.slice();
  applyBrushDab(buf, w, h, {
    x: 8, y: 2, radius: 1, opacity: 1, hardness: 1, mode: 'clone',
    source: frozen, cloneOffsetX: -50, cloneOffsetY: 0,
  });
  assert.deepEqual(buf, before);
});

test('alpha edge cleanup removes low-alpha haze specks while preserving core art and anti-aliased RGB', () => {
  const w = 6, h = 2;
  const buf = new Uint8ClampedArray(w * h * 4);
  // (0,0): stray white halo speck (alpha=30) -> wiped to 0,0,0,0
  buf.set([252, 250, 255, 30], 0);
  // (1,0): mid-low dirty fringe (alpha=96, RGB=180,120,100) -> alpha reduced, RGB preserved verbatim
  buf.set([180, 120, 100, 96], 4);
  // (2,0): healthy anti-aliased high-alpha edge (alpha=180 >= 148) -> completely untouched
  buf.set([90, 62, 58, 180], 8);
  // (3,0): solid core lineart (alpha=255) -> completely untouched
  buf.set([55, 40, 42, 255], 12);

  applyBrushDab(buf, w, h, {
    x: 1.5, y: 0, radius: 3, opacity: 1, hardness: 1, mode: 'alphaClean', alphaCutoff: 148,
  });

  assert.deepEqual(Array.from(buf.subarray(0, 4)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(buf.subarray(4, 7)), [180, 120, 100]);
  assert.ok(buf[7] > 0 && buf[7] < 96, `expected trimmed alpha in (0, 96), got ${buf[7]}`);
  assert.deepEqual(Array.from(buf.subarray(8, 12)), [90, 62, 58, 180]);
  assert.deepEqual(Array.from(buf.subarray(12, 16)), [55, 40, 42, 255]);
});

test('alphaClean dehalos high-opacity outer white fringe via White-to-Alpha while protecting interior white art & multi-dab strokes', () => {
  // 12x9 patch:
  // - x=0..1: transparent (alpha=0)
  // - x=2: high-opacity light-gray/white outer fringe adjacent to dark outline (alpha=240, RGB=[185,185,185] on y=2..4; pure white [255,255,255,255] on y=5)
  // - x=3..4: dark ink outline C_edge = [40, 32, 36, 255]
  // - x=5..10: solid interior white stripe [252, 252, 252, 255] (x=7..8 is >=3px away from all alpha==0!)
  // - x=11: transparent (alpha=0) -> x=10 is genuine outer white cuff edge with NO darker C_edge neighbor!
  const w = 12, h = 9;
  const buf = new Uint8ClampedArray(w * h * 4);
  const setPx = (x, y, rgba) => buf.set(rgba, (y * w + x) * 4);
  for (let y = 1; y <= 7; y++) {
    setPx(2, y, y === 5 ? [255, 255, 255, 255] : [185, 185, 185, 240]);
    setPx(3, y, [40, 32, 36, 255]);
    setPx(4, y, [40, 32, 36, 255]);
    for (let x = 5; x <= 10; x++) setPx(x, y, [252, 252, 252, 255]);
  }
  const frozen = buf.slice();
  const dabWeight = new Uint8Array(w * h);

  // Sweep two overlapping dabs along the entire patch (simulating continuous mouse drag at opacity=1)
  applyBrushDab(buf, w, h, {
    x: 5, y: 4, radius: 6, opacity: 1, hardness: 1, mode: 'alphaClean', source: frozen, dabWeight,
  });
  applyBrushDab(buf, w, h, {
    x: 6, y: 4, radius: 6, opacity: 1, hardness: 1, mode: 'alphaClean', source: frozen, dabWeight,
  });

  // 1. High-opacity light-gray outer fringe (2,4) became silky dark-ink antialiased edge (RGB=C_edge, alpha ~ 76)
  const dehaloed = Array.from(buf.subarray((4 * w + 2) * 4, (4 * w + 2) * 4 + 4));
  const lumEdge = 0.299 * 40 + 0.587 * 32 + 0.114 * 36;
  const expectedA = Math.round(240 * ((255 - 185) / (255 - lumEdge)));
  assert.deepEqual(dehaloed.slice(0, 3), [40, 32, 36]);
  assert.ok(Math.abs(dehaloed[3] - expectedA) <= 2, `expected smooth AA alpha ~${expectedA}, got ${dehaloed[3]}`);

  // 2. Pure white outer speck (2,5) next to dark outline wiped cleanly to 0,0,0,0
  assert.deepEqual(Array.from(buf.subarray((5 * w + 2) * 4, (5 * w + 2) * 4 + 4)), [0, 0, 0, 0]);

  // 3. Dark ink lineart (3,4) completely untouched
  assert.deepEqual(Array.from(buf.subarray((4 * w + 3) * 4, (4 * w + 3) * 4 + 4)), [40, 32, 36, 255]);

  // 4. Interior solid white stripe (7,4) completely untouched (not adjacent to alpha==0)
  assert.deepEqual(Array.from(buf.subarray((4 * w + 7) * 4, (4 * w + 7) * 4 + 4)), [252, 252, 252, 255]);

  // 5. Genuine white outer cuff edge (10,4) with no darker neighbor completely untouched
  assert.deepEqual(Array.from(buf.subarray((4 * w + 10) * 4, (4 * w + 10) * 4 + 4)), [252, 252, 252, 255]);

  // 6. Partial opacity (0.5) blends progressively between original fringe and target White-to-Alpha
  const half = frozen.slice();
  applyBrushDab(half, w, h, { x: 2, y: 4, radius: 0.6, opacity: 0.5, hardness: 1, mode: 'alphaClean' });
  const hPx = Array.from(half.subarray((4 * w + 2) * 4, (4 * w + 2) * 4 + 4));
  assert.ok(hPx[0] > 40 && hPx[0] < 185, `expected blended R in (40,185), got ${hPx[0]}`);
  assert.ok(hPx[3] > expectedA && hPx[3] < 240, `expected blended A in (${expectedA},240), got ${hPx[3]}`);
});

test('alphaClean removes tinted light-pink fringe outside dark wine-red lineart without hurting pink highlights', () => {
  // 12x9 patch:
  // - x=0..1: transparent
  // - x=2: 1px light-pink outer fringe [200, 134, 146, 235] (lum=155.1 > 150, sat=66 in [48..85])
  // - x=3..4: dark burgundy lineart C_edge = [118, 26, 44, 255] (nLum=55.6, delta=99.5 >= 60)
  // - x=5..8: interior solid pink highlight [246, 178, 196, 255]
  // - x=9: soft pastel pink [240, 156, 176, 255] (nLum=183.4)
  // - x=10: outer pink highlight [246, 178, 196, 255] (lum=200.4, delta vs x=9 is 17 < 60 -> MUST NOT touch!)
  // - x=11: transparent
  const w = 12, h = 9;
  const buf = new Uint8ClampedArray(w * h * 4);
  const setPx = (x, y, rgba) => buf.set(rgba, (y * w + x) * 4);
  for (let y = 1; y <= 7; y++) {
    setPx(2, y, [200, 134, 146, 235]);
    setPx(3, y, [118, 26, 44, 255]);
    setPx(4, y, [118, 26, 44, 255]);
    for (let x = 5; x <= 8; x++) setPx(x, y, [246, 178, 196, 255]);
    setPx(9, y, [240, 156, 176, 255]);
    setPx(10, y, [246, 178, 196, 255]);
  }
  applyBrushDab(buf, w, h, { x: 6, y: 4, radius: 6, opacity: 1, hardness: 1, mode: 'alphaClean' });

  // 1. Light-pink fringe next to dark burgundy lineart became smooth burgundy AA edge
  const fixed = Array.from(buf.subarray((4 * w + 2) * 4, (4 * w + 2) * 4 + 4));
  const lumP = 0.299 * 200 + 0.587 * 134 + 0.114 * 146;
  const lumE = 0.299 * 118 + 0.587 * 26 + 0.114 * 44;
  const expectedA = Math.round(235 * ((255 - lumP) / (255 - lumE)));
  assert.deepEqual(fixed.slice(0, 3), [118, 26, 44]);
  assert.ok(Math.abs(fixed[3] - expectedA) <= 2, `expected smooth burgundy AA alpha ~${expectedA}, got ${fixed[3]}`);

  // 2. Dark burgundy lineart untouched
  assert.deepEqual(Array.from(buf.subarray((4 * w + 3) * 4, (4 * w + 3) * 4 + 4)), [118, 26, 44, 255]);
  // 3. Interior pink highlight untouched
  assert.deepEqual(Array.from(buf.subarray((4 * w + 6) * 4, (4 * w + 6) * 4 + 4)), [246, 178, 196, 255]);
  // 4. Outer pastel pink highlight (no dark neighbor >= 60 delta) untouched
  assert.deepEqual(Array.from(buf.subarray((4 * w + 10) * 4, (4 * w + 10) * 4 + 4)), [246, 178, 196, 255]);
});

test('alphaClean replaces semi-transparent white outer fringe RGB with adjacent dark wine-red lineart', () => {
  const w = 8, h = 5;
  const buf = new Uint8ClampedArray(w * h * 4);
  const setPx = (x, y, rgba) => buf.set(rgba, (y * w + x) * 4);
  // x=0..1 transparent, x=2 semi-transparent pure white fringe (alpha=100 < 148, rgb=250), x=3..4 dark burgundy lineart
  for (let y = 1; y <= 3; y++) {
    setPx(2, y, [250, 250, 250, 100]);
    setPx(3, y, [118, 26, 44, 255]);
    setPx(4, y, [118, 26, 44, 255]);
  }
  applyBrushDab(buf, w, h, { x: 2, y: 2, radius: 1.5, opacity: 1, hardness: 1, mode: 'alphaClean' });

  const px = Array.from(buf.subarray((2 * w + 2) * 4, (2 * w + 2) * 4 + 4));
  // RGB must become dark wine-red C_edge (never leave bright 250,250,250 gray speck!), and alpha trimmed below 100
  assert.deepEqual(px.slice(0, 3), [118, 26, 44]);
  assert.ok(px[3] > 0 && px[3] < 50, `expected trimmed semi-transparent alpha in (0, 50), got ${px[3]}`);
  // Adjacent dark lineart untouched
  assert.deepEqual(Array.from(buf.subarray((2 * w + 3) * 4, (2 * w + 3) * 4 + 4)), [118, 26, 44, 255]);
});

test('alphaClean removes outermost 1px dark-outline mid-gray burr (lum 65..140) without chewing 2px outline or inner pink fill', () => {
  // 18x16 patch with a fully enclosed shape (2px dark wine-red outline wrapping pink fill + outermost 1px burr):
  // - outside x=2..15, y=2..13: transparent (alpha=0)
  // - perimeter ring x=2..15, y=2..13: outermost 1px gray-purple burr [118, 98, 108, 255] (lum=105.12 in 65..140, sat=20)
  // - inner 2px dark wine-red outline E = [40, 12, 20, 255] (nLum=21.28 < 68) on x=3..14, y=3..12
  // - interior pink fill [246, 178, 196, 255] on x=5..12, y=5..10 (strictly wrapped by 2px outline on all sides!)
  const w = 18, h = 16;
  const buf = new Uint8ClampedArray(w * h * 4);
  const setPx = (x, y, px) => buf.set(px, (y * w + x) * 4);
  for (let y = 2; y <= 13; y++) {
    for (let x = 2; x <= 15; x++) setPx(x, y, [118, 98, 108, 255]);
  }
  for (let y = 3; y <= 12; y++) {
    for (let x = 3; x <= 14; x++) setPx(x, y, [40, 12, 20, 255]);
  }
  for (let y = 5; y <= 10; y++) {
    for (let x = 5; x <= 12; x++) setPx(x, y, [246, 178, 196, 255]);
  }
  // Place a 2px-deep mid-gray pixel inside the right outline (x=13, y=7 -> 2px from x=16 transparent, 1px from x=14 outline)
  setPx(13, 7, [118, 98, 108, 255]);

  // Brush 1 full pass over the entire wrapped shape
  applyBrushDab(buf, w, h, { x: 8.5, y: 7.5, radius: 12, opacity: 1, hardness: 1, mode: 'alphaClean' });

  // 1. Outermost 1px burr (x=2, y=7) converted to semi-transparent dark wine-red E
  const cleaned = Array.from(buf.subarray((7 * w + 2) * 4, (7 * w + 2) * 4 + 4));
  assert.deepEqual(cleaned.slice(0, 3), [40, 12, 20]);
  const nLum = 0.299 * 40 + 0.587 * 12 + 0.114 * 20;
  const lum = 0.299 * 118 + 0.587 * 98 + 0.114 * 108;
  const expectedA = Math.round(255 * (1 - (lum - nLum) / (255 - nLum)));
  assert.ok(Math.abs(cleaned[3] - expectedA) <= 2, `expected physical AA alpha ~${expectedA}, got ${cleaned[3]}`);
  // Composited over #141A28 (20, 26, 40) must have luma < 65
  const a = cleaned[3] / 255;
  const cr = cleaned[0] * a + 20 * (1 - a);
  const cg = cleaned[1] * a + 26 * (1 - a);
  const cb = cleaned[2] * a + 40 * (1 - a);
  const compLuma = 0.299 * cr + 0.587 * cg + 0.114 * cb;
  assert.ok(compLuma < 65, `expected composited luma < 65 over #141A28, got ${compLuma.toFixed(2)}`);

  // 2. 2px dark outline untouched
  assert.deepEqual(Array.from(buf.subarray((7 * w + 3) * 4, (7 * w + 3) * 4 + 4)), [40, 12, 20, 255]);
  assert.deepEqual(Array.from(buf.subarray((7 * w + 4) * 4, (7 * w + 4) * 4 + 4)), [40, 12, 20, 255]);

  // 3. Inner pink fill: 0 pixels affected
  for (let y = 5; y <= 10; y++) {
    for (let x = 5; x <= 12; x++) {
      assert.deepEqual(Array.from(buf.subarray((y * w + x) * 4, (y * w + x) * 4 + 4)), [246, 178, 196, 255]);
    }
  }

  // 4. 2px-deep mid-gray shading at (13, 7) untouched (strict 1px boundary rule)
  assert.deepEqual(Array.from(buf.subarray((7 * w + 13) * 4, (7 * w + 13) * 4 + 4)), [118, 98, 108, 255]);

  // 5. Second separate stroke pass does not chew through already-cleaned edge, 2px outline, or inner fill
  const afterPass1 = buf.slice();
  applyBrushDab(buf, w, h, { x: 8.5, y: 7.5, radius: 12, opacity: 1, hardness: 1, mode: 'alphaClean' });
  assert.deepEqual(buf, afterPass1);
});

test('updateHeadMorphViewTexture hot-swaps bare-head view texture, deletes old GPU texture, and marks composite dirty', () => {
  const { renderer, deleted, premultiply, gl } = rendererFixture();
  const oldTex = { id: 'old-left' };
  let invalidated = 0;
  renderer.headMorph = {
    dirtyComposite: false,
    invalidateComposite() {
      invalidated++;
      this.dirtyComposite = true;
    },
  };
  renderer.headMorphGpu = {
    views: {
      front: { tex: { id: 'front' } },
      left: { tex: oldTex },
    },
  };
  assert.equal(renderer.updateHeadMorphViewTexture('missing', {}), false);
  assert.equal(renderer.updateHeadMorphViewTexture('left', {}), true);
  assert.equal(invalidated, 1);
  assert.equal(renderer.headMorph.dirtyComposite, true);
  assert.notEqual(renderer.headMorphGpu.views.left.tex, oldTex);
  assert.deepEqual(deleted, [oldTex]);
  assert.deepEqual(premultiply, [true, false]);

  // Upload error keeps existing texture intact and cleans up failed texture allocation
  const goodTex = renderer.headMorphGpu.views.left.tex;
  gl.texImage2D = () => { throw new Error('head view upload failed'); };
  assert.throws(() => renderer.updateHeadMorphViewTexture('left', {}), /head view upload failed/);
  assert.equal(renderer.headMorphGpu.views.left.tex, goodTex);
  assert.equal(deleted.length, 2);
});

test('writeRigEdits persists edited multiview head PNGs into mgem archive and viewDocs digests', async () => {
  const f = await projectFixture();
  const png = async n => new Uint8Array(await (await encodeStraightPng({
    width: 1, height: 1, data: rgba(n, 20, 30, 255),
  })).arrayBuffer());
  const addDoc = async (path, bytes) => {
    f.files.set(path, bytes);
    const doc = { path, sha256: await sha256(bytes) };
    f.project.documents.push(doc);
    return { ...doc };
  };
  const hmFront = await addDoc('documents/node-graph/rig/multiview/head_front.png', await png(11));
  const hmLeft = await addDoc('documents/node-graph/rig/multiview/head_left.png', await png(22));
  const hmJson = await addDoc('documents/node-graph/rig/multiview/head_morph.json', new TextEncoder().encode(JSON.stringify({
    frontSrc: 'multiview/head_front.png',
    views: { left: { src: 'multiview/head_left.png', fwdFlow: [0, 0, 0, 0, 0, 0, 0, 0] } },
  })));
  f.layersNode.data.multiView = { headMorphDoc: hmJson, viewDocs: { front: hmFront, left: hmLeft } };
  f.rigNode.data.headMorphDoc = hmJson;
  f.source.headMorphPath = hmJson.path;
  f.source.headMorphViewPathByKey = new Map([['front', hmFront.path], ['left', hmLeft.path]]);

  const newLeftPng = await png(99);
  const updated = await writeRigEdits({
    ...f,
    editedLayerPngs: new Map(),
    editedHeadMorphPngs: new Map([['left', newLeftPng]]),
  });
  const expectedDigest = await sha256(newLeftPng);
  assert.equal(f.files.get(hmLeft.path), newLeftPng);
  assert.equal(f.layersNode.data.multiView.viewDocs.left.sha256, expectedDigest);
  assert.equal(f.project.documents.find(d => d.path === hmLeft.path).sha256, expectedDigest);
  assert.ok(updated.stamp.includes(expectedDigest));

  pruneUnusedGraphDocuments(f.project, f.files);
  assert.ok(f.files.has(hmLeft.path));
  const packed = await packProject(f.project, f.files);
  const reopened = await unpackProject(packed.bytes);
  assert.deepEqual([...reopened.files.get(hmLeft.path)], [...newLeftPng]);
});

test('editor UI has bilingual labels and no HTML injection sinks', async () => {
  const src = await readFile(new URL('../public/live2d/pixel-editor.mjs', import.meta.url), 'utf8');
  assert.doesNotMatch(src, /innerHTML|outerHTML|insertAdjacentHTML|document\.write/);
  for (const [, key] of src.matchAll(/'(pixel[A-Z]\w+)'/g)) {
    assert.ok(LIVE2D_STUDIO_I18N[key]?.zh && LIVE2D_STUDIO_I18N[key]?.en, key);
  }
});

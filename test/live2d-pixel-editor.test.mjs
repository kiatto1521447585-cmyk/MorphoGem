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

test('editor UI has bilingual labels and no HTML injection sinks', async () => {
  const src = await readFile(new URL('../public/live2d/pixel-editor.mjs', import.meta.url), 'utf8');
  assert.doesNotMatch(src, /innerHTML|outerHTML|insertAdjacentHTML|document\.write/);
  for (const [, key] of src.matchAll(/'(pixel[A-Z]\w+)'/g)) {
    assert.ok(LIVE2D_STUDIO_I18N[key]?.zh && LIVE2D_STUDIO_I18N[key]?.en, key);
  }
});

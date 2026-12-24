// MorphoGem Package 3 — Rig Evaluator & Head Morph Edge-Case Unit Tests (node:test, zero deps)
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  IDENTITY,
  boneRegions,
  buildGrid,
  deformLayer,
  evaluateBones,
  evaluateChannels,
} from '../public/live2d/rig-evaluator.mjs';
import { HEAD_MORPH_PADDING, MultiViewHeadMorph } from '../public/live2d/head-morph.mjs';

import {
  WebGL2Live2DRenderer,
  classifyEyeParallaxRole,
  computeEyeParallaxOffsets,
  stepCatchlightLag,
} from '../public/live2d/renderer-webgl2.mjs';
import {
  summarizeMeshInversions,
  runRegressionCases,
  selectSoloInspectionTargets,
  compareQaReports,
} from '../scripts/live2d/qa_render_studio.mjs';

const DEG = Math.PI / 180;

test('rotation binding: explicit unit "deg" always converts small outputRange <= 1.6 to radians', () => {
  // The T-Pose footgun: outputRange [0, 1.2] would be misread as 1.2 rad without unit.
  for (const unit of ['deg', 'degree', 'degrees', 'DEG', ' Degrees ']) {
    const c = evaluateChannels(
      [{ param: 'ParamTilt', property: 'rotation', unit, inputRange: [0, 1], outputRange: [0, 1.2] }],
      { ParamTilt: 1 },
      { ParamTilt: 0 }
    );
    assert.ok(
      Math.abs(c.rotation - 1.2 * DEG) < 1e-9,
      `unit=${unit}: expected ${1.2 * DEG}, got ${c.rotation}`
    );
  }
});

test('rotation binding: explicit unit "rad" keeps raw radians even when large', () => {
  for (const unit of ['rad', 'radian', 'radians', 'RAD', ' Radians ']) {
    const c = evaluateChannels(
      [{ param: 'ParamTilt', property: 'rotation', unit, inputRange: [0, 1], outputRange: [0, 5.0] }],
      { ParamTilt: 1 },
      { ParamTilt: 0 }
    );
    assert.ok(Math.abs(c.rotation - 5.0) < 1e-9, `unit=${unit}: expected 5.0, got ${c.rotation}`);
  }
});

test('rotation binding: omitted or empty unit preserves legacy <=1.6 rad / >1.6 deg heuristic', () => {
  const small = evaluateChannels(
    [{ param: 'ParamA', property: 'rotation', inputRange: [0, 1], outputRange: [0, 1.2] }],
    { ParamA: 1 },
    { ParamA: 0 }
  );
  assert.ok(Math.abs(small.rotation - 1.2) < 1e-9, `expected 1.2 rad, got ${small.rotation}`);

  const large = evaluateChannels(
    [{ param: 'ParamA', property: 'rotation', inputRange: [0, 1], outputRange: [0, 12] }],
    { ParamA: 1 },
    { ParamA: 0 }
  );
  assert.ok(Math.abs(large.rotation - 12 * DEG) < 1e-9, `expected ${12 * DEG} rad, got ${large.rotation}`);

  const emptyUnit = evaluateChannels(
    [{ param: 'ParamA', property: 'rotation', unit: '   ', inputRange: [0, 1], outputRange: [0, 1.2] }],
    { ParamA: 1 },
    { ParamA: 0 }
  );
  assert.ok(Math.abs(emptyUnit.rotation - 1.2) < 1e-9, `expected legacy 1.2 rad, got ${emptyUnit.rotation}`);
});

test('inheritPerspective: child bone inherits parent yaw/pitch and exact same region', () => {
  const bones = [
    {
      id: 'torso',
      parentId: null,
      pivot: { x: 100, y: 300 },
      bindings: [
        { param: 'ParamAngleX', property: 'perspectiveX', inputRange: [-30, 30], outputRange: [-30, 30] },
        { param: 'ParamAngleY', property: 'perspectiveY', inputRange: [-30, 30], outputRange: [-30, 30] },
      ],
    },
    {
      id: 'arm_l',
      parentId: 'torso',
      inheritPerspective: true,
      pivot: { x: 60, y: 320 },
      bindings: [],
    },
    {
      id: 'arm_r',
      parentId: 'torso',
      pivot: { x: 140, y: 320 },
      bindings: [],
    },
  ];
  const values = { ParamAngleX: 30, ParamAngleY: -30 };
  const defaults = { ParamAngleX: 0, ParamAngleY: 0 };
  const states = evaluateBones(bones, values, defaults);

  const torso = states.get('torso');
  const armL = states.get('arm_l');
  const armR = states.get('arm_r');

  assert.ok(Math.abs(torso.channels.yaw - 30 * DEG) < 1e-9);
  assert.ok(Math.abs(torso.channels.pitch - (-30 * DEG)) < 1e-9);
  assert.ok(Math.abs(armL.channels.yaw - torso.channels.yaw) < 1e-9);
  assert.ok(Math.abs(armL.channels.pitch - torso.channels.pitch) < 1e-9);
  // Without inheritPerspective, child must keep null channels (legacy behavior unchanged).
  assert.equal(armR.channels.yaw, null);
  assert.equal(armR.channels.pitch, null);

  // boneRegions: child inherits the exact parent region when inheritPerspective is true.
  const layers = [
    { id: 'torso_base', boneId: 'torso', bbox: { x: 50, y: 200, width: 200, height: 180 }, pivot: { x: 150, y: 300 } },
    { id: 'arm_l_sleeve', boneId: 'arm_l', bbox: { x: 0, y: 220, width: 80, height: 160 }, pivot: { x: 40, y: 300 } },
    { id: 'arm_r_sleeve', boneId: 'arm_r', bbox: { x: 220, y: 220, width: 80, height: 160 }, pivot: { x: 260, y: 300 } },
  ];
  const regions = boneRegions(layers, bones);
  assert.deepEqual(regions.get('arm_l'), regions.get('torso'));
  assert.ok(regions.get('arm_r') && regions.get('arm_r').x !== regions.get('torso').x);

  // deformLayer 3D projection at a seam point shared by parent & child matches exactly when
  // the child uses inherited channels + inherited region.
  const torsoLayer = layers[0];
  const armLayer = { ...layers[1], bbox: layers[0].bbox, pivot: layers[0].pivot };
  const rest = new Float32Array([100, 300, 120, 340, 80, 280, 150, 260]);
  const parentOut = new Float32Array(rest.length);
  const childOut = new Float32Array(rest.length);
  deformLayer(
    { layer: torsoLayer, depth: 0.2, channels: { ...parentOutChannels(torso), yaw: null, pitch: null }, bone: torso, region: regions.get('torso') },
    rest,
    parentOut
  );
  deformLayer(
    { layer: armLayer, depth: 0.2, channels: { ...parentOutChannels(armL), yaw: null, pitch: null }, bone: armL, region: regions.get('arm_l') },
    rest,
    childOut
  );
  for (let i = 0; i < rest.length; i++) {
    assert.ok(
      Math.abs(parentOut[i] - childOut[i]) < 1e-5,
      `seam vertex ${i}: parent=${parentOut[i]} child=${childOut[i]}`
    );
  }
});

function parentOutChannels(state) {
  return {
    tx: 0,
    ty: 0,
    rotation: 0,
    scaleX: 1,
    scaleY: 1,
    skewX: 0,
    skewY: 0,
    opacity: null,
    yaw: state.channels.yaw,
    pitch: state.channels.pitch,
    breathe: null,
    sway: 0,
    squash: 1,
    arc: 0,
    punch: 0,
  };
}

test('inheritPerspective: explicit child bindings and explicit region override inherited values', () => {
  const bones = [
    {
      id: 'torso',
      parentId: null,
      pivot: { x: 100, y: 300 },
      bindings: [
        { param: 'ParamAngleX', property: 'perspectiveX', inputRange: [-30, 30], outputRange: [-30, 30] },
        { param: 'ParamAngleY', property: 'perspectiveY', inputRange: [-30, 30], outputRange: [-30, 30] },
      ],
    },
    {
      id: 'arm_l',
      parentId: 'torso',
      inheritPerspective: true,
      region: { x: 10, y: 20, width: 44, height: 55 },
      pivot: { x: 60, y: 320 },
      bindings: [
        { param: 'ParamAngleY', property: 'perspectiveY', inputRange: [-30, 30], outputRange: [-15, 15] },
      ],
    },
  ];
  const states = evaluateBones(
    bones,
    { ParamAngleX: 30, ParamAngleY: 30 },
    { ParamAngleX: 0, ParamAngleY: 0 }
  );
  const torso = states.get('torso');
  const armL = states.get('arm_l');
  // yaw inherited (no own binding), pitch stays explicit own binding.
  assert.ok(Math.abs(armL.channels.yaw - torso.channels.yaw) < 1e-9);
  assert.ok(Math.abs(armL.channels.pitch - 15 * DEG) < 1e-9);
  assert.notEqual(armL.channels.pitch, torso.channels.pitch);

  const layers = [
    { id: 'torso_base', boneId: 'torso', bbox: { x: 50, y: 200, width: 200, height: 180 } },
    { id: 'arm_l_sleeve', boneId: 'arm_l', bbox: { x: 0, y: 220, width: 80, height: 160 } },
  ];
  const regions = boneRegions(layers, bones);
  assert.deepEqual(regions.get('arm_l'), { x: 10, y: 20, width: 44, height: 55 });
});

test('inheritPerspective: cyclic parentId chain terminates and falls back to own layer bbox', () => {
  const bones = [
    { id: 'a', parentId: 'b', inheritPerspective: true, pivot: { x: 0, y: 0 }, bindings: [] },
    { id: 'b', parentId: 'a', inheritPerspective: true, pivot: { x: 0, y: 0 }, bindings: [] },
  ];
  const states = evaluateBones(bones, {}, {});
  assert.equal(states.get('a').channels.yaw, null);
  assert.equal(states.get('b').channels.yaw, null);

  const layers = [
    { id: 'layer_a', boneId: 'a', bbox: { x: 5, y: 6, width: 20, height: 30 } },
    { id: 'layer_b', boneId: 'b', bbox: { x: 40, y: 50, width: 10, height: 10 } },
  ];
  const regions = boneRegions(layers, bones);
  assert.deepEqual(regions.get('a'), { x: 5, y: 6, width: 20, height: 30 });
  assert.deepEqual(regions.get('b'), { x: 40, y: 50, width: 10, height: 10 });
});

function makeHeadMorphData() {
  // 2x2 grid => (2+1)*(2+1)*2 = 18 floats per flow, uniform displacement (4, 2) px.
  const flow = [];
  for (let i = 0; i < 9; i++) flow.push(4, 2);
  return {
    boneId: 'head',
    bbox: { x: 100, y: 100, width: 200, height: 160 },
    meshGrid: [2, 2],
    views: {
      right: { fwdFlow: flow, revFlow: flow.slice() },
      left: { fwdFlow: flow.map(v => v * -1), revFlow: flow.slice() },
      up: { fwdFlow: flow.map(v => v * 0.5), revFlow: flow.slice() },
      down: { fwdFlow: flow.map(v => v * -0.5), revFlow: flow.slice() },
    },
    bakedLayers: [],
    overlayLayers: [],
  };
}

test('MultiViewHeadMorph.sampleFlowDisplacement: inside bbox is exact bilinear flow', () => {
  const morph = new MultiViewHeadMorph(makeHeadMorphData());
  // alpha=0 before update -> zero displacement
  assert.deepEqual(morph.sampleFlowDisplacement(150, 140), { dx: 0, dy: 0 });

  // angleX=30, angleY=0 -> wH=1 (horizontal='right'), wV=0
  morph.update(30, 0, IDENTITY, true);
  assert.ok(morph.alpha > 0.99);
  assert.equal(morph.horizontal, 'right');
  assert.equal(morph.wH, 1);

  const inside = morph.sampleFlowDisplacement(150, 140);
  assert.deepEqual(inside, { dx: 4, dy: 2 });

  const onEdge = morph.sampleFlowDisplacement(100, 100);
  assert.deepEqual(onEdge, { dx: 4, dy: 2 });
});

test('MultiViewHeadMorph.sampleFlowDisplacement: outside bbox smoothly tapers and is exactly zero past padding', () => {
  const morph = new MultiViewHeadMorph(makeHeadMorphData());
  morph.update(30, 0, IDENTITY, true);

  // Half-padding outside right edge (bbox right edge = 300): outDist = 28 => smoothstep(0,56,28)=0.5 => falloff=0.5
  const half = morph.sampleFlowDisplacement(300 + HEAD_MORPH_PADDING / 2, 150);
  assert.ok(Math.abs(half.dx - 2) < 1e-6, `expected dx=2 at half padding, got ${half.dx}`);
  assert.ok(Math.abs(half.dy - 1) < 1e-6, `expected dy=1 at half padding, got ${half.dy}`);

  // Diagonal outside corner: dxOut=28, dyOut=0? use (300, 260) -> outDist = 0? bbox bottom=260.
  // Point (300+21, 260+28) => outDist = hypot(21,28) = 35 => falloff < 0.5
  const diag = morph.sampleFlowDisplacement(300 + 21, 260 + 28);
  assert.ok(diag.dx > 0 && diag.dx < 2, `expected attenuated diagonal falloff, got ${diag.dx}`);

  // At exactly padding distance => zero.
  const atPad = morph.sampleFlowDisplacement(300 + HEAD_MORPH_PADDING, 150);
  assert.deepEqual(atPad, { dx: 0, dy: 0 });

  // Far outside => zero.
  const far = morph.sampleFlowDisplacement(300 + HEAD_MORPH_PADDING * 2, 150);
  assert.deepEqual(far, { dx: 0, dy: 0 });

  // Above bbox (y < 100) by 14px => outDist=14, smoothstep(0,56,14): t=0.25 => 3*0.0625-2*0.015625=0.15625 => falloff=0.84375
  const top = morph.sampleFlowDisplacement(150, 100 - HEAD_MORPH_PADDING / 4);
  const expectedFalloff = 1 - (3 * 0.25 * 0.25 - 2 * 0.25 * 0.25 * 0.25);
  assert.ok(Math.abs(top.dx - 4 * expectedFalloff) < 1e-6, `top.dx=${top.dx} expected=${4 * expectedFalloff}`);
  assert.ok(Math.abs(top.dy - 2 * expectedFalloff) < 1e-6);
});

function mockScene() {
  const draws = [];
  const textures = new Map();
  let mode, fbo, unit, vao;
  const gl = new Proxy({
    activeTexture(u) { unit = u; },
    bindTexture(_, tex) { textures.set(unit, tex); },
    bindVertexArray(v) { vao = v; },
    bindFramebuffer(_, target) { fbo = target; },
    uniform1i(key, val) { if (key === 'mode') mode = val; },
    drawElements() { draws.push({fbo, vao, mode, hairMask: textures.get('TEXTURE2')}); },
  }, {get: (obj, key) => obj[key] ?? (/^[A-Z]/.test(key) ? key : () => {})});
  const canvas = {width: 10, height: 10};
  const target = name => ({...canvas, fbo: name, tex: name + '-texture'});
  const layerEntries = ['mask', 'eye_r_lash', 'brow_r', 'hair_front'].map((id, zIndex) => {
    const bbox = {x: 0, y: 0, ...canvas};
    const mesh = buildGrid(bbox, 1, 1);
    return {
      layer: {id, bbox, zIndex, clipTo: zIndex === 1 ? 'mask' : null},
      rest: mesh.rest, positions: mesh.rest.slice(), tex: id,
      mesh: {...mesh, vao: id, indexCount: 6, wireVao: id + '-wire', wireCount: 6},
      cpuAlpha: {width: 2, height: 1, data: new Uint8Array(zIndex === 0 ? [0, 255] : [255, 255])},
    };
  });
  const renderer = Object.assign(Object.create(WebGL2Live2DRenderer.prototype), {
    gl, canvas, layerEntries, rig: {canvas, bones: []}, defaults: {}, zoom: 1, panX: 0, panY: 0,
    layerById: new Map(layerEntries.map(e => [e.layer.id, e])), hiddenLayers: new Set(), regions: new Map(),
    debugChannel: 'color', tempLayerOpacities: new Map(), lighting: {}, seeThroughEnabled: true,
    seeThroughBrowStrength: 0.68, seeThroughLashStrength: 0.0,
    uLayer: {uMode: 'mode'}, uLight: {}, uLine: {}, clipMaskTarget: target('clip'),
    shadowCastTarget: target('cast'), shadowRecvTarget: target('recv'), sceneTarget: target('scene'),
  });
  return {renderer, draws, textures};
}

test('Alt picker uses the final texel and the deformed clip mask including Solo opacity', () => {
  const {renderer} = mockScene();
  renderer.setLayerPreviewOverrides({soloLayerId: 'eye_r_lash', opacityMultipliers: {mask: 0.5, eye_r_lash: 0.8}});
  renderer.render();
  assert.deepEqual(renderer.pickLayersAtCanvasPoint(2, 5), []);
  const hits = renderer.pickLayersAtCanvasPoint(8, 5);
  assert.equal(hits.length, 1);
  assert.equal(hits[0].alpha, 0.4);
  assert.equal(hits[0].layerId, 'eye_r_lash');
  renderer.hiddenLayers.add('mask');
  renderer.render();
  assert.deepEqual(renderer.pickLayersAtCanvasPoint(8, 5), []);
});

test('see-through defaults to brow-only, opts into lashes cleanly, and releases all texture units', () => {
  const {renderer, draws, textures} = mockScene();
  // Default: seeThroughEnabled=true, brow=0.68, lash=0.0 -> ONLY brow_r overlays hair_front (no lash ghost streak!)
  renderer.render();
  assert.ok(draws.some(d => d.fbo === 'recv' && d.vao === 'hair_front'));
  assert.deepEqual(draws.filter(d => d.mode === 5), [
    {fbo: null, vao: 'brow_r', mode: 5, hairMask: 'recv-texture'},
  ]);
  assert.ok([...textures.values()].every(tex => tex === null));

  // Enabling optional lash see-through restores 0.28 eyelash pass with clip mask separated from hair coverage
  draws.length = 0;
  renderer.setSeeThroughLash(true);
  assert.equal(renderer.getSeeThroughLash(), true);
  assert.equal(renderer.getSeeThroughStrengths().lash, 0.28);
  renderer.render();
  assert.deepEqual(draws.filter(d => d.mode === 5), [
    {fbo: null, vao: 'eye_r_lash', mode: 5, hairMask: 'recv-texture'},
    {fbo: null, vao: 'brow_r', mode: 5, hairMask: 'recv-texture'},
  ]);
  assert.ok([...textures.values()].every(tex => tex === null));

  // Disabling main see-through toggle turns off both brows and lashes across all channels
  for (const channel of ['depth', 'normals', 'color']) {
    draws.length = 0;
    renderer.setDebugChannel(channel);
    renderer.setSeeThrough(false);
    renderer.render();
    assert.equal(draws.some(d => d.mode === 5), false);
    assert.equal(draws.some(d => d.mode === 4), channel === 'depth');
    assert.ok([...textures.values()].every(tex => tex === null));
  }
});

test('Solo and depth fallback preserve baked layers and exclude other mesh wires', t => {
  const {renderer, draws} = mockScene();
  renderer.enableHeadMorph = true;
  renderer.headMorphGpu = {};
  renderer.headMorph = {isBakedLayer: () => true, update() { assert.fail('baked quad leaked'); }};
  renderer.setDebugChannel('depth');
  renderer.render();
  renderer.setDebugChannel('color');
  renderer.setLayerPreviewOverrides({opacityMultipliers: {mask: 0.4}});
  renderer.render();
  renderer.setLayerPreviewOverrides({soloLayerId: 'mask', opacityMultipliers: {}});
  renderer.viewMode = 'mesh';
  globalThis.window = {devicePixelRatio: 1};
  t.after(() => { delete globalThis.window; });
  renderer.render();
  assert.deepEqual(draws.filter(d => d.vao?.endsWith('-wire')).map(d => d.vao), ['mask-wire']);
});

test('export ignores preview overrides, restoring them even on renderer failure', () => {
  const {renderer} = mockScene();
  renderer.setDebugChannel('depth');
  renderer.setLayerPreviewOverrides({soloLayerId: 'mask', opacityMultipliers: {mask: 0.2}});
  const before = renderer.getLayerPreviewOverrides();
  renderer.render = () => {
    assert.equal(renderer.debugChannel, 'color');
    assert.deepEqual(renderer.getLayerPreviewOverrides(), {soloLayerId: null, opacityMultipliers: {}});
    throw Error('mock failure');
  };
  assert.throws(() => renderer._renderExportFrame({}, {}), /mock failure/);
  assert.equal(renderer.debugChannel, 'depth');
  assert.deepEqual(renderer.getLayerPreviewOverrides(), before);
});

test('strict QA cannot pass on absent inversion data or malformed negative-only picker results', async () => {
  const pose = {available: true, totalTriangles: 2, invertedCount: 0};
  assert.equal(summarizeMeshInversions([pose], true).failed, false);
  assert.equal(summarizeMeshInversions([{...pose, available: false}], true).failed, true);
  assert.equal(summarizeMeshInversions([], true).failed, true);
  assert.equal(summarizeMeshInversions([{...pose, invertedCount: 1}], true).failed, true);
  const run = await runRegressionCases({evalJs: async () => null}, [{point: [1, 1], forbidLayers: ['hidden']}]);
  assert.equal(run.failed, 1);
  assert.match(run.results[0].error, /Invalid layer picker/);
});

test('reject oversized mesh allocations and invalid head geometry before sampling', () => {
  const data = makeHeadMorphData();
  assert.throws(() => buildGrid(data.bbox, 100000, 100000), /oversized/);
  assert.throws(() => new MultiViewHeadMorph({...data, meshGrid: [-1, 500]}), /meshGrid/);
  assert.throws(() => new MultiViewHeadMorph({...data, bbox: {...data.bbox, width: 0}}), /bbox/);
  data.views.left.fwdFlow[0] = NaN;
  assert.throws(() => new MultiViewHeadMorph(data), /non-finite/);
});

test('offscreen frame does not replace live Solo hit data', () => {
  const {renderer} = mockScene();
  renderer.setLayerPreviewOverrides({soloLayerId: 'mask'});
  renderer.render();
  const before = renderer.pickLayersAtCanvasPoint(8, 5);
  renderer._renderExportFrame({}, {forceStageMode: true});
  assert.deepEqual(renderer.pickLayersAtCanvasPoint(8, 5), before);
});

test('exploded Solo keeps its projected mask without displaying the mask as artwork', () => {
  const {renderer, draws} = mockScene();
  Object.assign(renderer, {
    viewMode: 'exploded', explodedSpread: 1, explodedOrbit: 0, uGlass: {},
    glassGridCols: 1, glassGridRows: 1, glassMesh: {}, glassPositions: new Float32Array(8),
  });
  for (const entry of renderer.layerEntries) entry.explodedPositions = entry.rest.slice();
  renderer.setLayerPreviewOverrides({soloLayerId: 'eye_r_lash'});
  renderer.render();
  assert.equal(renderer.layerById.get('mask').lastVisible, false);
  assert.equal(renderer.layerById.get('eye_r_lash').lastVisible, true);
  assert.ok(draws.some(d => d.vao === 'mask' && d.fbo === 'clip'));
  renderer.hiddenLayers.add('mask');
  renderer.render();
  assert.equal(renderer.layerById.get('eye_r_lash').lastVisible, false);
});

test('viewport HTML writes contain only constant markup or empty strings', async () => {
  const {readFile} = await import('node:fs/promises');
  const src = await readFile(new URL('../public/viewport-2d.mjs', import.meta.url), 'utf8');
  const stripped = src.replace(/root\.innerHTML = `([^`]*)`;/g, (_, markup) => {
    assert.ok(!markup.includes('${'));
    return '';
  }).replace(/\.innerHTML = '';/g, '');
  assert.doesNotMatch(stripped, /\.(innerHTML|outerHTML|insertAdjacentHTML)\b/);
});

test('spherical eye parallax & decoupled catchlight lag separate cornea from iris safely', () => {
  assert.equal(classifyEyeParallaxRole('eye_l_highlight'), 'highlight');
  assert.equal(classifyEyeParallaxRole('eye_r_catchlight'), 'highlight');
  assert.equal(classifyEyeParallaxRole('highlight_r'), 'highlight');
  assert.equal(classifyEyeParallaxRole('eye_l_iris'), 'iris');
  assert.equal(classifyEyeParallaxRole('iris_r'), 'iris');
  assert.equal(classifyEyeParallaxRole('face_base'), null);

  // Live exponential lag trails behind a sudden right glance, then converges
  const init = stepCatchlightLag(null, 0, 0, 0, {deterministic: false});
  assert.equal(init.x, 0);
  const step1 = stepCatchlightLag(init, 1.0, 0.5, 0.033, {tau: 0.085, deterministic: false});
  assert.ok(step1.x > 0 && step1.x < 0.6, `expected damped lag x in (0, 0.6), got ${step1.x}`);
  assert.ok(step1.y > 0 && step1.y < 0.3, `expected damped lag y in (0, 0.3), got ${step1.y}`);
  const stepLate = stepCatchlightLag(step1, 1.0, 0.5, 0.25, {tau: 0.085, deterministic: false});
  assert.ok(stepLate.x > step1.x && stepLate.x <= 1.0);

  // Deterministic mode produces consistent reproducible slight trail regardless of prior state
  const detA = stepCatchlightLag({x: -0.9, y: -0.9, initialized: true}, 0.9, 0, 0, {deterministic: true});
  const detB = stepCatchlightLag({x: 0.9, y: 0.9, initialized: true}, 0.9, 0, 0, {deterministic: true});
  assert.deepEqual(detA, detB);
  assert.ok(detA.x < 0.9 && detA.x > 0.5);

  // Head turn viewer-right (+24 deg): anterior catchlight shifts +dx while recessed iris shifts -dx
  const hiTurn = computeEyeParallaxOffsets('highlight', {angleX: 24, angleY: 0, eyeX: 0, eyeY: 0, lagX: 0, lagY: 0, spanX: 80, spanY: 60});
  const irisTurn = computeEyeParallaxOffsets('iris', {angleX: 24, angleY: 0, eyeX: 0, eyeY: 0, lagX: 0, lagY: 0, spanX: 80, spanY: 60});
  assert.ok(hiTurn.dx > 2.5, `expected anterior highlight +dx, got ${hiTurn.dx}`);
  assert.ok(irisTurn.dx < -0.5, `expected recessed iris -dx, got ${irisTurn.dx}`);
  assert.ok(hiTurn.scaleX > 0.8 && hiTurn.scaleY > 0.8);
  assert.ok(irisTurn.scaleX > 0.8 && irisTurn.scaleY > 0.8);

  // Sudden right gaze jump (eyeX=1 while lagX=0): catchlight trails left (-dx)
  const hiLag = computeEyeParallaxOffsets('highlight', {angleX: 0, angleY: 0, eyeX: 1, eyeY: 0, lagX: 0, lagY: 0, spanX: 80, spanY: 60});
  assert.ok(hiLag.dx < -2.0, `expected trailing highlight -dx on right gaze jump, got ${hiLag.dx}`);

  // Disabled returns exact identity
  assert.deepEqual(
    computeEyeParallaxOffsets('highlight', {angleX: 30, eyeX: 1, lagX: 0, enabled: false}),
    {dx: 0, dy: 0, scaleX: 1, scaleY: 1}
  );
});

test('offscreen export preserves live eye catchlight lag state', () => {
  const {renderer} = mockScene();
  renderer.resetEyeLag(0.42, -0.31);
  renderer._renderExportFrame({ParamEyeBallX: -1, ParamEyeBallY: 1}, {forceStageMode: true});
  assert.equal(renderer._eyeLag.x, 0.42);
  assert.equal(renderer._eyeLag.y, -0.31);
});

test('selectSoloInspectionTargets picks core layers, adds 3x jaw close-up, and skips resting-hidden layers', () => {
  const targets = selectSoloInspectionTargets({
    canvas: {width: 1024, height: 1024},
    layers: [
      {id: 'hair_back', bbox: {x: 200, y: 80, width: 600, height: 700}, defaultVisible: true, defaultOpacity: 1},
      {id: 'face_base', bbox: {x: 340, y: 180, width: 340, height: 340}, defaultVisible: true, defaultOpacity: 1},
      {id: 'eye_l_iris', bbox: {x: 410, y: 310, width: 64, height: 64}, defaultVisible: true, defaultOpacity: 1},
      {id: 'mouth_open', bbox: {x: 470, y: 420, width: 84, height: 60}, defaultVisible: true, defaultOpacity: 0},
      {id: 'mouth_closed', bbox: {x: 470, y: 430, width: 84, height: 30}, defaultVisible: true, defaultOpacity: 1},
      {id: 'hair_front', bbox: {x: 300, y: 120, width: 420, height: 360}, defaultVisible: true, defaultOpacity: 1},
    ],
  });
  assert.equal(targets.length, 6);
  assert.deepEqual(
    targets.map(t => t.layerId),
    ['face_base', 'face_base', 'hair_back', 'hair_front', 'eye_l_iris', 'mouth_closed']
  );
  assert.match(targets[1].label, /jaw/i);
  assert.ok(targets[1].zoom >= 2.8);
});

test('neck with inheritPerspective stays locked (< 0.5px drift) to torso collar at ParamBodyAngleX = +-10', () => {
  const makeRig = (inheritNeck) => ({
    bones: [
      {
        id: 'torso',
        parentId: null,
        pivot: {x: 768, y: 1120},
        bindings: [
          {param: 'ParamBodyAngleX', property: 'perspectiveX', inputRange: [-10, 10], outputRange: [-0.12, 0.12]},
          {param: 'ParamBodyAngleY', property: 'perspectiveY', inputRange: [-10, 10], outputRange: [-0.08, 0.08]},
          {param: 'ParamBreath', property: 'ty', inputRange: [0, 1], outputRange: [0, -3]},
        ],
      },
      {
        id: 'neck',
        parentId: 'torso',
        inheritPerspective: inheritNeck,
        pivot: {x: 768, y: 640},
        bindings: [],
      },
    ],
    layers: [
      {id: 'torso', boneId: 'torso', depth: 0.0, bbox: {x: 520, y: 640, width: 500, height: 600}, pivot: {x: 768, y: 1120}},
      {id: 'neck', boneId: 'neck', depth: 0.0, bbox: {x: 690, y: 560, width: 160, height: 160}, pivot: {x: 768, y: 640}},
    ],
  });

  const evalJunctionDrift = (inheritNeck, bodyX) => {
    const rig = makeRig(inheritNeck);
    const defaults = {ParamBodyAngleX: 0, ParamBodyAngleY: 0, ParamBreath: 0};
    const vals = {ParamBodyAngleX: bodyX, ParamBodyAngleY: 0, ParamBreath: 1};
    const bones = evaluateBones(rig.bones, vals, defaults);
    const regs = boneRegions(rig.layers, rig.bones);
    const sharedPt = new Float32Array([720, 680]);
    const outTorso = new Float32Array(2);
    const outNeck = new Float32Array(2);
    const torsoCh = evaluateChannels([], vals, defaults, regs.get('torso').height);
    const neckCh = evaluateChannels([], vals, defaults, regs.get('neck').height);
    deformLayer({layer: rig.layers[0], depth: 0, channels: torsoCh, bone: bones.get('torso'), region: regs.get('torso')}, sharedPt, outTorso);
    deformLayer({layer: rig.layers[1], depth: 0, channels: neckCh, bone: bones.get('neck'), region: regs.get('neck')}, sharedPt, outNeck);
    return Math.hypot(outNeck[0] - outTorso[0], outNeck[1] - outTorso[1]);
  };

  for (const angle of [-10, 10]) {
    const syncedDrift = evalJunctionDrift(true, angle);
    const unsyncedDrift = evalJunctionDrift(false, angle);
    assert.ok(syncedDrift < 0.5, `expected synced neck/collar drift < 0.5px at angle=${angle}, got ${syncedDrift}`);
    assert.ok(unsyncedDrift > 3.0, `expected unsynced neck/collar drift > 3px at angle=${angle}, got ${unsyncedDrift}`);
  }
});

test('hat on head child bone with inheritPerspective bends on skull dome without floating detachment', () => {
  const makeHatRig = (inheritHat, layerId = 'hat') => ({
    bones: [
      {
        id: 'head',
        parentId: null,
        pivot: {x: 512, y: 500},
        bindings: [
          {param: 'ParamAngleX', property: 'perspectiveX', inputRange: [-30, 30], outputRange: [-0.62, 0.62]},
          {param: 'ParamAngleY', property: 'perspectiveY', inputRange: [-30, 30], outputRange: [-0.52, 0.52]},
        ],
      },
      {
        id: 'hat',
        parentId: 'head',
        inheritPerspective: inheritHat,
        pivot: {x: 512, y: 260},
        bindings: [],
      },
    ],
    layers: [
      {id: 'face_base', boneId: 'head', depth: 0.30, bbox: {x: 340, y: 220, width: 344, height: 360}, pivot: {x: 512, y: 400}},
      {id: layerId, boneId: 'hat', depth: 0.75, bbox: {x: 320, y: 120, width: 384, height: 180}, pivot: {x: 512, y: 260}},
    ],
  });

  const evalBrimSeparation = (inheritHat, layerId = 'hat') => {
    const rig = makeHatRig(inheritHat, layerId);
    const defaults = {ParamAngleX: 0, ParamAngleY: 0};
    const vals = {ParamAngleX: 28, ParamAngleY: 0};
    const bones = evaluateBones(rig.bones, vals, defaults);
    if (inheritHat) assert.equal(bones.get('hat').perspectiveSource, 'head');
    const regs = boneRegions(rig.layers, rig.bones);
    // Shared forehead brim contact point (v = 1.0 of hat bbox: y = 300, x = 512)
    const pt = new Float32Array([512, 300]);
    const outFace = new Float32Array(2);
    const outHat = new Float32Array(2);
    const chFace = evaluateChannels([], vals, defaults, regs.get('head').height);
    const chHat = evaluateChannels([], vals, defaults, regs.get('hat').height);
    deformLayer({layer: rig.layers[0], depth: 0.30, channels: chFace, bone: bones.get('head'), region: regs.get('head')}, pt, outFace);
    deformLayer({layer: rig.layers[1], depth: 0.75, channels: chHat, bone: bones.get('hat'), region: regs.get('hat')}, pt, outHat);
    return Math.hypot(outHat[0] - outFace[0], outHat[1] - outFace[1]);
  };

  const sepSyncedHat = evalBrimSeparation(true, 'hat');
  const sepUngradedProp = evalBrimSeparation(true, 'prop_floating');
  const sepRigidHat = evalBrimSeparation(false, 'hat');
  // Headwear brim skull-dome grading hugs forehead tightly vs both rigid non-inherited hat and ungraded depth=0.75 prop
  assert.ok(sepSyncedHat < sepUngradedProp * 0.5, `expected headwear brim grading to cut separation by >50%: hat=${sepSyncedHat.toFixed(2)} vs prop=${sepUngradedProp.toFixed(2)}`);
  assert.ok(sepSyncedHat < sepRigidHat * 0.25, `expected inherited perspective hat to eliminate rigid-translate hover: synced=${sepSyncedHat.toFixed(2)} vs rigid=${sepRigidHat.toFixed(2)}`);
});

test('getDeformedLayerMetrics reports bbox and centroid strictly for visible layers after deformation', () => {
  const {renderer} = mockScene();
  renderer.render();
  const baseMetrics = renderer.getDeformedLayerMetrics();
  assert.ok(baseMetrics.layerCount >= 2);
  const lash = baseMetrics.layers.find(l => l.layerId === 'eye_r_lash');
  assert.ok(lash, 'expected eye_r_lash in deformed metrics');
  assert.equal(lash.bbox.x, 0);
  assert.equal(lash.bbox.y, 0);
  assert.equal(lash.bbox.width, 10);
  assert.equal(lash.bbox.height, 10);
  assert.equal(lash.centroid.x, 5);
  assert.equal(lash.centroid.y, 5);

  // Simulate deformed mesh shift (+12.5, -3.25) and hidden mask layer
  const lashEntry = renderer.layerById.get('eye_r_lash');
  for (let i = 0; i < lashEntry.positions.length; i += 2) {
    lashEntry.positions[i] += 12.5;
    lashEntry.positions[i + 1] -= 3.25;
  }
  renderer.layerById.get('mask').lastVisible = false;
  const shifted = renderer.getDeformedLayerMetrics();
  assert.equal(shifted.layers.some(l => l.layerId === 'mask'), false);
  const lash2 = shifted.layers.find(l => l.layerId === 'eye_r_lash');
  assert.equal(lash2.bbox.x, 12.5);
  assert.equal(lash2.bbox.y, -3.25);
  assert.equal(lash2.centroid.x, 17.5);
  assert.equal(lash2.centroid.y, 1.75);
});

test('compareQaReports accurately classifies identical, improved, and regressed QA runs', () => {
  const baseline = {
    runtimeExceptions: [],
    consoleErrors: [],
    meshInversions: {
      totalInvertedTriangles: 10,
      perPose: [
        {pose: 'turn:AngleX=26,AngleY=0,AngleZ=6', invertedCount: 6},
        {pose: 'turn:AngleX=-26,AngleY=0,AngleZ=-6', invertedCount: 4},
      ],
    },
    regressionCases: {
      results: [
        {name: 'blink-right', passed: false},
        {name: 'mouth-open', passed: true},
      ],
    },
    poseMetrics: [
      {
        pose: 'turn:AngleX=26,AngleY=0,AngleZ=6',
        layers: [
          {layerId: 'face_base', bbox: {x: 100, y: 100, width: 200, height: 220}, centroid: {x: 200, y: 210}},
          {layerId: 'hat', bbox: {x: 90, y: 40, width: 220, height: 90}, centroid: {x: 200, y: 85}},
        ],
      },
    ],
  };

  // 1) Identical run -> zero deltas, no regression
  const same = compareQaReports(baseline, structuredClone(baseline));
  assert.equal(same.hasRegression, false);
  assert.equal(same.inversionDelta, 0);
  assert.equal(same.maxCentroidDeltaPx, 0);
  assert.deepEqual(same.topLayerShifts, []);

  // 2) Improved run -> fewer inversions + fixed case + intentional small shift -> no regression
  const improved = {
    runtimeExceptions: [],
    consoleErrors: [],
    meshInversions: {
      totalInvertedTriangles: 4,
      perPose: [
        {pose: 'turn:AngleX=26,AngleY=0,AngleZ=6', invertedCount: 0},
        {pose: 'turn:AngleX=-26,AngleY=0,AngleZ=-6', invertedCount: 4},
      ],
    },
    regressionCases: {
      results: [
        {name: 'blink-right', passed: true},
        {name: 'mouth-open', passed: true},
      ],
    },
    poseMetrics: [
      {
        pose: 'turn:AngleX=26,AngleY=0,AngleZ=6',
        layers: [
          {layerId: 'face_base', bbox: {x: 100, y: 100, width: 200, height: 220}, centroid: {x: 200, y: 210}},
          {layerId: 'hat', bbox: {x: 93, y: 44, width: 220, height: 90}, centroid: {x: 203, y: 89}},
        ],
      },
    ],
  };
  const diffOk = compareQaReports(baseline, improved);
  assert.equal(diffOk.hasRegression, false);
  assert.equal(diffOk.inversionDelta, -6);
  assert.equal(diffOk.improvedPoses.length, 1);
  assert.deepEqual(diffOk.regressionCaseChanges, {fixed: ['blink-right'], broken: []});
  assert.equal(diffOk.maxCentroidDeltaPx, 5);
  assert.equal(diffOk.topLayerShifts[0].layerId, 'hat');

  // Optional maxCentroidDriftPx threshold flags excessive drift as regression
  const driftStrict = compareQaReports(baseline, improved, {maxCentroidDriftPx: 3});
  assert.equal(driftStrict.hasRegression, true);

  // 3) Regressed run -> extra console error + new inverted pose + broken case -> hasRegression true
  const regressed = {
    runtimeExceptions: [],
    consoleErrors: ['WebGL error'],
    meshInversions: {
      totalInvertedTriangles: 14,
      perPose: [
        {pose: 'turn:AngleX=26,AngleY=0,AngleZ=6', invertedCount: 10},
        {pose: 'turn:AngleX=-26,AngleY=0,AngleZ=-6', invertedCount: 4},
      ],
    },
    regressionCases: {
      results: [
        {name: 'blink-right', passed: false},
        {name: 'mouth-open', passed: false},
      ],
    },
    poseMetrics: baseline.poseMetrics,
  };
  const diffBad = compareQaReports(baseline, regressed);
  assert.equal(diffBad.hasRegression, true);
  assert.equal(diffBad.inversionDelta, 4);
  assert.equal(diffBad.regressedPoses.length, 1);
  assert.deepEqual(diffBad.regressionCaseChanges.broken, ['mouth-open']);
  assert.deepEqual(diffBad.errorDelta, {runtimeExceptions: 0, consoleErrors: 1});
});

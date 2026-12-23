// MorphoGem 2.5D Multi-View Optical-Flow Head Morph Engine (pure ESM, zero DOM/PixiJS deps)
// Implements nine-grid head_morph.json shared-vertex pre-mapped UV warping for ghost-free 2.5D head turns,
// plus bakedLayers fade-out and bilinear optical-flow displacement sampling for overlayLayers.

import { applyAffine, buildGrid, clamp } from './rig-evaluator.mjs';

export const HEAD_VIEW_NAMES = Object.freeze(['left', 'right', 'up', 'down']);
export const HEAD_MORPH_PADDING = 56;

function smoothstep(from, to, value) {
  const t = clamp((value - from) / (to - from), 0, 1);
  return t * t * (3 - 2 * t);
}

/**
 * Validate a parsed head_morph.json descriptor.
 */
export function validateHeadMorphData(data) {
  if (!data || typeof data !== 'object') {
    throw new Error('Invalid head_morph.json: expected object');
  }
  if (!data.bbox || !Array.isArray(data.meshGrid) || data.meshGrid.length !== 2) {
    throw new Error('Invalid head_morph.json: missing bbox or meshGrid');
  }
  const [cols, rows] = data.meshGrid;
  const { x, y, width, height } = data.bbox;
  if (![x, y, width, height].every(Number.isFinite) || width <= 0 || height <= 0 ||
      ![cols, rows].every(n => Number.isSafeInteger(n) && n > 0)) {
    throw new Error('Invalid head_morph.json: invalid bbox or meshGrid');
  }
  const expectedLen = (cols + 1) * (rows + 1) * 2;
  if (!data.views || typeof data.views !== 'object') {
    throw new Error('Invalid head_morph.json: missing views');
  }
  let validViewCount = 0;
  for (const name of HEAD_VIEW_NAMES) {
    const view = data.views[name];
    if (!view) continue;
    if (!Array.isArray(view.fwdFlow) || view.fwdFlow.length !== expectedLen) {
      throw new Error(`Invalid head_morph.json: view "${name}" fwdFlow does not match ${cols}x${rows} grid`);
    }
    if (view.revFlow && (!Array.isArray(view.revFlow) || view.revFlow.length !== expectedLen)) {
      throw new Error(`Invalid head_morph.json: view "${name}" revFlow does not match ${cols}x${rows} grid`);
    }
    if (!view.fwdFlow.every(Number.isFinite) || (view.revFlow && !view.revFlow.every(Number.isFinite))) {
      throw new Error('Invalid head_morph.json: non-finite flow');
    }
    validViewCount++;
  }
  if (validViewCount === 0) {
    throw new Error('Invalid head_morph.json: requires at least one cardinal view (left/right/up/down)');
  }
  return true;
}

/**
 * Pure-math state holder for multi-view optical-flow head morphing.
 * Drives the WebGL2 renderer without requiring PixiJS or DOM inside this module.
 */
export class MultiViewHeadMorph {
  constructor(data) {
    validateHeadMorphData(data);
    this.data = data;
    this.boneId = data.boneId || 'head';
    this.bbox = { ...data.bbox };
    this.meshGrid = [data.meshGrid[0], data.meshGrid[1]];
    this.bakedLayers = Array.isArray(data.bakedLayers) ? new Set(data.bakedLayers) : null;
    this.overlayLayers = Array.isArray(data.overlayLayers) ? new Set(data.overlayLayers) : null;

    const [cols, rows] = this.meshGrid;
    const grid = buildGrid(this.bbox, cols, rows);
    this.rest = grid.rest;
    this.indices = grid.indices;
    this.sharedPositions = grid.rest.slice();

    // Pre-mapped UVs for each view so every active view shares identical deformed vertex positions:
    // P_morph = rest + wH * fwdH + wV * fwdV, and target view samples at (rest + fwdTarget) / bbox.
    this.viewUvs = {
      front: grid.uvs.slice(),
    };
    const { x, y, width, height } = this.bbox;
    const invW = width > 0 ? 1 / width : 0;
    const invH = height > 0 ? 1 / height : 0;
    this.zeroFlow = new Float32Array(grid.rest.length);
    for (const name of HEAD_VIEW_NAMES) {
      const fwd = data.views[name]?.fwdFlow;
      if (!fwd) {
        this.viewUvs[name] = grid.uvs.slice();
        continue;
      }
      const uvs = new Float32Array(grid.uvs.length);
      for (let i = 0; i < grid.rest.length; i += 2) {
        uvs[i] = clamp((grid.rest[i] + fwd[i] - x) * invW, 0, 1);
        uvs[i + 1] = clamp((grid.rest[i + 1] + fwd[i + 1] - y) * invH, 0, 1);
      }
      this.viewUvs[name] = uvs;
    }

    this.alpha = 0;
    this.wFront = 1;
    this.wH = 0;
    this.wV = 0;
    this.horizontal = 'right';
    this.vertical = 'up';
    this.compositeKey = '';
    this.dirtyComposite = true;
    this.quadPositions = new Float32Array(8);
  }

  get padding() {
    return HEAD_MORPH_PADDING;
  }

  get fboWidth() {
    return Math.max(2, Math.round(this.bbox.width + HEAD_MORPH_PADDING * 2));
  }

  get fboHeight() {
    return Math.max(2, Math.round(this.bbox.height + HEAD_MORPH_PADDING * 2));
  }

  isBakedLayer(layerId) {
    return this.bakedLayers ? this.bakedLayers.has(layerId) : false;
  }

  isOverlayLayer(layerId) {
    return this.overlayLayers ? this.overlayLayers.has(layerId) : false;
  }

  getMorphAlpha() {
    return this.alpha;
  }

  invalidateComposite() {
    this.dirtyComposite = true;
  }

  /**
   * Update blend weights, shared vertex positions, and world-space output quad.
   * `angleX`, `angleY` are in -30..30 degrees.
   * Returns `{ visible, needsComposite, passes }` where `passes` is the sequential Porter-Duff draw list.
   */
  update(angleX, angleY, headBoneWorld, enabled = true) {
    const tx = clamp(angleX / 30, -1, 1);
    const ty = clamp(angleY / 30, -1, 1);
    // Smooth handoff right off dead-center (0.25..1.8 deg)
    this.alpha = enabled ? smoothstep(0.008, 0.06, clamp(Math.hypot(tx, ty), 0, 1)) : 0;

    if (this.alpha <= 0.001) {
      return { visible: false, needsComposite: false, passes: [] };
    }

    const ax = Math.abs(tx);
    const ay = Math.abs(ty);
    let wH = clamp(ax / Math.max(1, ax + ay * 0.7), 0, 1);
    let wV = clamp(ay / Math.max(1, ay + ax * 0.7), 0, 1);
    const sum = wH + wV;
    if (sum > 1) {
      wH /= sum;
      wV /= sum;
    }

    this.wH = wH;
    this.wV = wV;
    this.wFront = Math.max(0, 1 - wH - wV);
    this.horizontal = tx < 0 ? 'left' : 'right';
    this.vertical = ty > 0 ? 'up' : 'down';

    const key = `${tx.toFixed(4)},${ty.toFixed(4)}`;
    const needsComposite = key !== this.compositeKey || this.dirtyComposite;
    const passes = [];

    if (needsComposite) {
      this.compositeKey = key;
      this.dirtyComposite = false;
      const hFlow = this.data.views[this.horizontal]?.fwdFlow || this.zeroFlow;
      const vFlow = this.data.views[this.vertical]?.fwdFlow || this.zeroFlow;
      const rest = this.rest;
      const pos = this.sharedPositions;
      for (let i = 0; i < rest.length; i++) {
        pos[i] = rest[i] + wH * hFlow[i] + wV * vFlow[i];
      }
    }

    // Sequential Porter-Duff normalized alpha weights keep composite 100% opaque with zero ghosting
    let accWeight = 0;
    const pushPass = (viewName, weight) => {
      if (weight <= 0.001) return;
      accWeight += weight;
      passes.push({
        viewName,
        weight,
        passAlpha: accWeight > 0 ? clamp(weight / accWeight, 0, 1) : 1,
      });
    };
    pushPass('front', this.wFront);
    pushPass(this.horizontal, this.wH);
    pushPass(this.vertical, this.wV);

    // Update bone-transformed world quad corners
    const { x, y, width, height } = this.bbox;
    const pad = HEAD_MORPH_PADDING;
    const corners = [
      [x - pad, y - pad],
      [x + width + pad, y - pad],
      [x - pad, y + height + pad],
      [x + width + pad, y + height + pad],
    ];
    for (let i = 0; i < 4; i++) {
      const p = applyAffine(headBoneWorld, { x: corners[i][0], y: corners[i][1] });
      this.quadPositions[i * 2] = p.x;
      this.quadPositions[i * 2 + 1] = p.y;
    }

    return {
      visible: true,
      needsComposite,
      passes,
      alpha: this.alpha,
    };
  }

  /**
   * Bilinear sample of optical-flow displacement at a rest-pose canvas coordinate.
   * Keeps overlayLayers (eyes/mouth/brows/accessories) locked onto the morphed head surface.
   * Inside `bbox` the displacement is 100% exact; outside `bbox` it smoothly tapers to zero over
   * `HEAD_MORPH_PADDING` px (smoothstep) so vertices far outside the head are never clamped/pulled.
   */
  sampleFlowDisplacement(canvasX, canvasY) {
    if (this.alpha <= 0.001) return { dx: 0, dy: 0 };
    const { x, y, width, height } = this.bbox;
    const dxOut = Math.max(x - canvasX, 0, canvasX - (x + width));
    const dyOut = Math.max(y - canvasY, 0, canvasY - (y + height));
    let falloff = 1;
    if (dxOut > 0 || dyOut > 0) {
      const outDist = Math.hypot(dxOut, dyOut);
      if (outDist >= HEAD_MORPH_PADDING) return { dx: 0, dy: 0 };
      falloff = 1 - smoothstep(0, HEAD_MORPH_PADDING, outDist);
      if (falloff <= 0) return { dx: 0, dy: 0 };
    }
    const [cols, rows] = this.meshGrid;
    const gx = clamp(((canvasX - x) / Math.max(1, width)) * cols, 0, cols);
    const gy = clamp(((canvasY - y) / Math.max(1, height)) * rows, 0, rows);
    const c = Math.min(cols - 1, Math.floor(gx));
    const r = Math.min(rows - 1, Math.floor(gy));
    const fx = gx - c;
    const fy = gy - r;
    const stride = (cols + 1) * 2;
    const i = (r * (cols + 1) + c) * 2;
    const below = i + stride;

    const sample = (flow, offset) =>
      (flow[i + offset] * (1 - fx) + flow[i + 2 + offset] * fx) * (1 - fy) +
      (flow[below + offset] * (1 - fx) + flow[below + 2 + offset] * fx) * fy;

    const hFlow = this.data.views[this.horizontal]?.fwdFlow || this.zeroFlow;
    const vFlow = this.data.views[this.vertical]?.fwdFlow || this.zeroFlow;
    return {
      dx: falloff * (this.wH * sample(hFlow, 0) + this.wV * sample(vFlow, 0)),
      dy: falloff * (this.wH * sample(hFlow, 1) + this.wV * sample(vFlow, 1)),
    };
  }
}

// MorphoGem 2.5D Live2D Rig Evaluator (Kinetic2D Rig Contract v1.0, pure ESM, zero DOM/WebGL deps)
// Supports parameter bindings -> channels -> hierarchical bones -> 2.5D ellipsoid mesh deformation & motion sampling.

const DEG = Math.PI / 180;
const DEPTH_RADIUS_RATIO = 0.90;
const DEPTH_ELEVATION_GAIN = 0.95;

const CORE_HEAD_INCLUDE = /(^|_)(face_base|head_base|face|head)($|_)/i;
const CORE_HEAD_EXCLUDE = /(hair|back|front|ahoge|ribbon|halo|wing|ear|blush|eye|brow|mouth|nose|shadow|glasses|hat|acc|neck)/i;
const CORE_TORSO_INCLUDE = /(^|_)(torso|body_base|chest|upper_body|body)($|_)/i;
const CORE_TORSO_EXCLUDE = /(hair|back|cape|cloak|tail|wing|skirt|leg|arm|hand|shadow|acc|neck)/i;
const APPENDAGE_EXCLUDE = /(hair_back|back_hair|ponytail|twintail|cape|cloak|tail|wing|ribbon|ahoge|scarf)/i;

/** 2D affine matrix: x' = a*x + c*y + tx, y' = b*x + d*y + ty */
export const IDENTITY = Object.freeze({ a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0 });

export function clamp(v, min, max) {
  return v < min ? min : v > max ? max : v;
}

export function ease(t, easing) {
  switch (easing) {
    case 'smooth':
      return t * t * (3 - 2 * t);
    case 'easeIn':
      return t * t;
    case 'easeOut':
      return 1 - (1 - t) * (1 - t);
    case 'easeInOut':
      return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    default:
      return t;
  }
}

export function evaluateBinding(binding, value) {
  const i0 = binding?.inputRange?.[0] ?? 0;
  const i1 = binding?.inputRange?.[1] ?? 1;
  const o0 = binding?.outputRange?.[0] ?? 0;
  const o1 = binding?.outputRange?.[1] ?? 0;
  const t = i1 === i0 ? (value >= i1 ? 1 : 0) : clamp((value - i0) / (i1 - i0), 0, 1);
  return o0 + (o1 - o0) * ease(t, binding?.easing);
}

export function defaultValues(rig) {
  const out = {};
  for (const p of rig?.parameters || []) {
    out[p.id] = Number.isFinite(p.default) ? p.default : 0;
  }
  return out;
}

/**
 * Evaluate a list of ParameterBindings into normalized deform channels.
 * Unit semantics follow Kinetic2D Rig Contract v1.0:
 *  - tx, ty: canonical canvas pixels (additive)
 *  - rotation: explicit `unit: "deg"|"rad"` wins; otherwise radians if |outputRange| <= 1.6, else degrees
 *  - scaleX, scaleY: factor; if neutral binding ~= 0, treated as additive delta (1 + v)
 *  - skewX, skewY: degrees if |outputRange| > 1, otherwise shear factor
 *  - opacity: multiplicative factor in [0, 1] (null if unbound)
 *  - perspectiveX, perspectiveY: normalized turn (1.0 = 30 deg); > 1.5 read as degrees
 *  - breatheExpand: normalized inhale [0..1]
 *  - swayBottom, arcBend: pixels; ranges within +-1.5 are fractions of regionHeight
 *  - squashY: neutral >= 0.5 => height multiplier; neutral < 0.5 => compression amount (1 - v)
 */
export function evaluateChannels(bindings, values, defaults, regionHeight = 0) {
  const c = {
    tx: 0,
    ty: 0,
    rotation: 0,
    scaleX: 1,
    scaleY: 1,
    skewX: 0,
    skewY: 0,
    opacity: null,
    yaw: null,
    pitch: null,
    breathe: null,
    sway: 0,
    squash: 1,
    arc: 0,
    punch: 0,
  };

  if (!Array.isArray(bindings) || !bindings.length) return c;

  for (const b of bindings) {
    if (!b || !b.param || !b.property) continue;
    const neutralInput = defaults[b.param] ?? 0;
    const rawVal = values[b.param] ?? neutralInput;
    const v = evaluateBinding(b, rawVal);
    const o0 = b.outputRange?.[0] ?? 0;
    const o1 = b.outputRange?.[1] ?? 0;
    const magnitude = Math.max(Math.abs(o0), Math.abs(o1));

    switch (b.property) {
      case 'tx':
        c.tx += v;
        break;
      case 'ty':
        c.ty += v;
        break;
      case 'rotation': {
        const unit = typeof b.unit === 'string' ? b.unit.trim().toLowerCase() : '';
        if (unit === 'deg' || unit === 'degree' || unit === 'degrees') {
          c.rotation += v * DEG;
        } else if (unit === 'rad' || unit === 'radian' || unit === 'radians') {
          c.rotation += v;
        } else {
          c.rotation += magnitude <= 1.6 ? v : v * DEG;
        }
        break;
      }
      case 'scaleX':
      case 'scaleY': {
        const neutralOut = evaluateBinding(b, neutralInput);
        const factor = Math.abs(neutralOut) < 0.25 ? 1 + v : v;
        if (b.property === 'scaleX') c.scaleX *= factor;
        else c.scaleY *= factor;
        break;
      }
      case 'skewX':
        c.skewX += magnitude > 1 ? Math.tan(v * DEG) : v;
        break;
      case 'skewY':
        c.skewY += magnitude > 1 ? Math.tan(v * DEG) : v;
        break;
      case 'opacity':
        c.opacity = (c.opacity ?? 1) * clamp(v, 0, 1);
        break;
      case 'perspectiveX':
        c.yaw = (c.yaw ?? 0) + (magnitude > 1.5 ? v : v * 30) * DEG;
        break;
      case 'perspectiveY':
        c.pitch = (c.pitch ?? 0) + (magnitude > 1.5 ? v : v * 30) * DEG;
        break;
      case 'breatheExpand':
        c.breathe = (c.breathe ?? 0) + v;
        break;
      case 'swayBottom':
        c.sway += magnitude <= 1.5 ? v * regionHeight : v;
        break;
      case 'squashY': {
        const isMultiplier = evaluateBinding(b, neutralInput) >= 0.5;
        c.squash *= Math.max(0.02, isMultiplier ? v : 1 - v);
        break;
      }
      case 'arcBend':
        c.arc += magnitude <= 1.5 ? v * regionHeight : v;
        break;
      case 'punchThrust':
        c.punch += v;
        break;
    }
  }
  return c;
}

export function multiply(p, q) {
  return {
    a: p.a * q.a + p.c * q.b,
    b: p.b * q.a + p.d * q.b,
    c: p.a * q.c + p.c * q.d,
    d: p.b * q.c + p.d * q.d,
    tx: p.a * q.tx + p.c * q.ty + p.tx,
    ty: p.b * q.tx + p.d * q.ty + p.ty,
  };
}

export function applyAffine(m, p) {
  return {
    x: m.a * p.x + m.c * p.y + m.tx,
    y: m.b * p.x + m.d * p.y + m.ty,
  };
}

/** Scale, then skew, then rotate about pivot, then translate. */
export function pivotTransform(pivot, c) {
  const px = pivot?.x ?? 0;
  const py = pivot?.y ?? 0;
  const cos = Math.cos(c.rotation);
  const sin = Math.sin(c.rotation);
  const ka = c.scaleX;
  const kb = c.skewY * c.scaleX;
  const kc = c.skewX * c.scaleY;
  const kd = c.scaleY;
  const a = cos * ka - sin * kb;
  const b = sin * ka + cos * kb;
  const cc = cos * kc - sin * kd;
  const d = sin * kc + cos * kd;
  return {
    a,
    b,
    c: cc,
    d,
    tx: px + c.tx - (a * px + cc * py),
    ty: py + c.ty - (b * px + d * py),
  };
}

/**
 * Resolve world affine transforms and channel states for every bone.
 * Parents are resolved recursively on demand; cycles are safely broken.
 */
export function evaluateBones(bones, values, defaults) {
  const list = Array.isArray(bones) ? bones : [];
  const byId = new Map(list.map(b => [b.id, b]));
  const out = new Map();
  const visiting = new Set();

  const resolve = bone => {
    const cached = out.get(bone.id);
    if (cached) return cached;
    visiting.add(bone.id);
    const channels = evaluateChannels(bone.bindings || [], values, defaults, 0);
    const local = pivotTransform(bone.pivot || { x: 0, y: 0 }, channels);
    const parent = bone.parentId ? byId.get(bone.parentId) : undefined;
    const world = parent && !visiting.has(parent.id)
      ? multiply(resolve(parent).world, local)
      : local;
    // Optional parent perspective inheritance for child bones (e.g. arm/sleeve/neck under torso,
    // or hat/headwear/ear child bone under head). Only fills channels the bone itself did not drive.
    let perspectiveSource = null;
    if (bone.inheritPerspective === true && (channels.yaw === null || channels.pitch === null)) {
      const seen = new Set([bone.id]);
      let cursor = parent;
      while (cursor && cursor.id && !seen.has(cursor.id)) {
        seen.add(cursor.id);
        const cached = out.get(cursor.id);
        const ancChannels = cached?.channels || evaluateChannels(cursor.bindings || [], values, defaults, 0);
        if (channels.yaw === null && ancChannels.yaw !== null) {
          channels.yaw = ancChannels.yaw;
          perspectiveSource ??= cursor.id;
        }
        if (channels.pitch === null && ancChannels.pitch !== null) {
          channels.pitch = ancChannels.pitch;
          perspectiveSource ??= cursor.id;
        }
        if (channels.yaw !== null && channels.pitch !== null) break;
        cursor = cursor.parentId ? byId.get(cursor.parentId) : undefined;
      }
    }
    visiting.delete(bone.id);
    const state = { world, channels, perspectiveSource };
    out.set(bone.id, state);
    return state;
  };

  for (const bone of list) resolve(bone);
  return out;
}

function unionLayerBboxes(list) {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const layer of list) {
    const b = layer?.bbox;
    if (!b) continue;
    if (b.x < x0) x0 = b.x;
    if (b.y < y0) y0 = b.y;
    if (b.x + b.width > x1) x1 = b.x + b.width;
    if (b.y + b.height > y1) y1 = b.y + b.height;
  }
  if (!Number.isFinite(x0)) return null;
  return { x: x0, y: y0, width: Math.max(1, x1 - x0), height: Math.max(1, y1 - y0) };
}

/**
 * Compute 3D ellipsoid anchor region for each bone.
 * Uses explicit `bone.region` if provided, otherwise locks head/torso bones to their core
 * anatomical base mesh (`face_base` / `torso`) so wind-blown `hair_back` or capes never drag
 * the 3D skull center off-axis and flatten facial curvature.
 */
export function boneRegions(layers, bones = []) {
  const out = new Map();
  const byBone = new Map();
  for (const layer of layers || []) {
    if (!layer?.bbox || !layer.boneId) continue;
    let list = byBone.get(layer.boneId);
    if (!list) {
      list = [];
      byBone.set(layer.boneId, list);
    }
    list.push(layer);
  }

  const boneList = Array.isArray(bones) ? bones : [];
  const boneById = new Map();
  for (const bone of boneList) {
    if (bone?.id) boneById.set(bone.id, bone);
  }

  const explicitRegions = new Map();
  for (const bone of boneList) {
    if (bone?.id && bone?.region && Number.isFinite(bone.region.width) && Number.isFinite(bone.region.height)) {
      explicitRegions.set(bone.id, { ...bone.region });
    }
  }

  const ownRegion = boneId => {
    const list = byBone.get(boneId);
    if (!list || !list.length) return null;
    let picked = null;
    if (/head/i.test(boneId)) {
      const anchors = list.filter(l => CORE_HEAD_INCLUDE.test(l.id || '') && !CORE_HEAD_EXCLUDE.test(l.id || ''));
      if (anchors.length) picked = unionLayerBboxes(anchors);
    } else if (/torso|body|chest/i.test(boneId)) {
      const anchors = list.filter(l => CORE_TORSO_INCLUDE.test(l.id || '') && !CORE_TORSO_EXCLUDE.test(l.id || ''));
      if (anchors.length) picked = unionLayerBboxes(anchors);
    }

    if (!picked) {
      const coreOnly = list.filter(l => !APPENDAGE_EXCLUDE.test(l.id || ''));
      picked = unionLayerBboxes(coreOnly.length ? coreOnly : list);
    }
    return picked;
  };

  const resolveRegion = (boneId, path) => {
    if (!boneId) return { region: null, cyclic: false };
    if (out.has(boneId)) return { region: out.get(boneId), cyclic: false };
    if (path.has(boneId)) return { region: null, cyclic: true };
    if (explicitRegions.has(boneId)) {
      const reg = explicitRegions.get(boneId);
      out.set(boneId, reg);
      return { region: reg, cyclic: false };
    }
    let cyclic = false;
    const bone = boneById.get(boneId);
    if (bone && bone.inheritPerspective === true && bone.parentId) {
      path.add(boneId);
      const parentRes = resolveRegion(bone.parentId, path);
      path.delete(boneId);
      cyclic = parentRes.cyclic;
      if (parentRes.region && !cyclic) {
        out.set(boneId, parentRes.region);
        return { region: parentRes.region, cyclic: false };
      }
    }
    // Safe fallback: own layer bbox (never a broken/cycled parent chain).
    const picked = ownRegion(boneId);
    if (picked) out.set(boneId, picked);
    return { region: picked, cyclic };
  };

  const allBoneIds = new Set([...byBone.keys(), ...boneById.keys(), ...explicitRegions.keys()]);
  for (const boneId of allBoneIds) {
    resolveRegion(boneId, new Set());
  }
  return out;
}

/**
 * Build a subdivided triangle mesh grid covering `bbox`.
 */
export function buildGrid(bbox, cols = 8, rows = 8) {
  const cCount = Math.max(1, Math.round(cols || 1));
  const rCount = Math.max(1, Math.round(rows || 1));
  const count = (cCount + 1) * (rCount + 1);
  if (!Number.isSafeInteger(count) || count > 1024 * 1024) {
    throw new RangeError('Invalid or oversized meshGrid');
  }
  const rest = new Float32Array(count * 2);
  const uvs = new Float32Array(count * 2);
  const indices = new Uint32Array(cCount * rCount * 6);

  let i = 0;
  for (let r = 0; r <= rCount; r++) {
    const v = r / rCount;
    const py = bbox.y + v * bbox.height;
    for (let c = 0; c <= cCount; c++) {
      const u = c / cCount;
      uvs[i] = u;
      uvs[i + 1] = v;
      rest[i] = bbox.x + u * bbox.width;
      rest[i + 1] = py;
      i += 2;
    }
  }

  let k = 0;
  for (let r = 0; r < rCount; r++) {
    for (let c = 0; c < cCount; c++) {
      const a = r * (cCount + 1) + c;
      const b = a + 1;
      const d = a + cCount + 1;
      const e = d + 1;
      indices[k++] = a;
      indices[k++] = b;
      indices[k++] = d;
      indices[k++] = b;
      indices[k++] = e;
      indices[k++] = d;
    }
  }

  return { rest, uvs, indices, cols: cCount, rows: rCount };
}

/**
 * Write deformed canonical canvas-space positions for one layer into `out`.
 * input: { layer, depth, channels, bone, region, warp }
 */
export function deformLayer(input, rest, out) {
  const { layer, channels: ch, bone, region, depth = 0, warp } = input;
  const { x: bx, y: by, width: bw, height: bh } = layer.bbox;
  const bc = bone?.channels;

  const squash = ch.squash * (bc?.squash ?? 1);
  const sway = ch.sway + (bc?.sway ?? 0);
  const arc = ch.arc + (bc?.arc ?? 0);
  const punch = ch.punch + (bc?.punch ?? 0);
  // Layer's own perspective/breathe binding overrides bone's to avoid doubling.
  const yaw = ch.yaw ?? bc?.yaw ?? 0;
  const pitch = ch.pitch ?? bc?.pitch ?? 0;
  const breathe = ch.breathe ?? bc?.breathe ?? 0;

  const local = pivotTransform(layer.pivot || { x: bx + bw / 2, y: by + bh / 2 }, ch);
  const world = bone?.world ?? IDENTITY;

  const midY = by + bh / 2;
  const reg = region || layer.bbox;
  const rcx = reg.x + reg.width / 2;
  const rcy = reg.y + reg.height * 0.53;
  const radX = Math.max(1, reg.width * 0.54);
  const radY = Math.max(1, reg.height * 0.52);
  const radZ = Math.max(1, radX * DEPTH_RADIUS_RATIO);
  const focal = Math.max(420, radX * 6.8);
  const isHeadBone = /head/i.test(layer.boneId || '') || /head/i.test(bone?.perspectiveSource || '');
  // Front layers curve on the forward skull dome (+zSurface); negative-depth layers (ears/hair_back)
  // keep their upper crown anchored near the skull while lower hanging hair transitions to the
  // rear hemisphere for natural counter-parallax without detaching a "double-crown bun" on top.
  const isDeepRear = depth < -0.15;
  const isFrontHair = isHeadBone && depth > 0.1 && /hair_front|bangs/i.test(layer.id || '');
  const isHeadwear = isHeadBone && !isFrontHair && depth > 0.1 &&
    /(?:^|_)(?:hat|cap|beret|hood|headwear|crown|tiara|headband|hairpin|hair_clip|ribbon_head|head_acc)(?:$|_)/i.test(layer.id || '');
  const baseHemisphere = depth < -0.08 ? clamp(1 + (depth + 0.08) * 2.2, -0.25, 1.0) : 1.0;
  const useNoseBridge = isHeadBone && depth >= -0.02 && depth <= 0.28;

  const sinYaw = Math.sin(yaw);
  const cosYaw = Math.cos(yaw);
  const sinPitch = Math.sin(pitch);
  const cosPitch = Math.cos(pitch);

  const chestX = bx + bw / 2;
  const chestY = by + bh * 0.36;
  const punchStrength = Math.abs(punch);
  const punchDir = punch >= 0 ? 1 : -1;
  const fistX = bx + bw * (punchDir > 0 ? 0.78 : 0.20);
  const fistY = by + bh * (punchDir > 0 ? 0.15 : 0.20);
  const shX = layer.pivot?.x ?? bx + bw / 2;
  const shY = layer.pivot?.y ?? by + bh / 2;

  const invBw = bw > 0 ? 1 / bw : 0;
  const invBh = bh > 0 ? 1 / bh : 0;

  for (let i = 0; i < rest.length; i += 2) {
    let x = rest[i];
    let y = rest[i + 1];
    const u = bw > 0 ? (x - bx) * invBw : 0.5;
    const v = bh > 0 ? (y - by) * invBh : 0.5;

    if (squash !== 1) {
      y = midY + (y - midY) * squash;
    }
    if (arc !== 0) {
      const e = (u - 0.5) * 2;
      y -= arc * (e * e - 1 / 3);
    }
    if (sway !== 0) {
      const w = v * v;
      x += sway * w;
      y -= Math.abs(sway) * w * 0.12;
    }
    if (breathe !== 0) {
      const nx = (x - chestX) / Math.max(1, bw * 0.55);
      const ny = (y - chestY) / Math.max(1, bh * 0.55);
      const w = Math.max(0, 1 - nx * nx) * Math.max(0, 1 - ny * ny);
      x += (x - chestX) * breathe * w * 1.4;
      y += (y - chestY) * breathe * w * 0.6;
      y -= breathe * bh * 0.07 * w;
    }
    if (punchStrength > 0.001) {
      const dSh = Math.hypot((x - shX) / Math.max(1, bw * 0.52), (y - shY) / Math.max(1, bh * 0.45));
      const dFist = Math.hypot((x - fistX) / Math.max(1, bw * 0.78), (y - fistY) / Math.max(1, bh * 0.78));
      const tPin = clamp((dSh - 0.22) / 0.55, 0, 1);
      const pinMask = tPin * tPin * (3 - 2 * tPin);
      const tReach = clamp((1.35 - dFist) / 1.15, 0, 1);
      const reachMask = tReach * tReach * (3 - 2 * tReach);
      const wPunch = pinMask * reachMask * punchStrength;

      const zoomGain = 0.42 * wPunch;
      x += (x - fistX) * zoomGain;
      y += (y - fistY) * zoomGain;
      x += punchDir * 44 * wPunch;
      y -= 26 * wPunch;

      const elbowPull = pinMask * (1 - reachMask * 0.5) * punchStrength;
      x += punchDir * 10 * elbowPull;
      y -= 10 * elbowPull;
    }

    // Layer-local transform in bone-rest space before curved 3D projection
    const lx0 = local.a * x + local.c * y + local.tx;
    const ly0 = local.b * x + local.d * y + local.ty;

    let sx = lx0;
    let sy = ly0;
    if (yaw !== 0 || pitch !== 0) {
      const px = lx0 - rcx;
      const py = ly0 - rcy;
      const nx = clamp(px / radX, -1.0, 1.0);
      const ny = clamp(py / radY, -1.0, 1.0);
      const r2 = Math.min(0.96, 0.78 * nx * nx + 0.52 * ny * ny);
      let zSurface = Math.sqrt(Math.max(0.04, 1 - r2));
      if (useNoseBridge) {
        const nyNose = ny - 0.08;
        zSurface += 0.22 * Math.exp(-(nx * nx) / 0.065 - (nyNose * nyNose) / 0.11);
      }
      // Crown-pinning for deep rear hair layers: v=0 (top of head) stays locked to skull crown,
      // while lower flowing hair (v >= 0.35) counter-parallaxes gracefully behind the neck/shoulders.
      let effDepth = depth;
      let effHemi = baseHemisphere;
      if (isDeepRear && isHeadBone) {
        const tDrop = clamp((v - 0.06) / 0.38, 0, 1);
        const dropWeight = tDrop * tDrop * (3 - 2 * tDrop);
        effDepth = depth * (0.14 + 0.86 * dropWeight);
        effHemi = 0.65 * (1 - dropWeight) + baseHemisphere * dropWeight;
      } else if (isFrontHair) {
        // Anti-wig vertical grading: crown/roots (v near 0) hug the skull dome at 0.55x depth,
        // while hanging fringe/tips (v >= 0.45) smoothly reach full 1.0x floating parallax.
        const tFringe = clamp(v / 0.45, 0, 1);
        const fringeWeight = tFringe * tFringe * (3 - 2 * tFringe);
        effDepth = depth * (0.55 + 0.45 * fringeWeight);
      } else if (isHeadwear) {
        // Anti-floating headwear grading: lower brim/contact rim (v -> 1) hugs the skull dome at
        // 0.52x depth so hats/berets/crowns bend with the forehead instead of hovering on yaw/pitch,
        // while upper dome/decor (v -> 0) keeps gentle 0.72x silhouette volume.
        const tBrim = clamp((v - 0.35) / 0.65, 0, 1);
        const brimWeight = tBrim * tBrim * (3 - 2 * tBrim);
        effDepth = depth * (0.72 - 0.20 * brimWeight);
      }
      const pz = radZ * (zSurface * effHemi + effDepth * DEPTH_ELEVATION_GAIN);

      // Pitch around horizontal X axis
      const y1 = py * cosPitch - pz * sinPitch;
      const z1 = py * sinPitch + pz * cosPitch;
      // Yaw around vertical Y axis
      const x2 = px * cosYaw + z1 * sinYaw;
      const z2 = -px * sinYaw + z1 * cosYaw;

      const pScale = clamp(focal / Math.max(focal * 0.45, focal - (z2 - pz)), 0.78, 1.24);
      sx = rcx + x2 * pScale;
      sy = rcy + y1 * pScale;
    }

    if (warp && warp.blend > 0.0001) {
      const d = warp.sample(lx0, ly0);
      sx += (lx0 + d.dx - sx) * warp.blend;
      sy += (ly0 + d.dy - sy) * warp.blend;
    }

    out[i] = world.a * sx + world.c * sy + world.tx;
    out[i + 1] = world.b * sx + world.d * sy + world.ty;
  }
}

/**
 * Sample a motion clip at `time` (seconds).
 * Each parameter forms an independent track across keyframes mentioning it.
 */
export function sampleMotion(clip, time) {
  const out = {};
  if (!clip || !Array.isArray(clip.keyframes) || !clip.keyframes.length) return out;
  const prev = {};
  const done = new Set();
  const frames = [...clip.keyframes].sort((a, b) => a.time - b.time);

  for (const frame of frames) {
    if (!frame?.params) continue;
    for (const [id, value] of Object.entries(frame.params)) {
      if (done.has(id)) continue;
      if (frame.time <= time) {
        prev[id] = { time: frame.time, value };
        out[id] = value;
        continue;
      }
      const from = prev[id];
      if (!from) {
        out[id] = value;
      } else {
        const span = Math.max(1e-6, frame.time - from.time);
        const t = clamp((time - from.time) / span, 0, 1);
        out[id] = from.value + (value - from.value) * ease(t, frame.easing);
      }
      done.add(id);
    }
  }
  return out;
}

/**
 * Lightweight deterministic Cubism / Kinetic2D rig audit (0..100).
 * Used as fallback when a loaded bundle has no pre-computed manifest audit.
 */
export function auditRigDocument(rig) {
  const checks = [];
  const layers = Array.isArray(rig?.layers) ? rig.layers : [];
  const bones = Array.isArray(rig?.bones) ? rig.bones : [];
  const params = Array.isArray(rig?.parameters) ? rig.parameters : [];
  const boneIds = new Set(bones.map(b => b.id));
  const layerIds = new Set(layers.map(l => l.id));

  const validCanvas = (rig?.canvas?.width || 0) >= 256 && (rig?.canvas?.height || 0) >= 256;
  checks.push({ id: 'canvas', label: 'Canvas Dimensions', passed: validCanvas, detail: `${rig?.canvas?.width || 0}×${rig?.canvas?.height || 0}` });

  const hasLayers = layers.length >= 4;
  checks.push({ id: 'layers', label: 'Layer Decomposition', passed: hasLayers, detail: `${layers.length} layers` });

  const boneRefsOk = layers.every(l => !l.boneId || boneIds.has(l.boneId));
  checks.push({ id: 'bones', label: 'Bone Hierarchy Integrity', passed: bones.length > 0 && boneRefsOk, detail: `${bones.length} bones` });

  const clipRefsOk = layers.every(l => !l.clipTo || layerIds.has(l.clipTo));
  checks.push({ id: 'clipping', label: 'Alpha Clipping Masks', passed: clipRefsOk, detail: clipRefsOk ? 'Valid' : 'Broken clipTo reference' });

  const paramSet = new Set(params.map(p => p.id));
  const coreParams = ['ParamAngleX', 'ParamAngleY', 'ParamEyeLOpen', 'ParamEyeROpen', 'ParamMouthOpenY'];
  const coreHit = coreParams.filter(id => paramSet.has(id)).length;
  checks.push({ id: 'params', label: 'Core Live2D Parameters', passed: coreHit >= 4, detail: `${coreHit}/${coreParams.length} standard params` });

  const hasPhysics = Array.isArray(rig?.physics) && rig.physics.length > 0;
  checks.push({ id: 'physics', label: 'Spring Physics Rules', passed: hasPhysics, detail: `${rig?.physics?.length || 0} rules` });

  const hasExpressions = Array.isArray(rig?.expressions) && rig.expressions.length > 0;
  checks.push({ id: 'expressions', label: 'Expression Presets', passed: hasExpressions, detail: `${rig?.expressions?.length || 0} presets` });

  const weights = [15, 20, 15, 10, 20, 10, 10];
  let score = 0;
  checks.forEach((chk, idx) => {
    if (chk.passed) score += weights[idx];
  });

  return {
    score,
    status: score >= 80 ? 'ready' : 'needs_attention',
    checks,
  };
}

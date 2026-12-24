// MorphoGem 2.5D / Live2D Real-Time Viewport Controller (Zero-build native ESM)
// Integrates WebGL2 2.5D mesh renderer, Kinetic2D Rig v1.0 evaluator, damped-spring physics,
// multi-view optical-flow head morphing, offline MediaPipe Face Landmarker, Web Audio formant lipsync,
// transparent Animated WebP / Sprite Sheet / WebM / PNG exporters, ZIP import, and built-in demo mascot.

import { unzipSync, zipSync } from './vendor/fflate.module.js';
import { LIVE2D_STUDIO_I18N, onLocaleChange, tr } from './i18n.mjs';
import { packProject, sha256 } from './mgem-project.mjs';
import { connectedLive2DRigNode, ensureNodeGraph, registerGraphDocument } from './node-graph.mjs';
import {
  auditRigDocument,
  clamp,
  defaultValues,
  sampleMotion,
} from './live2d/rig-evaluator.mjs';
import { PhysicsSolver } from './live2d/physics-solver.mjs';
import { HEAD_VIEW_NAMES, MultiViewHeadMorph } from './live2d/head-morph.mjs';
import { WebGL2Live2DRenderer } from './live2d/renderer-webgl2.mjs';
import { createLayerPixelEditorModal } from './live2d/pixel-editor.mjs';
import { FaceTracker } from './live2d/face-tracker.mjs';
import { AudioLipSync } from './live2d/audio-lipsync.mjs';
import {
  downloadBlob,
  encodeAnimatedWebp,
  exportSinglePngSnapshot,
  exportSpriteSheetZip,
  exportWebmVideo,
} from './live2d/animated-exporter.mjs';
import { buildDemoCharacterBundle } from './live2d/demo-character.mjs';
import { buildMascotEmbedHtml } from './live2d/mascot-embed-template.mjs';

const enc = new TextEncoder();
const dec = new TextDecoder();

function studioText(key) {
  const { zh, en } = LIVE2D_STUDIO_I18N[key];
  return tr(zh, en);
}

export async function requestPsd2LiveInstall(file = null) {
  if (file && (!/^[a-zA-Z0-9][a-zA-Z0-9._+-]*\.(?:zip|tar\.gz|tgz)$/i.test(file.name) ||
      file.name.includes('..') || /[\r\n]/.test(file.name) || file.name.length > 200)) {
    throw Error(tr('请使用官方归档的原始文件名。', 'Use the original official archive filename.'));
  }
  if (file && (!file.size || file.size > 512 * 1024 * 1024)) {
    throw Error(tr('归档不能为空或超过 512 MiB。', 'The archive must be nonempty and at most 512 MiB.'));
  }
  const endpoint = file ? 'install-local' : 'install';
  const resp = await fetch('/api/node-graph/live2d/psd2live/' + endpoint, file ? {
    method: 'POST',
    headers: {'Content-Type': 'application/octet-stream', 'X-Archive-Name': file.name},
    body: file,
  } : {method: 'POST'});
  const data = await resp.json().catch(() => null);
  if (!resp.ok || !data?.ok || data.sha256Verified !== true || !data.installed) {
    throw Error(data?.error || tr('安装或 SHA-256 校验失败', 'Installation or SHA-256 verification failed'));
  }
  return data;
}

function ensureStylesheetLoaded() {
  if (typeof document === 'undefined') return;
  const exists = [...document.querySelectorAll('link[rel="stylesheet"]')].some(el =>
    String(el.getAttribute('href') || '').includes('viewport-2d.css')
  );
  if (exists) return;
  const link = document.createElement('link');
  link.rel = 'stylesheet';
  link.href = new URL('./viewport-2d.css', import.meta.url).href;
  document.head.appendChild(link);
}

function guessMime(path) {
  const ext = String(path || '').split('.').pop()?.toLowerCase();
  if (ext === 'jpg' || ext === 'jpeg') return 'image/jpeg';
  if (ext === 'webp') return 'image/webp';
  return 'image/png';
}

function bytesToImage(bytes, mime = 'image/png') {
  return new Promise((resolve, reject) => {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const blob = new Blob([u8], { type: mime });
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Failed to decode image asset'));
    };
    img.src = url;
  });
}

function isSafeRelativeAssetPath(p) {
  if (typeof p !== 'string') return false;
  const raw = p.trim();
  if (!raw || raw.length > 512) return false;
  if (/[\u0000-\u001f\u007f]/.test(raw)) return false;
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(raw)) return false;
  if (raw.includes('\\')) return false;
  if (raw.startsWith('/')) return false;
  return !raw.split('/').some(seg => seg === '..');
}

function normalizeRelPath(p) {
  return String(p || '')
    .replace(/\\/g, '/')
    .replace(/^\.\/+/, '')
    .replace(/^\/+/, '');
}

function dirnameOf(p) {
  const norm = normalizeRelPath(p);
  const idx = norm.lastIndexOf('/');
  return idx >= 0 ? norm.slice(0, idx) : '';
}

function joinRelPath(dir, rel) {
  const cleanRel = normalizeRelPath(rel);
  if (!dir) return cleanRel;
  if (cleanRel.startsWith(dir + '/')) return cleanRel;
  return `${dir}/${cleanRel}`;
}

/**
 * Resolve a relative asset path inside either a Map<string, Uint8Array> or plain Record<string, Uint8Array>.
 */
function lookupFileBytes(fileStore, relPath, baseDir = '') {
  if (!fileStore || !relPath) return null;
  if (!isSafeRelativeAssetPath(relPath)) return null;
  if (baseDir && !isSafeRelativeAssetPath(baseDir)) return null;
  const isMap = fileStore instanceof Map;
  const get = k => (isMap ? fileStore.get(k) : fileStore[k]);
  const keys = () => (isMap ? [...fileStore.keys()] : Object.keys(fileStore));

  const clean = normalizeRelPath(relPath);
  const joined = baseDir ? joinRelPath(baseDir, clean) : clean;

  if (get(joined)) return { key: joined, bytes: get(joined) };
  if (get(clean)) return { key: clean, bytes: get(clean) };

  // Suffix match (handles nested ZIP root folder or project prefix)
  const suffix = '/' + clean;
  for (const k of keys()) {
    const nk = normalizeRelPath(k);
    if (nk === joined || nk === clean || nk.endsWith(suffix)) {
      return { key: k, bytes: get(k) };
    }
  }

  // Last-resort basename match inside same baseDir or whole store
  const baseName = clean.split('/').pop();
  if (baseName) {
    for (const k of keys()) {
      const nk = normalizeRelPath(k);
      if (baseDir && !nk.startsWith(baseDir + '/')) continue;
      if (nk.split('/').pop() === baseName) return { key: k, bytes: get(k) };
    }
    for (const k of keys()) {
      if (normalizeRelPath(k).split('/').pop() === baseName) return { key: k, bytes: get(k) };
    }
  }
  return null;
}

/**
 * Unpack a Kinetic2D / MorphoGem 2.5D ZIP package (Uint8Array / ArrayBuffer / File / Blob)
 * into a ready-to-render bundle.
 */
async function unpackKinetic2DZipBundle(input, label = 'Imported ZIP') {
  let u8;
  if (input instanceof Uint8Array) u8 = input;
  else if (input instanceof ArrayBuffer) u8 = new Uint8Array(input);
  else if (input && typeof input.arrayBuffer === 'function') u8 = new Uint8Array(await input.arrayBuffer());
  else throw new Error('Unsupported ZIP input type');

  const rawEntries = unzipSync(u8);
  const files = new Map();
  for (const [k, v] of Object.entries(rawEntries)) {
    if (!k.endsWith('/') && v && v.byteLength > 0) {
      files.set(normalizeRelPath(k), v);
    }
  }

  // Locate rig.json (prefer shallowest path)
  const rigCandidates = [...files.keys()]
    .filter(k => /(^|\/)rig\.json$/i.test(k))
    .sort((a, b) => a.length - b.length);
  if (!rigCandidates.length) {
    throw new Error(tr('ZIP 包中未找到 rig.json（需要标准 Kinetic2D / MorphoGem 2.5D 皮套包）', 'No rig.json found in ZIP package'));
  }

  const rigKey = rigCandidates[0];
  const baseDir = dirnameOf(rigKey);
  const rig = JSON.parse(dec.decode(files.get(rigKey)));

  // Optional manifest.json for audit score & subtitle
  let audit = null;
  const manifestHit = lookupFileBytes(files, 'manifest.json', baseDir);
  if (manifestHit) {
    try {
      const manifest = JSON.parse(dec.decode(manifestHit.bytes));
      if (manifest?.cubismAudit) audit = manifest.cubismAudit;
    } catch {
      // ignore malformed manifest
    }
  }

  return decodeRigFromFilesMap(rig, files, baseDir, { audit, sourceLabel: label });
}

/**
 * Decode all layer PNGs, optional head_morph.json + 5 head view textures, and optional lighting maps
 * from a files Map into a live bundle for WebGL2Live2DRenderer.
 */
async function decodeRigFromFilesMap(rig, files, baseDir = '', meta = {}) {
  const layerImages = new Map();
  const layerPathById = new Map();
  const layers = Array.isArray(rig?.layers) ? rig.layers : [];

  await Promise.all(
    layers.map(async layer => {
      const explicitPath = meta.layerPathById?.get?.(layer.id) || '';
      const hit = (explicitPath ? lookupFileBytes(files, explicitPath, baseDir) : null)
        || lookupFileBytes(files, layer.src, baseDir)
        || (layer.path ? lookupFileBytes(files, layer.path, baseDir) : null);
      if (!hit) return;
      try {
        const img = await bytesToImage(hit.bytes, guessMime(hit.key));
        layerImages.set(layer.id, img);
        layerPathById.set(layer.id, hit.key);
      } catch (err) {
        console.warn(`[viewport-2d] Failed to decode layer "${layer.id}" (${layer.src}):`, err);
      }
    })
  );

  // Optional Multi-View Head Morph (head_morph.json)
  let headMorph = null;
  let headMorphImages = null;
  let headMorphPath = '';
  const headMorphViewPathByKey = new Map();
  const hmRel = meta.headMorphPath || rig.multiViewHead || '';
  const hmHit = hmRel ? lookupFileBytes(files, hmRel, baseDir) : lookupFileBytes(files, 'head_morph.json', baseDir);
  if (hmHit) {
    try {
      const hmData = JSON.parse(dec.decode(hmHit.bytes));
      const hmDir = dirnameOf(hmHit.key) || baseDir;
      const hmInstance = new MultiViewHeadMorph(hmData);
      const viewImgs = {};
      const viewPathByKey = meta.viewPathByKey || {};
      const frontExplicit = viewPathByKey.front || '';
      const frontHit = (frontExplicit ? lookupFileBytes(files, frontExplicit, baseDir) : null)
        || lookupFileBytes(files, hmData.frontSrc, hmDir)
        || lookupFileBytes(files, hmData.frontSrc, baseDir);
      if (frontHit) {
        viewImgs.front = await bytesToImage(frontHit.bytes, guessMime(frontHit.key));
        headMorphViewPathByKey.set('front', frontHit.key);
      }
      let loadedExtraCount = 0;
      for (const vn of HEAD_VIEW_NAMES) {
        const src = hmData.views?.[vn]?.src;
        const explicit = viewPathByKey[vn] || '';
        const hit = (explicit ? lookupFileBytes(files, explicit, baseDir) : null)
          || (src ? (lookupFileBytes(files, src, hmDir) || lookupFileBytes(files, src, baseDir)) : null);
        if (hit) {
          viewImgs[vn] = await bytesToImage(hit.bytes, guessMime(hit.key));
          headMorphViewPathByKey.set(vn, hit.key);
          loadedExtraCount++;
        } else if (viewImgs.front) {
          viewImgs[vn] = viewImgs.front;
        }
      }
      if (viewImgs.front && loadedExtraCount > 0) {
        headMorph = hmInstance;
        headMorphImages = viewImgs;
        headMorphPath = hmHit.key;
      }
    } catch (err) {
      console.warn('[viewport-2d] Skipped invalid head_morph.json:', err);
    }
  }

  // Optional 2.5D normalMap + specularMask + depthMap + hairFlowMap (from rig.lighting or upstream live2d_layers.data.lighting)
  let normalMapImage = null;
  let specularMaskImage = null;
  let depthMapImage = null;
  let hairFlowMapImage = null;
  const normPath = meta.normalMapPath || rig?.lighting?.normalMap || '';
  const specPath = meta.specularMaskPath || rig?.lighting?.specularMask || '';
  const rawDepthPath = meta.depthMapPath || rig?.lighting?.depthMapBase || rig?.lighting?.depthMap || rig?.lighting?.depthMapDoc?.path || rig?.lighting?.depthBaseDoc?.path || '';
  const depthPath = typeof rawDepthPath === 'string' ? rawDepthPath : (rawDepthPath?.path || '');
  const rawHairFlowPath = meta.hairFlowMapPath || rig?.lighting?.hairFlowMap || rig?.lighting?.hairFlowDoc?.path || '';
  const hairFlowPath = typeof rawHairFlowPath === 'string' ? rawHairFlowPath : (rawHairFlowPath?.path || '');
  if (normPath) {
    if (!isSafeRelativeAssetPath(normPath)) {
      console.warn(`[viewport-2d] Ignored unsafe normalMap path: ${normPath}`);
    } else {
      const nHit = lookupFileBytes(files, normPath, baseDir);
      if (nHit) {
        try {
          normalMapImage = await bytesToImage(nHit.bytes, guessMime(nHit.key));
        } catch {
          // ignore
        }
      }
    }
  }
  if (specPath) {
    if (!isSafeRelativeAssetPath(specPath)) {
      console.warn(`[viewport-2d] Ignored unsafe specularMask path: ${specPath}`);
    } else {
      const sHit = lookupFileBytes(files, specPath, baseDir);
      if (sHit) {
        try {
          specularMaskImage = await bytesToImage(sHit.bytes, guessMime(sHit.key));
        } catch {
          // ignore
        }
      }
    }
  }
  if (depthPath && isSafeRelativeAssetPath(depthPath)) {
    const dHit = lookupFileBytes(files, depthPath, baseDir)
      || lookupFileBytes(files, 'lighting/depth_base.png', baseDir)
      || lookupFileBytes(files, 'depth_base.png', baseDir);
    if (dHit) {
      try {
        depthMapImage = await bytesToImage(dHit.bytes, guessMime(dHit.key));
      } catch {
        // ignore
      }
    }
  } else if (depthPath) {
    console.warn(`[viewport-2d] Ignored unsafe depthMap path: ${depthPath}`);
  }
  if (hairFlowPath && isSafeRelativeAssetPath(hairFlowPath)) {
    const hfHit = lookupFileBytes(files, hairFlowPath, baseDir)
      || lookupFileBytes(files, 'lighting/hair_flow.png', baseDir)
      || lookupFileBytes(files, 'hair_flow.png', baseDir);
    if (hfHit) {
      try {
        hairFlowMapImage = await bytesToImage(hfHit.bytes, guessMime(hfHit.key));
      } catch {
        // ignore
      }
    }
  } else if (hairFlowPath) {
    console.warn(`[viewport-2d] Ignored unsafe hairFlowMap path: ${hairFlowPath}`);
  }

  return {
    rig,
    layerImages,
    layerPathById,
    headMorph,
    headMorphImages,
    headMorphPath,
    headMorphViewPathByKey,
    normalMapImage,
    specularMaskImage,
    depthMapImage,
    hairFlowMapImage,
    audit: meta.audit || auditRigDocument(rig),
    isDemo: false,
    sourceLabel: meta.sourceLabel || rig.name || '2.5D Rig',
  };
}

/**
 * Inspect current .mgem project graph for a live2d_rig (or live2d_layers) node.
 */
function findProjectLive2DSource(project, files) {
  const nodes = project?.nodeGraph?.nodes || [];
  const edges = project?.nodeGraph?.edges || [];
  if (!nodes.length && !project?.live2d) return null;

  const nodeById = new Map(nodes.map(n => [n.id, n]));
  const collectUpstreamLayerHints = rigNode => {
    const layerPathById = new Map();
    const layerVersions = [];
    const viewPathByKey = {};
    const viewVersions = [];
    let normalMapPath = '';
    let specularMaskPath = '';
    let depthMapPath = '';
    let hairFlowMapPath = '';
    let headMorphFallbackPath = '';
    const inEdges = edges.filter(e => (e.toNode || e.to) === rigNode.id);
    const upstreamNodes = inEdges
      .map(e => nodeById.get(e.fromNode || e.from))
      .filter(n => n && n.type === 'live2d_layers');
    const sources = upstreamNodes.length
      ? upstreamNodes
      : nodes.filter(n => n.type === 'live2d_layers');
    for (const ln of sources) {
      const ld = ln.data || {};
      const list = Array.isArray(ld.layers) ? ld.layers :
        Object.entries(ld.layers || {}).map(([id, item]) => ({ id, ...item }));
      for (const item of list) {
        const resolved = item?.doc?.path || item?.path || item?.src || '';
        if (item?.id && resolved) {
          layerPathById.set(item.id, resolved);
          layerVersions.push([item.id, resolved, item.doc?.sha256 || item.sha256 || '']);
        }
      }
      if (!headMorphFallbackPath && ld.multiView?.headMorphDoc?.path) {
        headMorphFallbackPath = ld.multiView.headMorphDoc.path;
      }
      if (ld.multiView?.viewDocs && typeof ld.multiView.viewDocs === 'object') {
        for (const [vk, vDoc] of Object.entries(ld.multiView.viewDocs)) {
          const vp = typeof vDoc === 'string' ? vDoc : (vDoc?.path || '');
          if (vp && !viewPathByKey[vk]) {
            viewPathByKey[vk] = vp;
            viewVersions.push([vk, vp, typeof vDoc === 'object' ? (vDoc?.sha256 || '') : '']);
          }
        }
      }
      const normRef = ld.lighting?.normalDoc || ld.lighting?.normalMap;
      if (!normalMapPath && normRef) {
        normalMapPath = typeof normRef === 'string' ? normRef : (normRef.path || '');
      }
      const specRef = ld.lighting?.specularDoc || ld.lighting?.specularMask;
      if (!specularMaskPath && specRef) {
        specularMaskPath = typeof specRef === 'string' ? specRef : (specRef.path || '');
      }
      const depthRef = ld.lighting?.depthMapBase || ld.lighting?.depthMap || ld.lighting?.depthMapDoc || ld.lighting?.depthBaseDoc;
      if (!depthMapPath && depthRef) {
        depthMapPath = typeof depthRef === 'string' ? depthRef : (depthRef.path || '');
      }
      const hfRef = ld.lighting?.hairFlowMap || ld.lighting?.hairFlowDoc;
      if (!hairFlowMapPath && hfRef) {
        hairFlowMapPath = typeof hfRef === 'string' ? hfRef : (hfRef.path || '');
      }
    }
    if (!depthMapPath) {
      const depthFallback = ['lighting/depth_base.png', 'depth_base.png'].find(p => Boolean(lookupFileBytes(files, p, '')));
      if (depthFallback) depthMapPath = depthFallback;
    }
    if (!hairFlowMapPath) {
      const hfFallback = ['lighting/hair_flow.png', 'hair_flow.png'].find(p => Boolean(lookupFileBytes(files, p, '')));
      if (hfFallback) hairFlowMapPath = hfFallback;
    }
    const layerStamp = viewVersions.length
      ? `${JSON.stringify(layerVersions)}|views:${JSON.stringify(viewVersions)}`
      : JSON.stringify(layerVersions);
    return { layerPathById, layerStamp, viewPathByKey, normalMapPath,
      specularMaskPath, depthMapPath, hairFlowMapPath, headMorphFallbackPath };
  };

  // 1. Prefer activeLive2DRigNodeId (or first live2d_rig node) with registered rigDoc / rig / rigFile
  const activeRigId = project?.nodeGraph?.activeLive2DRigNodeId || '';
  const rigNodes = nodes
    .filter(n => n.type === 'live2d_rig')
    .sort((a, b) => (a.id === activeRigId ? -1 : b.id === activeRigId ? 1 : 0));
  for (const node of rigNodes) {
    const d = node.data || {};
    const hints = collectUpstreamLayerHints(node);
    const dLighting = d.lighting || {};
    const nodeDepthRef = dLighting.depthMapBase || dLighting.depthMap || dLighting.depthMapDoc || dLighting.depthBaseDoc;
    const depthMapPath = hints.depthMapPath || (typeof nodeDepthRef === 'string' ? nodeDepthRef : (nodeDepthRef?.path || ''));
    const nodeHfRef = dLighting.hairFlowMap || dLighting.hairFlowDoc;
    const hairFlowMapPath = hints.hairFlowMapPath || (typeof nodeHfRef === 'string' ? nodeHfRef : (nodeHfRef?.path || ''));
    let audit = d.cubismAudit || d.audit || null;
    if (!audit && d.manifestDoc?.path) {
      const mBytes = files?.get?.(d.manifestDoc.path);
      if (mBytes) {
        try {
          const manifest = JSON.parse(dec.decode(mBytes));
          if (manifest?.cubismAudit) audit = manifest.cubismAudit;
        } catch {
          // ignore
        }
      }
    }

    const headMorphPath = d.headMorphDoc?.path || d.headMorph?.path || hints.headMorphFallbackPath || '';
    const rigRef = d.rigDoc || d.rigFile || d.rigJson || null;
    if (rigRef && typeof rigRef === 'object' && typeof rigRef.path === 'string') {
      const bytes = files?.get?.(rigRef.path);
      if (bytes) {
        return {
          kind: 'rig_file',
          nodeId: node.id,
          stamp: `${node.id}:${rigRef.sha256 || rigRef.path}:${d.headMorphDoc?.sha256 || headMorphPath}:${hints.normalMapPath}:${depthMapPath}:${hairFlowMapPath}:${d.completedStamp || ''}:${hints.layerStamp}`,
          rigPath: rigRef.path,
          rigBytes: bytes,
          headMorphPath,
          layerPathById: hints.layerPathById,
          viewPathByKey: hints.viewPathByKey,
          normalMapPath: hints.normalMapPath,
          specularMaskPath: hints.specularMaskPath,
          depthMapPath,
          hairFlowMapPath,
          audit,
          label: node.params?.title || project?.name || 'Project 2.5D Rig',
        };
      }
    }
    if (d.rigDoc && typeof d.rigDoc === 'object' && Array.isArray(d.rigDoc.layers)) {
      return {
        kind: 'rig_inline',
        nodeId: node.id,
        stamp: `${node.id}:inline:${d.completedStamp || d.rigDoc.layers.length}:${depthMapPath}:${hairFlowMapPath}:${hints.layerStamp}`,
        rig: d.rigDoc,
        baseDir: d.baseDir || '',
        headMorphPath,
        layerPathById: hints.layerPathById,
        viewPathByKey: hints.viewPathByKey,
        normalMapPath: hints.normalMapPath,
        specularMaskPath: hints.specularMaskPath,
        depthMapPath,
        hairFlowMapPath,
        audit,
        label: node.params?.title || d.rigDoc.name || project?.name || 'Project 2.5D Rig',
      };
    }
    if (d.rig && typeof d.rig === 'object' && Array.isArray(d.rig.layers)) {
      return {
        kind: 'rig_inline',
        nodeId: node.id,
        stamp: `${node.id}:rig:${d.completedStamp || d.rig.layers.length}:${depthMapPath}:${hairFlowMapPath}:${hints.layerStamp}`,
        rig: d.rig,
        baseDir: d.baseDir || '',
        headMorphPath,
        layerPathById: hints.layerPathById,
        viewPathByKey: hints.viewPathByKey,
        normalMapPath: hints.normalMapPath,
        specularMaskPath: hints.specularMaskPath,
        depthMapPath,
        hairFlowMapPath,
        audit,
        label: node.params?.title || d.rig.name || project?.name || 'Project 2.5D Rig',
      };
    }
  }

  // 2. Fallback: live2d_layers node with decomposed PNG layers (synthesize a lightweight preview rig)
  const layerNodes = nodes.filter(n => n.type === 'live2d_layers');
  for (const node of layerNodes) {
    const d = node.data || {};
    const rawLayers = Array.isArray(d.layers)
      ? d.layers
      : (d.layers && typeof d.layers === 'object' ? Object.entries(d.layers).map(([id, v]) => ({ id, ...v })) : []);
    const valid = rawLayers.filter(l => {
      const p = l?.doc?.path || l?.path || l?.src;
      return Boolean(l && p && lookupFileBytes(files, p));
    });
    if (valid.length >= 1) {
      const cw = Number(d.canvas?.width || node.params?.canvasWidth) || 1024;
      const ch = Number(d.canvas?.height || node.params?.canvasHeight) || 1024;
      const synthRig = {
        version: '1.0',
        characterId: node.params?.characterId || node.id,
        name: node.params?.partName || node.params?.title || project?.name || 'Decomposed Layers Preview',
        subtitle: 'Auto-synthesized preview from live2d_layers',
        canvas: { width: cw, height: ch },
        bones: [
          {
            id: 'head',
            name: 'Head',
            parentId: null,
            pivot: { x: cw * 0.5, y: ch * 0.55 },
            bindings: [
              { param: 'ParamAngleX', property: 'perspectiveX', inputRange: [-30, 30], outputRange: [-0.8, 0.8], easing: 'linear' },
              { param: 'ParamAngleY', property: 'perspectiveY', inputRange: [-30, 30], outputRange: [-0.6, 0.6], easing: 'linear' },
              { param: 'ParamAngleZ', property: 'rotation', inputRange: [-30, 30], outputRange: [-12, 12], easing: 'linear' },
            ],
          },
        ],
        layers: valid.map((l, idx) => ({
          id: l.id || `layer_${idx}`,
          cubismId: l.cubismId || l.id || `Part_${idx}`,
          name: l.name || l.id || `Layer ${idx + 1}`,
          group: l.group || 'Layers',
          src: l.doc?.path || l.path || l.src,
          zIndex: Number.isFinite(l.zIndex) ? l.zIndex : idx * 10,
          depth: Number.isFinite(l.depth) ? l.depth : (idx / Math.max(1, valid.length - 1) - 0.5) * 0.6,
          bbox: l.bbox || { x: 0, y: 0, width: cw, height: ch },
          pivot: l.pivot || { x: cw * 0.5, y: ch * 0.5 },
          boneId: l.boneId || 'head',
          clipTo: l.clipTo,
          meshGrid: Array.isArray(l.meshGrid) ? l.meshGrid : [8, 8],
          defaultVisible: true,
          bindings: Array.isArray(l.bindings) ? l.bindings : [],
        })),
        parameters: [
          { id: 'ParamAngleX', name: 'Angle X', group: 'Head', min: -30, max: 30, default: 0, step: 0.5 },
          { id: 'ParamAngleY', name: 'Angle Y', group: 'Head', min: -30, max: 30, default: 0, step: 0.5 },
          { id: 'ParamAngleZ', name: 'Angle Z', group: 'Head', min: -30, max: 30, default: 0, step: 0.5 },
          { id: 'ParamBreath', name: 'Breath', group: 'Body', min: 0, max: 1, default: 0, step: 0.01 },
        ],
        physics: [],
        expressions: [],
        motions: [],
      };
      return {
        kind: 'rig_inline',
        nodeId: node.id,
        stamp: `${node.id}:layers:${valid.map(v => v.doc?.sha256 || v.sha256 || v.doc?.path || v.path || v.src).join(',')}`,
        rig: synthRig,
        baseDir: '',
        audit: auditRigDocument(synthRig),
        label: synthRig.name,
      };
    }
  }

  return null;
}

// Stage every digest before mutating the project. Only replace the exact document
// used by the decoder, never a basename match from a different character.
export async function writeRigEdits({
  project,
  files,
  source,
  rig,
  editedLayerPngs = new Map(),
  editedHeadMorphPngs = new Map(),
  headMorphData = null,
  isCurrent = () => true,
}) {
  const conflict = () => { throw new Error(studioText('pixelConflict')); };
  if (!project || !(files instanceof Map) || !source || source.projectId !== project.id) conflict();
  const nodes = project.nodeGraph?.nodes || [];
  const node = nodes.find(n => n.id === source.nodeId);
  if (!node || !['live2d_rig', 'live2d_layers'].includes(node.type)) conflict();
  const layers = new Map(rig.layers.map(layer => [layer.id, layer]));
  const changes = new Map();
  const byId = new Map();
  const viewByKey = new Map();
  const baseDir = source.baseDir || dirnameOf(source.rigPath);
  for (const [id, bytes] of editedLayerPngs) {
    const layer = layers.get(id);
    const rel = layer?.src || layer?.path;
    let path = source.layerPathById?.get(id);
    if (!path && isSafeRelativeAssetPath(rel)) {
      const joined = joinRelPath(baseDir, rel);
      path = files.has(joined) ? joined : normalizeRelPath(rel);
    }
    if (!layer || !isSafeRelativeAssetPath(path) || !files.has(path) ||
        path === source.rigPath || changes.has(path) || !bytes?.byteLength) conflict();
    const change = { path, bytes, previous: files.get(path) };
    changes.set(path, change);
    byId.set(id, change);
  }

  const validHeadViews = new Set(['front', ...HEAD_VIEW_NAMES]);
  let parsedHm = headMorphData;
  const hmPath = source.headMorphPath || '';
  const hmDir = hmPath ? dirnameOf(hmPath) : baseDir;
  if (editedHeadMorphPngs.size && !parsedHm) {
    const hmRel = hmPath || rig.multiViewHead || '';
    const hmHit = hmRel ? lookupFileBytes(files, hmRel, baseDir) : null;
    if (hmHit) {
      try { parsedHm = JSON.parse(dec.decode(hmHit.bytes)); } catch { parsedHm = null; }
    }
  }
  for (const [viewName, bytes] of editedHeadMorphPngs) {
    if (!validHeadViews.has(viewName)) conflict();
    let path = source.headMorphViewPathByKey?.get?.(viewName) || source.viewPathByKey?.[viewName] || '';
    if (!path && parsedHm) {
      const rel = viewName === 'front' ? parsedHm.frontSrc : parsedHm.views?.[viewName]?.src;
      if (isSafeRelativeAssetPath(rel)) {
        const joinedHm = joinRelPath(hmDir, rel);
        const joinedBase = joinRelPath(baseDir, rel);
        path = files.has(joinedHm) ? joinedHm : (files.has(joinedBase) ? joinedBase : normalizeRelPath(rel));
      }
    }
    if (!isSafeRelativeAssetPath(path) || !files.has(path) ||
        path === source.rigPath || changes.has(path) || !bytes?.byteLength) conflict();
    const change = { path, bytes, previous: files.get(path) };
    changes.set(path, change);
    viewByKey.set(viewName, change);
  }

  let rigRef;
  if (node.type === 'live2d_rig') {
    const bytes = enc.encode(JSON.stringify(rig, null, 2));
    if (source.rigPath) {
      const path = source.rigPath;
      if (!isSafeRelativeAssetPath(path) || !files.has(path)) conflict();
      changes.set(path, { path, bytes, previous: files.get(path) });
    } else {
      // Stage an inline rig's first registered file without touching live documents yet.
      rigRef = await registerGraphDocument({}, new Map(), 'rig.json', bytes, `live2d-rig-${node.id}`);
      changes.set(rigRef.path, { path: rigRef.path, bytes, digest: rigRef.sha256 });
    }
  }
  await Promise.all([...changes.values()].map(async change => {
    change.digest ??= await sha256(change.bytes);
  }));
  const current = findProjectLive2DSource(project, files);
  if (!isCurrent() || current?.nodeId !== node.id || (source.stamp && source.stamp !== current.stamp) ||
      (current.rigPath || '') !== (source.rigPath || '') ||
      [...changes.values()].some(c => files.get(c.path) !== c.previous)) conflict();

  project.documents ??= [];
  for (const { path, bytes, digest } of changes.values()) {
    files.set(path, bytes);
    const docs = project.documents.filter(d => d.path === path);
    if (!docs.length) project.documents.push({ path, sha256: digest });
    for (const doc of docs) doc.sha256 = digest;
  }
  if (node.type === 'live2d_rig') {
    const data = node.data;
    if (rigRef) data.rigDoc = rigRef;
    // The project's pruning pass retains the canonical rigDoc reference.
    data.rigDoc ??= data.rigFile || data.rigJson;
    for (const ref of [data.rigDoc, data.rigFile, data.rigJson]) {
      if (ref?.path && ref.path === source.rigPath) ref.sha256 = changes.get(ref.path).digest;
    }
    if (data.rig && typeof data.rig === 'object') data.rig = structuredClone(rig);
  }
  // Only resolve relative references on this rig's input nodes. Two characters
  // can use identical layer IDs and relative filenames in the same graph.
  const inputs = new Set((project.nodeGraph.edges || [])
    .filter(e => (e.toNode || e.to) === node.id)
    .map(e => e.fromNode || e.from)
    .filter(id => nodes.some(n => n.id === id && n.type === 'live2d_layers')));
  for (const ln of nodes) {
    if (ln.type !== 'live2d_layers') continue;
    const upstream = ln === node || (node.type === 'live2d_rig' && (!inputs.size || inputs.has(ln.id)));
    const list = ln.data?.layers || [];
    for (const [key, item] of Object.entries(list)) {
      if (!item || typeof item !== 'object') continue;
      const id = item.id || (Array.isArray(list) ? 'layer_' + key : key);
      const ref = item.doc?.path || item.path || item.src;
      const byLayer = byId.get(id);
      const relativeMatch = upstream && ref && byLayer && (byLayer.path === joinRelPath(baseDir, ref) ||
        current.layerPathById?.get(id) === ref);
      const change = changes.get(ref) || (relativeMatch && byLayer);
      if (change && change.path !== source.rigPath && change.path !== rigRef?.path) {
        if (!item.doc || typeof item.doc !== 'object') item.doc = {};
        item.doc.path = change.path;
        item.doc.sha256 = change.digest;
        if ('sha256' in item) item.sha256 = change.digest;
      }
      // A layers-only preview has no rig document. Keep its controls on the source layer.
      if (ln === node && layers.has(id)) {
        const { depth, pivot, zIndex } = layers.get(id);
        Object.assign(item, { depth, pivot: { ...pivot }, zIndex });
      }
    }
    if (viewByKey.size && ln.data?.multiView?.viewDocs && typeof ln.data.multiView.viewDocs === 'object') {
      for (const [vk, vChange] of viewByKey) {
        const existing = ln.data.multiView.viewDocs[vk];
        const existingPath = typeof existing === 'string' ? existing : existing?.path;
        const matched = existingPath === vChange.path
          || (upstream && existingPath && (joinRelPath(baseDir, existingPath) === vChange.path || joinRelPath(hmDir, existingPath) === vChange.path));
        if (matched) {
          if (!existing || typeof existing !== 'object') {
            ln.data.multiView.viewDocs[vk] = { path: vChange.path, sha256: vChange.digest };
          } else {
            existing.path = vChange.path;
            existing.sha256 = vChange.digest;
          }
        }
      }
    }
  }
  return findProjectLive2DSource(project, files);
}

function downloadStandaloneChanges(rig, edits, headMorphEdits = new Map(), headMorphData = null) {
  const safeName = String(rig.name || 'avatar').replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, '_').slice(0, 48) || 'avatar';
  const rigBytes = enc.encode(JSON.stringify(rig, null, 2));
  if (!edits.size && !headMorphEdits.size) {
    downloadBlob(new Blob([rigBytes], { type: 'application/json' }), safeName + '-rig-tweaked.json');
    return;
  }
  // One browser download for all edited layers & multiview head maps. Keep safe rig-relative PNG names.
  const entries = Object.create(null);
  entries['rig.json'] = rigBytes;
  let index = 0;
  for (const [id, png] of edits) {
    const src = rig.layers.find(l => l.id === id)?.src;
    let path = isSafeRelativeAssetPath(src) ? normalizeRelPath(src) : '';
    if (!/\.png$/i.test(path) || /[:*?"<>|]/.test(path) || entries[path]) {
      do { path = 'layers/edited-' + (++index) + '.png'; } while (entries[path]);
    }
    entries[path] = png;
  }
  for (const [viewName, png] of headMorphEdits) {
    const src = viewName === 'front' ? headMorphData?.frontSrc : headMorphData?.views?.[viewName]?.src;
    let path = isSafeRelativeAssetPath(src) ? normalizeRelPath(src) : `multiview/head_${viewName}.png`;
    if (!/\.png$/i.test(path) || /[:*?"<>|]/.test(path) || entries[path]) {
      do { path = 'multiview/head_edited-' + (++index) + '.png'; } while (entries[path]);
    }
    entries[path] = png;
  }
  downloadBlob(new Blob([zipSync(entries, { level: 0 })], { type: 'application/zip' }), safeName + '-edits.zip');
}

export function initViewport2D(hooks = {}) {
  ensureStylesheetLoaded();

  const root = document.querySelector('#viewport2DWorkspace');
  if (!root) {
    console.warn('[viewport-2d] #viewport2DWorkspace container not found in DOM.');
    return {
      sync: async () => {},
      resize: () => {},
      pause: () => {},
      resume: () => {},
      loadRigBundle: async () => {},
      destroy: () => {},
      refreshLabels: () => {},
    };
  }

  root.classList.add('vp2d-workspace');
  const notify = (msg, ms = 3600) => {
    if (typeof hooks.notify === 'function') hooks.notify(msg, ms);
    else if (typeof hooks.toast === 'function') hooks.toast(msg, ms);
    else console.info('[viewport-2d]', msg);
  };

  // --- Inject Modern Dark 2.5D Studio Layout (Compact 1-row top bar + collapsible secondary capsule) ---
  root.innerHTML = `
    <div class="vp2d-stage-wrap" id="vp2dStageWrap" data-bg="studio">
      <canvas class="vp2d-canvas" id="vp2dCanvas"></canvas>

      <!-- Compact Single-Row Floating Top Toolbar -->
      <div class="vp2d-toolbar" id="vp2dToolbar">
        <div class="vp2d-toolbar-cluster">
          <!-- Control Mode -->
          <div class="vp2d-pill-group" role="group" aria-label="Control Mode">
            <button type="button" class="vp2d-tool-btn active" data-ctrl-mode="mouse" data-i18n-2d="modeMouse"></button>
            <button type="button" class="vp2d-tool-btn" data-ctrl-mode="camera" data-i18n-2d="modeCamera"></button>
            <button type="button" class="vp2d-tool-btn" data-ctrl-mode="auto" data-i18n-2d="modeAuto"></button>
            <button type="button" class="vp2d-tool-btn" data-ctrl-mode="manual" data-i18n-2d="modeManual"></button>
          </div>

          <!-- View Inspection Mode -->
          <div class="vp2d-pill-group" role="group" aria-label="View Mode">
            <button type="button" class="vp2d-tool-btn active" data-view-mode="stage" data-i18n-2d="viewStage"></button>
            <button type="button" class="vp2d-tool-btn" data-view-mode="exploded" data-i18n-2d="viewExploded"></button>
            <button type="button" class="vp2d-tool-btn" data-view-mode="mesh" data-i18n-2d="viewMesh"></button>
          </div>
        </div>

        <div class="vp2d-toolbar-cluster">
          <!-- OBS Flip X & Clean Mode -->
          <div class="vp2d-pill-group" role="group" aria-label="Stage Quick Tools">
            <button type="button" class="vp2d-tool-btn" id="vp2dFlipXBtn" data-i18n-2d="flipXShort" title="OBS Flip X"></button>
            <button type="button" class="vp2d-tool-btn active" id="vp2dSeeThroughBtn" data-i18n-2d="seeThrough"></button>
            <button type="button" class="vp2d-tool-btn" id="vp2dObsCleanBtn" data-i18n-2d="obsClean"></button>
            <button type="button" class="vp2d-tool-btn accent-cyan" id="vp2dLoadDemoBtn" data-i18n-2d="srcDemo"></button>
            <label class="vp2d-tool-btn" style="cursor:pointer">
              <span data-i18n-2d="srcZip"></span>
              <input type="file" id="vp2dImportZipInput" accept=".zip" hidden>
            </label>
            <button type="button" class="vp2d-tool-btn" id="vp2dMoreToolsBtn" aria-expanded="false" data-i18n-2d="moreTools"></button>
          </div>
        </div>
      </div>

      <!-- Collapsible Secondary Capsule Popover (LipSync, Background & 3D Capture) -->
      <div class="vp2d-more-popover" id="vp2dMorePopover" hidden>
        <div class="vp2d-more-section">
          <div class="vp2d-more-label" data-i18n-2d="secLipSync"></div>
          <div class="vp2d-more-row">
            <button type="button" class="vp2d-tool-btn" id="vp2dMicBtn" data-i18n-2d="lipMic"></button>
            <button type="button" class="vp2d-tool-btn" id="vp2dDemoSpeechBtn" data-i18n-2d="lipDemo"></button>
          </div>
        </div>
        <div class="vp2d-more-section">
          <div class="vp2d-more-label" data-i18n-2d="secBackground"></div>
          <div class="vp2d-more-row">
            <button type="button" class="vp2d-tool-btn active" data-bg-mode="studio" data-i18n-2d="bgStudio"></button>
            <button type="button" class="vp2d-tool-btn" data-bg-mode="checker" data-i18n-2d="bgChecker"></button>
            <button type="button" class="vp2d-tool-btn" data-bg-mode="chroma_green" data-i18n-2d="bgGreen"></button>
            <button type="button" class="vp2d-tool-btn" data-bg-mode="chroma_blue" data-i18n-2d="bgBlue"></button>
            <button type="button" class="vp2d-tool-btn" data-bg-mode="transparent" data-i18n-2d="bgTrans"></button>
          </div>
        </div>
        <div class="vp2d-more-section">
          <div class="vp2d-more-label" data-i18n-2d="secRenderDebug"></div>
          <div class="vp2d-more-row vp2d-debug-group" role="group" aria-label="Render Debug Channel">
            <button type="button" class="vp2d-tool-btn active-debug" data-debug-channel="color" data-i18n-2d="debugColor"></button>
            <button type="button" class="vp2d-tool-btn" data-debug-channel="normals" data-i18n-2d="debugNormals"></button>
            <button type="button" class="vp2d-tool-btn" data-debug-channel="depth" data-i18n-2d="debugDepth"></button>
          </div>
          <div class="vp2d-more-row" style="margin-top:6px">
            <label id="vp2dSeeThroughLashLabel" style="display:flex;align-items:center;gap:6px;font-size:11px;color:#cbd5e1;cursor:pointer">
              <input type="checkbox" id="vp2dSeeThroughLashCb">
              <span data-i18n-2d="seeThroughLash"></span>
            </label>
          </div>
        </div>
        <div class="vp2d-more-section" id="vp2dCapture3DSection" hidden>
          <div class="vp2d-more-row">
            <button type="button" class="vp2d-tool-btn accent-cyan" id="vp2dCapture3DBtn" data-i18n-2d="srcCapture3D"></button>
          </div>
        </div>
      </div>

      <!-- 3D Exploded Orbit Hint -->
      <div class="vp2d-orbit-hint" id="vp2dOrbitHint" hidden data-i18n-2d="explodedHint"></div>

      <!-- Webcam PIP Preview -->
      <div class="vp2d-cam-preview" id="vp2dCamPreview" hidden>
        <video id="vp2dCamVideo" playsinline muted autoplay></video>
        <div class="vp2d-cam-caption">
          <span id="vp2dCamBackendLabel">MediaPipe</span>
          <button type="button" class="vp2d-cam-mirror-btn" id="vp2dCamMirrorBtn" data-i18n-2d="camMirror"></button>
        </div>
      </div>

      <!-- Stage Bottom Telemetry -->
      <div class="vp2d-status-bar" id="vp2dStatusBar">
        <span class="vp2d-status-dot" id="vp2dStatusDot"></span>
        <span id="vp2dStatusText">WebGL2 Ready</span>
        <span id="vp2dFpsText">-- FPS</span>
        <div class="vp2d-lip-meter" id="vp2dLipMeter" hidden>
          <div class="vp2d-lip-meter-fill" id="vp2dLipMeterFill"></div>
        </div>
      </div>

      <!-- Pixel Contribution Picker Overlay (Alt + Left Click) -->
      <div class="vp2d-pick-overlay" id="vp2dPickOverlay" hidden>
        <div class="vp2d-pick-head">
          <span id="vp2dPickTitle" class="vp2d-pick-title"></span>
          <button type="button" class="vp2d-pick-close" id="vp2dPickCloseBtn"></button>
        </div>
        <div class="vp2d-pick-coord" id="vp2dPickCoord"></div>
        <div class="vp2d-pick-list" id="vp2dPickList"></div>
      </div>

      <!-- OBS Clean Mode Exit Pill -->
      <button type="button" class="vp2d-obs-exit-hint" id="vp2dObsExitBtn" hidden data-i18n-2d="obsExitHint"></button>

      <!-- Empty Guide Overlay -->
      <div class="vp2d-empty-overlay" id="vp2dEmptyOverlay">
        <div class="vp2d-empty-card">
          <div class="vp2d-empty-icon">🎭</div>
          <h3 data-i18n-2d="emptyTitle"></h3>
          <p data-i18n-2d="emptyDesc"></p>
          <div class="vp2d-empty-actions">
            <button type="button" class="vp2d-btn primary" id="vp2dEmptyDemoBtn" data-i18n-2d="emptyDemoBtn"></button>
            <label class="vp2d-btn" style="cursor:pointer">
              <span data-i18n-2d="emptyZipBtn"></span>
              <input type="file" id="vp2dEmptyZipInput" accept=".zip" hidden>
            </label>
            <button type="button" class="vp2d-btn" id="vp2dEmptyBackBtn" data-i18n-2d="emptyBackBtn"></button>
          </div>
        </div>
      </div>
    </div>

    <!-- Right Inspector Sidebar -->
    <aside class="vp2d-inspector" id="vp2dInspector">
      <!-- Character Summary & Exports -->
      <div class="vp2d-card">
        <div class="vp2d-card-head" style="margin-bottom:6px">
          <div style="min-width:0">
            <h4 class="vp2d-char-title" id="vp2dCharName">--</h4>
            <div class="vp2d-char-sub" id="vp2dCharMeta">--</div>
          </div>
          <span class="vp2d-audit-badge" id="vp2dAuditBadge">--/100</span>
        </div>
        <div class="vp2d-export-grid">
          <button type="button" class="vp2d-btn violet span-2" id="vp2dExportVtsBtn" data-i18n-2d="btnExportVts"></button>
          <button type="button" class="vp2d-btn emerald" id="vp2dExportPsdBtn" data-i18n-2d="btnExportPsd"></button>
          <button type="button" class="vp2d-btn primary" id="vp2dToggleAnimExportBtn" data-i18n-2d="btnExportAnim"></button>
          <button type="button" class="vp2d-btn" id="vp2dStickerPngBtn" data-i18n-2d="btnStickerPng"></button>
          <button type="button" class="vp2d-btn" id="vp2dExportMascotBtn" data-i18n-2d="btnMascotHtml"></button>
        </div>

        <!-- Inline Animation & Snapshot Export Panel -->
        <div class="vp2d-export-box" id="vp2dExportBox" hidden>
          <div class="vp2d-export-row">
            <label class="vp2d-export-field">
              <span data-i18n-2d="expFormat"></span>
              <select id="vp2dExportFormat">
                <option value="webp">Animated WebP (Transparent)</option>
                <option value="spritesheet">PNG Sprite Sheet + JSON ZIP</option>
                <option value="webm">WebM Video (VP9 Transparent)</option>
                <option value="png">Single Frame PNG Snapshot</option>
              </select>
            </label>
            <label class="vp2d-export-field">
              <span data-i18n-2d="expSize"></span>
              <select id="vp2dExportSize">
                <option value="512" selected>512 px</option>
                <option value="768">768 px</option>
                <option value="1024">1024 px</option>
                <option value="256">256 px</option>
              </select>
            </label>
          </div>
          <div class="vp2d-export-row">
            <label class="vp2d-export-field">
              <span data-i18n-2d="expDuration"></span>
              <input type="number" id="vp2dExportDuration" min="0.5" max="10" step="0.5" value="2.5">
            </label>
            <label class="vp2d-export-field">
              <span data-i18n-2d="expFps"></span>
              <select id="vp2dExportFps">
                <option value="24" selected>24 FPS</option>
                <option value="30">30 FPS</option>
                <option value="15">15 FPS</option>
              </select>
            </label>
          </div>
          <div class="vp2d-progress-bar" id="vp2dExportProgressWrap" hidden>
            <div class="vp2d-progress-fill" id="vp2dExportProgressFill"></div>
          </div>
          <button type="button" class="vp2d-btn primary full" id="vp2dStartExportBtn" data-i18n-2d="btnStartExport"></button>
        </div>
      </div>

      <!-- Expressions -->
      <div class="vp2d-card" id="vp2dExprCard">
        <div class="vp2d-card-head">
          <strong data-i18n-2d="secExpressions"></strong>
          <button type="button" class="vp2d-btn sm" id="vp2dClearExprBtn" data-i18n-2d="btnReset"></button>
        </div>
        <div class="vp2d-chip-grid" id="vp2dExprGrid"></div>
      </div>

      <!-- Motions & Variant Toggle -->
      <div class="vp2d-card" id="vp2dMotionCard">
        <div class="vp2d-card-head">
          <strong data-i18n-2d="secMotions"></strong>
          <button type="button" class="vp2d-btn sm" id="vp2dStopMotionBtn" data-i18n-2d="btnStop"></button>
        </div>
        <div class="vp2d-chip-grid" id="vp2dMotionGrid"></div>
        <div id="vp2dVariantWrap" style="margin-top:9px" hidden>
          <div style="font-size:11px;color:#94a3b8;margin-bottom:5px" id="vp2dVariantLabel"></div>
          <div class="vp2d-btn-row" id="vp2dVariantBtns"></div>
        </div>
      </div>

      <!-- 2.5D Dynamic Lighting, Cast Shadows & Head Morph -->
      <div class="vp2d-card" id="vp2dEffectsCard">
        <div class="vp2d-card-head">
          <strong data-i18n-2d="secLighting"></strong>
          <div class="vp2d-btn-row">
            <button type="button" class="vp2d-btn sm" id="vp2dLightToggleBtn"></button>
          </div>
        </div>
        <div class="vp2d-light-row" id="vp2dLightControls">
          <div class="vp2d-light-pad" id="vp2dLightPad" title="Drag to move 2.5D light direction">
            <div class="vp2d-light-dot" id="vp2dLightDot"></div>
          </div>
          <div class="vp2d-light-sliders">
            <label class="vp2d-slider-row" style="grid-template-columns:52px 1fr 34px">
              <span class="vp2d-slider-label" data-i18n-2d="lightKey"></span>
              <input type="range" id="vp2dLightIntensity" min="0" max="1.5" step="0.05" value="0.9">
              <span class="vp2d-slider-val" id="vp2dLightIntensityVal">0.90</span>
            </label>
            <label class="vp2d-slider-row" style="grid-template-columns:52px 1fr 34px">
              <span class="vp2d-slider-label" data-i18n-2d="lightRim"></span>
              <input type="range" id="vp2dRimIntensity" min="0" max="1.5" step="0.05" value="0.7">
              <span class="vp2d-slider-val" id="vp2dRimIntensityVal">0.70</span>
            </label>
            <label style="display:flex;align-items:center;gap:6px;font-size:11px;color:#cbd5e1;cursor:pointer">
              <input type="checkbox" id="vp2dLightFollowMouse">
              <span data-i18n-2d="lightFollowMouse"></span>
            </label>
          </div>
        </div>
        <div class="vp2d-btn-row" style="margin-top:8px">
          <button type="button" class="vp2d-btn sm active" id="vp2dShadowToggleBtn" data-i18n-2d="toggleShadows"></button>
          <button type="button" class="vp2d-btn sm active" id="vp2dHeadMorphToggleBtn" data-i18n-2d="toggleHeadMorph" hidden></button>
          <button type="button" class="vp2d-btn sm" id="vp2dResetCamBtn" data-i18n-2d="btnResetCam"></button>
        </div>
      </div>

      <!-- Collapsible Parameter Sliders -->
      <details class="vp2d-accordion" id="vp2dParamsAccordion">
        <summary>
          <span data-i18n-2d="secParams"></span>
        </summary>
        <div class="vp2d-accordion-body">
          <div style="display:flex;justify-content:flex-end">
            <button type="button" class="vp2d-btn sm" id="vp2dResetParamsBtn" data-i18n-2d="btnResetParams"></button>
          </div>
          <div id="vp2dParamsContainer"></div>
        </div>
      </details>

      <!-- Collapsible Layer Visibility & Live Depth/Pivot/ZIndex Tweak Panel -->
      <details class="vp2d-accordion" id="vp2dLayersAccordion">
        <summary>
          <span id="vp2dLayersSummaryLabel" data-i18n-2d="secLayers"></span>
        </summary>
        <div class="vp2d-accordion-body">
          <div class="vp2d-btn-row" style="justify-content:space-between">
            <button type="button" class="vp2d-btn sm" id="vp2dSaveRigTweaksBtn" data-i18n-2d="btnSaveRigTweaks"></button>
            <button type="button" class="vp2d-btn sm" id="vp2dShowAllLayersBtn" data-i18n-2d="btnShowAllLayers"></button>
          </div>
          <div class="vp2d-layer-editor" id="vp2dLayerEditor">
            <div class="vp2d-layer-editor-empty" id="vp2dLayerEditorEmpty" data-i18n-2d="layerEditorEmpty"></div>
            <div class="vp2d-layer-editor-fields" id="vp2dLayerEditorFields" hidden>
              <div class="vp2d-layer-editor-head">
                <span id="vp2dLayerEditName" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">--</span>
                <button type="button" class="vp2d-btn sm vp2d-pixel-open" id="vp2dEditPixelsBtn" data-i18n-2d="pixelOpen"></button>
                <button type="button" class="vp2d-btn sm" id="vp2dLayerEditResetBtn" data-i18n-2d="layerResetOne"></button>
              </div>
              <label class="vp2d-slider-row" style="grid-template-columns:62px 1fr 40px">
                <span class="vp2d-slider-label" data-i18n-2d="layerDepth"></span>
                <input type="range" id="vp2dLayerDepthRange" min="-1" max="1" step="0.01" value="0">
                <span class="vp2d-slider-val" id="vp2dLayerDepthVal">0.00</span>
              </label>
              <label class="vp2d-slider-row" style="grid-template-columns:62px 1fr 40px">
                <span class="vp2d-slider-label" data-i18n-2d="layerPivotX"></span>
                <input type="range" id="vp2dLayerPivotXRange" min="0" max="1024" step="1" value="512">
                <span class="vp2d-slider-val" id="vp2dLayerPivotXVal">512</span>
              </label>
              <label class="vp2d-slider-row" style="grid-template-columns:62px 1fr 40px">
                <span class="vp2d-slider-label" data-i18n-2d="layerPivotY"></span>
                <input type="range" id="vp2dLayerPivotYRange" min="0" max="1024" step="1" value="512">
                <span class="vp2d-slider-val" id="vp2dLayerPivotYVal">512</span>
              </label>
              <div class="vp2d-layer-z-row">
                <span data-i18n-2d="layerZIndex"></span>
                <input type="number" id="vp2dLayerZInput" step="1" value="0">
                <div class="vp2d-btn-row" style="gap:3px">
                  <button type="button" class="vp2d-btn sm" id="vp2dLayerZDownBtn">-5</button>
                  <button type="button" class="vp2d-btn sm" id="vp2dLayerZUpBtn">+5</button>
                </div>
              </div>
            </div>
          </div>
          <div id="vp2dLayersContainer" style="display:flex;flex-direction:column;gap:5px"></div>
          <details class="vp2d-sub-accordion" id="vp2dHeadViewsGroup" hidden>
            <summary>
              <span id="vp2dHeadViewsLabel" data-i18n-2d="secHeadMorphViews"></span>
            </summary>
            <div class="vp2d-head-views-list" id="vp2dHeadViewsContainer"></div>
          </details>
        </div>
      </details>
    </aside>

    <!-- On-Demand PSD2Live Compiler Engine Installer Modal (zero .exe bloat, pure MIT host) -->
    <div class="vp2d-modal-backdrop" id="vp2dVtsModal" hidden>
      <div class="vp2d-modal-card" role="dialog" aria-modal="true" aria-labelledby="vp2dVtsModalTitle">
        <div class="vp2d-modal-head">
          <strong id="vp2dVtsModalTitle">🎮 安装 PSD2Live 无头编译引擎 (.moc3)</strong>
          <button type="button" class="vp2d-btn sm" id="vp2dVtsCloseX" aria-label="Close">✕</button>
        </div>
        <p class="vp2d-modal-desc" id="vp2dVtsModalDesc"></p>
        <div class="vp2d-modal-meta" id="vp2dVtsModalMeta"></div>
        <div class="vp2d-modal-progress" id="vp2dVtsProgressWrap" hidden>
          <div class="vp2d-progress-bar"><div class="vp2d-progress-fill" id="vp2dVtsProgressFill"></div></div>
          <div class="vp2d-modal-progress-text" id="vp2dVtsProgressText"></div>
        </div>
        <div class="vp2d-modal-actions">
          <button type="button" class="vp2d-btn violet" id="vp2dVtsInstallBtn"></button>
          <button type="button" class="vp2d-btn" id="vp2dVtsLocalBtn"></button>
          <input type="file" id="vp2dVtsArchive" accept=".zip,.tar.gz,.tgz" hidden>
          <button type="button" class="vp2d-btn emerald" id="vp2dVtsPsdOnlyBtn"></button>
          <button type="button" class="vp2d-btn" id="vp2dVtsCancelBtn"></button>
        </div>
      </div>
    </div>
  `;

  // --- DOM Handles ---
  const stageWrap = root.querySelector('#vp2dStageWrap');
  const canvas = root.querySelector('#vp2dCanvas');
  const emptyOverlay = root.querySelector('#vp2dEmptyOverlay');
  const morePopover = root.querySelector('#vp2dMorePopover');
  const moreToolsBtn = root.querySelector('#vp2dMoreToolsBtn');
  const flipXBtn = root.querySelector('#vp2dFlipXBtn');
  const seeThroughBtn = root.querySelector('#vp2dSeeThroughBtn');
  const seeThroughLashLabel = root.querySelector('#vp2dSeeThroughLashLabel');
  const seeThroughLashCb = root.querySelector('#vp2dSeeThroughLashCb');
  const pickOverlay = root.querySelector('#vp2dPickOverlay');
  const pickTitle = root.querySelector('#vp2dPickTitle');
  const pickCloseBtn = root.querySelector('#vp2dPickCloseBtn');
  const pickCoord = root.querySelector('#vp2dPickCoord');
  const pickList = root.querySelector('#vp2dPickList');
  let lastPickPoint = null;
  const orbitHint = root.querySelector('#vp2dOrbitHint');
  const camPreview = root.querySelector('#vp2dCamPreview');
  const camVideo = root.querySelector('#vp2dCamVideo');
  const camBackendLabel = root.querySelector('#vp2dCamBackendLabel');
  const camMirrorBtn = root.querySelector('#vp2dCamMirrorBtn');
  const statusDot = root.querySelector('#vp2dStatusDot');
  const statusText = root.querySelector('#vp2dStatusText');
  const fpsText = root.querySelector('#vp2dFpsText');
  const lipMeter = root.querySelector('#vp2dLipMeter');
  const lipMeterFill = root.querySelector('#vp2dLipMeterFill');
  const obsExitBtn = root.querySelector('#vp2dObsExitBtn');

  const micBtn = root.querySelector('#vp2dMicBtn');
  const demoSpeechBtn = root.querySelector('#vp2dDemoSpeechBtn');
  const obsCleanBtn = root.querySelector('#vp2dObsCleanBtn');
  const loadDemoBtn = root.querySelector('#vp2dLoadDemoBtn');
  const importZipInput = root.querySelector('#vp2dImportZipInput');
  const capture3DSection = root.querySelector('#vp2dCapture3DSection');
  const capture3DBtn = root.querySelector('#vp2dCapture3DBtn');

  const emptyDemoBtn = root.querySelector('#vp2dEmptyDemoBtn');
  const emptyZipInput = root.querySelector('#vp2dEmptyZipInput');
  const emptyBackBtn = root.querySelector('#vp2dEmptyBackBtn');

  const charNameEl = root.querySelector('#vp2dCharName');
  const charMetaEl = root.querySelector('#vp2dCharMeta');
  const auditBadgeEl = root.querySelector('#vp2dAuditBadge');
  const exportVtsBtn = root.querySelector('#vp2dExportVtsBtn');
  const vtsModal = root.querySelector('#vp2dVtsModal');
  const vtsModalTitle = root.querySelector('#vp2dVtsModalTitle');
  const vtsModalDesc = root.querySelector('#vp2dVtsModalDesc');
  const vtsModalMeta = root.querySelector('#vp2dVtsModalMeta');
  const vtsProgressWrap = root.querySelector('#vp2dVtsProgressWrap');
  const vtsProgressFill = root.querySelector('#vp2dVtsProgressFill');
  const vtsProgressText = root.querySelector('#vp2dVtsProgressText');
  const vtsLocalBtn = root.querySelector('#vp2dVtsLocalBtn');
  const vtsArchive = root.querySelector('#vp2dVtsArchive');
  const vtsInstallBtn = root.querySelector('#vp2dVtsInstallBtn');
  const vtsPsdOnlyBtn = root.querySelector('#vp2dVtsPsdOnlyBtn');
  const vtsCancelBtn = root.querySelector('#vp2dVtsCancelBtn');
  const vtsCloseX = root.querySelector('#vp2dVtsCloseX');
  const exportPsdBtn = root.querySelector('#vp2dExportPsdBtn');
  const toggleAnimExportBtn = root.querySelector('#vp2dToggleAnimExportBtn');
  const stickerPngBtn = root.querySelector('#vp2dStickerPngBtn');
  const exportMascotBtn = root.querySelector('#vp2dExportMascotBtn');
  const exportBox = root.querySelector('#vp2dExportBox');
  const exportFormatSel = root.querySelector('#vp2dExportFormat');
  const exportSizeSel = root.querySelector('#vp2dExportSize');
  const exportDurationInput = root.querySelector('#vp2dExportDuration');
  const exportFpsSel = root.querySelector('#vp2dExportFps');
  const exportProgressWrap = root.querySelector('#vp2dExportProgressWrap');
  const exportProgressFill = root.querySelector('#vp2dExportProgressFill');
  const startExportBtn = root.querySelector('#vp2dStartExportBtn');

  const exprCard = root.querySelector('#vp2dExprCard');
  const exprGrid = root.querySelector('#vp2dExprGrid');
  const clearExprBtn = root.querySelector('#vp2dClearExprBtn');
  const motionCard = root.querySelector('#vp2dMotionCard');
  const motionGrid = root.querySelector('#vp2dMotionGrid');
  const stopMotionBtn = root.querySelector('#vp2dStopMotionBtn');
  const variantWrap = root.querySelector('#vp2dVariantWrap');
  const variantLabel = root.querySelector('#vp2dVariantLabel');
  const variantBtns = root.querySelector('#vp2dVariantBtns');

  const lightToggleBtn = root.querySelector('#vp2dLightToggleBtn');
  const lightControls = root.querySelector('#vp2dLightControls');
  const lightPad = root.querySelector('#vp2dLightPad');
  const lightDot = root.querySelector('#vp2dLightDot');
  const lightIntensityInput = root.querySelector('#vp2dLightIntensity');
  const lightIntensityVal = root.querySelector('#vp2dLightIntensityVal');
  const rimIntensityInput = root.querySelector('#vp2dRimIntensity');
  const rimIntensityVal = root.querySelector('#vp2dRimIntensityVal');
  const lightFollowMouseCb = root.querySelector('#vp2dLightFollowMouse');
  const shadowToggleBtn = root.querySelector('#vp2dShadowToggleBtn');
  const headMorphToggleBtn = root.querySelector('#vp2dHeadMorphToggleBtn');
  const resetCamBtn = root.querySelector('#vp2dResetCamBtn');

  const paramsAccordion = root.querySelector('#vp2dParamsAccordion');
  const layersAccordion = root.querySelector('#vp2dLayersAccordion');
  const layerEditor = root.querySelector('#vp2dLayerEditor');
  for (const panel of [paramsAccordion, layersAccordion]) {
    panel.addEventListener('toggle', () => {
      if (panel.open) panel.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    });
  }
  const paramsContainer = root.querySelector('#vp2dParamsContainer');
  const resetParamsBtn = root.querySelector('#vp2dResetParamsBtn');
  const layersSummaryLabel = root.querySelector('#vp2dLayersSummaryLabel');
  const layersContainer = root.querySelector('#vp2dLayersContainer');
  const headViewsGroup = root.querySelector('#vp2dHeadViewsGroup');
  const headViewsLabel = root.querySelector('#vp2dHeadViewsLabel');
  const headViewsContainer = root.querySelector('#vp2dHeadViewsContainer');
  const showAllLayersBtn = root.querySelector('#vp2dShowAllLayersBtn');
  const saveRigTweaksBtn = root.querySelector('#vp2dSaveRigTweaksBtn');
  const layerEditorEmpty = root.querySelector('#vp2dLayerEditorEmpty');
  const layerEditorFields = root.querySelector('#vp2dLayerEditorFields');
  const layerEditName = root.querySelector('#vp2dLayerEditName');
  const layerEditResetBtn = root.querySelector('#vp2dLayerEditResetBtn');
  const layerDepthRange = root.querySelector('#vp2dLayerDepthRange');
  const layerDepthVal = root.querySelector('#vp2dLayerDepthVal');
  const layerPivotXRange = root.querySelector('#vp2dLayerPivotXRange');
  const layerPivotXVal = root.querySelector('#vp2dLayerPivotXVal');
  const layerPivotYRange = root.querySelector('#vp2dLayerPivotYRange');
  const layerPivotYVal = root.querySelector('#vp2dLayerPivotYVal');
  const layerZInput = root.querySelector('#vp2dLayerZInput');
  const layerZDownBtn = root.querySelector('#vp2dLayerZDownBtn');
  const layerZUpBtn = root.querySelector('#vp2dLayerZUpBtn');

  if (typeof hooks.capture3DMultiView === 'function') {
    capture3DSection.hidden = false;
  }

  // --- Runtime Console/Error Capture for Headless QA Hook ---
  const capturedErrors = [];
  const pushCapturedError = msg => {
    const text = String(msg || 'Unknown error');
    capturedErrors.push(text);
    if (capturedErrors.length > 200) capturedErrors.shift();
  };
  const onWindowError = ev => {
    pushCapturedError(ev?.error?.stack || ev?.message || 'Window error');
  };
  const onWindowRejection = ev => {
    const r = ev?.reason;
    pushCapturedError(r?.stack || r?.message || String(r || 'Unhandled rejection'));
  };
  window.addEventListener('error', onWindowError);
  window.addEventListener('unhandledrejection', onWindowRejection);

  // --- Subsystems ---
  let renderer = null;
  try {
    renderer = new WebGL2Live2DRenderer(canvas);
  } catch (err) {
    console.error('[viewport-2d] WebGL2 init failed:', err);
    pushCapturedError(err?.message || String(err));
    statusDot.classList.add('warn');
    statusText.textContent = tr('WebGL2 初始化失败', 'WebGL2 Unavailable');
  }

  const physics = new PhysicsSolver();
  const faceTracker = new FaceTracker();
  const lipSync = new AudioLipSync();

  // --- Runtime State ---
  let activeBundle = null;
  let activeProjectSource = null; // tracks current project rig node/path for saving tweaks & VTS export
  let lastProjectStamp = '';
  let userLoadedCustom = false; // prevents sync() from overwriting Demo/ZIP when project has no rig
  let destroyed = false;
  let paused = false;
  let rafId = 0;
  let lastFrameTs = 0;
  let clockSec = 0;
  let fpsFrames = 0;
  let fpsLastCheck = performance.now();

  let controlMode = 'mouse'; // 'mouse' | 'camera' | 'auto' | 'manual'
  let deterministicMode = false;
  let activeExpressionId = null;
  let activeMotionId = null;
  let motionClock = 0;
  let lightFollowMouse = false;
  let obsCleanMode = false;
  let obsFadeTimer = null;
  let exporting = false;
  let selectedLayerId = null;
  let rigTweaksDirty = false;
  const editedLayerPngs = new Map();
  const editedHeadMorphPngs = new Map();
  let activePixelTarget = null;
  let editRevision = 0;
  let syncRevision = 0;
  let layerOrigSnapshot = new Map(); // layerId -> { depth, pivot: {x,y}, zIndex }
  let soloLayerId = null;
  const tempLayerOpacities = new Map();

  // Parameter maps
  let paramDefs = [];
  let paramDefById = new Map();
  let paramDefaults = {};
  let manualParams = {};
  let currentParams = {};
  let exprSmoothed = {};
  let variantOverrides = {};
  let sliderInputsById = new Map(); // paramId -> { range, valEl }
  let lastSliderSyncTs = 0;

  // Mouse & blink tracking
  let mouseNormX = 0;
  let mouseNormY = 0;
  let smoothMouseX = 0;
  let smoothMouseY = 0;
  let nextBlinkAt = 2.6;
  let blinkElapsed = -1;

  // --- Bilingual Strings ---
  const I18N_MAP = {
    modeMouse: ['🖱️ 鼠标', '🖱️ Mouse'],
    modeCamera: ['📷 面捕', '📷 Face'],
    modeAuto: ['🤖 自动', '🤖 Auto'],
    modeManual: ['🎛️ 手动', '🎛️ Manual'],
    secLipSync: ['语音口型', 'Lip Sync'],
    secBackground: ['舞台背景', 'Background'],
    lipMic: ['🎤 麦克风口型', '🎤 Mic LipSync'],
    lipDemo: ['🗣️ 口型演示', '🗣️ Demo Speech'],
    viewStage: ['舞台', 'Stage'],
    viewExploded: ['3D炸裂', '3D Explode'],
    viewMesh: ['网格', 'Mesh'],
    bgStudio: ['深色', 'Studio'],
    bgChecker: ['棋盘', 'Checker'],
    bgGreen: ['绿幕', 'Green'],
    bgBlue: ['蓝幕', 'Blue'],
    bgTrans: ['透明', 'Clear'],
    obsClean: ['📺 OBS', '📺 OBS'],
    obsExitHint: ['OBS 纯净模式 · 按 Esc 退出', 'OBS Clean Mode · Press Esc to Exit'],
    flipXShort: [LIVE2D_STUDIO_I18N.flipXShort.zh, LIVE2D_STUDIO_I18N.flipXShort.en],
    moreTools: [LIVE2D_STUDIO_I18N.moreTools.zh, LIVE2D_STUDIO_I18N.moreTools.en],
    explodedHint: [LIVE2D_STUDIO_I18N.explodedHint.zh, LIVE2D_STUDIO_I18N.explodedHint.en],
    srcDemo: ['✨ 演示', '✨ Demo'],
    srcZip: ['📂 ZIP', '📂 ZIP'],
    srcCapture3D: ['🧊 从 3D 视口采样转头', '🧊 Capture 3D Head Views'],
    camMirror: ['镜像', 'Mirror'],
    emptyTitle: ['2.5D / Live2D 实时皮套视口已就绪', '2.5D / Live2D Real-Time Viewport Ready'],
    emptyDesc: [
      '当前工程尚未接入已绑定的 2.5D 皮套节点。你可以立即加载内置「灵蝶看板娘 Lumi」体验 60fps 鼠标追踪、离线 MediaPipe 真面捕、语音口型、3D 亚克力分层炸裂与透明动态 WebP 导出，或直接拖入本地 Kinetic2D ZIP 包！',
      'No rigged 2.5D avatar is connected in this project yet. Launch the built-in Lumi demo mascot to try 60fps tracking, offline MediaPipe face capture, voice lipsync, 3D acrylic cel-sheet explosion, and transparent Animated WebP export—or drop a Kinetic2D ZIP here!',
    ],
    emptyDemoBtn: ['✨ 立即加载内置演示皮套', '✨ Load Built-in Demo Avatar'],
    emptyZipBtn: ['📂 导入本地 2.5D ZIP', '📂 Import Local 2.5D ZIP'],
    emptyBackBtn: ['← 返回节点画布', '← Back to Node Canvas'],
    btnExportVts: [LIVE2D_STUDIO_I18N.btnExportVts.zh, LIVE2D_STUDIO_I18N.btnExportVts.en],
    btnExportPsd: ['📦 导出 Cubism PSD', '📦 Export Cubism PSD'],
    btnExportAnim: ['🎬 导出透明动图', '🎬 Export Anim'],
    btnStickerPng: [LIVE2D_STUDIO_I18N.btnStickerPng.zh, LIVE2D_STUDIO_I18N.btnStickerPng.en],
    btnMascotHtml: [LIVE2D_STUDIO_I18N.btnMascotHtml.zh, LIVE2D_STUDIO_I18N.btnMascotHtml.en],
    expFormat: ['导出格式', 'Format'],
    expSize: ['最大边长', 'Max Size'],
    expDuration: ['时长 (秒)', 'Duration (s)'],
    expFps: ['帧率', 'Frame Rate'],
    btnStartExport: ['⬇ 开始渲染并下载', '⬇ Render & Download'],
    secExpressions: ['🎭 快捷表情预设', '🎭 Expression Presets'],
    secMotions: ['💃 循环动作与形态', '💃 Motions & Variants'],
    secLighting: ['💡 2.5D 法线打光与阴影', '💡 2.5D Lighting & Shadows'],
    lightKey: ['主光', 'Key'],
    lightRim: ['轮廓光', 'Rim'],
    lightFollowMouse: ['光源跟随鼠标', 'Light Follows Mouse'],
    toggleShadows: ['实时投射阴影', 'Cast Shadows'],
    toggleHeadMorph: ['多视角光流转头', 'Multi-View Morph'],
    btnResetCam: ['复位视角', 'Reset View'],
    secParams: ['🎛️ 参数滑块调试', '🎛️ Rig Parameters'],
    secLayers: ['📚 图层显隐与微调', '📚 Layers & Tweaks'],
    layerEditorEmpty: [LIVE2D_STUDIO_I18N.layerEditorEmpty.zh, LIVE2D_STUDIO_I18N.layerEditorEmpty.en],
    layerDepth: [LIVE2D_STUDIO_I18N.layerDepth.zh, LIVE2D_STUDIO_I18N.layerDepth.en],
    layerPivotX: [LIVE2D_STUDIO_I18N.layerPivotX.zh, LIVE2D_STUDIO_I18N.layerPivotX.en],
    layerPivotY: [LIVE2D_STUDIO_I18N.layerPivotY.zh, LIVE2D_STUDIO_I18N.layerPivotY.en],
    layerZIndex: [LIVE2D_STUDIO_I18N.layerZIndex.zh, LIVE2D_STUDIO_I18N.layerZIndex.en],
    layerResetOne: [LIVE2D_STUDIO_I18N.layerResetOne.zh, LIVE2D_STUDIO_I18N.layerResetOne.en],
    pixelOpen: [LIVE2D_STUDIO_I18N.pixelOpen.zh, LIVE2D_STUDIO_I18N.pixelOpen.en],
    btnSaveRigTweaks: [LIVE2D_STUDIO_I18N.btnSaveRigTweaks.zh, LIVE2D_STUDIO_I18N.btnSaveRigTweaks.en],
    btnReset: ['重置', 'Reset'],
    btnStop: ['停止', 'Stop'],
    btnResetParams: ['重置全部参数', 'Reset All'],
    btnShowAllLayers: ['全部显示', 'Show All'],
    seeThrough: [LIVE2D_STUDIO_I18N.seeThrough.zh, LIVE2D_STUDIO_I18N.seeThrough.en],
    seeThroughLash: [LIVE2D_STUDIO_I18N.seeThroughLash.zh, LIVE2D_STUDIO_I18N.seeThroughLash.en],
    secHeadMorphViews: [LIVE2D_STUDIO_I18N.secHeadMorphViews.zh, LIVE2D_STUDIO_I18N.secHeadMorphViews.en],
    debugColor: [LIVE2D_STUDIO_I18N.debugColor.zh, LIVE2D_STUDIO_I18N.debugColor.en],
    debugNormals: [LIVE2D_STUDIO_I18N.debugNormals.zh, LIVE2D_STUDIO_I18N.debugNormals.en],
    debugDepth: [LIVE2D_STUDIO_I18N.debugDepth.zh, LIVE2D_STUDIO_I18N.debugDepth.en],
    secRenderDebug: [LIVE2D_STUDIO_I18N.secRenderDebug.zh, LIVE2D_STUDIO_I18N.secRenderDebug.en],
    pickTitle: [LIVE2D_STUDIO_I18N.pickTitle.zh, LIVE2D_STUDIO_I18N.pickTitle.en],
    pickEmpty: [LIVE2D_STUDIO_I18N.pickEmpty.zh, LIVE2D_STUDIO_I18N.pickEmpty.en],
    pickClose: [LIVE2D_STUDIO_I18N.pickClose.zh, LIVE2D_STUDIO_I18N.pickClose.en],
    layerSolo: [LIVE2D_STUDIO_I18N.layerSolo.zh, LIVE2D_STUDIO_I18N.layerSolo.en],
    layerOpacityTitle: [LIVE2D_STUDIO_I18N.layerOpacityTitle.zh, LIVE2D_STUDIO_I18N.layerOpacityTitle.en],
    sliderResetHint: [LIVE2D_STUDIO_I18N.sliderResetHint.zh, LIVE2D_STUDIO_I18N.sliderResetHint.en],
  };

  function refreshLabels() {
    for (const [key, [zh, en]] of Object.entries(I18N_MAP)) {
      const text = tr(zh, en);
      for (const el of root.querySelectorAll(`[data-i18n-2d="${key}"]`)) {
        el.textContent = text;
      }
    }
    // Title-only hints (elements whose visible label comes from another key)
    seeThroughBtn.title = tr(LIVE2D_STUDIO_I18N.seeThroughTitle.zh, LIVE2D_STUDIO_I18N.seeThroughTitle.en);
    seeThroughLashLabel.title = tr(LIVE2D_STUDIO_I18N.seeThroughLashTitle.zh, LIVE2D_STUDIO_I18N.seeThroughLashTitle.en);
    pickTitle.textContent = tr(LIVE2D_STUDIO_I18N.pickTitle.zh, LIVE2D_STUDIO_I18N.pickTitle.en);
    pickCloseBtn.title = tr(LIVE2D_STUDIO_I18N.pickClose.zh, LIVE2D_STUDIO_I18N.pickClose.en);
    pickCloseBtn.setAttribute('aria-label', tr(LIVE2D_STUDIO_I18N.pickClose.zh, LIVE2D_STUDIO_I18N.pickClose.en));
    for (const row of layersContainer.querySelectorAll('.vp2d-layer-row')) {
      const soloBtn = row.querySelector('.vp2d-solo-btn');
      if (soloBtn) soloBtn.title = tr(LIVE2D_STUDIO_I18N.layerSolo.zh, LIVE2D_STUDIO_I18N.layerSolo.en);
      const opacityRange = row.querySelector('.vp2d-layer-opacity-range');
      if (opacityRange) opacityRange.title = tr(LIVE2D_STUDIO_I18N.layerOpacityTitle.zh, LIVE2D_STUDIO_I18N.layerOpacityTitle.en);
    }
    for (const range of paramsContainer.querySelectorAll('input[type="range"]')) {
      range.title = tr(LIVE2D_STUDIO_I18N.sliderResetHint.zh, LIVE2D_STUDIO_I18N.sliderResetHint.en);
    }
    updateLightingUI();
    updateCharacterSummaryUI();
    rebuildHeadViewsList();
    refreshSaveLabel();
    pixelEditor.refreshLabels();
  }

  function setStatus(text, isWarn = false) {
    statusText.textContent = text;
    statusDot.classList.toggle('warn', Boolean(isWarn));
  }

  function updateLightingUI() {
    if (!renderer) return;
    const hasNorm = renderer.hasNormalMap();
    const enabled = Boolean(renderer.lighting.enabled && hasNorm);
    lightToggleBtn.disabled = !hasNorm;
    lightToggleBtn.classList.toggle('active', enabled);
    lightToggleBtn.textContent = !hasNorm
      ? tr('无法线图', 'No Normal Map')
      : enabled
        ? tr('打光: 开', 'Light: ON')
        : tr('打光: 关', 'Light: OFF');
    lightControls.style.opacity = hasNorm ? (enabled ? '1' : '0.52') : '0.35';
    lightControls.style.pointerEvents = hasNorm ? 'auto' : 'none';

    const azRad = (renderer.lighting.azimuth * Math.PI) / 180;
    const elevNorm = clamp((85 - renderer.lighting.elevation) / 75, 0.1, 0.92);
    const r = elevNorm * 32;
    const dotX = 39 + Math.sin(azRad) * r;
    const dotY = 39 - Math.cos(azRad) * r;
    lightDot.style.left = `${dotX.toFixed(1)}px`;
    lightDot.style.top = `${dotY.toFixed(1)}px`;
    lightIntensityInput.value = String(renderer.lighting.intensity);
    lightIntensityVal.textContent = renderer.lighting.intensity.toFixed(2);
    rimIntensityInput.value = String(renderer.lighting.rimIntensity);
    rimIntensityVal.textContent = renderer.lighting.rimIntensity.toFixed(2);

    shadowToggleBtn.classList.toggle('active', renderer.enableCastShadows);
    headMorphToggleBtn.hidden = !renderer.hasHeadMorph();
    headMorphToggleBtn.classList.toggle('active', renderer.enableHeadMorph);
  }

  function updateCharacterSummaryUI() {
    if (!activeBundle?.rig) {
      charNameEl.textContent = tr('未加载皮套', 'No Avatar Loaded');
      charMetaEl.textContent = tr('支持 Kinetic2D Rig v1.0 / Live2D 分层', 'Supports Kinetic2D Rig v1.0');
      auditBadgeEl.textContent = '--/100';
      auditBadgeEl.classList.remove('warn');
      layersSummaryLabel.textContent = tr('📚 图层显隐列表 (0)', '📚 Layers (0)');
      return;
    }
    const rig = activeBundle.rig;
    const layerCount = rig.layers?.length || 0;
    const boneCount = rig.bones?.length || 0;
    const paramCount = rig.parameters?.length || 0;
    charNameEl.textContent = rig.name || activeBundle.sourceLabel || '2.5D Avatar';
    charMetaEl.textContent = tr(
      `${layerCount} 图层 · ${boneCount} 骨骼 · ${paramCount} 参数${renderer?.hasHeadMorph() ? ' · 多视角光流' : ''}`,
      `${layerCount} layers · ${boneCount} bones · ${paramCount} params${renderer?.hasHeadMorph() ? ' · Multi-View' : ''}`
    );
    const score = Number.isFinite(activeBundle.audit?.score) ? activeBundle.audit.score : 100;
    auditBadgeEl.textContent = `${Math.round(score)}/100`;
    auditBadgeEl.classList.toggle('warn', score < 80);
    layersSummaryLabel.textContent = tr(`📚 图层显隐与微调 (${layerCount})`, `📚 Layers & Tweaks (${layerCount})`);
  }

  function refreshSaveLabel() {
    saveRigTweaksBtn.textContent = studioText((editedLayerPngs.size || editedHeadMorphPngs.size)
      ? (userLoadedCustom ? 'pixelExport' : 'pixelSave') : 'btnSaveRigTweaks');
  }

  function markRigTweaksDirty(dirty = true) {
    editRevision++;
    rigTweaksDirty = Boolean(dirty);
    saveRigTweaksBtn.classList.toggle('amber', rigTweaksDirty);
    refreshSaveLabel();
  }

  const HEAD_VIEW_LABEL_KEYS = {
    front: 'headViewFront',
    left: 'headViewLeft',
    right: 'headViewRight',
    up: 'headViewUp',
    down: 'headViewDown',
  };

  function headViewDisplayLabel(viewName) {
    const key = HEAD_VIEW_LABEL_KEYS[viewName];
    return key ? studioText(key) : String(viewName || '');
  }

  const pixelEditor = createLayerPixelEditorModal({
    tr,
    async onApply({ layerId, canvas: editedCanvas, pngBytes }) {
      const target = activePixelTarget;
      if (target?.kind === 'headMorph') {
        const viewName = target.viewName;
        if (!activeBundle?.headMorphImages || !renderer?.updateHeadMorphViewTexture(viewName, editedCanvas)) {
          throw new Error(studioText('pixelUnavailable'));
        }
        activeBundle.headMorphImages[viewName] = editedCanvas;
        editedHeadMorphPngs.set(viewName, pngBytes);
        markRigTweaksDirty(true);
        renderer.render(currentParams, { deterministic: deterministicMode });
      } else {
        if (!activeBundle || !renderer?.updateLayerTexture(layerId, editedCanvas)) {
          throw new Error(studioText('pixelUnavailable'));
        }
        activeBundle.layerImages.set(layerId, editedCanvas);
        editedLayerPngs.set(layerId, pngBytes);
        markRigTweaksDirty(true);
        renderer.render(currentParams, { deterministic: deterministicMode });
        if (lastPickPoint) {
          const { x, y } = lastPickPoint;
          renderPickOverlay(renderer.pickLayersAtCanvasPoint(x, y), lastPickPoint);
        }
      }
      if (userLoadedCustom) {
        notify(studioText('pixelStandalone'), 4200);
        return;
      }
      saveRigTweaksBtn.disabled = true;
      try {
        const saved = await saveRigTweaksToProject({ silent: true });
        notify(studioText(saved ? 'pixelSaved' : 'pixelApplied'), 4200);
      } catch (error) {
        console.warn('[viewport-2d] Auto-save after pixel retouch failed:', error);
        notify(studioText('pixelSaveFailed') + (error?.message ? ' ' + error.message : ''), 4800);
      } finally {
        saveRigTweaksBtn.disabled = false;
      }
    },
    onDownload({ layerId, blob }) {
      const name = String(layerId).replace(/[^\p{L}\p{N}_-]+/gu, '_').slice(0, 80);
      downloadBlob(blob, (name || 'layer') + '.png');
    },
  });

  function openPixelEditor(layerId) {
    if (destroyed || exporting || pixelEditor.isOpen) return false;
    const layer = activeBundle?.rig?.layers?.find(l => l.id === layerId);
    const image = layer && (activeBundle.layerImages.get(layerId) || activeBundle.layerImages.get(layer.src));
    try {
      if (image) {
        activePixelTarget = { kind: 'layer', layerId };
        if (pixelEditor.open({ layerId, layerName: layer.name || layerId, image })) return true;
      }
    } catch (error) {
      console.warn('[viewport-2d] Pixel editor:', error);
    }
    activePixelTarget = null;
    notify(studioText('pixelUnavailable'));
    return false;
  }

  function openHeadMorphPixelEditor(viewName) {
    if (destroyed || exporting || pixelEditor.isOpen) return false;
    const key = String(viewName || '').trim();
    const valid = key === 'front' || HEAD_VIEW_NAMES.includes(key);
    const image = valid ? activeBundle?.headMorphImages?.[key] : null;
    const hasView = key === 'front' ? Boolean(image) : Boolean(image && activeBundle?.headMorph?.data?.views?.[key]);
    try {
      if (hasView && image) {
        activePixelTarget = { kind: 'headMorph', viewName: key };
        const label = `head_${key}.png (${headViewDisplayLabel(key)})`;
        if (pixelEditor.open({ layerId: `head_${key}`, layerName: label, image })) return true;
      }
    } catch (error) {
      console.warn('[viewport-2d] Head morph pixel editor:', error);
    }
    activePixelTarget = null;
    notify(studioText('pixelUnavailable'));
    return false;
  }
  root.querySelector('#vp2dEditPixelsBtn').onclick = () => openPixelEditor(selectedLayerId);

  function pixelButton(layerId) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'vp2d-btn sm vp2d-pixel-open';
    btn.setAttribute('data-i18n-2d', 'pixelOpen');
    btn.textContent = studioText('pixelOpen');
    btn.addEventListener('click', ev => {
      ev.stopPropagation();
      openPixelEditor(layerId);
    });
    return btn;
  }

  function refreshLayerEditorUI() {
    const rig = activeBundle?.rig;
    const layer = rig?.layers?.find(l => l.id === selectedLayerId) || null;
    if (!layer) {
      layerEditorEmpty.hidden = false;
      layerEditorFields.hidden = true;
      return;
    }
    const cw = rig.canvas?.width || 1024;
    const ch = rig.canvas?.height || 1024;
    const depth = clamp(Number(layer.depth) || 0, -1, 1);
    const pvX = Number.isFinite(layer.pivot?.x)
      ? layer.pivot.x
      : (layer.bbox ? layer.bbox.x + layer.bbox.width * 0.5 : cw * 0.5);
    const pvY = Number.isFinite(layer.pivot?.y)
      ? layer.pivot.y
      : (layer.bbox ? layer.bbox.y + layer.bbox.height * 0.5 : ch * 0.5);
    const zVal = Number.isFinite(layer.zIndex) ? layer.zIndex : 0;

    layerEditorEmpty.hidden = true;
    layerEditorFields.hidden = false;
    layerEditName.textContent = `${layer.name || layer.id} (${layer.id})`;
    layerDepthRange.value = String(depth);
    layerDepthVal.textContent = depth.toFixed(2);
    layerPivotXRange.max = String(Math.round(cw));
    layerPivotXRange.value = String(Math.round(clamp(pvX, 0, cw)));
    layerPivotXVal.textContent = String(Math.round(pvX));
    layerPivotYRange.max = String(Math.round(ch));
    layerPivotYRange.value = String(Math.round(clamp(pvY, 0, ch)));
    layerPivotYVal.textContent = String(Math.round(pvY));
    layerZInput.value = String(zVal);
  }

  function rebuildLayerListOnly() {
    const rig = activeBundle?.rig;
    layersContainer.innerHTML = '';
    const sortedTopDown = [...(rig?.layers || [])].sort((a, b) => (b.zIndex ?? 0) - (a.zIndex ?? 0));
    for (const layer of sortedTopDown) {
      const row = document.createElement('div');
      const isVis = renderer ? renderer.isLayerVisible(layer.id) : true;
      const isSel = layer.id === selectedLayerId;
      const isSolo = soloLayerId === layer.id;
      row.className = `vp2d-layer-row${isVis ? '' : ' hidden-layer'}${isSel ? ' selected' : ''}${isSolo ? ' solo-active' : ''}`;
      row.dataset.layerId = layer.id;

      const meta = document.createElement('div');
      meta.className = 'vp2d-layer-meta';
      const nameSpan = document.createElement('span');
      nameSpan.className = 'vp2d-layer-name';
      nameSpan.textContent = layer.name || layer.id;
      nameSpan.title = `${layer.id} (z=${layer.zIndex ?? 0}, d=${(Number(layer.depth) || 0).toFixed(2)})`;
      meta.appendChild(nameSpan);

      const badge = document.createElement('span');
      badge.className = 'vp2d-layer-badge';
      badge.textContent = `z${layer.zIndex ?? 0} d${(Number(layer.depth) || 0).toFixed(2)}`;
      meta.appendChild(badge);

      if (layer.clipTo) {
        const tag = document.createElement('span');
        tag.className = 'vp2d-layer-tag';
        tag.textContent = `✂ ${layer.clipTo}`;
        meta.appendChild(tag);
      }

      const actions = document.createElement('div');
      actions.className = 'vp2d-layer-actions';

      const soloBtn = document.createElement('button');
      soloBtn.type = 'button';
      soloBtn.className = `vp2d-solo-btn${isSolo ? ' active' : ''}`;
      soloBtn.textContent = 'S';
      soloBtn.title = tr(LIVE2D_STUDIO_I18N.layerSolo.zh, LIVE2D_STUDIO_I18N.layerSolo.en);
      soloBtn.setAttribute('aria-pressed', String(isSolo));
      soloBtn.addEventListener('click', ev => {
        ev.stopPropagation();
        soloLayerId = soloLayerId === layer.id ? null : layer.id;
        syncLayerPreviewOverrides();
        for (const r of layersContainer.querySelectorAll('.vp2d-layer-row')) {
          const active = soloLayerId === r.dataset.layerId;
          r.classList.toggle('solo-active', active);
          const sb = r.querySelector('.vp2d-solo-btn');
          if (sb) {
            sb.classList.toggle('active', active);
            sb.setAttribute('aria-pressed', String(active));
          }
        }
      });

      const opacityWrap = document.createElement('div');
      opacityWrap.className = 'vp2d-layer-opacity-wrap';
      const opacityRange = document.createElement('input');
      opacityRange.type = 'range';
      opacityRange.className = 'vp2d-layer-opacity-range';
      opacityRange.min = '0';
      opacityRange.max = '1';
      opacityRange.step = '0.05';
      opacityRange.value = String(tempLayerOpacities.has(layer.id) ? tempLayerOpacities.get(layer.id) : 1);
      opacityRange.title = tr(LIVE2D_STUDIO_I18N.layerOpacityTitle.zh, LIVE2D_STUDIO_I18N.layerOpacityTitle.en);
      const opacityVal = document.createElement('span');
      opacityVal.className = 'vp2d-layer-opacity-val';
      opacityVal.textContent = `${Math.round(Number(opacityRange.value) * 100)}%`;
      opacityRange.addEventListener('pointerdown', ev => ev.stopPropagation());
      opacityRange.addEventListener('click', ev => ev.stopPropagation());
      opacityRange.addEventListener('input', ev => {
        ev.stopPropagation();
        const v = clamp(Number(opacityRange.value), 0, 1);
        if (!Number.isFinite(v)) return;
        if (v >= 0.999) tempLayerOpacities.delete(layer.id);
        else tempLayerOpacities.set(layer.id, v);
        opacityVal.textContent = `${Math.round(v * 100)}%`;
        syncLayerPreviewOverrides();
      });
      opacityRange.addEventListener('dblclick', ev => {
        ev.stopPropagation();
        ev.preventDefault();
        tempLayerOpacities.delete(layer.id);
        opacityRange.value = '1';
        opacityVal.textContent = '100%';
        syncLayerPreviewOverrides();
      });
      opacityWrap.append(opacityRange, opacityVal);

      const eyeBtn = document.createElement('button');
      eyeBtn.type = 'button';
      eyeBtn.className = 'vp2d-eye-btn';
      eyeBtn.textContent = isVis ? '👁' : '🚫';
      eyeBtn.onclick = ev => {
        ev.stopPropagation();
        if (!renderer) return;
        const nextVis = !renderer.isLayerVisible(layer.id);
        renderer.setLayerVisible(layer.id, nextVis);
        row.classList.toggle('hidden-layer', !nextVis);
        eyeBtn.textContent = nextVis ? '👁' : '🚫';
      };

      actions.append(pixelButton(layer.id), soloBtn, opacityWrap, eyeBtn);
      row.addEventListener('click', ev => {
        if (ev.target && ev.target.closest && ev.target.closest('.vp2d-layer-actions')) return;
        selectedLayerId = layer.id;
        for (const r of layersContainer.querySelectorAll('.vp2d-layer-row')) {
          r.classList.toggle('selected', r.dataset.layerId === selectedLayerId);
        }
        refreshLayerEditorUI();
      });
      row.append(meta, actions);
      layersContainer.appendChild(row);
    }
    refreshLayerEditorUI();
    rebuildHeadViewsList();
  }

  function getEditableHeadMorphViews() {
    if (!activeBundle?.headMorph || !activeBundle?.headMorphImages) return [];
    const views = [];
    for (const vn of ['front', ...HEAD_VIEW_NAMES]) {
      const img = activeBundle.headMorphImages[vn];
      if (!img) continue;
      if (vn === 'front' || activeBundle.headMorph.data?.views?.[vn]) {
        views.push(vn);
      }
    }
    return views;
  }

  function rebuildHeadViewsList() {
    headViewsContainer.innerHTML = '';
    const views = getEditableHeadMorphViews();
    if (!views.length) {
      headViewsGroup.hidden = true;
      return;
    }
    headViewsGroup.hidden = false;
    headViewsLabel.textContent = `${studioText('secHeadMorphViews')} (${views.length})`;
    for (const vn of views) {
      const row = document.createElement('div');
      row.className = 'vp2d-head-view-row';
      row.dataset.headView = vn;

      const meta = document.createElement('div');
      meta.className = 'vp2d-head-view-meta';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'vp2d-layer-name';
      nameSpan.textContent = `head_${vn}.png`;

      const badge = document.createElement('span');
      badge.className = 'vp2d-layer-badge';
      badge.textContent = headViewDisplayLabel(vn);

      meta.append(nameSpan, badge);

      const editBtn = document.createElement('button');
      editBtn.type = 'button';
      editBtn.className = 'vp2d-btn sm vp2d-pixel-open';
      editBtn.setAttribute('data-i18n-2d', 'pixelOpen');
      editBtn.textContent = studioText('pixelOpen');
      editBtn.addEventListener('click', ev => {
        ev.stopPropagation();
        openHeadMorphPixelEditor(vn);
      });

      row.append(meta, editBtn);
      headViewsContainer.appendChild(row);
    }
  }

  function syncLayerPreviewOverrides() {
    renderer?.setLayerPreviewOverrides({ soloLayerId, opacityMultipliers: tempLayerOpacities });
    if (paused || deterministicMode) renderer?.render(currentParams);
  }

  function setSeeThroughUI(enabled) {
    if (!renderer) return;
    const next = Boolean(enabled);
    renderer.setSeeThrough(next);
    seeThroughBtn.classList.toggle('active', next);
    seeThroughBtn.setAttribute('aria-pressed', String(next));
    if (paused || deterministicMode) renderer.render(currentParams);
  }

  function setSeeThroughLashUI(enabled) {
    if (!renderer) return;
    const next = Boolean(enabled);
    renderer.setSeeThroughLash(next);
    seeThroughLashCb.checked = next;
    if (paused || deterministicMode) renderer.render(currentParams);
  }

  function setDebugChannelUI(ch) {
    if (!renderer) return;
    const norm = (ch === 'normals' || ch === 'depth') ? ch : 'color';
    renderer.setDebugChannel(norm);
    for (const btn of root.querySelectorAll('[data-debug-channel]')) {
      btn.classList.toggle('active-debug', btn.dataset.debugChannel === norm);
    }
    if (paused || deterministicMode) renderer.render(currentParams);
  }

  function rebuildInspectorLists() {
    const rig = activeBundle?.rig;
    // 1. Expressions
    exprGrid.innerHTML = '';
    const exprs = rig?.expressions || [];
    exprCard.hidden = !exprs.length;
    for (const ex of exprs) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `vp2d-chip${activeExpressionId === ex.id ? ' active' : ''}`;
      btn.dataset.exprId = ex.id;
      const exprLabel = document.createElement('span');
      exprLabel.textContent = String(ex.name || ex.id || '');
      btn.appendChild(exprLabel);
      if (ex.hotkey) {
        const hotkeySpan = document.createElement('span');
        hotkeySpan.className = 'vp2d-kbd';
        hotkeySpan.textContent = String(ex.hotkey);
        btn.appendChild(hotkeySpan);
      }
      btn.onclick = () => {
        activeExpressionId = activeExpressionId === ex.id ? null : ex.id;
        syncExpressionChips();
      };
      exprGrid.appendChild(btn);
    }

    // 2. Motions & Variant Toggle
    motionGrid.innerHTML = '';
    const motions = rig?.motions || [];
    for (const m of motions) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `vp2d-chip${activeMotionId === m.id ? ' active' : ''}`;
      btn.dataset.motionId = m.id;
      const motionLabel = document.createElement('span');
      motionLabel.textContent = `▶ ${String(m.name || m.id || '')}`;
      const rawDur = Number(m.duration);
      const safeDur = Number.isFinite(rawDur) && rawDur > 0 ? rawDur : 2;
      const motionDur = document.createElement('span');
      motionDur.className = 'vp2d-kbd';
      motionDur.textContent = `${safeDur.toFixed(1)}s`;
      btn.append(motionLabel, motionDur);
      btn.onclick = () => {
        if (activeMotionId === m.id) {
          activeMotionId = null;
        } else {
          activeMotionId = m.id;
          motionClock = 0;
        }
        syncMotionChips();
      };
      motionGrid.appendChild(btn);
    }

    const vt = rig?.variantToggle;
    if (vt && Array.isArray(vt.options) && vt.options.length) {
      variantWrap.hidden = false;
      variantLabel.textContent = vt.label || vt.param;
      variantBtns.innerHTML = '';
      for (const opt of vt.options) {
        const b = document.createElement('button');
        b.type = 'button';
        const curVal = variantOverrides[vt.param] ?? paramDefaults[vt.param] ?? opt.value;
        b.className = `vp2d-btn sm${Math.abs(curVal - opt.value) < 0.01 ? ' active' : ''}`;
        b.textContent = opt.label || opt.id;
        b.onclick = () => {
          variantOverrides[vt.param] = opt.value;
          manualParams[vt.param] = opt.value;
          for (const sib of variantBtns.children) sib.classList.remove('active');
          b.classList.add('active');
        };
        variantBtns.appendChild(b);
      }
    } else {
      variantWrap.hidden = true;
    }
    motionCard.hidden = !motions.length && variantWrap.hidden;

    // 3. Parameter Sliders grouped by parameterGroups
    paramsContainer.innerHTML = '';
    sliderInputsById.clear();
    const groupsOrder = Array.isArray(rig?.parameterGroups) && rig.parameterGroups.length
      ? rig.parameterGroups
      : ['Head', 'Eyes', 'Brows', 'Mouth', 'Body', 'Physics', 'Extras'];

    const grouped = new Map();
    for (const g of groupsOrder) grouped.set(g, []);
    for (const p of paramDefs) {
      const g = p.group || 'Extras';
      if (!grouped.has(g)) grouped.set(g, []);
      grouped.get(g).push(p);
    }

    for (const [groupName, list] of grouped.entries()) {
      if (!list.length) continue;
      const title = document.createElement('div');
      title.className = 'vp2d-param-group-title';
      title.textContent = groupName;
      paramsContainer.appendChild(title);

      for (const p of list) {
        const row = document.createElement('label');
        row.className = 'vp2d-slider-row';
        const lbl = document.createElement('span');
        lbl.className = 'vp2d-slider-label';
        lbl.textContent = p.name || p.id;
        lbl.title = p.id;

        const range = document.createElement('input');
        range.type = 'range';
        range.min = String(p.min);
        range.max = String(p.max);
        range.step = String(p.step || (Math.abs(p.max - p.min) > 10 ? 0.5 : 0.02));
        range.value = String(manualParams[p.id] ?? p.default ?? 0);

        const valEl = document.createElement('span');
        valEl.className = 'vp2d-slider-val';
        valEl.textContent = Number(range.value).toFixed(Math.abs(p.max - p.min) > 10 ? 1 : 2);

        range.addEventListener('input', () => {
          const num = Number(range.value);
          manualParams[p.id] = num;
          if (paused || deterministicMode) {
            currentParams[p.id] = num;
            renderer?.render(currentParams);
          }
          valEl.textContent = num.toFixed(Math.abs(p.max - p.min) > 10 ? 1 : 2);
          if (controlMode !== 'manual') {
            setControlMode('manual');
          }
        });

        const resetToDefault = () => {
          const defVal = p.default ?? 0;
          range.value = String(defVal);
          manualParams[p.id] = defVal;
          // Only pin the variant-toggle parameter; clearing other overrides prevents
          // a double-click reset from freezing expressions / face tracking on that param.
          if (rig?.variantToggle?.param === p.id) {
            variantOverrides[p.id] = defVal;
            for (const sib of variantBtns.children) sib.classList.remove('active');
          }
          else delete variantOverrides[p.id];
          valEl.textContent = Number(defVal).toFixed(Math.abs(p.max - p.min) > 10 ? 1 : 2);
          if (controlMode !== 'manual') {
            setControlMode('manual');
          }
          if (paused || deterministicMode) {
            currentParams[p.id] = defVal;
            renderer?.render(currentParams);
          }
        };
        range.title = tr(LIVE2D_STUDIO_I18N.sliderResetHint.zh, LIVE2D_STUDIO_I18N.sliderResetHint.en);
        range.addEventListener('dblclick', ev => {
          ev.preventDefault();
          ev.stopPropagation();
          resetToDefault();
        });

        row.append(lbl, range, valEl);
        paramsContainer.appendChild(row);
        sliderInputsById.set(p.id, { range, valEl, decimals: Math.abs(p.max - p.min) > 10 ? 1 : 2 });
      }
    }

    // 4. Layer Visibility & Live Tweak List (topmost first for intuitive art-app ordering)
    rebuildLayerListOnly();
  }

  function syncExpressionChips() {
    for (const btn of exprGrid.querySelectorAll('[data-expr-id]')) {
      btn.classList.toggle('active', btn.dataset.exprId === activeExpressionId);
    }
  }

  function syncMotionChips() {
    for (const btn of motionGrid.querySelectorAll('[data-motion-id]')) {
      btn.classList.toggle('active', btn.dataset.motionId === activeMotionId);
    }
  }

  async function loadRigBundle(input, projectSource = null) {
    if (!renderer) {
      notify(tr('当前浏览器不支持 WebGL2，无法渲染 2.5D 皮套', 'WebGL2 is unavailable in this browser'));
      return;
    }

    let bundle = input;
    if (
      input instanceof Uint8Array ||
      input instanceof ArrayBuffer ||
      (typeof Blob !== 'undefined' && input instanceof Blob)
    ) {
      const label = input.name || 'Imported Kinetic2D ZIP';
      bundle = await unpackKinetic2DZipBundle(input, label);
    }

    if (!bundle?.rig || !bundle?.layerImages) {
      throw new Error('Invalid rig bundle passed to loadRigBundle()');
    }

    syncRevision++;
    pixelEditor.close();
    activePixelTarget = null;
    editedLayerPngs.clear();
    editedHeadMorphPngs.clear();
    activeProjectSource = projectSource;
    userLoadedCustom = !projectSource;
    lastProjectStamp = projectSource?.stamp || '';
    activeBundle = bundle;
    selectedLayerId = null;
    markRigTweaksDirty(false);
    layerOrigSnapshot = new Map();
    for (const l of bundle.rig.layers || []) {
      const pv = l.pivot || (l.bbox ? { x: l.bbox.x + l.bbox.width * 0.5, y: l.bbox.y + l.bbox.height * 0.5 } : { x: 512, y: 512 });
      layerOrigSnapshot.set(l.id, {
        depth: Number(l.depth) || 0,
        pivot: { x: pv.x, y: pv.y },
        zIndex: Number.isFinite(l.zIndex) ? l.zIndex : 0,
      });
    }
    soloLayerId = null;
    tempLayerOpacities.clear();
    hidePickOverlay();
    renderer.loadRig(bundle);
    renderer.setLayerPreviewOverrides({ soloLayerId: null, opacityMultipliers: tempLayerOpacities });
    if (renderer.getSeeThrough() !== true) {
      renderer.setSeeThrough(true);
    }
    renderer.setSeeThroughLash(false);
    renderer.setDebugChannel('color');
    seeThroughBtn.classList.toggle('active', renderer.getSeeThrough());
    seeThroughBtn.setAttribute('aria-pressed', String(renderer.getSeeThrough()));
    seeThroughLashCb.checked = renderer.getSeeThroughLash();
    for (const btn of root.querySelectorAll('[data-debug-channel]')) {
      btn.classList.toggle('active-debug', btn.dataset.debugChannel === 'color');
    }
    physics.setRules(bundle.rig.physics || []);
    physics.reset();

    paramDefs = Array.isArray(bundle.rig.parameters) ? bundle.rig.parameters : [];
    paramDefById = new Map(paramDefs.map(p => [p.id, p]));
    paramDefaults = defaultValues(bundle.rig);
    manualParams = { ...paramDefaults };
    currentParams = { ...paramDefaults };
    exprSmoothed = {};
    variantOverrides = {};
    activeExpressionId = null;
    activeMotionId = null;
    motionClock = 0;

    // Enable 2.5D normal lighting automatically on demo mascot if normalMap is available?
    // Keep it ready & off by default so colors stay pure until user clicks or tests, or turn on subtly.
    renderer.setLightingConfig({ enabled: false });

    emptyOverlay.hidden = true;
    updateCharacterSummaryUI();
    updateLightingUI();
    rebuildInspectorLists();
    resizeViewport();
    setStatus(
      tr(
        `已就绪 · ${bundle.rig.name || '2.5D 皮套'} (${bundle.rig.layers?.length || 0} 层)`,
        `Ready · ${bundle.rig.name || '2.5D Avatar'} (${bundle.rig.layers?.length || 0} layers)`
      )
    );
  }

  // --- Control Modes & Hardware Lifecycle ---
  async function setControlMode(nextMode) {
    if (nextMode === controlMode && (nextMode !== 'camera' || faceTracker.active)) return;

    // Stop camera when leaving camera mode
    if (controlMode === 'camera' && nextMode !== 'camera') {
      faceTracker.stop();
      camPreview.hidden = true;
    }

    controlMode = nextMode;
    for (const btn of root.querySelectorAll('[data-ctrl-mode]')) {
      btn.classList.toggle('active', btn.dataset.ctrlMode === controlMode);
    }

    if (nextMode === 'camera') {
      setStatus(tr('正在启动摄像头与离线 MediaPipe Face Landmarker…', 'Starting webcam & offline MediaPipe...'));
      try {
        const res = await faceTracker.start({
          videoEl: camVideo,
          mirror: true,
          onStatus: info => {
            if (info.state === 'ready') {
              camPreview.hidden = false;
              camBackendLabel.textContent = info.backend === 'mediapipe-gpu' ? 'MediaPipe GPU' : 'MediaPipe CPU';
              setStatus(tr('📷 离线 MediaPipe 真面捕运行中', '📷 Offline MediaPipe Face Tracking'));
            } else if (info.state === 'fallback') {
              camPreview.hidden = false;
              camBackendLabel.textContent = tr('轻量质心降级', 'Skin Fallback');
              setStatus(tr('⚠ MediaPipe WASM 不可用，已降级为轻量肤色质心追踪', '⚠ Fallback skin-centroid tracking'), true);
              notify(
                tr(
                  'MediaPipe 离线模型初始化受限，已优雅降级为轻量肤色质心追踪',
                  'MediaPipe WASM unavailable; gracefully fell back to lightweight skin-centroid tracking'
                ),
                4500
              );
            }
          },
        });
        if (!faceTracker.active && res?.backend === 'idle') {
          camPreview.hidden = true;
        }
      } catch (err) {
        camPreview.hidden = true;
        controlMode = 'mouse';
        for (const btn of root.querySelectorAll('[data-ctrl-mode]')) {
          btn.classList.toggle('active', btn.dataset.ctrlMode === 'mouse');
        }
        setStatus(tr('摄像头未启动（已切回鼠标跟随）', 'Camera unavailable (Mouse mode)'), true);
        notify(
          tr(`摄像头启动失败：${err.message || err}`, `Camera error: ${err.message || err}`),
          4800
        );
      }
    } else if (nextMode === 'mouse') {
      setStatus(tr('🖱️ 鼠标实时追踪中', '🖱️ Mouse Tracking'));
    } else if (nextMode === 'auto') {
      setStatus(tr('🤖 自动独角戏演示中', '🤖 Auto Idle Performance'));
    } else if (nextMode === 'manual') {
      setStatus(tr('🎛️ 手动滑块调试模式', '🎛️ Manual Parameter Mode'));
    }
  }

  function syncLipButtons() {
    const mode = lipSync.getMode();
    micBtn.classList.toggle('active-emerald', mode === 'mic');
    demoSpeechBtn.classList.toggle('active-emerald', mode === 'demo');
    lipMeter.hidden = mode === 'off';
  }

  async function toggleMicLipSync() {
    if (lipSync.getMode() === 'mic') {
      lipSync.stop();
      syncLipButtons();
      return;
    }
    try {
      await lipSync.startMic(sample => {
        lipMeterFill.style.width = `${Math.round(clamp(sample.mouthOpenY * 100, 0, 100))}%`;
      });
      syncLipButtons();
      notify(tr('🎤 已开启麦克风实时元音口型 (AEIOU)', '🎤 Real-time microphone vowel lip-sync enabled'));
    } catch (err) {
      lipSync.stop();
      syncLipButtons();
      notify(tr(`麦克风启动失败：${err.message || err}`, `Mic error: ${err.message || err}`), 4500);
    }
  }

  function toggleDemoSpeech() {
    if (lipSync.getMode() === 'demo') {
      lipSync.stop();
      syncLipButtons();
      return;
    }
    lipSync.startDemo(sample => {
      lipMeterFill.style.width = `${Math.round(clamp(sample.mouthOpenY * 100, 0, 100))}%`;
    });
    syncLipButtons();
    notify(tr('🗣️ 已开启演示说话口型循环', '🗣️ Synthetic AEIOU demo speech enabled'));
  }

  function setObsCleanMode(enabled) {
    obsCleanMode = Boolean(enabled);
    root.classList.toggle('obs-clean', obsCleanMode);
    obsCleanBtn.classList.toggle('active', obsCleanMode);
    obsExitBtn.hidden = !obsCleanMode;
    obsExitBtn.classList.remove('faded');
    if (obsFadeTimer) {
      clearTimeout(obsFadeTimer);
      obsFadeTimer = null;
    }
    if (obsCleanMode) {
      obsFadeTimer = setTimeout(() => obsExitBtn.classList.add('faded'), 2800);
    }
    requestAnimationFrame(() => resizeViewport());
  }

  // --- Core Parameter Evaluation (used by both live 60fps loop and offline animation exporter) ---
  function evaluateFrameParams(dt, simTime, { useAutoMotion = false, liveHardware = true } = {}) {
    const out = { ...paramDefaults };
    const setIfValid = (id, val) => {
      const def = paramDefById.get(id);
      if (def) out[id] = clamp(val, def.min, def.max);
      else out[id] = val;
    };

    // Breath oscillation
    const breath = 0.5 + 0.5 * Math.sin(simTime * 1.9);

    if (useAutoMotion) {
      // Deterministic procedural capture for animated export
      const motions = activeBundle?.rig?.motions || [];
      const clip = (activeMotionId && motions.find(m => m.id === activeMotionId)) || motions[0] || null;
      if (clip && clip.duration > 0) {
        const sampled = sampleMotion(clip, simTime % clip.duration);
        for (const [k, v] of Object.entries(sampled)) setIfValid(k, v);
      } else {
        setIfValid('ParamAngleX', Math.sin(simTime * 1.6) * 14);
        setIfValid('ParamAngleY', Math.sin(simTime * 1.1 + 0.6) * 9);
        setIfValid('ParamAngleZ', Math.sin(simTime * 0.9) * 6);
        setIfValid('ParamBodyAngleX', Math.sin(simTime * 1.6 - 0.4) * 4);
      }
      setIfValid('ParamBreath', breath);
      // Natural blink once every ~2.3s during capture
      const bp = simTime % 2.3;
      const blink = bp > 2.14 ? Math.sin(((bp - 2.14) / 0.16) * Math.PI) : 0;
      setIfValid('ParamEyeLOpen', 1 - blink);
      setIfValid('ParamEyeROpen', 1 - blink);
    } else if (controlMode === 'manual' || deterministicMode) {
      for (const p of paramDefs) {
        out[p.id] = manualParams[p.id] ?? p.default ?? 0;
      }
      for (const [k, v] of Object.entries(manualParams)) {
        if (!(k in out)) out[k] = v;
      }
    } else if (controlMode === 'camera' && liveHardware) {
      const sample = faceTracker.getLatestSample();
      for (const [k, v] of Object.entries(sample)) {
        if (k.startsWith('Param')) setIfValid(k, v);
      }
      setIfValid('ParamBreath', breath);
    } else if (controlMode === 'auto') {
      const motions = activeBundle?.rig?.motions || [];
      const clip = (activeMotionId && motions.find(m => m.id === activeMotionId)) || motions[0] || null;
      if (clip && clip.duration > 0) {
        const sampled = sampleMotion(clip, simTime % clip.duration);
        for (const [k, v] of Object.entries(sampled)) setIfValid(k, v);
      } else {
        setIfValid('ParamAngleX', Math.sin(simTime * 0.95) * 18 + Math.sin(simTime * 0.37) * 6);
        setIfValid('ParamAngleY', Math.sin(simTime * 0.72 + 0.9) * 12);
        setIfValid('ParamAngleZ', Math.sin(simTime * 0.64) * 8);
        setIfValid('ParamBodyAngleX', Math.sin(simTime * 0.95 - 0.5) * 5);
        setIfValid('ParamEyeBallX', Math.sin(simTime * 1.35) * 0.65);
        setIfValid('ParamEyeBallY', Math.sin(simTime * 0.85) * 0.4);
      }
      setIfValid('ParamBreath', breath);
    } else {
      // Mouse tracking mode (automatically mirrors X tracking sign when OBS flipX is enabled)
      const k = 1 - Math.exp(-10 * dt);
      smoothMouseX += (mouseNormX - smoothMouseX) * k;
      smoothMouseY += (mouseNormY - smoothMouseY) * k;
      const flipDir = renderer?.getFlipX?.() ? -1 : 1;
      setIfValid('ParamAngleX', smoothMouseX * 26 * flipDir);
      setIfValid('ParamAngleY', smoothMouseY * 20);
      setIfValid('ParamAngleZ', (smoothMouseX * 7.5 + Math.sin(simTime * 0.8) * 1.4) * flipDir);
      setIfValid('ParamBodyAngleX', smoothMouseX * 5.8 * flipDir);
      setIfValid('ParamEyeBallX', smoothMouseX * 0.85 * flipDir);
      setIfValid('ParamEyeBallY', smoothMouseY * 0.72);
      setIfValid('ParamBreath', breath);
    }

    // Natural autonomous blinking in mouse & auto modes (disabled in deterministic mode)
    if (!useAutoMotion && !deterministicMode && (controlMode === 'mouse' || controlMode === 'auto')) {
      if (simTime >= nextBlinkAt && blinkElapsed < 0) {
        blinkElapsed = 0;
      }
      if (blinkElapsed >= 0) {
        blinkElapsed += dt;
        const blinkDur = 0.16;
        if (blinkElapsed >= blinkDur) {
          blinkElapsed = -1;
          nextBlinkAt = simTime + 2.4 + Math.random() * 2.8;
        } else {
          const closed = Math.sin((blinkElapsed / blinkDur) * Math.PI);
          const open = clamp(1 - closed, 0, 1);
          setIfValid('ParamEyeLOpen', open);
          setIfValid('ParamEyeROpen', open);
        }
      }
    }

    // Active motion clip overlay (in mouse/manual mode when user clicks a motion button)
    if (!useAutoMotion && activeMotionId && controlMode !== 'auto') {
      const clip = (activeBundle?.rig?.motions || []).find(m => m.id === activeMotionId);
      if (clip && clip.duration > 0) {
        motionClock += dt;
        const t = clip.loop ? (motionClock % clip.duration) : Math.min(motionClock, clip.duration);
        const sampled = sampleMotion(clip, t);
        for (const [k, v] of Object.entries(sampled)) setIfValid(k, v);
        if (!clip.loop && motionClock >= clip.duration) {
          activeMotionId = null;
          syncMotionChips();
        }
      }
    }

    // Expression preset smooth blending
    const activeExpr = activeExpressionId
      ? (activeBundle?.rig?.expressions || []).find(e => e.id === activeExpressionId)
      : null;
    const exprTarget = activeExpr?.params || {};
    const exprBlend = 1 - Math.exp(-12 * dt);
    const exprKeys = new Set([...Object.keys(exprSmoothed), ...Object.keys(exprTarget)]);
    for (const k of exprKeys) {
      const targetVal = Object.prototype.hasOwnProperty.call(exprTarget, k) ? exprTarget[k] : null;
      if (targetVal !== null) {
        const cur = Object.prototype.hasOwnProperty.call(exprSmoothed, k) ? exprSmoothed[k] : (out[k] ?? 0);
        const next = cur + (targetVal - cur) * exprBlend;
        exprSmoothed[k] = next;
        setIfValid(k, next);
      } else {
        // Decay smoothly back to live base parameter
        const base = out[k] ?? 0;
        const cur = exprSmoothed[k];
        const next = cur + (base - cur) * exprBlend;
        if (Math.abs(next - base) < 0.004) {
          delete exprSmoothed[k];
        } else {
          exprSmoothed[k] = next;
          setIfValid(k, next);
        }
      }
    }

    // Live audio / demo speech lip-sync override
    if (liveHardware && lipSync.isActive()) {
      const lip = lipSync.getLatestSample();
      setIfValid('ParamMouthOpenY', clamp(lip.mouthOpenY, 0, 1));
      setIfValid('ParamMouthVowelE', clamp(lip.vowelE, 0, 1));
      setIfValid('ParamMouthVowelO', clamp(lip.vowelO, 0, 1));
      const baseForm = out.ParamMouthForm ?? 0;
      setIfValid('ParamMouthForm', clamp(baseForm * 0.4 + lip.mouthForm * 0.85, -1, 1));
    }

    // Variant toggles always apply
    for (const [k, v] of Object.entries(variantOverrides)) {
      setIfValid(k, v);
    }

    // Damped-spring physics pass
    const physOut = physics.step(dt, out);
    for (const [k, v] of Object.entries(physOut)) {
      setIfValid(k, v);
    }

    return out;
  }

  // --- Main 60fps Loop ---
  function animate(now) {
    if (destroyed || paused) {
      rafId = 0;
      return;
    }
    rafId = requestAnimationFrame(animate);

    const dt = lastFrameTs ? clamp((now - lastFrameTs) / 1000, 0.001, 0.05) : 1 / 60;
    lastFrameTs = now;
    clockSec += dt;

    // Update FPS readout every 0.5s
    fpsFrames++;
    if (now - fpsLastCheck >= 500) {
      const fps = Math.round((fpsFrames * 1000) / (now - fpsLastCheck));
      fpsText.textContent = `${fps} FPS`;
      fpsFrames = 0;
      fpsLastCheck = now;
    }

    if (!renderer || !activeBundle || exporting) return;

    if (lightFollowMouse && !deterministicMode && renderer.lighting.enabled && renderer.hasNormalMap()) {
      renderer.setLightingConfig({
        azimuth: clamp(smoothMouseX * 85, -135, 135),
        elevation: clamp(42 + smoothMouseY * 32, 12, 78),
      });
      updateLightingUI();
    }

    try {
      if (!deterministicMode) {
        currentParams = evaluateFrameParams(dt, clockSec, { liveHardware: true });
      }
      renderer.render(currentParams, { dt, deterministic: deterministicMode });
    } catch (err) {
      pushCapturedError(err?.stack || err?.message || String(err));
    }

    // Sync sliders when parameter drawer is open (throttled to ~15Hz for zero DOM overhead)
    if (paramsAccordion.open && controlMode !== 'manual' && !deterministicMode && now - lastSliderSyncTs > 65) {
      lastSliderSyncTs = now;
      for (const [id, ctl] of sliderInputsById.entries()) {
        const val = currentParams[id];
        if (val !== undefined) {
          ctl.range.value = String(val);
          ctl.valEl.textContent = val.toFixed(ctl.decimals);
        }
      }
    }
  }

  function resizeViewport() {
    if (!renderer || destroyed) return;
    const rect = stageWrap.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    renderer.resize(rect.width, rect.height);
    if (activeBundle) {
      renderer.render(currentParams);
    }
  }

  const ro = new ResizeObserver(() => resizeViewport());
  ro.observe(stageWrap);

  // --- Export Pipeline (Animated WebP / Sprite Sheet ZIP / WebM / Single PNG) ---
  async function runAnimationExport() {
    if (!renderer || !activeBundle || exporting) return;
    exporting = true;
    startExportBtn.disabled = true;
    exportProgressWrap.hidden = false;
    exportProgressFill.style.width = '4%';

    const format = exportFormatSel.value;
    const maxSize = Number(exportSizeSel.value) || 512;
    const durationSec = clamp(Number(exportDurationInput.value) || 2.5, 0.5, 10);
    const fps = Number(exportFpsSel.value) || 24;
    const safeName = (activeBundle.rig.name || 'avatar')
      .replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, '_')
      .slice(0, 48) || 'avatar';

    try {
      if (format === 'png') {
        const frame = renderer.captureFrameRgba(currentParams, { maxSize, transparent: true });
        exportProgressFill.style.width = '80%';
        const blob = await exportSinglePngSnapshot(frame);
        downloadBlob(blob, `${safeName}-snapshot.png`);
        exportProgressFill.style.width = '100%';
        notify(tr(`✓ 已导出高清透明快照 ${safeName}-snapshot.png`, `✓ Exported ${safeName}-snapshot.png`));
        return;
      }

      if (format === 'webm') {
        // Record live transparent WebM directly from WebGL2 canvas
        exporting = false; // keep live rAF running during MediaRecorder capture
        const prevBg = renderer.bgMode;
        renderer.setBgMode('transparent');
        const { blob } = await exportWebmVideo(canvas, {
          durationMs: Math.round(durationSec * 1000),
          fps,
          onProgress: r => {
            exportProgressFill.style.width = `${Math.round(r * 100)}%`;
          },
        });
        renderer.setBgMode(prevBg);
        downloadBlob(blob, `${safeName}.webm`);
        notify(tr(`✓ 已导出透明 WebM 视频 ${safeName}.webm`, `✓ Exported ${safeName}.webm`));
        return;
      }

      // Frame-by-frame deterministic offscreen RGBA capture for Animated WebP or Sprite Sheet
      const totalFrames = Math.max(4, Math.round(durationSec * fps));
      const dt = 1 / fps;
      const delayMs = Math.round(1000 / fps);
      const frames = [];

      // Warm up physics 0.4s so loop starts cleanly
      physics.reset();
      for (let w = 0; w < Math.round(fps * 0.4); w++) {
        evaluateFrameParams(dt, w * dt, { useAutoMotion: true, liveHardware: false });
      }

      for (let i = 0; i < totalFrames; i++) {
        const simT = i * dt;
        const params = evaluateFrameParams(dt, simT, { useAutoMotion: true, liveHardware: false });
        const captured = renderer.captureFrameRgba(params, { maxSize, transparent: true });
        frames.push({ ...captured, delayMs });
        exportProgressFill.style.width = `${Math.round(((i + 1) / totalFrames) * 55)}%`;
        if ((i & 2) === 2) await new Promise(r => setTimeout(r, 0));
      }

      if (format === 'webp') {
        const webpBlob = await encodeAnimatedWebp(frames, {
          quality: 0.9,
          fps,
          loopCount: 0,
          onProgress: r => {
            exportProgressFill.style.width = `${55 + Math.round(r * 45)}%`;
          },
        });
        downloadBlob(webpBlob, `${safeName}-animated.webp`);
        notify(tr(`✓ 已导出透明动态 WebP：${safeName}-animated.webp`, `✓ Exported ${safeName}-animated.webp`));
      } else {
        const res = await exportSpriteSheetZip(frames, {
          baseName: safeName,
          fps,
          onProgress: r => {
            exportProgressFill.style.width = `${55 + Math.round(r * 45)}%`;
          },
        });
        downloadBlob(res.blob, res.filename);
        notify(tr(`✓ 已导出透明精灵图包：${res.filename}`, `✓ Exported ${res.filename}`));
      }
    } catch (err) {
      notify(tr(`导出失败：${err.message || err}`, `Export failed: ${err.message || err}`), 5200);
    } finally {
      exporting = false;
      startExportBtn.disabled = false;
      setTimeout(() => {
        exportProgressWrap.hidden = true;
        exportProgressFill.style.width = '0%';
      }, 900);
    }
  }

  // --- View Mode / Background / OBS Flip X Helpers ---
  function setViewModeUI(mode) {
    if (!renderer) return;
    const norm = mode === 'exploded' || mode === 'mesh' ? mode : 'stage';
    renderer.setViewMode(norm);
    for (const b of root.querySelectorAll('[data-view-mode]')) {
      b.classList.toggle('active', b.dataset.viewMode === norm);
    }
    orbitHint.hidden = norm !== 'exploded';
  }

  function setBgModeUI(mode) {
    const norm = mode || 'studio';
    stageWrap.dataset.bg = norm;
    renderer?.setBgMode(norm);
    for (const b of root.querySelectorAll('[data-bg-mode]')) {
      b.classList.toggle('active', b.dataset.bgMode === norm);
    }
  }

  function setFlipXUI(enabled) {
    if (!renderer) return;
    const next = Boolean(enabled);
    renderer.setFlipX(next);
    flipXBtn.classList.toggle('active', next);
  }

  function setMorePopoverOpen(open) {
    const next = Boolean(open);
    morePopover.hidden = !next;
    moreToolsBtn.classList.toggle('active', next);
    moreToolsBtn.setAttribute('aria-expanded', String(next));
  }

  function imageToPngDataUrl(img, maxEdge = 1024) {
    const w = img?.naturalWidth || img?.videoWidth || img?.width || 0;
    const h = img?.naturalHeight || img?.videoHeight || img?.height || 0;
    if (w < 1 || h < 1) return '';
    const scale = Math.min(1, maxEdge / Math.max(w, h));
    const tw = Math.max(1, Math.round(w * scale));
    const th = Math.max(1, Math.round(h * scale));
    const c = document.createElement('canvas');
    c.width = tw;
    c.height = th;
    const ctx = c.getContext('2d');
    if (!ctx) return '';
    ctx.drawImage(img, 0, 0, tw, th);
    return c.toDataURL('image/png');
  }

  async function saveRigTweaksToProject({ silent = false } = {}) {
    if (!activeBundle?.rig) {
      if (!silent) notify(tr('当前尚未加载 2.5D 皮套', 'No 2.5D avatar loaded'));
      return false;
    }
    if (userLoadedCustom) {
      if (silent) return false;
      const hasPixels = editedLayerPngs.size > 0 || editedHeadMorphPngs.size > 0;
      downloadStandaloneChanges(
        activeBundle.rig,
        editedLayerPngs,
        editedHeadMorphPngs,
        activeBundle.headMorph?.data || null
      );
      editedLayerPngs.clear();
      editedHeadMorphPngs.clear();
      markRigTweaksDirty(false);
      notify(hasPixels ? studioText('pixelExported') : tr('已导出更新后的绑骨 JSON。', 'Updated rig JSON exported.'), 4200);
      return false;
    }

    const { project, files } = hooks.get?.() || {};
    const source = activeProjectSource;
    const revision = editRevision;
    const hasPixels = editedLayerPngs.size > 0 || editedHeadMorphPngs.size > 0;
    const updated = await writeRigEdits({
      project,
      files,
      source,
      rig: activeBundle.rig,
      editedLayerPngs,
      editedHeadMorphPngs,
      headMorphData: activeBundle.headMorph?.data || null,
      isCurrent() {
        const live = hooks.get?.();
        return !destroyed && activeProjectSource === source && revision === editRevision &&
          live?.project === project && live.files === files;
      },
    });
    syncRevision++;
    lastProjectStamp = updated.stamp;
    activeProjectSource = { ...source, stamp: updated.stamp, kind: updated.kind, rigPath: updated.rigPath || '' };
    editedLayerPngs.clear();
    editedHeadMorphPngs.clear();
    markRigTweaksDirty(false);
    hooks.changed?.();
    if (!silent) {
      notify(hasPixels ? studioText('pixelSaved') : tr('已将绑骨微调写回项目并触发自动保存。', 'Rig tweaks saved. Autosave triggered.'), 4200);
    }
    return true;
  }

  // --- Event Bindings ---
  // Control mode buttons
  for (const btn of root.querySelectorAll('[data-ctrl-mode]')) {
    btn.onclick = () => {
      deterministicMode = false;
      void setControlMode(btn.dataset.ctrlMode);
    };
  }

  // Lip-sync buttons
  micBtn.onclick = () => void toggleMicLipSync();
  demoSpeechBtn.onclick = () => toggleDemoSpeech();

  // View mode buttons
  for (const btn of root.querySelectorAll('[data-view-mode]')) {
    btn.onclick = () => setViewModeUI(btn.dataset.viewMode);
  }

  // Background mode buttons
  for (const btn of root.querySelectorAll('[data-bg-mode]')) {
    btn.onclick = () => setBgModeUI(btn.dataset.bgMode);
  }

  // OBS Flip X toggle
  flipXBtn.onclick = () => {
    if (!renderer) return;
    const next = !renderer.getFlipX();
    setFlipXUI(next);
    notify(
      next
        ? tr('⇄ 已开启 OBS 左右换边（法线打光与投影同步镜像）', '⇄ OBS Flip X enabled (lighting & shadows mirrored)')
        : tr('⇄ 已恢复默认朝向', '⇄ Restored default horizontal orientation'),
      2600
    );
  };

  // See-Through bangs toggle + opt-in lash toggle + Render Debug channel switcher
  seeThroughBtn.onclick = () => {
    if (!renderer) return;
    setSeeThroughUI(!renderer.getSeeThrough());
  };
  seeThroughLashCb.onchange = () => {
    if (!renderer) return;
    setSeeThroughLashUI(seeThroughLashCb.checked);
  };
  for (const btn of root.querySelectorAll('[data-debug-channel]')) {
    btn.onclick = ev => {
      ev.stopPropagation();
      setDebugChannelUI(btn.dataset.debugChannel);
    };
  }
  pickCloseBtn.onclick = ev => {
    ev.stopPropagation();
    hidePickOverlay();
  };

  // Collapsible secondary toolbar popover
  moreToolsBtn.onclick = ev => {
    ev.stopPropagation();
    setMorePopoverOpen(morePopover.hidden);
  };
  const onStageDocPointerDown = ev => {
    if (!morePopover.hidden && !morePopover.contains(ev.target) && !moreToolsBtn.contains(ev.target)) {
      setMorePopoverOpen(false);
    }
  };
  document.addEventListener('pointerdown', onStageDocPointerDown);

  obsCleanBtn.onclick = () => {
    setMorePopoverOpen(false);
    setObsCleanMode(!obsCleanMode);
  };
  obsExitBtn.onclick = () => setObsCleanMode(false);

  // Quick load Demo Avatar
  const triggerLoadDemo = async () => {
    try {
      const bundle = buildDemoCharacterBundle();
      await loadRigBundle(bundle);
      notify(tr('✨ 已加载内置 2.5D 演示皮套「Lumi · 灵蝶看板娘」', '✨ Loaded built-in 2.5D demo mascot "Lumi"'));
    } catch (err) {
      notify(tr(`加载演示皮套失败：${err.message || err}`, `Demo load failed: ${err.message || err}`));
    }
  };
  loadDemoBtn.onclick = triggerLoadDemo;
  emptyDemoBtn.onclick = triggerLoadDemo;

  // ZIP import via file inputs & drag-and-drop
  const handleZipFile = async file => {
    if (!file) return;
    try {
      setStatus(tr('正在解压并加载 2.5D 皮套 ZIP…', 'Unpacking 2.5D ZIP...'));
      await loadRigBundle(file);
      notify(tr(`✓ 已导入 2.5D 皮套包：${file.name}`, `✓ Imported 2.5D ZIP: ${file.name}`));
    } catch (err) {
      setStatus(tr('ZIP 导入失败', 'ZIP import failed'), true);
      notify(err.message || String(err), 5000);
    }
  };
  importZipInput.onchange = ev => {
    const f = ev.target.files?.[0];
    ev.target.value = '';
    void handleZipFile(f);
  };
  emptyZipInput.onchange = ev => {
    const f = ev.target.files?.[0];
    ev.target.value = '';
    void handleZipFile(f);
  };

  stageWrap.addEventListener('dragover', ev => {
    ev.preventDefault();
    stageWrap.classList.add('drag-over');
  });
  stageWrap.addEventListener('dragleave', () => stageWrap.classList.remove('drag-over'));
  stageWrap.addEventListener('drop', ev => {
    ev.preventDefault();
    stageWrap.classList.remove('drag-over');
    const file = ev.dataTransfer?.files?.[0];
    if (file && /\.zip$/i.test(file.name)) {
      void handleZipFile(file);
    }
  });

  // Back to Node Canvas
  emptyBackBtn.onclick = () => {
    if (typeof hooks.onBackToCanvas === 'function') hooks.onBackToCanvas();
    else if (typeof hooks.setWorkspaceMode === 'function') hooks.setWorkspaceMode('canvas');
  };

  // Capture 3D Multi-View bridge (shown only if hooks.capture3DMultiView exists)
  capture3DBtn.onclick = async () => {
    if (typeof hooks.capture3DMultiView !== 'function') return;
    try {
      capture3DBtn.disabled = true;
      setStatus(tr('🧊 正在从 3D 视口采样多角度转头视角…', '🧊 Capturing multi-view head angles from 3D viewport...'));
      const result = await hooks.capture3DMultiView();
      if (result?.rig && result?.layerImages) {
        await loadRigBundle(result);
      } else {
        await syncFromProject();
      }
      notify(tr('✓ 3D 多角度转头采样完成', '✓ 3D multi-view head capture complete'));
    } catch (err) {
      notify(tr(`3D 采样失败：${err.message || err}`, `3D capture failed: ${err.message || err}`), 4800);
    } finally {
      capture3DBtn.disabled = false;
    }
  };

  // 1. Export VTS (.moc3 / PSD2Live) with On-Demand Portable Compiler Installer & Integrity Check
  let vtsInstallInFlight = false;
  let vtsModalPendingNodeId = '';

  function closeVtsModal() {
    if (vtsInstallInFlight) return;
    vtsModal.hidden = true;
    vtsProgressWrap.hidden = true;
    vtsProgressFill.style.width = '0%';
    vtsProgressText.textContent = '';
  }

  function openVtsInstallModal(statusInfo, targetNodeId) {
    vtsModalPendingNodeId = targetNodeId;
    const needsRepair = Boolean(statusInfo?.needsRepair);
    const dirLabel = statusInfo?.managedDir || '%LOCALAPPDATA%\\MorphoGem\\tools\\psd2live';
    const pkgLabel = statusInfo?.expectedAssetSuffix || 'windows-x64-portable.zip';
    const isHeadlessPkg = pkgLabel.toLowerCase().includes('headless') || statusInfo?.packageFlavor === 'headless';
    const sizeHintMB = Number(statusInfo?.expectedSizeHintMB) || (isHeadlessPkg ? 75 : 115);

    if (needsRepair) {
      const reasonText = String(statusInfo?.brokenReason || '').trim();
      const packageName = isHeadlessPkg ? tr('无头版', 'headless') : tr('便携版', 'portable');
      vtsModalTitle.textContent = tr(
        '🔄 升级修复 PSD2Live 编译引擎 (.moc3)',
        '🔄 Upgrade & Repair PSD2Live Compiler (.moc3)'
      );
      vtsModalDesc.textContent = tr(
        `${reasonText || '本机已安装的 PSD2Live 缺少内置算法插件 runtime.jar，无法编译 .moc3。'} 点击下方按钮将直接从官方 GitHub Releases 拉取${packageName}（约 ${sizeHintMB} MB），校验 SHA-256 和插件布局后替换旧版，并自动编译下载 Cubism 5 .moc3 模型包。`,
        `${reasonText ? `${reasonText} ` : 'The local PSD2Live installation is missing bundled algorithm plugin runtime.jar files and cannot compile .moc3. '}Click below to fetch the official ${packageName} archive (~${sizeHintMB} MB, SHA-256 and plugin layout checked) from GitHub Releases, replace the broken install, and auto-compile your Cubism 5 .moc3 package.`
      );
      vtsInstallBtn.textContent = tr(
        `🔄 一键升级为${packageName} (~${sizeHintMB} MB) 并编译 .moc3`,
        `🔄 Upgrade to ${packageName} (~${sizeHintMB} MB) + Compile .moc3`
      );
    } else {
      vtsModalTitle.textContent = tr(
        '🎮 一键安装 PSD2Live 编译引擎 (.moc3)',
        '🎮 Install PSD2Live Compiler (.moc3)'
      );
      vtsModalDesc.textContent = isHeadlessPkg
        ? tr(
            `本机尚未安装外部开源工具 PSD2Live（GPL-3.0 协议，不随 MorphoGem 安装包捆绑）。点击下方按钮即可直接从官方 GitHub Releases 拉取无头版（约 ${sizeHintMB} MB，内置运行库、免装 Java、自动校验 SHA-256 与插件完整度），安装完成后将自动编译并下载 Cubism 5 .moc3 模型包。`,
            `External open-source compiler PSD2Live (GPL-3.0, not bundled inside MorphoGem) was not found locally. Click below to fetch the official archive (~${sizeHintMB} MB, bundled JRE, SHA-256 & plugin integrity verified) directly from GitHub Releases and auto-compile your Cubism 5 .moc3 package.`
          )
        : tr(
            `本机尚未安装外部开源工具 PSD2Live（GPL-3.0 协议，不随 MorphoGem 安装包捆绑）。点击下方按钮即可直接从官方 GitHub Releases 拉取完整便携版（约 ${sizeHintMB} MB，内置完整算法插件与运行库、免装 Java、自动校验 SHA-256），安装完成后将自动编译并下载 Cubism 5 .moc3 模型包。`,
            `External open-source compiler PSD2Live (GPL-3.0, not bundled inside MorphoGem) was not found locally. Click below to fetch the official full portable archive (~${sizeHintMB} MB, complete bundled plugins & JRE, SHA-256 verified) directly from GitHub Releases and auto-compile your Cubism 5 .moc3 package.`
          );
      vtsInstallBtn.textContent = tr(
        `⬇️ 一键下载安装 (~${sizeHintMB} MB) 并编译 .moc3`,
        `⬇️ Download & Install (~${sizeHintMB} MB) + Compile .moc3`
      );
    }
    vtsModalMeta.textContent = tr(
      `目标包：${pkgLabel}  ·  安装目录：${dirLabel}`,
      `Package: ${pkgLabel}  ·  Install dir: ${dirLabel}`
    );
    vtsModalMeta.textContent += tr(
      '。本地导入请保留官方原文件名，仍需联网获取 SHA256SUMS.txt。',
      '. For local import, keep the official filename. Internet access is required for SHA256SUMS.txt.'
    );
    vtsLocalBtn.textContent = tr('📂 导入本地官方压缩包', '📂 Import local official archive');
    vtsLocalBtn.disabled = false;
    vtsPsdOnlyBtn.textContent = tr('📦 仅导出 PSD2Live 规范 PSD', '📦 Export PSD2Live PSD Only');
    vtsCancelBtn.textContent = tr('取消', 'Cancel');
    vtsInstallBtn.disabled = false;
    vtsPsdOnlyBtn.disabled = false;
    vtsCancelBtn.disabled = false;
    vtsCloseX.disabled = false;
    vtsProgressWrap.hidden = true;
    vtsProgressFill.style.width = '0%';
    vtsProgressText.textContent = '';
    vtsModal.hidden = false;
  }

  async function runVtsExport(targetNodeId, { mode = 'auto' } = {}) {
    const stateObj = typeof hooks.get === 'function' ? hooks.get() : null;
    const project = stateObj?.project || null;
    const files = stateObj?.files || null;
    if (!project || !(files instanceof Map)) return;

    const prevDisabled = exportVtsBtn.disabled;
    exportVtsBtn.disabled = true;
    try {
      if (rigTweaksDirty) {
        await saveRigTweaksToProject({ silent: true });
      }
      setStatus(
        mode === 'psd-only'
          ? tr('📦 正在导出 PSD2Live 规范命名 PSD…', '📦 Exporting PSD2Live-formatted PSD...')
          : tr('🎮 正在打包并编译 VTS (.moc3 / PSD2Live) 资产包…', '🎮 Exporting VTS (.moc3 / PSD2Live) package...')
      );
      notify(
        mode === 'psd-only'
          ? tr('⏳ 正在生成 PSD2Live 规范 PSD 包…', '⏳ Building PSD2Live-formatted PSD ZIP...')
          : tr('⏳ 正在生成并编译 VTS (.moc3 / PSD2Live) 资产包，请稍候…', '⏳ Building VTS (.moc3 / PSD2Live) ZIP package...'),
        8000
      );

      const packed = await packProject(project, files);
      const res = await fetch('/api/node-graph/live2d/export-vts', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Node-Id': targetNodeId,
          'X-Vts-Mode': mode,
        },
        body: packed.bytes,
      });
      if (!res.ok) {
        const errObj = await res.json().catch(() => ({}));
        throw new Error(errObj.error || `VTS export failed (${res.status})`);
      }

      const compiledHdr = String(res.headers.get('X-PSD2Live-Compiled') || '').trim().toLowerCase();
      const isCompiled = compiledHdr === '1' || compiledHdr === 'true' || compiledHdr === 'yes';
      const rawSummary = res.headers.get('X-PSD2Live-Summary') || '';
      let summaryObj = null;
      if (rawSummary) {
        try {
          summaryObj = JSON.parse(decodeURIComponent(rawSummary));
        } catch {
          try {
            summaryObj = JSON.parse(rawSummary);
          } catch {
            summaryObj = null;
          }
        }
      }

      const zipBlob = await res.blob();
      const safeName = (project.name || activeBundle?.rig?.name || 'character')
        .replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, '_')
        .slice(0, 48) || 'character';
      const cd = res.headers.get('Content-Disposition') || '';
      const fnMatch = cd.match(/filename\*?=(?:UTF-8''|")?([^";\n]+)/i);
      let dlName = `${safeName}-${isCompiled ? 'vts-moc3' : 'psd2live-psd-only'}.zip`;
      if (fnMatch && fnMatch[1]) {
        try {
          dlName = decodeURIComponent(fnMatch[1].replace(/["']/g, '').trim()) || dlName;
        } catch {
          // keep fallback filename
        }
      }

      downloadBlob(zipBlob, dlName);

      if (isCompiled) {
        setStatus(tr('🎮 VTS .moc3 编译包已导出', '🎮 VTS .moc3 exported'));
        notify(
          tr(
            `🎉 已直接编译 Cubism 5 .moc3 模型包（${dlName}），解压即可直进 VTube Studio！`,
            `🎉 Compiled Cubism 5 .moc3 bundle (${dlName}) ready to drop straight into VTube Studio!`
          ),
          9000
        );
      } else if (mode === 'psd-only') {
        setStatus(tr('📦 PSD2Live 规范 PSD 已导出（不含 .moc3）', '📦 PSD2Live PSD exported (no .moc3)'));
        notify(
          tr(
            `📦 已导出 PSD2Live 规范命名 PSD + 编译说明（${dlName}，未编译 .moc3）。`,
            `📦 Exported PSD2Live-formatted PSD + guide (${dlName}, PSD only without .moc3).`
          ),
          9000
        );
      } else {
        const warns = Array.isArray(summaryObj?.warnings) ? summaryObj.warnings.map(w => String(w || '').trim()).filter(Boolean) : [];
        const pickedWarn =
          String(summaryObj?.compileError || '').trim() ||
          warns.find(w => /psd2live|exception|error|missing|failed|exit/i.test(w)) ||
          warns[warns.length - 1] ||
          '';
        const cleanReason = pickedWarn.replace(/\s+/g, ' ').slice(0, 220);
        setStatus(
          tr('⚠️ 未生成 .moc3（已降级导出规范 PSD）', '⚠️ .moc3 compile failed (fell back to PSD only)'),
          true
        );
        notify(
          tr(
            `⚠️ 未生成 .moc3（已降级导出规范 PSD：${dlName}，暂不可直接导入 VTube Studio）。${cleanReason ? `原因：${cleanReason}` : '请查看包内 vts_export_report.json。'}`,
            `⚠️ Failed to compile .moc3 (fell back to PSD only: ${dlName}; cannot be imported directly into VTube Studio).${cleanReason ? ` Reason: ${cleanReason}` : ' Check vts_export_report.json inside the ZIP.'}`
          ),
          12000
        );
      }
    } catch (err) {
      setStatus(tr('VTS 导出失败', 'VTS export failed'), true);
      notify(tr(`VTS 导出失败：${err.message || err}`, `VTS export failed: ${err.message || err}`), 5800);
    } finally {
      exportVtsBtn.disabled = prevDisabled;
    }
  }

  vtsCancelBtn.onclick = closeVtsModal;
  vtsCloseX.onclick = closeVtsModal;
  vtsModal.onclick = ev => {
    if (ev.target === vtsModal) closeVtsModal();
  };

  vtsPsdOnlyBtn.onclick = async () => {
    if (vtsInstallInFlight) return;
    const nodeId = vtsModalPendingNodeId;
    closeVtsModal();
    await runVtsExport(nodeId, { mode: 'psd-only' });
  };

  vtsInstallBtn.onclick = () => installAndExport();
  vtsLocalBtn.onclick = () => {
    if (!vtsInstallInFlight) vtsArchive.click();
  };
  vtsArchive.onchange = () => {
    const file = vtsArchive.files?.[0];
    vtsArchive.value = '';
    if (file && !vtsModal.hidden) return installAndExport(file);
  };

  async function installAndExport(file = null) {
    if (vtsInstallInFlight) return;
    const nodeId = vtsModalPendingNodeId;
    vtsLocalBtn.disabled = true;
    vtsInstallInFlight = true;
    vtsInstallBtn.disabled = true;
    vtsPsdOnlyBtn.disabled = true;
    vtsCancelBtn.disabled = true;
    vtsCloseX.disabled = true;
    vtsProgressWrap.hidden = false;
    vtsProgressFill.style.width = '3%';
    vtsProgressText.textContent = file
      ? tr('正在导入 ' + file.name, 'Importing ' + file.name)
      : tr('正在连接 GitHub Releases 获取最新版 PSD2Live 编译引擎信息…', 'Fetching latest PSD2Live release metadata...');

    let polling = false;
    let stopped = false;
    const pollTimer = setInterval(async () => {
      if (polling) return;
      polling = true;
      try {
        const pr = await fetch('/api/node-graph/live2d/psd2live/progress');
        if (!pr.ok) return;
        const p = await pr.json();
        if (stopped) return;
        const pct = Math.max(0, Math.min(100, Number(p.percent) || 0));
        vtsProgressFill.style.width = `${pct}%`;
        const dlMB = ((Number(p.downloadedBytes) || 0) / (1024 * 1024)).toFixed(1);
        const totMB = ((Number(p.totalBytes) || 0) / (1024 * 1024)).toFixed(1);
        if (p.state === 'fetching_meta') {
          vtsProgressText.textContent = tr('正在查询官方发行版与 SHA256SUMS.txt…', 'Checking the official release and SHA256SUMS.txt...');
        } else if (p.state === 'uploading') {
          vtsProgressText.textContent = tr(
            `正在导入 ${p.assetName}（${dlMB} / ${totMB} MB · ${pct}%）…`,
            `Importing ${p.assetName} (${dlMB} / ${totMB} MB · ${pct}%)...`
          );
        } else if (p.state === 'downloading') {
          vtsProgressText.textContent = tr(
            `正在下载 ${p.assetName || 'PSD2Live'}（${dlMB} / ${totMB} MB · ${pct}%）…`,
            `Downloading ${p.assetName || 'PSD2Live'} (${dlMB} / ${totMB} MB · ${pct}%)...`
          );
        } else if (p.state === 'verifying') {
          vtsProgressText.textContent = tr('🔒 正在校验 SHA-256 完整度…', '🔒 Verifying SHA-256 checksum...');
        } else if (p.state === 'extracting') {
          vtsProgressText.textContent = tr('📂 SHA-256 校验通过，正在解压并校验内置插件完整度…', '📂 SHA-256 verified, extracting & verifying bundled plugins...');
        } else if (p.state === 'done') {
          vtsProgressText.textContent = tr(`✅ 已安装 PSD2Live ${p.version || ''}，正在自动编译 .moc3…`, `✅ Installed PSD2Live ${p.version || ''}, compiling .moc3...`);
        }
      } catch {
        // The POST response carries the final result.
      } finally {
        polling = false;
      }
    }, 350);

    try {
      const data = await requestPsd2LiveInstall(file);
      vtsProgressFill.style.width = '100%';
      vtsProgressText.textContent = tr(
        `✅ PSD2Live ${data.version || ''} 安装成功（${data.sizeMB || '?'} MB${data.sha256Verified ? ' · SHA-256 已校验' : ''}），正在自动编译 .moc3…`,
        `✅ Installed PSD2Live ${data.version || ''} (${data.sizeMB || '?'} MB${data.sha256Verified ? ' · SHA-256 verified' : ''}), compiling .moc3...`
      );
      notify(
        tr(
          `✅ PSD2Live ${data.version || ''} 编译引擎已就绪，开始编译 Cubism 5 .moc3！`,
          `✅ PSD2Live ${data.version || ''} compiler installed! Compiling .moc3...`
        ),
        5000
      );
      stopped = true;
      clearInterval(pollTimer);
      vtsInstallInFlight = false;
      closeVtsModal();
      await runVtsExport(nodeId, { mode: 'auto' });
    } catch (err) {
      stopped = true;
      clearInterval(pollTimer);
      vtsInstallInFlight = false;
      vtsLocalBtn.disabled = false;
      vtsInstallBtn.disabled = false;
      vtsPsdOnlyBtn.disabled = false;
      vtsCancelBtn.disabled = false;
      vtsCloseX.disabled = false;
      vtsProgressText.textContent = tr(
        `❌ 安装失败：${err.message || err}（可点下方按钮先导出规范 PSD）`,
        `❌ Install failed: ${err.message || err} (you can still export PSD below)`
      );
      notify(tr(`PSD2Live 安装失败：${err.message || err}`, `PSD2Live install failed: ${err.message || err}`), 6500);
    }
  }

  exportVtsBtn.onclick = async () => {
    const stateObj = typeof hooks.get === 'function' ? hooks.get() : null;
    const project = stateObj?.project || null;
    const files = stateObj?.files || null;
    if (!project || !(files instanceof Map)) {
      notify(tr('当前未连接到项目存储，请先打开或创建一个包含 2.5D 绑骨节点的项目。', 'No active project found for VTS export.'), 4800);
      return;
    }
    const g = ensureNodeGraph(project);
    const conn = connectedLive2DRigNode(g);
    const targetNodeId = conn?.exportNode?.id || conn?.rigNode?.id || activeProjectSource?.nodeId || '';
    if (!targetNodeId) {
      notify(
        tr(
          '当前项目尚未包含已绑定的 2.5D 皮套节点，请先在节点画布完成 2.5D 拆层与绑骨后再导出 VTS！',
          'No rigged 2.5D avatar node found in the current project. Build a 2.5D rig in Node Canvas first!'
        ),
        5200
      );
      return;
    }

    exportVtsBtn.disabled = true;
    try {
      const stRes = await fetch('/api/node-graph/live2d/psd2live/status');
      const stData = stRes.ok ? await stRes.json().catch(() => null) : null;
      exportVtsBtn.disabled = false;
      if (stData && stData.ok && !stData.installed) {
        openVtsInstallModal(stData, targetNodeId);
        return;
      }
      await runVtsExport(targetNodeId, { mode: 'auto' });
    } catch {
      exportVtsBtn.disabled = false;
      await runVtsExport(targetNodeId, { mode: 'auto' });
    }
  };

  // 2. High-Res Transparent Expression Sticker PNG button
  stickerPngBtn.onclick = async () => {
    if (!renderer || !activeBundle?.rig) {
      notify(tr('请先加载一个 2.5D 皮套再导出表情贴纸！', 'Load a 2.5D avatar before capturing a sticker!'));
      return;
    }
    stickerPngBtn.disabled = true;
    try {
      const blob = await renderer.captureTransparentPngBlob(2, currentParams);
      const safeName = (activeBundle.rig.name || 'avatar')
        .replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, '_')
        .slice(0, 48) || 'avatar';
      const exprTag = activeExpressionId ? `-${activeExpressionId}` : '-sticker';
      const filename = `${safeName}${exprTag}.png`;
      downloadBlob(blob, filename);
      notify(tr(`🏷️ 已导出高清纯透明表情贴纸：${filename}`, `🏷️ Exported transparent sticker: ${filename}`), 4200);
    } catch (err) {
      notify(tr(`表情贴纸导出失败：${err.message || err}`, `Sticker capture failed: ${err.message || err}`), 4800);
    } finally {
      stickerPngBtn.disabled = false;
    }
  };

  // 3. Standalone Website Live Mascot HTML Embed button
  exportMascotBtn.onclick = async () => {
    if (!activeBundle?.rig || !activeBundle?.layerImages) {
      notify(tr('请先加载一个 2.5D 皮套再生成官网挂件！', 'Load a 2.5D avatar first!'));
      return;
    }
    exportMascotBtn.disabled = true;
    try {
      const layerDataUrls = {};
      for (const layer of activeBundle.rig.layers || []) {
        const img = activeBundle.layerImages.get(layer.id) || activeBundle.layerImages.get(layer.src);
        if (!img) continue;
        const url = imageToPngDataUrl(img, 1024);
        if (url) layerDataUrls[layer.id] = url;
      }
      const html = buildMascotEmbedHtml({
        name: activeBundle.rig.name || activeBundle.sourceLabel || 'MorphoGem Mascot',
        rig: activeBundle.rig,
        layerDataUrls,
      });
      const safeName = (activeBundle.rig.name || 'mascot')
        .replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, '_')
        .slice(0, 48) || 'mascot';
      const filename = `${safeName}-mascot-embed.html`;
      downloadBlob(new Blob([html], { type: 'text/html;charset=utf-8' }), filename);
      notify(
        tr(
          `🌐 已生成零依赖官网活体挂件：${filename}（双击即可打开预览，或复制挂件代码嵌进官网右下角）`,
          `🌐 Exported zero-dependency live mascot embed: ${filename}`
        ),
        5600
      );
    } catch (err) {
      notify(tr(`官网挂件导出失败：${err.message || err}`, `Mascot HTML export failed: ${err.message || err}`), 5000);
    } finally {
      exportMascotBtn.disabled = false;
    }
  };

  // Cubism PSD export button
  exportPsdBtn.onclick = async () => {
    if (typeof hooks.exportLive2DPsd === 'function') {
      try {
        if (rigTweaksDirty) await saveRigTweaksToProject({ silent: true });
        await hooks.exportLive2DPsd();
      } catch (err) {
        notify(err.message || String(err), 4800);
      }
    } else {
      notify(
        tr(
          '当前后端尚未接入 Cubism PSD 导出接口，可先使用右侧「导出透明动图」或返回节点画布执行后端导出。',
          'Cubism PSD export hook is not wired yet; use Animated Export or run the backend node pipeline.'
        ),
        4200
      );
    }
  };

  toggleAnimExportBtn.onclick = () => {
    exportBox.hidden = !exportBox.hidden;
  };
  startExportBtn.onclick = () => void runAnimationExport();

  // Expressions & Motions controls
  clearExprBtn.onclick = () => {
    activeExpressionId = null;
    syncExpressionChips();
  };
  stopMotionBtn.onclick = () => {
    activeMotionId = null;
    syncMotionChips();
  };

  // Lighting pad & controls
  lightToggleBtn.onclick = () => {
    if (!renderer || !renderer.hasNormalMap()) return;
    renderer.setLightingConfig({ enabled: !renderer.lighting.enabled });
    updateLightingUI();
  };

  const updateLightFromPointer = ev => {
    if (!renderer || !renderer.hasNormalMap()) return;
    const rect = lightPad.getBoundingClientRect();
    const dx = (ev.clientX - (rect.left + rect.width / 2)) / (rect.width / 2);
    const dy = (ev.clientY - (rect.top + rect.height / 2)) / (rect.height / 2);
    const dist = clamp(Math.hypot(dx, dy), 0.08, 1.0);
    const azimuth = (Math.atan2(dx, -dy) * 180) / Math.PI;
    const elevation = clamp(85 - dist * 70, 12, 82);
    renderer.setLightingConfig({ enabled: true, azimuth, elevation });
    updateLightingUI();
  };
  let draggingLight = false;
  lightPad.addEventListener('pointerdown', ev => {
    draggingLight = true;
    lightPad.setPointerCapture(ev.pointerId);
    updateLightFromPointer(ev);
  });
  lightPad.addEventListener('pointermove', ev => {
    if (draggingLight) updateLightFromPointer(ev);
  });
  lightPad.addEventListener('pointerup', () => {
    draggingLight = false;
  });

  lightIntensityInput.oninput = () => {
    renderer?.setLightingConfig({ intensity: Number(lightIntensityInput.value) });
    updateLightingUI();
  };
  rimIntensityInput.oninput = () => {
    renderer?.setLightingConfig({ rimIntensity: Number(rimIntensityInput.value) });
    updateLightingUI();
  };
  lightFollowMouseCb.onchange = () => {
    lightFollowMouse = lightFollowMouseCb.checked;
    if (lightFollowMouse && renderer?.hasNormalMap()) {
      renderer.setLightingConfig({ enabled: true });
      updateLightingUI();
    }
  };

  shadowToggleBtn.onclick = () => {
    if (!renderer) return;
    renderer.enableCastShadows = !renderer.enableCastShadows;
    updateLightingUI();
  };

  headMorphToggleBtn.onclick = () => {
    if (!renderer) return;
    renderer.enableHeadMorph = !renderer.enableHeadMorph;
    updateLightingUI();
  };

  resetCamBtn.onclick = () => renderer?.resetCamera();

  // Reset all parameters & show all layers
  resetParamsBtn.onclick = () => {
    manualParams = { ...paramDefaults };
    activeExpressionId = null;
    activeMotionId = null;
    variantOverrides = {};
    physics.reset();
    for (const [id, ctl] of sliderInputsById.entries()) {
      const v = manualParams[id] ?? 0;
      ctl.range.value = String(v);
      ctl.valEl.textContent = v.toFixed(ctl.decimals);
    }
    syncExpressionChips();
    syncMotionChips();
  };

  showAllLayersBtn.onclick = () => {
    if (!renderer || !activeBundle) return;
    for (const l of activeBundle.rig.layers || []) {
      renderer.setLayerVisible(l.id, true);
    }
    // If the soloed layer had been hidden, leaving solo on would render an all-hidden canvas; clear it.
    if (soloLayerId) {
      soloLayerId = null;
      syncLayerPreviewOverrides();
    }
    rebuildLayerListOnly();
  };

  saveRigTweaksBtn.onclick = async () => {
    saveRigTweaksBtn.disabled = true;
    try {
      await saveRigTweaksToProject();
    } catch (error) {
      notify(studioText('pixelSaveFailed') + ' ' + error.message, 4800);
    } finally {
      saveRigTweaksBtn.disabled = false;
    }
  };

  // Live Layer Depth / Pivot / ZIndex Tweak Controls (instant 60fps feedback)
  const applyLayerTweak = ({ resort = false } = {}) => {
    if (!renderer || !activeBundle?.rig || !selectedLayerId) return;
    const layer = activeBundle.rig.layers?.find(l => l.id === selectedLayerId);
    if (!layer) return;

    layer.depth = clamp(Number(layerDepthRange.value) || 0, -1, 1);
    layerDepthVal.textContent = layer.depth.toFixed(2);

    const pvX = Number(layerPivotXRange.value);
    const pvY = Number(layerPivotYRange.value);
    layer.pivot = {
      x: Number.isFinite(pvX) ? Math.round(pvX) : (layer.pivot?.x ?? 512),
      y: Number.isFinite(pvY) ? Math.round(pvY) : (layer.pivot?.y ?? 512),
    };
    layerPivotXVal.textContent = String(layer.pivot.x);
    layerPivotYVal.textContent = String(layer.pivot.y);

    const zNum = Number(layerZInput.value);
    if (Number.isFinite(zNum)) {
      layer.zIndex = Math.round(zNum);
    }

    renderer.refreshLayerMetadata();
    markRigTweaksDirty(true);
    if (resort) {
      rebuildLayerListOnly();
    } else {
      const row = layersContainer.querySelector(`.vp2d-layer-row[data-layer-id="${CSS.escape(layer.id)}"]`);
      const badge = row?.querySelector('.vp2d-layer-badge');
      if (badge) badge.textContent = `z${layer.zIndex ?? 0} d${layer.depth.toFixed(2)}`;
    }
    if (paused || deterministicMode) {
      renderer.render(currentParams);
    }
  };

  layerDepthRange.oninput = () => applyLayerTweak({ resort: false });
  layerPivotXRange.oninput = () => applyLayerTweak({ resort: false });
  layerPivotYRange.oninput = () => applyLayerTweak({ resort: false });
  layerZInput.onchange = () => applyLayerTweak({ resort: true });
  layerZDownBtn.onclick = () => {
    layerZInput.value = String((Number(layerZInput.value) || 0) - 5);
    applyLayerTweak({ resort: true });
  };
  layerZUpBtn.onclick = () => {
    layerZInput.value = String((Number(layerZInput.value) || 0) + 5);
    applyLayerTweak({ resort: true });
  };
  layerEditResetBtn.onclick = () => {
    if (!renderer || !activeBundle?.rig || !selectedLayerId) return;
    const layer = activeBundle.rig.layers?.find(l => l.id === selectedLayerId);
    const orig = layerOrigSnapshot.get(selectedLayerId);
    if (!layer || !orig) return;
    layer.depth = orig.depth;
    layer.pivot = { x: orig.pivot.x, y: orig.pivot.y };
    layer.zIndex = orig.zIndex;
    markRigTweaksDirty(true);
    renderer.refreshLayerMetadata();
    rebuildLayerListOnly();
    if (paused || deterministicMode) renderer.render(currentParams);
  };

  // Camera mirror toggle
  camMirrorBtn.onclick = () => {
    const next = !faceTracker.mirror;
    faceTracker.setMirror(next);
    camPreview.classList.toggle('unmirrored', !next);
  };

  // Stage pointer interactions: mouse tracking + 3D exploded orbit drag + pan + wheel zoom + double-click reset
  let dragAction = null; // 'orbit' | 'pan' | null
  let lastPanX = 0;
  let lastPanY = 0;

  canvas.addEventListener('pointerdown', ev => {
    if (ev.altKey && ev.button === 0) {
      ev.preventDefault();
      ev.stopPropagation();
      dragAction = null;
      performPixelPickAtClient(ev.clientX, ev.clientY);
      return;
    }
    if (ev.button === 0 || ev.button === 1 || ev.button === 2) {
      const wantOrbit = renderer?.viewMode === 'exploded' && ((ev.button === 0 && !ev.shiftKey) || ev.altKey);
      dragAction = wantOrbit ? 'orbit' : 'pan';
      lastPanX = ev.clientX;
      lastPanY = ev.clientY;
      canvas.setPointerCapture(ev.pointerId);
    }
  });

  function hidePickOverlay() {
    lastPickPoint = null;
    if (!pickOverlay) return;
    pickOverlay.hidden = true;
    if (pickList) pickList.replaceChildren();
    if (pickCoord) pickCoord.textContent = '';
  }

  function selectLayerFromPick(layerId) {
    if (!layerId || !activeBundle?.rig) return;
    layersAccordion.open = true;
    selectedLayerId = layerId;
    for (const r of layersContainer.querySelectorAll('.vp2d-layer-row')) {
      r.classList.toggle('selected', r.dataset.layerId === layerId);
    }
    refreshLayerEditorUI();
    requestAnimationFrame(() => {
      if (destroyed || !layersAccordion.open || selectedLayerId !== layerId) return;
      const options = { block: 'nearest', behavior: 'smooth' };
      layersContainer.querySelector('.vp2d-layer-row.selected')?.scrollIntoView(options);
      layerEditor.scrollIntoView(options);
    });
  }

  function renderPickOverlay(hits, canvasPt) {
    if (!pickOverlay || !pickList) return;
    lastPickPoint = canvasPt;
    pickTitle.textContent = tr(LIVE2D_STUDIO_I18N.pickTitle.zh, LIVE2D_STUDIO_I18N.pickTitle.en);
    pickCloseBtn.textContent = tr('✕', '✕');
    pickCloseBtn.title = tr(LIVE2D_STUDIO_I18N.pickClose.zh, LIVE2D_STUDIO_I18N.pickClose.en);
    pickCoord.textContent = `canvas (${Math.round(canvasPt.x)}, ${Math.round(canvasPt.y)}) · ${hits.length} hit${hits.length === 1 ? '' : 's'}`;
    pickList.replaceChildren();
    if (!hits.length) {
      const empty = document.createElement('div');
      empty.className = 'vp2d-pick-empty';
      empty.textContent = tr(LIVE2D_STUDIO_I18N.pickEmpty.zh, LIVE2D_STUDIO_I18N.pickEmpty.en);
      pickList.appendChild(empty);
    } else {
      // Show top-most (highest zIndex) first for intuitive art-layer inspection
      const ordered = [...hits].sort((a, b) => (b.zIndex ?? 0) - (a.zIndex ?? 0));
      for (const hit of ordered) {
        const item = document.createElement('button');
        item.type = 'button';
        item.className = 'vp2d-pick-item';
        item.dataset.layerId = hit.layerId;
        const nameEl = document.createElement('span');
        nameEl.className = 'vp2d-pick-item-name';
        nameEl.textContent = `${hit.name || hit.layerId} (${hit.layerId})`;
        const subEl = document.createElement('span');
        subEl.className = 'vp2d-pick-item-sub';
        const alphaPct = Math.round((Number(hit.alpha) || 0) * 100);
        const uv = Array.isArray(hit.uv) ? hit.uv : [0, 0];
        subEl.textContent = `z=${hit.zIndex ?? 0} · alpha ${alphaPct}% · uv (${Number(uv[0] ?? 0).toFixed(3)}, ${Number(uv[1] ?? 0).toFixed(3)})`;
        item.append(nameEl, subEl);
        item.addEventListener('click', ev => {
          ev.stopPropagation();
          selectLayerFromPick(hit.layerId);
        });
        const row = document.createElement('div');
        row.className = 'vp2d-pick-row';
        row.append(item, pixelButton(hit.layerId));
        pickList.appendChild(row);
      }
    }
    pickOverlay.hidden = false;
  }

  function performPixelPickAtClient(clientX, clientY) {
    if (!renderer || !activeBundle?.rig) return [];
    const pt = renderer.screenToCanvasPoint(clientX, clientY);
    const hits = renderer.pickLayersAtCanvasPoint(pt.x, pt.y) || [];
    renderPickOverlay(hits, pt);
    return hits;
  }
  canvas.addEventListener('pointermove', ev => {
    const rect = stageWrap.getBoundingClientRect();
    if (rect.width > 1 && rect.height > 1) {
      mouseNormX = clamp(((ev.clientX - rect.left) / rect.width) * 2 - 1, -1, 1);
      mouseNormY = clamp(-(((ev.clientY - rect.top) / rect.height) * 2 - 1), -1, 1);
    }
    if (dragAction && renderer) {
      const dx = ev.clientX - lastPanX;
      const dy = ev.clientY - lastPanY;
      if (dragAction === 'orbit') {
        renderer.setExplodedOrbit(renderer.getExplodedOrbit() + dx * 0.0045);
        if (paused || deterministicMode) renderer.render(currentParams);
      } else {
        renderer.panByCssPixels(dx, dy);
        if (paused || deterministicMode) renderer.render(currentParams);
      }
      lastPanX = ev.clientX;
      lastPanY = ev.clientY;
    }
  });
  canvas.addEventListener('pointerup', () => {
    dragAction = null;
  });
  canvas.addEventListener('pointercancel', () => {
    dragAction = null;
  });
  canvas.addEventListener('dblclick', () => {
    renderer?.resetCamera();
    if (paused || deterministicMode) renderer?.render(currentParams);
  });
  canvas.addEventListener('wheel', ev => {
    if (!renderer) return;
    ev.preventDefault();
    const factor = ev.deltaY < 0 ? 1.1 : 1 / 1.1;
    renderer.zoomBy(factor);
  }, { passive: false });

  // Also track pointer smoothly anywhere in window while stage is active
  const onWindowPointerMove = ev => {
    if (paused || destroyed || !activeBundle || pixelEditor.isOpen) return;
    const rect = stageWrap.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    mouseNormX = clamp(((ev.clientX - rect.left) / rect.width) * 2 - 1, -1.25, 1.25);
    mouseNormY = clamp(-(((ev.clientY - rect.top) / rect.height) * 2 - 1), -1.25, 1.25);
  };
  window.addEventListener('pointermove', onWindowPointerMove, { passive: true });

  // Global keyboard shortcuts (Esc exits OBS clean mode; 1-9 trigger expressions while viewport active)
  const onWindowKeyDown = ev => {
    if (destroyed || pixelEditor.isOpen) return;
    if (ev.key === 'Escape' && obsCleanMode) {
      setObsCleanMode(false);
      return;
    }
    if (ev.key === 'Escape' && !pickOverlay.hidden) {
      hidePickOverlay();
      return;
    }
    if (paused || !activeBundle) return;
    const tag = (ev.target?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;

    const expr = (activeBundle.rig.expressions || []).find(
      e => e.hotkey && String(e.hotkey).toLowerCase() === ev.key.toLowerCase()
    );
    if (expr) {
      activeExpressionId = activeExpressionId === expr.id ? null : expr.id;
      syncExpressionChips();
    }
  };
  window.addEventListener('keydown', onWindowKeyDown);

  const unsubLocale = onLocaleChange(() => refreshLabels());

  // Seed initial UI state for new toolbar controls once SDK renderer is ready
  if (renderer) {
    seeThroughBtn.classList.toggle('active', Boolean(renderer.getSeeThrough?.()));
    seeThroughBtn.setAttribute('aria-pressed', String(Boolean(renderer.getSeeThrough?.())));
    seeThroughLashCb.checked = Boolean(renderer.getSeeThroughLash?.());
    for (const btn of root.querySelectorAll('[data-debug-channel]')) {
      btn.classList.toggle('active-debug', btn.dataset.debugChannel === (renderer.getDebugChannel?.() || 'color'));
    }
  }
  pickCloseBtn.textContent = '✕';

  // --- Sync from MorphoGem .mgem Project ---
  async function syncFromProject() {
    if (destroyed) return;
    const revision = ++syncRevision;
    const stateObj = typeof hooks.get === 'function' ? hooks.get() : null;
    const project = stateObj?.project || stateObj;
    const files = stateObj?.files || new Map();

    const found = findProjectLive2DSource(project, files);
    if (!found) {
      lastProjectStamp = '';
      if (!activeBundle || !userLoadedCustom) {
        if (!userLoadedCustom && activeBundle) {
          pixelEditor.close();
          activePixelTarget = null;
          editedLayerPngs.clear();
          editedHeadMorphPngs.clear();
          markRigTweaksDirty(false);
          activeProjectSource = null;
          hidePickOverlay();
          renderer?.clearRig();
          activeBundle = null;
          updateCharacterSummaryUI();
          rebuildInspectorLists();
        }
        emptyOverlay.hidden = Boolean(activeBundle);
      }
      return;
    }

    if (found.stamp === lastProjectStamp && activeBundle && activeProjectSource?.projectId === project.id && !userLoadedCustom) {
      return;
    }

    try {
      let rigObj = found.rig && structuredClone(found.rig);
      let baseDir = found.baseDir || '';
      if (found.kind === 'rig_file') {
        rigObj = JSON.parse(dec.decode(found.rigBytes));
        baseDir = dirnameOf(found.rigPath);
      }
      const bundle = await decodeRigFromFilesMap(rigObj, files, baseDir, {
        headMorphPath: found.headMorphPath,
        layerPathById: found.layerPathById,
        viewPathByKey: found.viewPathByKey,
        normalMapPath: found.normalMapPath,
        specularMaskPath: found.specularMaskPath,
        depthMapPath: found.depthMapPath,
        hairFlowMapPath: found.hairFlowMapPath,
        audit: found.audit,
        sourceLabel: found.label,
      });
      if (destroyed || revision !== syncRevision) return;
      await loadRigBundle(bundle, {
        projectId: project.id,
        stamp: found.stamp,
        nodeId: found.nodeId,
        kind: found.kind,
        rigPath: found.rigPath || '',
        baseDir,
        layerPathById: bundle.layerPathById,
        headMorphPath: bundle.headMorphPath || found.headMorphPath || '',
        headMorphViewPathByKey: bundle.headMorphViewPathByKey,
        viewPathByKey: found.viewPathByKey,
      });
    } catch (err) {
      console.warn('[viewport-2d] Project sync failed:', err);
      pushCapturedError(err?.message || String(err));
      notify(tr(`加载项目 2.5D 资产失败：${err.message || err}`, `Failed to load project 2.5D rig: ${err.message || err}`), 4800);
    }
  }

  // --- Headless Automated QA & Dynamic Inspection Hook (`window.__morphoLive2D`) ---
  function ensureCanvasReadyForRender() {
    if (!renderer) return;
    const rect = stageWrap.getBoundingClientRect();
    if (rect.width >= 10 && rect.height >= 10) {
      renderer.resize(rect.width, rect.height);
    } else if (canvas.width < 16 || canvas.height < 16) {
      renderer.resize(800, 720);
    }
  }

  const morphoLive2DApi = {
    openPixelEditor,
    openHeadMorphPixelEditor,
    hasEditedLayers: () => editedLayerPngs.size > 0 || editedHeadMorphPngs.size > 0,
    get ready() {
      return Boolean(renderer && activeBundle?.rig && renderer.layerEntries.length > 0);
    },
    getRigSummary() {
      const rig = activeBundle?.rig;
      const headBone = (rig?.bones || []).find(b => /head/i.test(b.id || ''));
      const headRegion = headBone ? renderer?.regions?.get(headBone.id) || null : null;
      return {
        name: rig?.name || activeBundle?.sourceLabel || '',
        canvas: rig?.canvas ? { width: rig.canvas.width, height: rig.canvas.height } : null,
        headRegion: headRegion ? { ...headRegion } : null,
        layerCount: rig?.layers?.length || 0,
        boneCount: rig?.bones?.length || 0,
        hasLighting: Boolean(renderer?.hasNormalMap()),
        hasHeadMorph: Boolean(renderer?.hasHeadMorph()),
        headMorphViews: getEditableHeadMorphViews(),
        hasDepthMap: Boolean(renderer?.hasDepthMap?.()),
        hasHairFlowMap: Boolean(renderer?.hasHairFlowMap?.()),
        seeThrough: Boolean(renderer?.getSeeThrough?.()),
        seeThroughLash: Boolean(renderer?.getSeeThroughLash?.()),
        eyeParallax: Boolean(renderer?.getEyeParallaxEnabled?.()),
        debugChannel: renderer?.getDebugChannel?.() || 'color',
        viewMode: renderer?.viewMode || 'stage',
        flipX: Boolean(renderer?.getFlipX?.()),
        layers: (rig?.layers || []).map(l => ({
          id: l.id,
          name: l.name || l.id,
          zIndex: Number(l.zIndex) || 0,
          bbox: l.bbox ? { x: l.bbox.x, y: l.bbox.y, width: l.bbox.width, height: l.bbox.height } : null,
          defaultVisible: l.defaultVisible !== false,
          defaultOpacity: Number.isFinite(l.defaultOpacity) ? l.defaultOpacity : 1,
        })),
        expressions: (rig?.expressions || []).map(e => ({ id: e.id, name: e.name || e.id })),
      };
    },
    setEyeParallax(enabled) {
      renderer?.setEyeParallaxEnabled?.(Boolean(enabled));
      if (paused || deterministicMode) renderer?.render?.(currentParams, { deterministic: deterministicMode });
      return Boolean(renderer?.getEyeParallaxEnabled?.());
    },
    getEyeParallax() {
      return Boolean(renderer?.getEyeParallaxEnabled?.());
    },
    setSeeThrough(enabled) {
      setSeeThroughUI(Boolean(enabled));
      return Boolean(renderer?.getSeeThrough?.());
    },
    getSeeThrough() {
      return Boolean(renderer?.getSeeThrough?.());
    },
    setSeeThroughLash(enabled) {
      setSeeThroughLashUI(Boolean(enabled));
      return Boolean(renderer?.getSeeThroughLash?.());
    },
    getSeeThroughLash() {
      return Boolean(renderer?.getSeeThroughLash?.());
    },
    setSeeThroughStrengths(opts) {
      renderer?.setSeeThroughStrengths?.(opts);
      if (seeThroughLashCb && renderer?.getSeeThroughLash) {
        seeThroughLashCb.checked = renderer.getSeeThroughLash();
      }
      if (paused || deterministicMode) renderer?.render?.(currentParams, { deterministic: deterministicMode });
      return renderer?.getSeeThroughStrengths?.() || { brow: 0.68, lash: 0 };
    },
    getSeeThroughStrengths() {
      return renderer?.getSeeThroughStrengths?.() || { brow: 0.68, lash: 0 };
    },
    setDebugChannel(ch) {
      setDebugChannelUI(ch);
      return renderer?.getDebugChannel?.() || 'color';
    },
    getDebugChannel() {
      return renderer?.getDebugChannel?.() || 'color';
    },
    pickLayersAtPoint(canvasX, canvasY) {
      if (!renderer) return [];
      return renderer.pickLayersAtCanvasPoint(Number(canvasX), Number(canvasY)) || [];
    },
    getMeshInversions() {
      if (!renderer) return { totalTriangles: 0, invertedCount: 0, perLayer: [] };
      return renderer.getVisibleTriangleInversions();
    },
    getLayerMetrics() {
      if (!renderer || typeof renderer.getDeformedLayerMetrics !== 'function') {
        return { layerCount: 0, layers: [] };
      }
      return renderer.getDeformedLayerMetrics();
    },
    setLayerPreviewOverrides(opts = {}) {
      if (!renderer) return { soloLayerId: null, opacityMultipliers: {} };
      if (opts && typeof opts === 'object') {
        if (opts.soloLayerId !== undefined) {
          soloLayerId = typeof opts.soloLayerId === 'string' && opts.soloLayerId.length > 0 ? opts.soloLayerId : null;
        }
        if (opts.opacityMultipliers !== undefined) {
          tempLayerOpacities.clear();
          const src = opts.opacityMultipliers;
          const entries = src instanceof Map ? src.entries() : Object.entries(src || {});
          for (const [layerId, value] of entries) {
            const v = Number(value);
            if (!layerId || !Number.isFinite(v)) continue;
            const clamped = clamp(v, 0, 1);
            if (clamped < 0.999) tempLayerOpacities.set(String(layerId), clamped);
          }
        }
        renderer.setLayerPreviewOverrides({ soloLayerId, opacityMultipliers: tempLayerOpacities });
        for (const r of layersContainer.querySelectorAll('.vp2d-layer-row')) {
          const isSolo = soloLayerId === r.dataset.layerId;
          r.classList.toggle('solo-active', isSolo);
          const sb = r.querySelector('.vp2d-solo-btn');
          if (sb) {
            sb.classList.toggle('active', isSolo);
            sb.setAttribute('aria-pressed', String(isSolo));
          }
          const rangeEl = r.querySelector('.vp2d-layer-opacity-range');
          const valEl = r.querySelector('.vp2d-layer-opacity-val');
          if (rangeEl) {
            const cur = tempLayerOpacities.has(r.dataset.layerId) ? tempLayerOpacities.get(r.dataset.layerId) : 1;
            rangeEl.value = String(cur);
            if (valEl) valEl.textContent = `${Math.round(cur * 100)}%`;
          }
        }
        if (paused || deterministicMode) renderer.render(currentParams);
      }
      return renderer.getLayerPreviewOverrides();
    },
    getLayerPreviewOverrides() {
      if (!renderer) return { soloLayerId: null, opacityMultipliers: {} };
      return renderer.getLayerPreviewOverrides();
    },
    async loadDemo() {
      const bundle = buildDemoCharacterBundle();
      await loadRigBundle(bundle);
      ensureCanvasReadyForRender();
      renderer?.render(currentParams);
      return morphoLive2DApi.getRigSummary();
    },
    setDeterministic(enabled) {
      deterministicMode = Boolean(enabled);
      if (deterministicMode) {
        if (faceTracker.active) {
          faceTracker.stop();
          camPreview.hidden = true;
        }
        if (lipSync.isActive()) {
          lipSync.stop();
          syncLipButtons();
        }
        lightFollowMouse = false;
        lightFollowMouseCb.checked = false;
        activeMotionId = null;
        blinkElapsed = -1;
        controlMode = 'manual';
        for (const btn of root.querySelectorAll('[data-ctrl-mode]')) {
          btn.classList.toggle('active', btn.dataset.ctrlMode === 'manual');
        }
        syncMotionChips();
      }
    },
    setPose({
      params,
      expressionId,
      viewMode,
      lighting,
      keyIntensity,
      rimIntensity,
      castShadows,
      flipX,
      bgMode,
      zoom,
      panX,
      panY,
      explodedOrbit,
      stepSeconds,
      seeThrough,
      seeThroughLash,
      debugChannel,
    } = {}) {
      if (!renderer) return;
      if (controlMode !== 'manual') {
        morphoLive2DApi.setDeterministic(true);
      }

      if (viewMode !== undefined) setViewModeUI(viewMode);
      if (bgMode !== undefined) setBgModeUI(bgMode);
      if (flipX !== undefined) setFlipXUI(Boolean(flipX));
      if (seeThrough !== undefined) setSeeThroughUI(Boolean(seeThrough));
      if (seeThroughLash !== undefined) setSeeThroughLashUI(Boolean(seeThroughLash));
      if (debugChannel !== undefined) setDebugChannelUI(debugChannel);
      if (lighting !== undefined) {
        if (typeof lighting === 'boolean') {
          renderer.setLightingConfig({ enabled: lighting });
        } else if (lighting && typeof lighting === 'object') {
          renderer.setLightingConfig(lighting);
        }
      }
      if (keyIntensity !== undefined && Number.isFinite(Number(keyIntensity))) {
        renderer.setLightingConfig({ intensity: Number(keyIntensity) });
      }
      if (rimIntensity !== undefined && Number.isFinite(Number(rimIntensity))) {
        renderer.setLightingConfig({ rimIntensity: Number(rimIntensity) });
      }
      if (castShadows !== undefined) {
        renderer.enableCastShadows = Boolean(castShadows);
      }
      if (zoom !== undefined && Number.isFinite(Number(zoom))) {
        renderer.zoom = clamp(Number(zoom), 0.35, 4.5);
      }
      if (panX !== undefined && Number.isFinite(Number(panX))) {
        renderer.panX = Number(panX);
      }
      if (panY !== undefined && Number.isFinite(Number(panY))) {
        renderer.panY = Number(panY);
      }
      if (explodedOrbit !== undefined && Number.isFinite(Number(explodedOrbit))) {
        renderer.setExplodedOrbit(Number(explodedOrbit));
      }

      if (expressionId !== undefined) {
        activeExpressionId = expressionId || null;
        exprSmoothed = {};
        if (activeExpressionId) {
          const ex = (activeBundle?.rig?.expressions || []).find(e => e.id === activeExpressionId);
          if (ex?.params) {
            for (const [k, v] of Object.entries(ex.params)) {
              exprSmoothed[k] = v;
            }
          }
        }
        syncExpressionChips();
      }

      const explicitKeys = new Set();
      if (params && typeof params === 'object') {
        manualParams = { ...paramDefaults };
        for (const [k, raw] of Object.entries(params)) {
          const num = Number(raw);
          if (!Number.isFinite(num)) continue;
          const def = paramDefById.get(k);
          manualParams[k] = def ? clamp(num, def.min, def.max) : num;
          explicitKeys.add(k);
        }
      }

      const nextParams = { ...paramDefaults, ...manualParams };
      // Apply active expression immediately without smoothing delay (explicit params win on conflict)
      if (activeExpressionId) {
        const ex = (activeBundle?.rig?.expressions || []).find(e => e.id === activeExpressionId);
        if (ex?.params) {
          for (const [k, v] of Object.entries(ex.params)) {
            if (!explicitKeys.has(k)) {
              const def = paramDefById.get(k);
              nextParams[k] = def ? clamp(v, def.min, def.max) : v;
            }
          }
        }
      }
      for (const [k, v] of Object.entries(variantOverrides)) {
        if (!explicitKeys.has(k)) nextParams[k] = v;
      }

      const secs = Number(stepSeconds);
      if (Number.isFinite(secs) && secs > 0) {
        const fixedDt = 1 / 60;
        const steps = Math.min(600, Math.max(1, Math.round(secs / fixedDt)));
        let physOut = {};
        for (let s = 0; s < steps; s++) {
          physOut = physics.step(fixedDt, nextParams);
        }
        for (const [k, v] of Object.entries(physOut)) {
          if (!explicitKeys.has(k)) {
            const def = paramDefById.get(k);
            nextParams[k] = def ? clamp(v, def.min, def.max) : v;
          }
        }
      } else {
        const physOut = physics.step(0, nextParams);
        for (const [k, v] of Object.entries(physOut)) {
          if (!explicitKeys.has(k)) {
            const def = paramDefById.get(k);
            nextParams[k] = def ? clamp(v, def.min, def.max) : v;
          }
        }
      }

      currentParams = nextParams;
      updateLightingUI();
      ensureCanvasReadyForRender();
      try {
        renderer.render(currentParams, { deterministic: true });
      } catch (err) {
        pushCapturedError(err?.stack || err?.message || String(err));
      }
    },
    renderNow() {
      if (!renderer) return;
      ensureCanvasReadyForRender();
      try {
        renderer.render(currentParams, { deterministic: deterministicMode });
      } catch (err) {
        pushCapturedError(err?.stack || err?.message || String(err));
      }
    },
    getConsoleErrors() {
      return [...capturedErrors];
    },
  };

  if (typeof window !== 'undefined') {
    window.__morphoLive2D = morphoLive2DApi;
  }

  function pause() {
    if (paused) return;
    paused = true;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (faceTracker.active) {
      faceTracker.stop();
      camPreview.hidden = true;
      if (controlMode === 'camera') {
        controlMode = 'mouse';
        for (const btn of root.querySelectorAll('[data-ctrl-mode]')) {
          btn.classList.toggle('active', btn.dataset.ctrlMode === 'mouse');
        }
      }
    }
    if (lipSync.isActive()) {
      lipSync.stop();
      syncLipButtons();
    }
    if (obsCleanMode) {
      setObsCleanMode(false);
    }
  }

  function resume() {
    if (destroyed) return;
    paused = false;
    lastFrameTs = 0;
    resizeViewport();
    if (!rafId) {
      rafId = requestAnimationFrame(animate);
    }
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    pixelEditor.close();
    activePixelTarget = null;
    editedLayerPngs.clear();
    editedHeadMorphPngs.clear();
    pause();
    ro.disconnect();
    unsubLocale();
    document.removeEventListener('pointerdown', onStageDocPointerDown);
    window.removeEventListener('pointermove', onWindowPointerMove);
    window.removeEventListener('keydown', onWindowKeyDown);
    window.removeEventListener('error', onWindowError);
    window.removeEventListener('unhandledrejection', onWindowRejection);
    if (typeof window !== 'undefined' && window.__morphoLive2D === morphoLive2DApi) {
      delete window.__morphoLive2D;
    }
    if (obsFadeTimer) clearTimeout(obsFadeTimer);
    renderer?.destroy();
    renderer = null;
    root.innerHTML = '';
  }

  refreshLabels();
  resizeViewport();
  // Start paused if hidden; caller invokes resume() when switching to 2D tab, or start running immediately if visible
  const isInitiallyVisible = root.offsetParent !== null || getComputedStyle(root).display !== 'none';
  if (isInitiallyVisible) {
    resume();
  } else {
    paused = true;
  }

  return {
    sync: syncFromProject,
    resize: resizeViewport,
    pause,
    resume,
    loadRigBundle,
    destroy,
    refreshLabels,
  };
}

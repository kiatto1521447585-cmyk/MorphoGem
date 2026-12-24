#!/usr/bin/env node
/**
 * MorphoGem Zero-Dependency Headless Edge/Chrome CDP Dynamic Live2D QA Runner (MIT License).
 *
 * Launches a local headless Chromium/Edge instance (WebGL2 via ANGLE SwiftShader) and drives
 * `window.__morphoLive2D` through pure native `fetch` + `WebSocket` CDP calls (zero npm deps!):
 *   1. 3x3 extreme head-turn grid (`ParamAngleX: -26 / 0 / +26` x `ParamAngleY: +18 / 0 / -18`,
 *      `ParamAngleZ: ±6`) composited on an offscreen browser canvas -> `qa_turn_9grid.png`
 *   2. Up to 8 quick expressions grid -> `qa_expressions_grid.png`
 *   3. 3D acrylic exploded cel view (`viewMode: 'exploded'`) -> `qa_exploded_cel.png`
 *   4. Contour-clipped live mesh view (`viewMode: 'mesh'`) -> `qa_live_mesh.png`
 *   5. Collects CDP `Runtime.exceptionThrown`, console errors, and `window.__morphoLive2D.getConsoleErrors()`
 *      -> `qa_report.json` (exits with code 2 if any runtime/console error occurred).
 *
 * Usage:
 *   node scripts/live2d/qa_render_studio.mjs [--url http://127.0.0.1:8769] [--project path/to/project.mgem] [--out out_dir] [--demo]
 */

import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import {spawn, spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

function printHelp() {
  console.log(`MorphoGem Headless CDP Live2D 2.5D QA Runner (zero npm dependencies)

Usage:
  node scripts/live2d/qa_render_studio.mjs [options]

Options:
  --url <origin>       Connect to an already running MorphoGem server (otherwise spawns one on a free port)
  --project <file>     Load a local .mgem project file into the session before QA
  --out <dir>          Output directory for QA PNGs and qa_report.json (default: ./qa_live2d_out)
  --demo               Force loading the built-in 2.5D demo avatar via window.__morphoLive2D.loadDemo()
  --regression-cases <dir>  Replay every *.json bad-frame regression case inside <dir>
  --fail-on-inversion  Exit non-zero when extreme-pose mesh triangle inversions are detected
  --compare-report <file>   Compare current QA run against a prior qa_report.json (inversions, cases, layer drift)
  --fail-on-regression      Exit non-zero when --compare-report detects regressions (errors/inversions/broken cases)
  MGEM_QA_OFFLINE_DEMO=1  Use local CDP pipes and read-only in-process requests for --demo only
  --browser <path>     Explicit Edge/Chrome executable path (or set env CDP_BROWSER)
  --width <px>         Browser viewport width (default: 1280)
  --height <px>        Browser viewport height (default: 900)
  --timeout <ms>       Ready timeout in milliseconds (default: 30000)
  -h, --help           Show this help text
`);
}

function parseArgs(argv) {
  const opts = {
    url: '',
    project: '',
    out: '',
    demo: false,
    regressionCases: '',
    failOnInversion: false,
    compareReport: '',
    failOnRegression: false,
    browser: '',
    width: 1280,
    height: 900,
    timeout: 30000,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-h' || a === '--help') {
      opts.help = true;
    } else if (a === '--demo') {
      opts.demo = true;
    } else if (a === '--fail-on-inversion') {
      opts.failOnInversion = true;
    } else if (a === '--compare-report' && argv[i + 1]) {
      opts.compareReport = argv[++i];
    } else if (a === '--fail-on-regression') {
      opts.failOnRegression = true;
    } else if (a === '--regression-cases' && argv[i + 1]) {
      opts.regressionCases = argv[++i];
    } else if (a === '--url' && argv[i + 1]) {
      opts.url = argv[++i];
    } else if (a === '--project' && argv[i + 1]) {
      opts.project = argv[++i];
    } else if (a === '--out' && argv[i + 1]) {
      opts.out = argv[++i];
    } else if (a === '--browser' && argv[i + 1]) {
      opts.browser = argv[++i];
    } else if (a === '--width' && argv[i + 1]) {
      opts.width = Math.max(640, Number(argv[++i]) || 1280);
    } else if (a === '--height' && argv[i + 1]) {
      opts.height = Math.max(480, Number(argv[++i]) || 900);
    } else if (a === '--timeout' && argv[i + 1]) {
      opts.timeout = Math.max(5000, Number(argv[++i]) || 30000);
    }
  }
  return opts;
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

function findBrowserExecutable(explicitPath = '') {
  const candidates = [];
  if (explicitPath) candidates.push(explicitPath);
  if (process.env.CDP_BROWSER) candidates.push(process.env.CDP_BROWSER);
  if (process.env.EDGE_PATH) candidates.push(process.env.EDGE_PATH);
  if (process.env.CHROME_PATH) candidates.push(process.env.CHROME_PATH);

  if (process.platform === 'win32') {
    const localApp = process.env.LOCALAPPDATA || '';
    const pf = process.env.PROGRAMFILES || 'C:\\Program Files';
    const pf86 = process.env['PROGRAMFILES(X86)'] || 'C:\\Program Files (x86)';
    candidates.push(
      path.join(pf86, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(pf, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(localApp, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      path.join(pf, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf86, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(localApp, 'Google', 'Chrome', 'Application', 'chrome.exe'),
      path.join(pf, 'Chromium', 'Application', 'chrome.exe')
    );
  } else if (process.platform === 'darwin') {
    candidates.push(
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Chromium.app/Contents/MacOS/Chromium'
    );
  } else {
    candidates.push(
      '/usr/bin/microsoft-edge',
      '/usr/bin/google-chrome',
      '/usr/bin/google-chrome-stable',
      '/usr/bin/chromium',
      '/usr/bin/chromium-browser'
    );
  }

  for (const c of candidates) {
    if (c && fsSync.existsSync(c)) {
      return c;
    }
  }
  return null;
}

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect(timeoutMs = 10000) {
    if (typeof WebSocket !== 'function') {
      throw Error('Global WebSocket API is unavailable; Node.js >= 22 is required for zero-dependency CDP.');
    }
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('CDP WebSocket connect timeout')), timeoutMs);
      this.ws.addEventListener('open', () => {
        clearTimeout(timer);
        resolve();
      });
      this.ws.addEventListener('error', ev => {
        clearTimeout(timer);
        reject(Error(`CDP WebSocket error: ${ev?.message || 'connection failed'}`));
      });
    });

    this.ws.addEventListener('message', ev => this.receive(ev.data));
    this.ws.addEventListener('close', () => this.disconnected());
  }

  receive(data) {
    let msg;
    try {
      msg = JSON.parse(typeof data === 'string' ? data : Buffer.from(data).toString('utf8'));
    } catch {
      return;
    }
    if (msg.id && this.pending.has(msg.id)) {
      const entry = this.pending.get(msg.id);
      this.pending.delete(msg.id);
      clearTimeout(entry.timer);
      if (msg.error) {
        entry.reject(Error(`CDP ${entry.method} error: ${msg.error.message || JSON.stringify(msg.error)}`));
      } else {
        entry.resolve(msg.result || {});
      }
      return;
    }
    if (msg.method) {
      const cbs = this.listeners.get(msg.method);
      if (cbs) {
        for (const cb of cbs) {
          try { cb(msg.params || {}); } catch {}
        }
      }
    }
  }

  disconnected() {
    for (const [, entry] of this.pending) {
      clearTimeout(entry.timer);
      entry.reject(Error('CDP WebSocket closed unexpectedly'));
    }
    this.pending.clear();
  }

  async connectPipe(browser, server, baseUrl) {
    const [, , , input, output] = browser.stdio;
    let pending = '';
    output.setEncoding('utf8');
    output.on('data', chunk => {
      const messages = (pending + chunk).split('\0');
      pending = messages.pop();
      for (const msg of messages) this.receive(msg);
    });
    input.on('error', () => this.disconnected());
    output.on('error', () => this.disconnected());
    output.on('close', () => {
      if (this.ws) this.ws.readyState = WebSocket.CLOSED;
      this.disconnected();
    });
    this.ws = {
      readyState: WebSocket.OPEN,
      send: raw => input.write(raw + '\0'),
      close: () => input.end(),
    };
    const {targetInfos} = await this.send('Target.getTargets');
    const page = targetInfos.find(t => t.type === 'page');
    if (!page) throw Error('Missing Chromium page target');
    const {sessionId} = await this.send('Target.attachToTarget', {targetId: page.targetId, flatten: true});
    this.sessionId = sessionId;

    // Run the real local server handlers in process for the built-in demo.
    // No external requests or write methods are allowed on this transport.
    this.on('Fetch.requestPaused', ({requestId, request}) => {
      const url = new URL(request.url);
      if (url.origin !== new URL(baseUrl).origin || request.method !== 'GET') {
        this.send('Fetch.failRequest', {requestId, errorReason: 'BlockedByClient'}).catch(() => {});
        return;
      }
      const req = {url: url.pathname + url.search, method: 'GET', headers: {host: url.host}};
      let responseCode = 200;
      let responseHeaders = [];
      server.emit('request', req, {
        writeHead(code, headers = {}) {
          responseCode = code;
          responseHeaders = Object.entries(headers).map(([name, value]) => ({name, value: String(value)}));
        },
        end: bytes => {
          const body = Buffer.from(bytes || '').toString('base64');
          return this.send('Fetch.fulfillRequest', {requestId, responseCode, responseHeaders, body})
            .catch(() => {});
        },
      });
    });
    await this.send('Fetch.enable', {patterns: [{urlPattern: '*'}]});
  }

  on(eventName, handler) {
    if (!this.listeners.has(eventName)) this.listeners.set(eventName, []);
    this.listeners.get(eventName).push(handler);
  }

  send(method, params = {}, timeoutMs = 30000) {
    return new Promise((resolve, reject) => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
        reject(Error(`CDP socket not open for ${method}`));
        return;
      }
      const id = this.nextId++;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(Error(`CDP timeout (${timeoutMs}ms) calling ${method}`));
      }, timeoutMs);
      this.pending.set(id, {resolve, reject, timer, method});
      const sessionId = method === 'Browser.close' ? undefined : this.sessionId;
      this.ws.send(JSON.stringify({id, method, params, sessionId}));
    });
  }

  async evalJs(expression, timeoutMs = 30000) {
    const res = await this.send(
      'Runtime.evaluate',
      {
        expression,
        awaitPromise: true,
        returnByValue: true,
      },
      timeoutMs
    );
    if (res.exceptionDetails) {
      const text =
        res.exceptionDetails.exception?.description ||
        res.exceptionDetails.text ||
        'Runtime evaluation exception';
      throw Error(text);
    }
    return res.result ? res.result.value : undefined;
  }

  async close() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try { this.ws.close(); } catch {}
    }
  }
}

async function waitForCdpTarget(port, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const list = await res.json();
        const page = list.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {
      // keep waiting for browser startup
    }
    await sleep(180);
  }
  throw Error(`Timed out waiting for headless browser CDP endpoint on port ${port}`);
}

function decodePngDataUrl(dataUrl) {
  const str = String(dataUrl || '');
  const idx = str.indexOf(',');
  if (idx < 0) throw Error('Invalid PNG data URL returned from browser');
  return Buffer.from(str.slice(idx + 1), 'base64');
}

async function captureStageFrameDataUrl(cdp, {transparent = false} = {}) {
  // Primary path: grab the live WebGL2 canvas inside requestAnimationFrame right after renderNow()
  const fast = await cdp.evalJs(`(async () => {
    const transparent = ${JSON.stringify(Boolean(transparent))};
    const api = window.__morphoLive2D || {};
    const canvas = (typeof api.getCanvas === 'function' ? api.getCanvas() : null)
      || document.querySelector('#vp2dCanvas')
      || document.querySelector('#viewport2DWorkspace canvas');
    if (!canvas || canvas.width < 2 || canvas.height < 2) {
      return { ok: false, reason: 'canvas_missing' };
    }
    const rect = canvas.getBoundingClientRect();
    const waitRaf = () => new Promise(r => requestAnimationFrame(() => r()));
    await waitRaf();
    await waitRaf();

    let dataUrl = null;
    if (!transparent && typeof api.capturePngDataUrl === 'function') {
      try { dataUrl = await api.capturePngDataUrl(); } catch {}
    }
    if (!dataUrl) {
      dataUrl = await new Promise(resolve => {
        requestAnimationFrame(() => {
          try { if (typeof api.renderNow === 'function') api.renderNow(); } catch {}
          try {
            const tmp = document.createElement('canvas');
            tmp.width = canvas.width;
            tmp.height = canvas.height;
            const ctx = tmp.getContext('2d');
            if (transparent) {
              ctx.clearRect(0, 0, tmp.width, tmp.height);
              ctx.drawImage(canvas, 0, 0);
              resolve(tmp.toDataURL('image/png'));
              return;
            }
            ctx.fillStyle = '#0f172a';
            ctx.fillRect(0, 0, tmp.width, tmp.height);
            ctx.drawImage(canvas, 0, 0);
            // Sample a grid of points to ensure the GL drawing buffer wasn't cleared
            const s = ctx.getImageData(0, 0, tmp.width, tmp.height).data;
            let nonBg = 0;
            const step = Math.max(4, Math.floor(s.length / 4 / 2000)) * 4;
            for (let i = 0; i < s.length; i += step) {
              if (Math.abs(s[i] - 15) + Math.abs(s[i + 1] - 23) + Math.abs(s[i + 2] - 42) > 12) {
                nonBg++;
              }
            }
            resolve(nonBg > 8 ? tmp.toDataURL('image/png') : null);
          } catch {
            resolve(null);
          }
        });
      });
    }
    return {
      ok: Boolean(dataUrl),
      dataUrl,
      rect: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
    };
  })()`);

  if (fast?.ok && fast.dataUrl) {
    return fast.dataUrl;
  }

  // Fallback path: clip CDP Page.captureScreenshot to the exact canvas bounding rect
  const rect = fast?.rect;
  if (!rect || rect.width < 2 || rect.height < 2) {
    throw Error('Unable to capture 2.5D stage canvas: canvas rect is empty');
  }
  const shot = await cdp.send('Page.captureScreenshot', {
    format: 'png',
    clip: {
      x: Math.max(0, rect.x),
      y: Math.max(0, rect.y),
      width: Math.max(2, rect.width),
      height: Math.max(2, rect.height),
      scale: 1,
    },
  });
  return `data:image/png;base64,${shot.data}`;
}

async function applyLive2DPose(
  cdp,
  {
    params = {},
    viewMode = 'stage',
    expressionId = null,
    explodedOrbit = undefined,
    stepSeconds = undefined,
    zoom = undefined,
    panX = undefined,
    panY = undefined,
    lighting = undefined,
    castShadows = undefined,
    flipX = undefined,
    seeThrough = undefined,
    debugChannel = undefined,
    bgMode = undefined,
    soloLayerId = undefined,
  } = {}
) {
  await cdp.evalJs(`(async () => {
    const api = window.__morphoLive2D || {};
    const poseArg = ${JSON.stringify({
      params,
      expressionId,
      viewMode,
      ...(explodedOrbit !== undefined ? {explodedOrbit} : {}),
      ...(stepSeconds !== undefined ? {stepSeconds} : {}),
      ...(zoom !== undefined ? {zoom} : {}),
      ...(panX !== undefined ? {panX} : {}),
      ...(panY !== undefined ? {panY} : {}),
      ...(lighting !== undefined ? {lighting} : {}),
      ...(castShadows !== undefined ? {castShadows} : {}),
      ...(flipX !== undefined ? {flipX} : {}),
      ...(seeThrough !== undefined ? {seeThrough} : {}),
      ...(debugChannel !== undefined ? {debugChannel} : {}),
      ...(bgMode !== undefined ? {bgMode} : {}),
    })};
    const soloArg = ${JSON.stringify(soloLayerId === undefined ? '__UNSET__' : soloLayerId)};

    if (typeof api.setDeterministic === 'function') {
      api.setDeterministic(true);
    }
    if (soloArg !== '__UNSET__' && typeof api.setLayerPreviewOverrides === 'function') {
      api.setLayerPreviewOverrides({ soloLayerId: soloArg });
    }
    if (typeof api.setPose === 'function') {
      await api.setPose(poseArg);
    } else {
      if (poseArg.viewMode) {
        const btn = document.querySelector('[data-view-mode="' + poseArg.viewMode + '"]');
        if (btn && !btn.classList.contains('active')) btn.click();
      }
      if (typeof api.setParams === 'function') {
        api.setParams(poseArg.params || {});
      }
    }
    if (typeof api.renderNow === 'function') {
      api.renderNow();
    }
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  })()`);
}

async function composeGridInBrowser(cdp, {title, cols, rows, cellW, cellH, tiles}) {
  // Pass tile PNG data URLs to an offscreen browser 2D canvas and draw clean labeled grid
  const dataUrl = await cdp.evalJs(`(async () => {
    const title = ${JSON.stringify(title)};
    const cols = ${JSON.stringify(cols)};
    const rows = ${JSON.stringify(rows)};
    const cellW = ${JSON.stringify(cellW)};
    const cellH = ${JSON.stringify(cellH)};
    const tiles = ${JSON.stringify(tiles)};

    const pad = 12;
    const headerH = 38;
    const labelH = 26;
    const totalW = cols * cellW + (cols + 1) * pad;
    const totalH = headerH + rows * (cellH + labelH) + (rows + 1) * pad;

    const canvas = document.createElement('canvas');
    canvas.width = totalW;
    canvas.height = totalH;
    const ctx = canvas.getContext('2d');

    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, totalW, totalH);

    // Header bar
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(0, 0, totalW, headerH);
    ctx.fillStyle = '#f8fafc';
    ctx.font = 'bold 16px "Segoe UI", system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText(title, pad, headerH / 2);

    const loadImg = src => new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error('Failed to decode tile image'));
      im.src = src;
    });

    for (let i = 0; i < tiles.length; i++) {
      const t = tiles[i];
      const col = i % cols;
      const row = Math.floor(i / cols);
      const x = pad + col * (cellW + pad);
      const y = headerH + pad + row * (cellH + labelH + pad);

      // Cell container
      ctx.fillStyle = '#111827';
      ctx.fillRect(x, y, cellW, cellH + labelH);
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, cellW - 1, cellH + labelH - 1);

      // Top label strip
      ctx.fillStyle = '#1e293b';
      ctx.fillRect(x + 1, y + 1, cellW - 2, labelH - 1);
      ctx.fillStyle = t.labelColor || '#38bdf8';
      ctx.font = '600 13px Consolas, "Segoe UI", monospace';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(t.label || ''), x + 8, y + labelH / 2);

      // Optional per-tile inspection backdrop (e.g. #9EABAD light gray & #1E2228 dark slate)
      if (t.tileBg) {
        ctx.fillStyle = String(t.tileBg);
        ctx.fillRect(x + 1, y + labelH, cellW - 2, cellH - 1);
      }

      // Fit tile image cleanly inside cell
      const im = await loadImg(t.dataUrl);
      const scale = Math.min(cellW / Math.max(1, im.width), cellH / Math.max(1, im.height));
      const dw = Math.round(im.width * scale);
      const dh = Math.round(im.height * scale);
      const dx = x + Math.floor((cellW - dw) / 2);
      const dy = y + labelH + Math.floor((cellH - dh) / 2);
      ctx.drawImage(im, dx, dy, dw, dh);
    }

    return canvas.toDataURL('image/png');
  })()`, 60000);
  return decodePngDataUrl(dataUrl);
}

async function collectMeshInversions(cdp, poseLabel) {
  const raw = await cdp.evalJs(`(() => {
    const api = window.__morphoLive2D || {};
    if (typeof api.getMeshInversions !== 'function') {
      return { available: false, totalTriangles: 0, invertedCount: 0, perLayer: [] };
    }
    try {
      const r = api.getMeshInversions() || {};
      return {
        available: true,
        totalTriangles: Math.max(0, Number(r.totalTriangles) || 0),
        invertedCount: Math.max(0, Number(r.invertedCount) || 0),
        perLayer: Array.isArray(r.perLayer) ? r.perLayer : [],
      };
    } catch (err) {
      return { available: false, error: String(err && err.message || err), totalTriangles: 0, invertedCount: 0, perLayer: [] };
    }
  })()`).catch(() => ({available: false, totalTriangles: 0, invertedCount: 0, perLayer: []}));

  const perLayer = Array.isArray(raw?.perLayer) ? raw.perLayer : [];
  const offenders = perLayer
    .filter(l => l && (Number(l.inverted) || 0) > 0)
    .map(l => ({
      layerId: String(l.layerId ?? ''),
      total: Math.max(0, Number(l.total) || 0),
      inverted: Math.max(0, Number(l.inverted) || 0),
    }))
    .sort((a, b) => b.inverted - a.inverted)
    .slice(0, 8);
  return {
    pose: String(poseLabel),
    totalTriangles: Math.max(0, Number(raw?.totalTriangles) || 0),
    invertedCount: Math.max(0, Number(raw?.invertedCount) || 0),
    worstLayers: offenders,
    available: Boolean(raw?.available),
  };
}

async function collectPoseLayerMetrics(cdp, poseLabel) {
  const raw = await cdp.evalJs(`(() => {
    const api = window.__morphoLive2D || {};
    if (typeof api.getLayerMetrics !== 'function') {
      return { available: false, layerCount: 0, layers: [] };
    }
    try {
      const r = api.getLayerMetrics() || {};
      return {
        available: true,
        layerCount: Math.max(0, Number(r.layerCount) || 0),
        layers: Array.isArray(r.layers) ? r.layers : [],
      };
    } catch (err) {
      return { available: false, error: String(err && err.message || err), layerCount: 0, layers: [] };
    }
  })()`).catch(() => ({available: false, layerCount: 0, layers: []}));

  const layers = (Array.isArray(raw?.layers) ? raw.layers : [])
    .filter(l => l && typeof l.layerId === 'string' && l.layerId)
    .map(l => ({
      layerId: String(l.layerId),
      zIndex: Number(l.zIndex) || 0,
      alpha: Number(l.alpha) || 0,
      bbox: {
        x: Number(l.bbox?.x) || 0,
        y: Number(l.bbox?.y) || 0,
        width: Number(l.bbox?.width) || 0,
        height: Number(l.bbox?.height) || 0,
      },
      centroid: {
        x: Number(l.centroid?.x) || 0,
        y: Number(l.centroid?.y) || 0,
      },
    }));

  return {
    pose: String(poseLabel),
    available: Boolean(raw?.available),
    layerCount: layers.length,
    layers,
  };
}

/**
 * Pure before/after diff between two `qa_report.json` objects.
 * Quantifies mesh inversion changes, bad-frame regression case flips, error deltas,
 * and per-pose deformed layer centroid/bbox drift across shared poses & layers.
 */
export function compareQaReports(beforeReport, afterReport, options = {}) {
  const before = beforeReport && typeof beforeReport === 'object' ? beforeReport : {};
  const after = afterReport && typeof afterReport === 'object' ? afterReport : {};

  const beforeErrs = Array.isArray(before.runtimeExceptions) ? before.runtimeExceptions.length : 0;
  const afterErrs = Array.isArray(after.runtimeExceptions) ? after.runtimeExceptions.length : 0;
  const beforeConsole = Array.isArray(before.consoleErrors) ? before.consoleErrors.length : 0;
  const afterConsole = Array.isArray(after.consoleErrors) ? after.consoleErrors.length : 0;
  const errorDelta = {
    runtimeExceptions: afterErrs - beforeErrs,
    consoleErrors: afterConsole - beforeConsole,
  };

  // Mesh inversions comparison
  const bInvTotal = Math.max(0, Number(before.meshInversions?.totalInvertedTriangles) || 0);
  const aInvTotal = Math.max(0, Number(after.meshInversions?.totalInvertedTriangles) || 0);
  const inversionDelta = aInvTotal - bInvTotal;

  const bInvByPose = new Map();
  for (const p of Array.isArray(before.meshInversions?.perPose) ? before.meshInversions.perPose : []) {
    if (p && typeof p.pose === 'string') bInvByPose.set(p.pose, Math.max(0, Number(p.invertedCount) || 0));
  }
  const improvedPoses = [];
  const regressedPoses = [];
  let comparedInversionPoses = 0;
  for (const p of Array.isArray(after.meshInversions?.perPose) ? after.meshInversions.perPose : []) {
    if (!p || typeof p.pose !== 'string' || !bInvByPose.has(p.pose)) continue;
    comparedInversionPoses++;
    const prev = bInvByPose.get(p.pose);
    const cur = Math.max(0, Number(p.invertedCount) || 0);
    if (cur < prev) {
      improvedPoses.push({pose: p.pose, before: prev, after: cur, delta: cur - prev});
    } else if (cur > prev) {
      regressedPoses.push({pose: p.pose, before: prev, after: cur, delta: cur - prev});
    }
  }
  improvedPoses.sort((a, b) => a.delta - b.delta);
  regressedPoses.sort((a, b) => b.delta - a.delta);

  // Bad-frame regression cases comparison
  const bCases = new Map();
  for (const c of Array.isArray(before.regressionCases?.results) ? before.regressionCases.results : []) {
    if (c && typeof c.name === 'string') bCases.set(c.name, Boolean(c.passed));
  }
  const fixedCases = [];
  const brokenCases = [];
  for (const c of Array.isArray(after.regressionCases?.results) ? after.regressionCases.results : []) {
    if (!c || typeof c.name !== 'string' || !bCases.has(c.name)) continue;
    const prevPass = bCases.get(c.name);
    const curPass = Boolean(c.passed);
    if (!prevPass && curPass) fixedCases.push(c.name);
    else if (prevPass && !curPass) brokenCases.push(c.name);
  }

  // Per-pose deformed layer geometry drift comparison
  const bMetricsByPose = new Map();
  for (const pm of Array.isArray(before.poseMetrics) ? before.poseMetrics : []) {
    if (!pm || typeof pm.pose !== 'string' || !Array.isArray(pm.layers)) continue;
    const layerMap = new Map();
    for (const l of pm.layers) {
      if (l && typeof l.layerId === 'string') layerMap.set(l.layerId, l);
    }
    bMetricsByPose.set(pm.pose, layerMap);
  }

  let comparedMetricPoses = 0;
  let comparedLayerSamples = 0;
  let maxCentroidDeltaPx = 0;
  const shifts = [];
  for (const pm of Array.isArray(after.poseMetrics) ? after.poseMetrics : []) {
    if (!pm || typeof pm.pose !== 'string' || !Array.isArray(pm.layers)) continue;
    const bLayers = bMetricsByPose.get(pm.pose);
    if (!bLayers) continue;
    comparedMetricPoses++;
    for (const l of pm.layers) {
      if (!l || typeof l.layerId !== 'string') continue;
      const bl = bLayers.get(l.layerId);
      if (!bl) continue;
      comparedLayerSamples++;
      const dx = (Number(l.centroid?.x) || 0) - (Number(bl.centroid?.x) || 0);
      const dy = (Number(l.centroid?.y) || 0) - (Number(bl.centroid?.y) || 0);
      const dist = Math.hypot(dx, dy);
      if (dist > maxCentroidDeltaPx) maxCentroidDeltaPx = dist;
      if (dist >= 0.01) {
        shifts.push({
          pose: pm.pose,
          layerId: l.layerId,
          dx: Number(dx.toFixed(2)),
          dy: Number(dy.toFixed(2)),
          centroidDeltaPx: Number(dist.toFixed(2)),
          bboxWidthDelta: Number(((Number(l.bbox?.width) || 0) - (Number(bl.bbox?.width) || 0)).toFixed(2)),
          bboxHeightDelta: Number(((Number(l.bbox?.height) || 0) - (Number(bl.bbox?.height) || 0)).toFixed(2)),
        });
      }
    }
  }
  shifts.sort((a, b) => b.centroidDeltaPx - a.centroidDeltaPx);
  const topLayerShifts = shifts.slice(0, 10);

  const maxDriftLimit = Number(options.maxCentroidDriftPx);
  const driftExceeded = Number.isFinite(maxDriftLimit) && maxDriftLimit >= 0 && maxCentroidDeltaPx > maxDriftLimit;
  const hasRegression = Boolean(
    errorDelta.runtimeExceptions > 0 ||
      errorDelta.consoleErrors > 0 ||
      inversionDelta > 0 ||
      regressedPoses.length > 0 ||
      brokenCases.length > 0 ||
      driftExceeded
  );

  return {
    ...(options.baselinePath ? {baselinePath: String(options.baselinePath)} : {}),
    comparedPoses: Math.max(comparedInversionPoses, comparedMetricPoses),
    comparedMetricPoses,
    comparedLayerSamples,
    beforeInversions: bInvTotal,
    afterInversions: aInvTotal,
    inversionDelta,
    improvedPoses,
    regressedPoses,
    regressionCaseChanges: {
      fixed: fixedCases,
      broken: brokenCases,
    },
    errorDelta,
    maxCentroidDeltaPx: Number(maxCentroidDeltaPx.toFixed(2)),
    topLayerShifts,
    hasRegression,
  };
}

export function selectSoloInspectionTargets(rigSummary) {
  const cw = Math.max(1, Number(rigSummary?.canvas?.width) || 1024);
  const ch = Math.max(1, Number(rigSummary?.canvas?.height) || 1024);
  const layers = Array.isArray(rigSummary?.layers) ? rigSummary.layers : [];
  const visible = layers.filter(
    l =>
      l &&
      typeof l.id === 'string' &&
      l.defaultVisible !== false &&
      (l.defaultOpacity === undefined || Number(l.defaultOpacity) > 0.05) &&
      l.bbox &&
      Number(l.bbox.width) > 4 &&
      Number(l.bbox.height) > 4
  );
  if (!visible.length) return [];

  const frameBox = (box, minZoom, maxZoom) => {
    const bw = Math.max(16, Number(box.width) || 64);
    const bh = Math.max(16, Number(box.height) || 64);
    const cx = Number(box.x) + bw * 0.5;
    const cy = Number(box.y) + bh * 0.5;
    const fitZoom = (Math.min(cw, ch) * 0.72) / Math.max(bw, bh);
    const zoom = Math.min(maxZoom, Math.max(minZoom, fitZoom));
    return {
      zoom: Number(zoom.toFixed(3)),
      panX: Number((cx - cw * 0.5).toFixed(2)),
      // Compensate renderer's subtle -0.022*ch toolbar headroom offset so target centers cleanly
      panY: Number((cy - ch * 0.5 + ch * 0.022).toFixed(2)),
    };
  };

  const targets = [];
  const pickFirst = re => visible.find(l => re.test(l.id));

  const face = pickFirst(/^(?:face|face_base|head_base)$/i);
  if (face) {
    targets.push({
      layerId: face.id,
      label: `${face.id} (2x)`,
      ...frameBox(face.bbox, 1.8, 2.6),
    });
    const jawBox = {
      x: Number(face.bbox.x) + Number(face.bbox.width) * 0.08,
      y: Number(face.bbox.y) + Number(face.bbox.height) * 0.62,
      width: Number(face.bbox.width) * 0.84,
      height: Number(face.bbox.height) * 0.42,
    };
    targets.push({
      layerId: face.id,
      label: `${face.id} jaw (3x)`,
      ...frameBox(jawBox, 2.8, 4.2),
    });
  }

  const backHair = pickFirst(/(?:^|_)(?:hair_?back|back_?hair)(?:$|_)/i);
  if (backHair) {
    targets.push({
      layerId: backHair.id,
      label: `${backHair.id} (2x)`,
      ...frameBox(backHair.bbox, 1.5, 2.4),
    });
  }

  const frontHair = pickFirst(/(?:^|_)(?:hair_?front|front_?hair|bangs)(?:$|_)/i);
  if (frontHair) {
    targets.push({
      layerId: frontHair.id,
      label: `${frontHair.id} (2x)`,
      ...frameBox(frontHair.bbox, 1.8, 2.6),
    });
  }

  const eye =
    pickFirst(/^(?:eye_l_iris|iris_l|eye_r_iris|iris_r)$/i) ||
    pickFirst(/^(?:eye_l_lash|eyelash_l|eye_r_lash|eyelash_r|eye_l_white|eye_white_l)$/i);
  if (eye) {
    targets.push({
      layerId: eye.id,
      label: `${eye.id} (3x)`,
      ...frameBox(eye.bbox, 2.8, 4.2),
    });
  }

  const mouth = pickFirst(/^(?:mouth_closed|mouth_open|mouth|mouth_base)$/i) || pickFirst(/^mouth/i);
  if (mouth) {
    targets.push({
      layerId: mouth.id,
      label: `${mouth.id} (3x)`,
      ...frameBox(mouth.bbox, 2.8, 4.2),
    });
  }

  if (targets.length < 2) {
    const byArea = [...visible]
      .sort((a, b) => b.bbox.width * b.bbox.height - a.bbox.width * a.bbox.height)
      .slice(0, 4);
    for (const l of byArea) {
      if (targets.some(t => t.layerId === l.id)) continue;
      targets.push({
        layerId: l.id,
        label: `${l.id} (2x)`,
        ...frameBox(l.bbox, 1.6, 3.0),
      });
    }
  }
  return targets.slice(0, 6);
}

export function summarizeMeshInversions(perPose, failOnInversion) {
  const poses = Array.isArray(perPose) ? perPose : [];
  let totalTrianglesChecked = 0;
  let totalInvertedTriangles = 0;
  let maxInvertedInPose = 0;
  let worstPose = null;
  for (const p of poses) {
    totalTrianglesChecked += p.totalTriangles;
    totalInvertedTriangles += p.invertedCount;
    if (p.invertedCount > maxInvertedInPose) {
      maxInvertedInPose = p.invertedCount;
      worstPose = p.pose;
    }
  }
  const checked = poses.filter(p => p.available && p.totalTriangles > 0);
  return {
    totalCheckedPoses: checked.length,
    failed: Boolean(failOnInversion && (!checked.length || checked.length !== poses.length || totalInvertedTriangles > 0)),
    totalTrianglesChecked,
    totalInvertedTriangles,
    maxInvertedInPose,
    worstPose,
    failOnInversion: Boolean(failOnInversion),
    perPose: poses,
  };
}

/** Resolve `candidate` and require it to stay strictly inside `baseDir`. */
function isInsideDir(baseDir, candidate) {
  const base = path.resolve(baseDir);
  const target = path.resolve(candidate);
  const rel = path.relative(base, target);
  return Boolean(rel) && !rel.startsWith('..') && !path.isAbsolute(rel);
}

/**
 * Load every `*.json` regression case from `dir`, rejecting symlinks/traversal outside `dir`.
 * Returns `{ cases: [{ file, name, params, ... } | { file, name, error }], errors: [] }`.
 */
async function loadRegressionCases(dir) {
  const baseDir = path.resolve(dir);
  const out = { cases: [], errors: [] };
  let entries;
  try {
    entries = await fs.readdir(baseDir, {withFileTypes: true});
  } catch (err) {
    out.errors.push(`regression case directory unreadable: ${err?.message || err}`);
    return out;
  }
  const names = entries
    .map(e => e.name)
    .filter(n => n.toLowerCase().endsWith('.json'))
    .sort((a, b) => a.localeCompare(b));
  for (const name of names) {
    const candidate = path.join(baseDir, name);
    if (!isInsideDir(baseDir, candidate)) {
      out.cases.push({file: name, name, error: 'regression case path escapes case directory'});
      continue;
    }
    let stat;
    try {
      stat = await fs.stat(candidate);
      const real = await fs.realpath(candidate);
      if (!isInsideDir(baseDir, real)) {
        out.cases.push({file: name, name, error: 'regression case symlink escapes case directory'});
        continue;
      }
    } catch (err) {
      out.cases.push({file: name, name, error: `cannot stat regression case: ${err?.message || err}`});
      continue;
    }
    if (!stat.isFile()) {
      out.cases.push({file: name, name, error: 'regression case is not a regular file'});
      continue;
    }
    let parsed;
    try {
      const rawText = await fs.readFile(candidate, 'utf8');
      // Windows editors/PowerShell often emit a UTF-8 BOM; strip it before parsing.
      parsed = JSON.parse(rawText.replace(/^\uFEFF/, ''));
    } catch (err) {
      out.cases.push({file: name, name, error: `invalid JSON: ${err?.message || err}`});
      continue;
    }
    const list = Array.isArray(parsed) ? parsed : [parsed];
    list.forEach((item, idx) => {
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        out.cases.push({file: name, name: `${name}#${idx + 1}`, error: 'regression case must be a JSON object'});
        return;
      }
      out.cases.push({...item, file: name, name: String(item.name || name.replace(/\.json$/i, ''))});
    });
  }
  return out;
}

export async function runRegressionCases(cdp, loadedCases) {
  const results = [];
  for (const c of loadedCases) {
    const name = String(c.name || c.file || 'case');
    if (c.error) {
      results.push({
        name,
        file: c.file || null,
        passed: false,
        error: c.error,
        expectLayers: [],
        forbidLayers: [],
        missingLayers: [],
        forbiddenHitLayers: [],
        hits: [],
      });
      continue;
    }
    const params = c.params && typeof c.params === 'object' && !Array.isArray(c.params) ? c.params : {};
    const viewMode = typeof c.viewMode === 'string' && c.viewMode ? c.viewMode : 'stage';
    const expressionId = c.expressionId === undefined ? null : c.expressionId;
    const minAlphaRaw = c.minAlpha === undefined || c.minAlpha === null ? NaN : Number(c.minAlpha);
    const minAlpha = Number.isFinite(minAlphaRaw) ? Math.max(0, minAlphaRaw) : 0.05;
    const point = Array.isArray(c.point) && c.point.length === 2 ? [Number(c.point[0]), Number(c.point[1])] : null;
    const expectLayers = Array.isArray(c.expectLayers) ? c.expectLayers.map(String) : [];
    const forbidLayers = Array.isArray(c.forbidLayers) ? c.forbidLayers.map(String) : [];
    if (!point || !Number.isFinite(point[0]) || !Number.isFinite(point[1])) {
      results.push({
        name,
        file: c.file || null,
        passed: false,
        error: 'regression case requires a numeric "point": [x, y]',
        expectLayers,
        forbidLayers,
        missingLayers: expectLayers,
        forbiddenHitLayers: [],
        hits: [],
      });
      continue;
    }
    try {
      await applyLive2DPose(cdp, {
        params,
        viewMode,
        expressionId,
        ...(c.seeThrough !== undefined ? {seeThrough: Boolean(c.seeThrough)} : {}),
        ...(typeof c.debugChannel === 'string' ? {debugChannel: c.debugChannel} : {}),
        ...(c.flipX !== undefined ? {flipX: Boolean(c.flipX)} : {}),
      });
      const hitsRaw = await cdp.evalJs(`(() => {
        const api = window.__morphoLive2D || {};
        if (typeof api.pickLayersAtPoint !== 'function') throw Error('Layer picker unavailable');
        return api.pickLayersAtPoint(${point[0]}, ${point[1]});
      })()`);
      if (!Array.isArray(hitsRaw)) throw Error('Invalid layer picker result');
      const hits = hitsRaw
        .map(h => ({
          layerId: String(h?.layerId ?? ''),
          name: String(h?.name ?? h?.layerId ?? ''),
          zIndex: Number(h?.zIndex) || 0,
          alpha: Number(h?.alpha) || 0,
        }))
        .filter(h => h.layerId && h.alpha >= minAlpha);
      const hitIds = new Set(hits.map(h => h.layerId));
      const missingLayers = expectLayers.filter(id => !hitIds.has(id));
      const forbiddenHitLayers = forbidLayers.filter(id => hitIds.has(id));
      const passed = missingLayers.length === 0 && forbiddenHitLayers.length === 0;
      results.push({
        name,
        file: c.file || null,
        passed,
        point,
        minAlpha,
        expressionId,
        viewMode,
        expectLayers,
        forbidLayers,
        missingLayers,
        forbiddenHitLayers,
        hits,
        ...(passed ? {} : {error: 'layer hit assertions failed'}),
      });
    } catch (err) {
      results.push({
        name,
        file: c.file || null,
        passed: false,
        error: err?.message || String(err),
        point,
        expectLayers,
        forbidLayers,
        missingLayers: expectLayers,
        forbiddenHitLayers: [],
        hits: [],
      });
    }
  }
  const passed = results.filter(r => r.passed).length;
  return {
    total: results.length,
    passed,
    failed: results.length - passed,
    results,
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printHelp();
    return 0;
  }

  const outDir = path.resolve(opts.out || path.join(process.cwd(), 'qa_live2d_out'));
  await fs.mkdir(outDir, {recursive: true});

  const browserExe = findBrowserExecutable(opts.browser);
  if (!browserExe) {
    const errReport = {
      ok: false,
      error: 'No Edge/Chrome browser found. Install Microsoft Edge or Google Chrome, or set CDP_BROWSER.',
    };
    console.log(JSON.stringify(errReport, null, 2));
    return 1;
  }

  let tempServer = null;
  let tempServerDir = '';
  let baseUrl = opts.url ? opts.url.replace(/\/+$/, '') : '';
  let browserProc = null;
  let userDataDir = '';
  let cdp = null;

  const runtimeExceptions = [];
  const cdpConsoleErrors = [];
  const startedAt = new Date().toISOString();

  try {
    // 1. Start isolated ephemeral MorphoGem server when --url is not supplied
    if (!baseUrl) {
      tempServerDir = await fs.mkdtemp(path.join(os.tmpdir(), 'mgem-qa-srv-'));
      const {startMorphoGemServer} = await import('../../server.mjs');
      const srv = await startMorphoGemServer({
        port: 0,
        host: '127.0.0.1',
        sessionOptions: {
          directory: path.join(tempServerDir, 'Projects'),
          stateFile: path.join(tempServerDir, 'session.json'),
        },
      });
      tempServer = srv.server;
      baseUrl = srv.url;
    }

    // 2. Pre-load .mgem project via /api/session/open if --project is specified
    let loadedProjectPath = null;
    if (opts.project) {
      const absProj = path.resolve(opts.project);
      const projBytes = await fs.readFile(absProj);
      const openRes = await fetch(`${baseUrl}/api/session/open`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          Origin: baseUrl,
        },
        body: projBytes,
      });
      if (!openRes.ok) {
        const msg = await openRes.text().catch(() => openRes.statusText);
        throw Error(`Failed to open project via /api/session/open (${openRes.status}): ${msg}`);
      }
      loadedProjectPath = absProj;
    }

    // 3. Launch headless Edge/Chrome with SwiftShader WebGL2 & remote debugging
    const offlineDemo = opts.demo && !opts.url && !opts.project && process.env.MGEM_QA_OFFLINE_DEMO === '1';
    const cdpPort = offlineDemo ? null : await getFreePort();
    userDataDir = await fs.mkdtemp(path.join(os.tmpdir(), 'mgem-qa-cdp-'));
    const launchArgs = [
      offlineDemo ? '--remote-debugging-pipe' : `--remote-debugging-port=${cdpPort}`,
      `--user-data-dir=${userDataDir}`,
      '--headless=new',
      // Some Windows test hosts cannot launch a separate software GPU process.
      ...(offlineDemo
        ? ['--in-process-gpu', '--single-process', '--disable-background-networking', '--js-flags=--jitless'] : []),
      '--enable-webgl',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
      '--ignore-gpu-blocklist',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      `--window-size=${opts.width},${opts.height}`,
      'about:blank',
    ];
    browserProc = spawn(browserExe, launchArgs, {
      windowsHide: true,
      stdio: offlineDemo ? ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'] : ['ignore', 'ignore', 'pipe'],
    });
    // Drain stderr so an unread pipe can never block the browser, and keep a spawn 'error'
    // listener attached so ENOENT/EACCES surfaces as a rejected launch instead of crashing Node.
    if (browserProc.stderr) browserProc.stderr.resume();
    const spawnFailure = new Promise((_, reject) => {
      browserProc.once('error', err => reject(Error(`Failed to launch browser (${browserExe}): ${err?.message || err}`)));
    });
    spawnFailure.catch(() => {});

    if (offlineDemo) {
      cdp = new CdpClient(null);
      await Promise.race([cdp.connectPipe(browserProc, tempServer, baseUrl), spawnFailure]);
    } else {
      const wsUrl = await Promise.race([waitForCdpTarget(cdpPort, 15000), spawnFailure]);
      cdp = new CdpClient(wsUrl);
      await cdp.connect(10000);
    }

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: opts.width,
      height: opts.height,
      deviceScaleFactor: 1,
      mobile: false,
    });

    cdp.on('Runtime.exceptionThrown', params => {
      const details = params?.exceptionDetails || {};
      runtimeExceptions.push({
        text: details.text || 'Uncaught exception',
        description: details.exception?.description || '',
        url: details.url || '',
        lineNumber: details.lineNumber ?? null,
        columnNumber: details.columnNumber ?? null,
      });
    });

    cdp.on('Runtime.consoleAPICalled', params => {
      if (params?.type === 'error') {
        const msg = (params.args || [])
          .map(a => a.description || a.value || a.type || '')
          .join(' ')
          .trim();
        if (msg) cdpConsoleErrors.push(msg);
      }
    });

    // 4. Open MorphoGem Studio and switch to 2.5D Live2D Viewport
    await cdp.send('Page.navigate', {url: baseUrl});

    const deadline = Date.now() + opts.timeout;
    while (Date.now() < deadline) {
      const readyDom = await cdp.evalJs(`Boolean(
        document.readyState === 'complete' &&
        document.querySelector('[data-ws-mode="viewport2d"]')
      )`).catch(() => false);
      if (readyDom) break;
      await sleep(150);
    }

    // Give project bootstrap a brief moment if --project was pre-loaded
    if (loadedProjectPath) {
      await sleep(600);
    }

    await cdp.evalJs(`(() => {
      const btn = document.querySelector('[data-ws-mode="viewport2d"]');
      if (!btn) throw new Error('2.5D viewport workspace switch button not found');
      btn.click();
    })()`);

    // Wait for window.__morphoLive2D to mount
    let hasHook = false;
    while (Date.now() < deadline) {
      hasHook = await cdp.evalJs(`Boolean(window.__morphoLive2D)`).catch(() => false);
      if (hasHook) break;
      await sleep(150);
    }
    if (!hasHook) {
      throw Error('Timed out waiting for window.__morphoLive2D hook on 2.5D viewport');
    }

    // Load demo character if requested or no project was provided
    if (opts.demo || !loadedProjectPath) {
      await cdp.evalJs(`(async () => {
        const api = window.__morphoLive2D;
        if (api && typeof api.loadDemo === 'function') {
          await api.loadDemo();
        } else {
          const b = document.querySelector('#vp2dLoadDemoBtn') || document.querySelector('#vp2dEmptyDemoBtn');
          if (b) b.click();
        }
      })()`);
    }

    // Wait for window.__morphoLive2D.ready === true
    let isReady = false;
    while (Date.now() < deadline) {
      isReady = await cdp.evalJs(`Boolean(window.__morphoLive2D && window.__morphoLive2D.ready)`).catch(() => false);
      if (isReady) break;
      await sleep(150);
    }
    if (!isReady) {
      throw Error('Timed out waiting for window.__morphoLive2D.ready === true');
    }

    // Enable deterministic mode (freeze idle jitter/blink/mouse drift)
    await cdp.evalJs(`(() => {
      if (typeof window.__morphoLive2D?.setDeterministic === 'function') {
        window.__morphoLive2D.setDeterministic(true);
      }
    })()`);

    // Compute automatic head+shoulders close-up framing for 9-grid & expressions
    const closeupCam = await cdp.evalJs(`(() => {
      const s = window.__morphoLive2D?.getRigSummary?.();
      const cw = s?.canvas?.width || 1024;
      const ch = s?.canvas?.height || 1024;
      const hr = s?.headRegion;
      if (hr && hr.height > 10) {
        const targetSpan = Math.max(hr.height * 2.55, hr.width * 2.8);
        const zoom = Math.min(3.4, Math.max(1.25, (ch * 1.18) / targetSpan));
        const headCx = hr.x + hr.width * 0.5;
        const headCy = hr.y + hr.height * 0.62;
        const panX = headCx - cw * 0.5;
        const panY = headCy - (ch * 0.5 - ch * 0.032);
        return { zoom, panX, panY };
      }
      return { zoom: 1.0, panX: 0, panY: 0 };
    })()`).catch(() => ({zoom: 1.0, panX: 0, panY: 0}));

    // 5. Capture 3x3 extreme head-turn grid (ParamAngleX: -26/0/+26 x ParamAngleY: +18/0/-18, ParamAngleZ: ±6)
    const turnAnglesX = [-26, 0, 26];
    const turnAnglesY = [18, 0, -18];
    const turnTiles = [];
    const meshInversionPoses = [];
    const poseMetrics = [];
    for (const ay of turnAnglesY) {
      for (const ax of turnAnglesX) {
        const az = ax < 0 ? -6 : ax > 0 ? 6 : 0;
        await applyLive2DPose(cdp, {
          params: {
            ParamAngleX: ax,
            ParamAngleY: ay,
            ParamAngleZ: az,
            ParamEyeLOpen: 1,
            ParamEyeROpen: 1,
            ParamMouthOpenY: 0,
          },
          viewMode: 'stage',
          lighting: true,
          castShadows: true,
          zoom: closeupCam.zoom,
          panX: closeupCam.panX,
          panY: closeupCam.panY,
          expressionId: null,
        });
        const turnPoseLabel = `turn:AngleX=${ax},AngleY=${ay},AngleZ=${az}`;
        meshInversionPoses.push(await collectMeshInversions(cdp, turnPoseLabel));
        poseMetrics.push(await collectPoseLayerMetrics(cdp, turnPoseLabel));
        const frameUrl = await captureStageFrameDataUrl(cdp);
        const label = `X:${ax >= 0 ? '+' : ''}${ax}°  Y:${ay >= 0 ? '+' : ''}${ay}°  Z:${az >= 0 ? '+' : ''}${az}°`;
        turnTiles.push({label, dataUrl: frameUrl});
      }
    }

    const turnGridPath = path.join(outDir, 'qa_turn_9grid.png');
    const turnGridBuf = await composeGridInBrowser(cdp, {
      title: 'MorphoGem 2.5D QA — 3x3 Extreme Head Turn Grid (ParamAngleX/Y/Z)',
      cols: 3,
      rows: 3,
      cellW: 360,
      cellH: 400,
      tiles: turnTiles,
    });
    await fs.writeFile(turnGridPath, turnGridBuf);

    // 6. Capture quick expressions grid (up to 8 expressions)
    const expressions = await cdp.evalJs(`(() => {
      const api = window.__morphoLive2D || {};
      let list = [];
      if (typeof api.getRigSummary === 'function') {
        list = api.getRigSummary()?.expressions || [];
      } else if (typeof api.getExpressions === 'function') {
        list = api.getExpressions() || [];
      } else if (typeof api.getRig === 'function') {
        list = api.getRig()?.expressions || [];
      } else if (Array.isArray(api.expressions)) {
        list = api.expressions;
      }
      return list.slice(0, 8).map(e => ({
        id: String(e.id || ''),
        name: String(e.name || e.id || ''),
      }));
    })()`);

    const exprTiles = [];
    if (Array.isArray(expressions) && expressions.length > 0) {
      for (const expr of expressions) {
        await applyLive2DPose(cdp, {
          params: {},
          viewMode: 'stage',
          lighting: true,
          castShadows: true,
          zoom: closeupCam.zoom,
          panX: closeupCam.panX,
          panY: closeupCam.panY,
          expressionId: expr.id,
        });
        const exprPoseLabel = `expression:${expr.id}`;
        meshInversionPoses.push(await collectMeshInversions(cdp, exprPoseLabel));
        poseMetrics.push(await collectPoseLayerMetrics(cdp, exprPoseLabel));
        const frameUrl = await captureStageFrameDataUrl(cdp);
        exprTiles.push({label: `${expr.name} (${expr.id})`, dataUrl: frameUrl});
      }
    } else {
      await applyLive2DPose(cdp, {
        params: {ParamAngleX: 0, ParamAngleY: 0, ParamAngleZ: 0},
        viewMode: 'stage',
        lighting: true,
        castShadows: true,
        zoom: closeupCam.zoom,
        panX: closeupCam.panX,
        panY: closeupCam.panY,
        expressionId: null,
      });
      meshInversionPoses.push(await collectMeshInversions(cdp, 'expression:neutral'));
      poseMetrics.push(await collectPoseLayerMetrics(cdp, 'expression:neutral'));
      const frameUrl = await captureStageFrameDataUrl(cdp);
      exprTiles.push({label: 'Neutral (no expressions declared)', dataUrl: frameUrl});
    }

    const exprCols = Math.min(4, Math.max(1, exprTiles.length));
    const exprRows = Math.ceil(exprTiles.length / exprCols);
    const exprGridPath = path.join(outDir, 'qa_expressions_grid.png');
    const exprGridBuf = await composeGridInBrowser(cdp, {
      title: `MorphoGem 2.5D QA — Quick Expressions (${exprTiles.length})`,
      cols: exprCols,
      rows: exprRows,
      cellW: 340,
      cellH: 380,
      tiles: exprTiles,
    });
    await fs.writeFile(exprGridPath, exprGridBuf);

    // 6b. Capture 6-pose interactive stress grid (3x2) -> qa_stress_grid.png
    // Covers diagonal mid-turn close-ups, eye-gaze extremes, and torso+arm shoulder framing.
    const bodyCam = await cdp.evalJs(`(() => {
      const s = window.__morphoLive2D?.getRigSummary?.();
      const cw = s?.canvas?.width || 1024;
      const ch = s?.canvas?.height || 1024;
      const hr = s?.headRegion;
      if (hr && hr.height > 10) {
        const targetSpan = Math.max(hr.height * 4.4, hr.width * 4.6);
        const zoom = Math.min(2.2, Math.max(0.92, (ch * 1.12) / targetSpan));
        const bodyCx = hr.x + hr.width * 0.5;
        const bodyCy = Math.min(ch * 0.55, hr.y + hr.height * 1.55);
        return { zoom, panX: bodyCx - cw * 0.5, panY: bodyCy - ch * 0.5 };
      }
      return { zoom: 0.92, panX: 0, panY: 0 };
    })()`).catch(() => ({zoom: 0.92, panX: 0, panY: 0}));
    const stressPoses = [
      {
        label: 'Diag Mid R-Up',
        params: {ParamAngleX: 15, ParamAngleY: 10, ParamAngleZ: 3, ParamEyeLOpen: 1, ParamEyeROpen: 1, ParamMouthOpenY: 0},
        cam: closeupCam,
      },
      {
        label: 'Diag Mid L-Up',
        params: {ParamAngleX: -15, ParamAngleY: 10, ParamAngleZ: -3, ParamEyeLOpen: 1, ParamEyeROpen: 1, ParamMouthOpenY: 0},
        cam: closeupCam,
      },
      {
        label: 'Gaze Right',
        params: {ParamAngleX: 12, ParamAngleY: 0, ParamAngleZ: 2, ParamEyeBallX: 0.9, ParamEyeLOpen: 1, ParamEyeROpen: 1},
        cam: closeupCam,
      },
      {
        label: 'Gaze Left',
        params: {ParamAngleX: -12, ParamAngleY: 0, ParamAngleZ: -2, ParamEyeBallX: -0.9, ParamEyeLOpen: 1, ParamEyeROpen: 1},
        cam: closeupCam,
      },
      {
        label: 'Body L + Arm Out',
        params: {ParamAngleX: -24, ParamBodyAngleX: -10, ParamBodyAngleY: 4, ParamArmLA: -1, ParamArmRA: -1, ParamEyeLOpen: 1, ParamEyeROpen: 1},
        cam: bodyCam,
      },
      {
        label: 'Body R + Arm Out',
        params: {ParamAngleX: 24, ParamBodyAngleX: 10, ParamBodyAngleY: 4, ParamArmLA: -1, ParamArmRA: -1, ParamEyeLOpen: 1, ParamEyeROpen: 1},
        cam: bodyCam,
      },
    ];
    const stressTiles = [];
    for (const sp of stressPoses) {
      await applyLive2DPose(cdp, {
        params: sp.params,
        viewMode: 'stage',
        lighting: true,
        castShadows: true,
        zoom: sp.cam.zoom,
        panX: sp.cam.panX,
        panY: sp.cam.panY,
        expressionId: null,
      });
      const stressPoseLabel = `stress:${sp.label}:AngleX=${sp.params.ParamAngleX}`;
      meshInversionPoses.push(await collectMeshInversions(cdp, stressPoseLabel));
      poseMetrics.push(await collectPoseLayerMetrics(cdp, stressPoseLabel));
      const frameUrl = await captureStageFrameDataUrl(cdp);
      stressTiles.push({label: sp.label, dataUrl: frameUrl});
    }
    const stressGridPath = path.join(outDir, 'qa_stress_grid.png');
    const stressGridBuf = await composeGridInBrowser(cdp, {
      title: `MorphoGem 2.5D QA — 6-Pose Interactive Stress Grid`,
      cols: 3,
      rows: 2,
      cellW: 360,
      cellH: 400,
      tiles: stressTiles,
    });
    await fs.writeFile(stressGridPath, stressGridBuf);

    // 7. Capture viewMode: 'exploded' (3D acrylic cel-film depth peel, full-body framing)
    await applyLive2DPose(cdp, {
      params: {ParamAngleX: 16, ParamAngleY: 6, ParamAngleZ: 3},
      viewMode: 'exploded',
      zoom: 1.0,
      panX: 0,
      panY: 0,
      expressionId: null,
      explodedOrbit: 0.48,
    });
    const explodedPath = path.join(outDir, 'qa_exploded_cel.png');
    const explodedUrl = await captureStageFrameDataUrl(cdp);
    await fs.writeFile(explodedPath, decodePngDataUrl(explodedUrl));

    // 8. Capture viewMode: 'mesh' (contour-clipped live mesh wireframe, full-body framing)
    await applyLive2DPose(cdp, {
      params: {ParamAngleX: 0, ParamAngleY: 0, ParamAngleZ: 0},
      viewMode: 'mesh',
      zoom: 1.0,
      panX: 0,
      panY: 0,
      expressionId: null,
    });
    const meshPath = path.join(outDir, 'qa_live_mesh.png');
    const meshUrl = await captureStageFrameDataUrl(cdp);
    await fs.writeFile(meshPath, decodePngDataUrl(meshUrl));

    // 8b. Capture Dual Light (#9EABAD) / Dark (#1E2228) 2x/3x Solo Layer Inspection Board -> qa_solo_inspection.png
    const soloSummary = await cdp.evalJs(`(() => window.__morphoLive2D?.getRigSummary?.() || null)()`).catch(() => null);
    const soloTargets = selectSoloInspectionTargets(soloSummary);
    let soloInspectionPath = null;
    if (soloTargets.length > 0) {
      const soloTiles = [];
      try {
        for (const tgt of soloTargets) {
          await applyLive2DPose(cdp, {
            params: {},
            viewMode: 'stage',
            bgMode: 'transparent',
            lighting: false,
            castShadows: false,
            seeThrough: false,
            soloLayerId: tgt.layerId,
            zoom: tgt.zoom,
            panX: tgt.panX,
            panY: tgt.panY,
            expressionId: null,
          });
          const frameUrl = await captureStageFrameDataUrl(cdp, {transparent: true});
          soloTiles.push(
            {
              label: `${tgt.label} · #9EABAD`,
              labelColor: '#fde68a',
              tileBg: '#9EABAD',
              dataUrl: frameUrl,
            },
            {
              label: `${tgt.label} · #1E2228`,
              labelColor: '#93c5fd',
              tileBg: '#1E2228',
              dataUrl: frameUrl,
            }
          );
        }
      } finally {
        await applyLive2DPose(cdp, {
          params: {},
          viewMode: 'stage',
          bgMode: 'studio',
          lighting: true,
          castShadows: true,
          seeThrough: true,
          soloLayerId: null,
          zoom: 1.0,
          panX: 0,
          panY: 0,
          expressionId: null,
        }).catch(() => {});
      }

      if (soloTiles.length > 0) {
        const soloCols = soloTiles.length >= 4 ? 4 : 2;
        const soloRows = Math.ceil(soloTiles.length / soloCols);
        soloInspectionPath = path.join(outDir, 'qa_solo_inspection.png');
        const soloBuf = await composeGridInBrowser(cdp, {
          title: `MorphoGem 2.5D QA — Dual Backdrop Solo Edge Inspection (#9EABAD Light / #1E2228 Dark)`,
          cols: soloCols,
          rows: soloRows,
          cellW: 320,
          cellH: 340,
          tiles: soloTiles,
        });
        await fs.writeFile(soloInspectionPath, soloBuf);
      }
    }

    // 9. Replay bad-frame regression cases (optional)
    let regressionCases = null;
    if (opts.regressionCases) {
      const loaded = await loadRegressionCases(opts.regressionCases);
      const run = await runRegressionCases(cdp, loaded.cases);
      regressionCases = {
        dir: path.resolve(opts.regressionCases),
        total: run.total,
        passed: run.passed,
        failed: run.failed,
        loadErrors: loaded.errors,
        results: run.results,
      };
    }

    const meshInversions = summarizeMeshInversions(meshInversionPoses, opts.failOnInversion);
    const regressionFailed = Boolean(regressionCases && (regressionCases.failed > 0 || regressionCases.loadErrors.length > 0));
    const inversionFailed = meshInversions.failed;

    // 10. Collect hook console errors & build final QA report
    const hookConsoleErrors = await cdp.evalJs(`(() => {
      const api = window.__morphoLive2D;
      if (api && typeof api.getConsoleErrors === 'function') {
        const errs = api.getConsoleErrors();
        return Array.isArray(errs) ? errs.map(String) : [];
      }
      return [];
    })()`).catch(() => []);

    const rigSummary = await cdp.evalJs(`(() => {
      const api = window.__morphoLive2D || {};
      if (typeof api.getRigSummary === 'function') {
        return api.getRigSummary();
      }
      const rig = typeof api.getRig === 'function' ? api.getRig() : null;
      return rig
        ? {
            characterId: rig.characterId || null,
            name: rig.name || null,
            layerCount: Array.isArray(rig.layers) ? rig.layers.length : 0,
            expressionCount: Array.isArray(rig.expressions) ? rig.expressions.length : 0,
          }
        : null;
    })()`).catch(() => null);

    const allConsoleErrors = [...new Set([...cdpConsoleErrors, ...hookConsoleErrors])];
    const hasErrors = runtimeExceptions.length > 0 || allConsoleErrors.length > 0;

    let comparison = null;
    let comparisonFailed = false;
    if (opts.compareReport) {
      const baselinePath = path.resolve(opts.compareReport);
      let stat;
      try {
        stat = await fs.stat(baselinePath);
        if (!stat.isFile()) throw new Error('baseline report path is not a regular file');
        if (stat.size > 32 * 1024 * 1024) throw new Error('baseline report exceeds 32 MiB size limit');
        const rawText = await fs.readFile(baselinePath, 'utf8');
        const baselineObj = JSON.parse(rawText.replace(/^\uFEFF/, ''));
        if (!baselineObj || typeof baselineObj !== 'object' || Array.isArray(baselineObj)) {
          throw new Error('baseline report must be a JSON object');
        }
        comparison = compareQaReports(
          baselineObj,
          {
            meshInversions,
            regressionCases,
            poseMetrics,
            runtimeExceptions,
            consoleErrors: allConsoleErrors,
          },
          {baselinePath}
        );
        if (opts.failOnRegression && comparison.hasRegression) {
          comparisonFailed = true;
        }
      } catch (err) {
        comparison = {
          baselinePath,
          error: `failed to load --compare-report: ${err?.message || err}`,
          hasRegression: true,
        };
        comparisonFailed = true;
      }
    }

    const reportOk = !hasErrors && !regressionFailed && !inversionFailed && !comparisonFailed;

    const report = {
      ok: reportOk,
      offlineDemo,
      startedAt,
      finishedAt: new Date().toISOString(),
      url: baseUrl,
      browser: browserExe,
      project: loadedProjectPath,
      demo: Boolean(opts.demo || !loadedProjectPath),
      rig: rigSummary,
      outputs: {
        turn9Grid: turnGridPath,
        expressionsGrid: exprGridPath,
        stressGrid: stressGridPath,
        explodedCel: explodedPath,
        liveMesh: meshPath,
        ...(soloInspectionPath ? {soloInspection: soloInspectionPath} : {}),
      },
      expressionsCaptured: exprTiles.length,
      meshInversions,
      poseMetrics,
      regressionCases,
      ...(comparison ? {comparison} : {}),
      runtimeExceptions,
      consoleErrors: allConsoleErrors,
    };

    const reportPath = path.join(outDir, 'qa_report.json');
    await fs.writeFile(reportPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
    console.log(JSON.stringify({...report, reportPath}, null, 2));
    return !reportOk ? 2 : 0;
  } catch (err) {
    const failReport = {
      ok: false,
      startedAt,
      finishedAt: new Date().toISOString(),
      url: baseUrl,
      browser: browserExe,
      error: err?.message || String(err),
      runtimeExceptions,
      consoleErrors: cdpConsoleErrors,
    };
    try {
      await fs.writeFile(path.join(outDir, 'qa_report.json'), JSON.stringify(failReport, null, 2) + '\n', 'utf8');
    } catch {}
    console.log(JSON.stringify(failReport, null, 2));
    return 2;
  } finally {
    // 1) Ask the browser to shut down cleanly over CDP (bounded 3000ms), then close the socket.
    if (cdp) {
      try {
        await Promise.race([
          cdp.send('Browser.close', {}, 3000).catch(() => {}),
          sleep(3000),
        ]);
      } catch {}
      await cdp.close().catch(() => {});
    }
    // 2) Wait briefly, then kill any surviving browser process tree (Windows: taskkill /T /F /PID).
    await sleep(350);
    const procAlive = () => {
      if (!browserProc || !browserProc.pid) return false;
      if (browserProc.exitCode !== null || browserProc.signalCode !== null) return false;
      try {
        process.kill(browserProc.pid, 0);
        return true;
      } catch {
        return false;
      }
    };
    if (procAlive()) {
      if (process.platform === 'win32') {
        try {
          spawnSync('taskkill', ['/T', '/F', '/PID', String(browserProc.pid)], {
            windowsHide: true,
            stdio: 'ignore',
            timeout: 8000,
          });
        } catch {}
      } else {
        try { browserProc.kill('SIGKILL'); } catch {}
      }
    }
    await sleep(150);
    if (tempServer) {
      await new Promise(resolve => tempServer.close(() => resolve()));
    }
    if (userDataDir) {
      await fs.rm(userDataDir, {recursive: true, force: true}).catch(() => {});
    }
    if (tempServerDir) {
      await fs.rm(tempServerDir, {recursive: true, force: true}).catch(() => {});
    }
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  main().then(code => process.exit(code));
}

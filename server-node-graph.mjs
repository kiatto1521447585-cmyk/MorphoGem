import fs from 'node:fs/promises';
import {createWriteStream} from 'node:fs';
import {pipeline} from 'node:stream/promises';
import {PassThrough} from 'node:stream';
import crypto from 'node:crypto';
import http from 'node:http';
import path from 'node:path';
import os from 'node:os';
import zlib from 'node:zlib';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {findBlender, findBundledPython, sameOrigin, atomicWrite} from './server-blender.mjs';
import {unpackProject, packProject, zipStore} from './public/mgem-project.mjs';
import {
  GRAPH_VIEWS_4,
  ensureNodeGraph,
  getNode,
  isMeshNodeType,
  resolveUpstreamViewsNode,
  incomingEdges,
  nodeInputStamp,
  connectedAssemblyMeshes,
  connectedLive2DRigNode,
  registerGraphDocument,
  pruneUnusedGraphDocuments,
} from './public/node-graph.mjs';
import {registerMeshCandidatesIntoNode} from './scripts/node-graph-cli.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));
const DAEMON_STATE_FILE = process.env.TRIPO_DAEMON_STATE_FILE
  ? path.resolve(process.env.TRIPO_DAEMON_STATE_FILE)
  : path.join(root, 'tripo_mcp', '.daemon-state.json');

const PSD2LIVE_REPO_OWNER = 'tsunehimatoi';
const PSD2LIVE_REPO_NAME = 'psd2live';
const PSD2LIVE_RELEASES_API = `https://api.github.com/repos/${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}/releases/latest`;
const PSD2LIVE_RELEASES_PAGE = `https://github.com/${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}/releases`;
const PSD2LIVE_OFFICIAL_DOWNLOAD_PREFIX = `https://github.com/${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}/releases/download/`;
const PSD2LIVE_ALLOWED_REDIRECT_HOSTS = new Set([
  'github.com',
  'objects.githubusercontent.com',
  'release-assets.githubusercontent.com',
]);
const PSD2LIVE_MAX_REDIRECTS = 5;
const PSD2LIVE_DOWNLOAD_IDLE_TIMEOUT_MS = 60000; // 60s idle heartbeat timeout (no new chunks -> abort)
const PSD2LIVE_MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024; // 512 MiB compressed archive cap
const PSD2LIVE_ARCHIVE_MAX_ENTRIES = 20000;
const PSD2LIVE_ARCHIVE_MAX_TOTAL_BYTES = 1024 * 1024 * 1024; // 1 GiB
const PSD2LIVE_ARCHIVE_MAX_FILE_BYTES = 512 * 1024 * 1024; // 512 MiB

let psd2liveInstallState = {
  state: 'idle', // idle | uploading | fetching_meta | downloading | verifying | extracting | done | error
  percent: 0,
  downloadedBytes: 0,
  totalBytes: 0,
  version: null,
  assetName: null,
  sha256Verified: false,
  binPath: null,
  error: null,
  updatedAt: null,
};
let activePsd2LiveInstallPromise = null;

function updatePsd2LiveInstallState(patch) {
  psd2liveInstallState = {
    ...psd2liveInstallState,
    ...patch,
    updatedAt: new Date().toISOString(),
  };
}

function getManagedPsd2LiveDir() {
  const override = String(process.env.MORPHOGEM_PSD2LIVE_DIR || '').trim();
  if (override) return path.resolve(override);
  if (process.platform === 'win32') {
    const localApp = String(process.env.LOCALAPPDATA || '').trim();
    return localApp
      ? path.join(localApp, 'MorphoGem', 'tools', 'psd2live')
      : path.join(os.homedir(), 'AppData', 'Local', 'MorphoGem', 'tools', 'psd2live');
  }
  const xdg = String(process.env.XDG_DATA_HOME || '').trim();
  return xdg
    ? path.join(xdg, 'MorphoGem', 'tools', 'psd2live')
    : path.join(os.homedir(), '.local', 'share', 'MorphoGem', 'tools', 'psd2live');
}

export function getExpectedPsd2LiveAssetSuffix(plat = process.platform, arch = process.arch) {
  if (plat === 'win32') {
    return arch === 'arm64' ? 'windows-arm64-portable.zip' : 'windows-x64-portable.zip';
  }
  if (plat === 'darwin') {
    return arch === 'arm64' ? 'macos-arm64-headless.tar.gz' : 'macos-x86_64-headless.tar.gz';
  }
  return arch === 'arm64' ? '-linux-arm64.tar.gz' : '-linux-x64.tar.gz';
}

export function getExpectedPsd2LiveSizeHintMB(plat = process.platform) {
  if (plat === 'darwin') return 75;
  if (plat === 'linux') return 121;
  return 115;
}

function parseSha256Sums(text, targetAssetName) {
  let digest = null;
  for (const line of String(text || '').split(/\r?\n/)) {
    const m = line.trim().match(/^([a-fA-F0-9]{64})\s+\*?(?:\.\/)?(.+)$/);
    if (!m || m[2] !== targetAssetName) continue;
    if (digest !== null) throw Error('SHA256SUMS.txt 包含重复条目，已拒绝安装');
    digest = m[1].toLowerCase();
  }
  return digest;
}

function isPathInsideDir(baseDir, targetPath, {allowSame = false} = {}) {
  const resolvedBase = path.resolve(baseDir);
  const resolvedTarget = path.resolve(targetPath);
  const rel = path.relative(resolvedBase, resolvedTarget);
  if (rel === '') return Boolean(allowSame);
  if (rel === '..' || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel)) return false;
  return true;
}

function assertSafeSingleSegment(value, label) {
  const s = String(value || '').trim();
  if (!s || s === '.' || s === '..' || /[/\\\x00-\x1f]/.test(s) || s.includes('..') || path.basename(s) !== s) {
    throw Error(`非法的 ${label}：${value}`);
  }
  return s;
}

export function validatePsd2LiveReleaseMeta(release) {
  if (!release || typeof release !== 'object') {
    throw Error('GitHub Release 元数据格式无效');
  }
  const tag = assertSafeSingleSegment(release.tag_name, 'Release tag');
  if (!release.html_url && !release.url) {
    throw Error(`Release 元数据缺少官方仓库标识（${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}）`);
  }
  if (release.html_url) {
    const hu = new URL(String(release.html_url));
    const prefix = `/${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}/releases/tag/`;
    if (hu.protocol !== 'https:' || hu.hostname.toLowerCase() !== 'github.com' || !hu.pathname.toLowerCase().startsWith(prefix)) {
      throw Error(`Release 来源不属于官方仓库 ${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}`);
    }
  }
  if (release.url) {
    const au = new URL(String(release.url));
    const apiPrefix = `/repos/${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}/releases/`;
    if (au.protocol !== 'https:' || au.hostname.toLowerCase() !== 'api.github.com' || !au.pathname.toLowerCase().startsWith(apiPrefix)) {
      throw Error(`Release API URL 不属于官方仓库 ${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}`);
    }
  }
  return tag;
}

export function validateOfficialPsd2LiveDownloadUrl(rawUrl, expectedTag, expectedAssetName) {
  const tag = assertSafeSingleSegment(expectedTag, 'Release tag');
  const assetName = assertSafeSingleSegment(expectedAssetName, 'Asset name');
  let parsed;
  try {
    parsed = new URL(String(rawUrl || ''));
  } catch {
    throw Error(`无效的官方下载地址：${rawUrl}`);
  }
  if (parsed.protocol !== 'https:') {
    throw Error(`拒绝非 HTTPS 下载协议：${parsed.protocol}`);
  }
  if (parsed.hostname.toLowerCase() !== 'github.com' || parsed.port !== '' || parsed.username || parsed.password) {
    throw Error(`拒绝非官方下载主机：${parsed.host}`);
  }
  if (!parsed.href.startsWith(PSD2LIVE_OFFICIAL_DOWNLOAD_PREFIX)) {
    throw Error(`下载地址未匹配官方前缀 ${PSD2LIVE_OFFICIAL_DOWNLOAD_PREFIX}`);
  }
  const rawSegments = parsed.pathname.split('/').filter(Boolean);
  if (rawSegments.length !== 6) {
    throw Error(`官方 Release 下载路径格式异常：${parsed.pathname}`);
  }
  const [owner, repo, relKw, dlKw, rawTagSeg, rawAssetSeg] = rawSegments;
  if (
    owner.toLowerCase() !== PSD2LIVE_REPO_OWNER ||
    repo.toLowerCase() !== PSD2LIVE_REPO_NAME ||
    relKw !== 'releases' ||
    dlKw !== 'download'
  ) {
    throw Error(`下载地址不属于官方仓库 ${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}`);
  }
  for (const seg of [rawTagSeg, rawAssetSeg]) {
    if (/%2f|%5c|\.\./i.test(seg)) {
      throw Error(`下载地址包含非法编码或路径穿越段：${seg}`);
    }
  }
  let decodedTag;
  let decodedAsset;
  try {
    decodedTag = decodeURIComponent(rawTagSeg);
    decodedAsset = decodeURIComponent(rawAssetSeg);
  } catch {
    throw Error('下载地址 URL 编码无效');
  }
  if (decodedTag !== tag || decodedAsset !== assetName) {
    throw Error(`下载地址与目标 Release/Asset 不匹配（期望 ${tag}/${assetName}，实际 ${decodedTag}/${decodedAsset}）`);
  }
  return parsed.toString();
}

export function validatePsd2LiveRedirectUrl(locationHeader, currentUrl) {
  if (!locationHeader || typeof locationHeader !== 'string') {
    throw Error('下载重定向缺少 Location 响应头');
  }
  let nextUrl;
  try {
    nextUrl = new URL(locationHeader, currentUrl);
  } catch {
    throw Error(`无效的重定向地址：${locationHeader}`);
  }
  if (nextUrl.protocol !== 'https:') {
    throw Error(`拒绝重定向到非 HTTPS 协议：${nextUrl.protocol}`);
  }
  if (nextUrl.port !== '' || nextUrl.username || nextUrl.password) {
    throw Error(`拒绝带非标准端口或凭据的重定向地址：${nextUrl.host}`);
  }
  const host = nextUrl.hostname.toLowerCase();
  if (!PSD2LIVE_ALLOWED_REDIRECT_HOSTS.has(host)) {
    throw Error(`拒绝重定向到非官方下载域名：${host}`);
  }
  if (host === 'github.com') {
    const lowPath = nextUrl.pathname.toLowerCase();
    const expectedPathPrefix = `/${PSD2LIVE_REPO_OWNER}/${PSD2LIVE_REPO_NAME}/releases/download/`;
    if (!lowPath.startsWith(expectedPathPrefix) || /%2f|%5c|\.\./i.test(nextUrl.pathname)) {
      throw Error(`拒绝重定向到非官方 Release 下载路径：${nextUrl.pathname}`);
    }
  }
  return nextUrl.toString();
}

export function createIdleTimeoutController(idleMs = PSD2LIVE_DOWNLOAD_IDLE_TIMEOUT_MS, timeoutMessage = null) {
  const ms = Math.max(50, Number(idleMs) || PSD2LIVE_DOWNLOAD_IDLE_TIMEOUT_MS);
  const controller = new AbortController();
  let timer = null;
  let timedOut = false;

  const makeReason = () => {
    const secs = Math.max(1, Math.round(ms / 1000));
    const err = Error(
      timeoutMessage ||
        `下载空闲超时（连续 ${secs} 秒未收到新数据，请检查网络或配置 NODE_USE_ENV_PROXY=1 / HTTPS_PROXY 代理）`
    );
    err.code = 'ETIMEDOUT';
    err.name = 'IdleTimeoutError';
    return err;
  };

  const reset = () => {
    if (controller.signal.aborted) return;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort(makeReason());
    }, ms);
    timer.unref?.();
  };

  const clear = () => {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
  };

  reset();
  return {
    signal: controller.signal,
    touch: reset,
    clear,
    isTimedOut: () => timedOut,
    getReason: () => controller.signal.reason,
    abort: reason => {
      clear();
      controller.abort(reason);
    },
  };
}

export async function fetchOfficialPsd2LiveAsset(
  initialUrl,
  {
    expectedTag,
    expectedAssetName,
    headers = {},
    timeoutMs = 30000,
    idleTimeoutMs = null,
    maxRedirects = PSD2LIVE_MAX_REDIRECTS,
    fetchImpl = fetch,
  } = {}
) {
  let currentUrl = validateOfficialPsd2LiveDownloadUrl(initialUrl, expectedTag, expectedAssetName);
  const useIdleTimeout = Number.isFinite(Number(idleTimeoutMs)) && Number(idleTimeoutMs) > 0;
  const idleTimeout = useIdleTimeout ? createIdleTimeoutController(Number(idleTimeoutMs)) : null;
  const deadline = useIdleTimeout ? Infinity : Date.now() + timeoutMs;

  try {
    for (let hop = 0; hop <= maxRedirects; hop += 1) {
      const signal = idleTimeout
        ? idleTimeout.signal
        : AbortSignal.timeout(Math.max(1000, deadline - Date.now()));
      if (idleTimeout) idleTimeout.touch();
      let resp;
      try {
        resp = await fetchImpl(currentUrl, {
          method: 'GET',
          headers,
          redirect: 'manual',
          signal,
        });
      } catch (fetchErr) {
        if (idleTimeout?.isTimedOut()) {
          throw idleTimeout.getReason() || fetchErr;
        }
        throw fetchErr;
      }

      if (idleTimeout) idleTimeout.touch();

      if (resp.status >= 300 && resp.status < 400) {
        const location = resp.headers?.get?.('location');
        try {
          await resp.body?.cancel?.();
        } catch {}
        if (hop >= maxRedirects) {
          throw Error(`下载重定向次数超过上限（${maxRedirects}）`);
        }
        currentUrl = validatePsd2LiveRedirectUrl(location, currentUrl);
        continue;
      }

      return {response: resp, finalUrl: currentUrl, idleTimeout};
    }

    throw Error(`下载重定向次数超过上限（${maxRedirects}）`);
  } catch (err) {
    idleTimeout?.clear();
    throw err;
  }
}

export function validateArchiveEntryPath(
  rawEntryName,
  {allowDirectory = true, stripLeadingDotSlash = false} = {}
) {
  if (typeof rawEntryName !== 'string' || !rawEntryName.length) {
    throw Error('压缩包包含空路径条目');
  }
  if (/[\x00-\x1f]/.test(rawEntryName)) {
    throw Error(`压缩包条目路径包含非法控制字符：${JSON.stringify(rawEntryName)}`);
  }
  if (rawEntryName.includes('\\')) {
    throw Error(`拒绝包含反斜杠的压缩包条目：${rawEntryName}`);
  }
  let normalized = rawEntryName;
  if (stripLeadingDotSlash) {
    while (normalized.startsWith('./')) {
      normalized = normalized.slice(2);
    }
  }
  if (!normalized) {
    throw Error(`压缩包条目路径无效：${rawEntryName}`);
  }
  if (normalized.startsWith('/') || normalized.startsWith('~') || /^[a-zA-Z]:/.test(normalized)) {
    throw Error(`拒绝绝对路径或带盘符的压缩包条目：${rawEntryName}`);
  }
  const isDir = normalized.endsWith('/');
  if (isDir && !allowDirectory) {
    throw Error(`拒绝非预期的目录条目：${rawEntryName}`);
  }
  const trimmed = isDir ? normalized.slice(0, -1) : normalized;
  if (!trimmed) {
    throw Error(`压缩包条目路径无效：${rawEntryName}`);
  }
  const segments = trimmed.split('/');
  for (const seg of segments) {
    if (!seg || seg === '.' || seg === '..' || seg.includes(':')) {
      throw Error(`拒绝包含越界或非法路径段的压缩包条目：${rawEntryName}`);
    }
  }
  return {cleanRelPath: segments.join('/'), segments, isDir};
}

async function scanDirForPsd2LiveBin(baseDir, {ignoreMeta = false, requireVerifiedMeta = false} = {}) {
  try {
    const st = await fs.stat(baseDir);
    if (!st.isDirectory()) return null;
  } catch {
    return null;
  }

  if (!ignoreMeta) {
    try {
      const metaRaw = await fs.readFile(path.join(baseDir, 'install-meta.json'), 'utf8');
      const meta = JSON.parse(metaRaw);
      if (meta?.binPath && meta?.sha256Verified === true) {
        const resolvedBin = path.resolve(String(meta.binPath));
        if (isPathInsideDir(baseDir, resolvedBin)) {
          const st = await fs.stat(resolvedBin);
          if (st.isFile()) return resolvedBin;
        }
      }
    } catch {
      // fall through
    }
    if (requireVerifiedMeta) {
      return null;
    }
  }

  const preferred = process.platform === 'win32'
    ? [
        'psd2live.exe',
        'psd2live-headless.exe',
        'psd2live.bat',
        'psd2live.cmd',
        'psd2live-headless.bat',
        'psd2live-headless.cmd',
      ]
    : ['psd2live', 'psd2live-headless'];
  const prioMap = new Map(preferred.map((n, i) => [n.toLowerCase(), i]));
  const hits = [];
  let jarFallback = null;

  async function walk(dir, depth) {
    if (depth > 4) return;
    let entries = [];
    try {
      entries = await fs.readdir(dir, {withFileTypes: true});
    } catch {
      return;
    }
    for (const ent of entries) {
      if (ent.isSymbolicLink()) continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        await walk(full, depth + 1);
      } else if (ent.isFile()) {
        const low = ent.name.toLowerCase();
        if (prioMap.has(low)) {
          hits.push({prio: prioMap.get(low), depth, full});
        } else if (!jarFallback && /psd2live.*headless.*\.jar$/i.test(ent.name)) {
          jarFallback = full;
        }
      }
    }
  }

  await walk(baseDir, 0);
  if (hits.length) {
    hits.sort((a, b) => a.prio - b.prio || a.depth - b.depth || a.full.localeCompare(b.full));
    return hits[0].full;
  }
  return jarFallback;
}

const PSD2LIVE_INTEGRITY_SKIP_DIRS = new Set(['runtime', 'jre', 'jmods', 'legal', 'man']);
const PSD2LIVE_PLUGIN_MANIFEST_RE = /(?:^|\/)algorithm-plugins\/([^/]+)\/plugin\.json$/i;
const PSD2LIVE_PLUGIN_RUNTIME_JAR_RE = /(?:^|\/)algorithm-plugins\/([^/]+)\/runtime\.jar$/i;
const PSD2LIVE_STANDALONE_WORKER_JAR_RE = /^algorithm-worker(?:-[^/]+)?\.jar$/i;

export async function listZipEntryNamesFromFile(filePath, {maxEntries = 100000} = {}) {
  let fh = null;
  try {
    fh = await fs.open(filePath, 'r');
    const st = await fh.stat();
    const size = st.size;
    if (!st.isFile() || !Number.isSafeInteger(size) || size < 22) return null;
    const read = async (pos, length) => {
      if (pos < 0 || pos > size - length) throw Error('Invalid ZIP range');
      const buf = Buffer.alloc(length);
      for (let off = 0; off < length;) {
        const {bytesRead} = await fh.read(buf, off, length - off, pos + off);
        if (!bytesRead) throw Error('Truncated ZIP');
        off += bytesRead;
      }
      return buf;
    };
    // Leave room for the ZIP64 locator before a maximum-length EOCD comment.
    const start = Math.max(0, size - 65557 - 20);
    const tail = await read(start, size - start);
    const end = findZipEocdOffset(tail);
    if (end < 0 || tail.readUInt32LE(end + 4) !== 0) return null;
    const diskCount = tail.readUInt16LE(end + 8);
    let totalEntries = tail.readUInt16LE(end + 10);
    let cdSize = tail.readUInt32LE(end + 12);
    let cdOffset = tail.readUInt32LE(end + 16);
    let boundary = start + end;
    const loc = end - 20;
    if (loc >= 0 && tail.readUInt32LE(loc) === 0x07064b50) {
      if (tail.readUInt32LE(loc + 4) !== 0 || tail.readUInt32LE(loc + 16) !== 1) return null;
      boundary = readUInt64AsSafeNumber(tail, loc + 8, 'offset');
      if (boundary > start + loc - 56) return null;
      const z = await read(boundary, 56);
      if (z.readUInt32LE(0) !== 0x06064b50 || z.readBigUInt64LE(16) !== 0n ||
          readUInt64AsSafeNumber(z, 4, 'size') !== start + loc - boundary - 12 ||
          z.readBigUInt64LE(24) !== z.readBigUInt64LE(32)) return null;
      const merge = (value, sentinel, field) => {
        const actual = readUInt64AsSafeNumber(z, field, 'directory');
        if (value !== sentinel && value !== actual) throw Error('Conflicting ZIP64 fields');
        return actual;
      };
      merge(diskCount, 0xffff, 32);
      totalEntries = merge(totalEntries, 0xffff, 32);
      cdSize = merge(cdSize, 0xffffffff, 40);
      cdOffset = merge(cdOffset, 0xffffffff, 48);
    } else if (diskCount !== totalEntries || totalEntries === 0xffff ||
               cdOffset === 0xffffffff || cdSize === 0xffffffff) {
      return null;
    }
    if (!Number.isSafeInteger(maxEntries) || totalEntries > Math.min(maxEntries, 100000) ||
        cdSize > 16 * 1024 * 1024 || cdSize < totalEntries * 47 || cdOffset !== boundary - cdSize) return null;
    const cdBuf = await read(cdOffset, cdSize);

    const names = [];
    let cursor = 0;
    while (cursor < cdSize) {
      if (names.length >= totalEntries || cursor > cdSize - 46 ||
          cdBuf.readUInt32LE(cursor) !== 0x02014b50 || cdBuf.readUInt16LE(cursor + 34)) return null;
      const nameLen = cdBuf.readUInt16LE(cursor + 28);
      const extraLen = cdBuf.readUInt16LE(cursor + 30);
      const commentLen = cdBuf.readUInt16LE(cursor + 32);
      const recordEnd = cursor + 46 + nameLen + extraLen + commentLen;
      if (!nameLen || nameLen > 4096 || recordEnd <= cursor || recordEnd > cdSize) return null;
      const local = cdBuf.readUInt32LE(cursor + 42);
      if (local !== 0xffffffff && local > cdOffset - 30 - nameLen) return null;
      const name = cdBuf.toString('utf8', cursor + 46, cursor + 46 + nameLen);
      if (name.includes('\0')) return null;
      names.push(name);
      cursor = recordEnd;
    }
    return names.length === totalEntries ? names : null;
  } catch {
    return null;
  } finally {
    if (fh) {
      await fh.close().catch(() => {});
    }
  }
}

export async function verifyPsd2LiveInstallIntegrity(installDir) {
  try {
    const st = await fs.stat(installDir);
    if (!st.isDirectory()) {
      return {
        ok: false,
        missingBundledRuntimeJars: false,
        pluginManifestCount: 0,
        runtimeJarCount: 0,
        scannedJarCount: 0,
        reason: 'PSD2Live 安装目录无效。',
      };
    }
  } catch {
    return {
      ok: false,
      missingBundledRuntimeJars: false,
      pluginManifestCount: 0,
      runtimeJarCount: 0,
      scannedJarCount: 0,
      reason: 'PSD2Live 安装目录不存在。',
    };
  }

  const pluginManifests = new Set();
  const pluginRuntimeJars = new Set();
  const jarPaths = [];
  const workers = new Set();
  const manifestDirs = new Set();
  const unpackedRoots = new Set();
  let incompleteScan = false;
  const resolvedBase = path.resolve(installDir);

  function recordCandidatePath(rawPath, jarDir) {
    const norm = String(rawPath || '').replace(/\\/g, '/').replace(/^\/+/, '');
    const mManifest = norm.match(PSD2LIVE_PLUGIN_MANIFEST_RE);
    if (mManifest) {
      pluginManifests.add(mManifest[1].toLowerCase());
      if (jarDir) manifestDirs.add(jarDir);
      else unpackedRoots.add(path.resolve(resolvedBase, norm.slice(0, mManifest.index)));
      if (pluginManifests.size > 4096) incompleteScan = true;
    }
    const mRuntime = norm.match(PSD2LIVE_PLUGIN_RUNTIME_JAR_RE);
    if (mRuntime) pluginRuntimeJars.add(mRuntime[1].toLowerCase());
  }

  async function walk(dir, depth) {
    if (depth > 6 || incompleteScan) return;
    let entries = [];
    try {
      entries = await fs.readdir(dir, {withFileTypes: true});
    } catch {
      incompleteScan = true;
      return;
    }
    for (const ent of entries) {
      if (incompleteScan) break;
      if (ent.isSymbolicLink()) continue;
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) {
        if (PSD2LIVE_INTEGRITY_SKIP_DIRS.has(ent.name.toLowerCase())) continue;
        await walk(full, depth + 1);
      } else if (ent.isFile()) {
        const relPosix = path.relative(resolvedBase, full).replace(/\\/g, '/');
        if (!ent.name.toLowerCase().endsWith('.jar')) {
          recordCandidatePath(relPosix);
        } else if (jarPaths.length < 500) {
          jarPaths.push(full);
        } else {
          incompleteScan = true;
        }
      }
    }
  }

  await walk(resolvedBase, 0);

  let scannedJarCount = 0;
  for (const jarPath of jarPaths) {
    const names = await listZipEntryNamesFromFile(jarPath);
    const base = path.basename(jarPath);
    const dir = path.dirname(jarPath);
    if (!names?.length) {
      if (/^psd2live.*\.jar$/i.test(base)) incompleteScan = true;
      continue;
    }
    scannedJarCount += 1;
    if (PSD2LIVE_STANDALONE_WORKER_JAR_RE.test(base) && !/-(sources|javadoc|tests)\.jar$/i.test(base)) {
      workers.add(dir);
    }
    recordCandidatePath(path.relative(resolvedBase, jarPath));
    for (const name of names) recordCandidatePath(name, dir);
    if (pluginManifests.size + pluginRuntimeJars.size > 4096) {
      incompleteScan = true;
      break;
    }
  }

  // A worker in an unrelated tool directory cannot satisfy a headless classpath.
  const hasStandaloneWorkerJar = workers.size > 0 && [...manifestDirs].every(dir => workers.has(dir)) &&
    [...unpackedRoots].every(root => ['', 'app', 'lib/app'].some(sub => workers.has(path.join(root, sub))));
  if (incompleteScan) {
    return {
      ok: false, missingBundledRuntimeJars: false, hasStandaloneWorkerJar, scannedJarCount,
      pluginManifestCount: pluginManifests.size, runtimeJarCount: pluginRuntimeJars.size,
      reason: 'PSD2Live 主程序 JAR 损坏或目录超过检查上限，请重新安装。',
    };
  }
  const missing = [...pluginManifests].filter(id => !pluginRuntimeJars.has(id));
  if (!hasStandaloneWorkerJar && missing.length) {
    return {
      ok: false,
      missingBundledRuntimeJars: true,
      hasStandaloneWorkerJar,
      pluginManifestCount: pluginManifests.size,
      runtimeJarCount: pluginRuntimeJars.size,
      scannedJarCount,
      reason:
        `PSD2Live 缺少 ${missing.length} 个算法插件的 runtime.jar，且未检测到可用的同目录 algorithm-worker.jar，请重新安装官方发布包。`,
    };
  }

  return {
    ok: true,
    missingBundledRuntimeJars: false,
    hasStandaloneWorkerJar,
    pluginManifestCount: pluginManifests.size,
    runtimeJarCount: pluginRuntimeJars.size,
    scannedJarCount,
    reason: null,
  };
}

export async function probeLocalPsd2LiveStatus() {
  const managedDir = getManagedPsd2LiveDir();
  const expectedAssetSuffix = getExpectedPsd2LiveAssetSuffix();
  const expectedSizeHintMB = getExpectedPsd2LiveSizeHintMB();
  const packageFlavor = process.platform === 'darwin' ? 'headless' : 'portable';
  let installMeta = null;
  try {
    installMeta = JSON.parse(await fs.readFile(path.join(managedDir, 'install-meta.json'), 'utf8'));
  } catch {
    installMeta = null;
  }

  // Only trust explicit PSD2LIVE_BIN or managedDir with verified install-meta.json + plugin integrity
  let binPath = null;
  let needsRepair = false;
  let brokenReason = null;
  const envBin = String(process.env.PSD2LIVE_BIN || '').trim();
  if (envBin) {
    try {
      const st = await fs.stat(envBin);
      if (st.isFile()) binPath = path.resolve(envBin);
    } catch {}
  }
  if (!binPath) {
    const managedBin = await scanDirForPsd2LiveBin(managedDir, {requireVerifiedMeta: true});
    if (managedBin) {
      const integrity = await verifyPsd2LiveInstallIntegrity(managedDir);
      if (integrity.ok) {
        binPath = managedBin;
      } else {
        needsRepair = true;
        brokenReason = integrity.reason;
      }
    }
  }
  if (!binPath && !needsRepair) {
    try {
      const checkRun = await runLive2DPythonScript('export_psd2live.py', ['--check-status'], {timeoutMs: 15000});
      const parsed = parseTrailingJson(checkRun.stdout);
      if (parsed?.ok && parsed.installed && parsed.binPath) {
        binPath = parsed.binPath;
      }
    } catch {
      // ignore if python check fails
    }
  }

  return {
    ok: true,
    installed: Boolean(binPath),
    needsRepair,
    brokenReason,
    binPath: binPath || null,
    managedDir,
    version: installMeta?.version || null,
    assetName: installMeta?.assetName || null,
    sha256Verified: Boolean(installMeta?.sha256Verified),
    installedAt: installMeta?.installedAt || null,
    platform: process.platform,
    arch: process.arch,
    expectedAssetSuffix,
    expectedSizeHintMB,
    packageFlavor,
    releasesUrl: PSD2LIVE_RELEASES_PAGE,
    installState: psd2liveInstallState,
  };
}

function findZipEocdOffset(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 22) return -1;
  const minOffset = Math.max(0, buf.length - 65557);
  for (let off = buf.length - 22; off >= minOffset; off -= 1) {
    if (buf.readUInt32LE(off) === 0x06054b50) {
      const commentLen = buf.readUInt16LE(off + 20);
      if (off + 22 + commentLen === buf.length) return off;
    }
  }
  return -1;
}

function readUInt64AsSafeNumber(buf, offset, label) {
  const val = buf.readBigUInt64LE(offset);
  if (val > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw Error(`ZIP64 字段超出安全整数范围：${label}`);
  }
  return Number(val);
}

function parseZipEntries(buf, {maxEntries, maxTotalBytes, maxFileBytes}) {
  const eocdOff = findZipEocdOffset(buf);
  if (eocdOff < 0) {
    throw Error('无效的 ZIP 压缩包：未找到 EOCD 目录尾');
  }
  let totalEntries = buf.readUInt16LE(eocdOff + 10);
  let cdSize = buf.readUInt32LE(eocdOff + 12);
  let cdOffset = buf.readUInt32LE(eocdOff + 16);

  if (totalEntries === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) {
    const locOff = eocdOff - 20;
    if (locOff < 0 || buf.readUInt32LE(locOff) !== 0x07064b50) {
      throw Error('无效的 ZIP64 压缩包：缺少 ZIP64 定位器');
    }
    const z64Off = readUInt64AsSafeNumber(buf, locOff + 8, 'zip64EocdOffset');
    if (z64Off + 56 > buf.length || buf.readUInt32LE(z64Off) !== 0x06064b50) {
      throw Error('无效的 ZIP64 压缩包：ZIP64 EOCD 损坏');
    }
    totalEntries = readUInt64AsSafeNumber(buf, z64Off + 32, 'zip64TotalEntries');
    cdSize = readUInt64AsSafeNumber(buf, z64Off + 40, 'zip64CdSize');
    cdOffset = readUInt64AsSafeNumber(buf, z64Off + 48, 'zip64CdOffset');
  }

  if (totalEntries > maxEntries) {
    throw Error(`ZIP 条目数超出安全上限（${totalEntries} > ${maxEntries}）`);
  }
  if (cdSize > 16 * 1024 * 1024 || cdOffset > eocdOff - cdSize) {
    throw Error('ZIP 中央目录越界损坏');
  }

  const entries = [];
  let cursor = cdOffset;
  const cdEnd = cdOffset + cdSize;
  let declaredTotalBytes = 0;

  while (cursor < cdEnd) {
    if (cursor + 46 > cdEnd || buf.readUInt32LE(cursor) !== 0x02014b50) {
      throw Error('ZIP 中央目录记录头无效');
    }
    if (entries.length >= maxEntries) {
      throw Error(`ZIP 条目数超出安全上限（> ${maxEntries}）`);
    }
    const versionMadeBy = buf.readUInt16LE(cursor + 4);
    const gpbf = buf.readUInt16LE(cursor + 8);
    const method = buf.readUInt16LE(cursor + 10);
    const crc32 = buf.readUInt32LE(cursor + 16);
    let compSize = buf.readUInt32LE(cursor + 20);
    let uncompSize = buf.readUInt32LE(cursor + 24);
    const nameLen = buf.readUInt16LE(cursor + 28);
    const extraLen = buf.readUInt16LE(cursor + 30);
    const commentLen = buf.readUInt16LE(cursor + 32);
    const externalAttrs = buf.readUInt32LE(cursor + 38);
    let localHeaderOffset = buf.readUInt32LE(cursor + 42);

    const recordEnd = cursor + 46 + nameLen + extraLen + commentLen;
    if (!nameLen || nameLen > 4096 || recordEnd <= cursor || recordEnd > cdEnd) {
      throw Error('ZIP 中央目录条目长度越界');
    }
    if ((gpbf & 0x01) !== 0) {
      throw Error('拒绝加密的 ZIP 条目');
    }

    const rawName = buf.subarray(cursor + 46, cursor + 46 + nameLen).toString('utf8');
    const extraBuf = buf.subarray(cursor + 46 + nameLen, cursor + 46 + nameLen + extraLen);

    // Parse ZIP64 extra field (header ID 0x0001) when 32-bit fields overflow
    if (uncompSize === 0xffffffff || compSize === 0xffffffff || localHeaderOffset === 0xffffffff) {
      let exPos = 0;
      while (exPos + 4 <= extraBuf.length) {
        const hdrId = extraBuf.readUInt16LE(exPos);
        const dataLen = extraBuf.readUInt16LE(exPos + 2);
        const dataStart = exPos + 4;
        if (dataStart + dataLen > extraBuf.length) break;
        if (hdrId === 0x0001) {
          let p = dataStart;
          if (uncompSize === 0xffffffff && p + 8 <= dataStart + dataLen) {
            uncompSize = readUInt64AsSafeNumber(extraBuf, p, 'uncompSize');
            p += 8;
          }
          if (compSize === 0xffffffff && p + 8 <= dataStart + dataLen) {
            compSize = readUInt64AsSafeNumber(extraBuf, p, 'compSize');
            p += 8;
          }
          if (localHeaderOffset === 0xffffffff && p + 8 <= dataStart + dataLen) {
            localHeaderOffset = readUInt64AsSafeNumber(extraBuf, p, 'localHeaderOffset');
          }
          break;
        }
        exPos = dataStart + dataLen;
      }
    }

    // Reject symlinks, hardlinks, FIFOs, device nodes, and NTFS reparse points
    const hostOs = versionMadeBy >> 8;
    const unixMode = (externalAttrs >>> 16) & 0xffff;
    const unixType = unixMode & 0o170000;
    if (unixType === 0o120000) {
      throw Error(`拒绝压缩包中的符号链接条目：${rawName}`);
    }
    if (unixType !== 0 && unixType !== 0o100000 && unixType !== 0o040000) {
      throw Error(`拒绝压缩包中的特殊文件类型条目（mode 0${unixType.toString(8)}）：${rawName}`);
    }
    if ((hostOs === 0 || hostOs === 10 || hostOs === 11 || hostOs === 14) && (externalAttrs & 0x0400) !== 0) {
      throw Error(`拒绝压缩包中的 NTFS 重解析点/链接条目：${rawName}`);
    }

    const validated = validateArchiveEntryPath(rawName);
    if (!validated.isDir) {
      if (uncompSize > maxFileBytes) {
        throw Error(`ZIP 单文件体积超出安全上限（${rawName}: ${uncompSize} bytes）`);
      }
      declaredTotalBytes += uncompSize;
      if (declaredTotalBytes > maxTotalBytes) {
        throw Error(`ZIP 解压总大小超出安全上限（> ${maxTotalBytes} bytes）`);
      }
    }

    entries.push({
      rawName,
      segments: validated.segments,
      isDir: validated.isDir,
      method,
      crc32,
      compSize,
      uncompSize,
      localHeaderOffset,
      unixMode: hostOs === 3 ? unixMode : 0,
    });
    cursor = recordEnd;
  }

  if (entries.length !== totalEntries) throw Error('ZIP 中央目录条目数量不一致');
  return entries;
}

async function extractZipSafely(archivePath, stageDir, limits) {
  const buf = await fs.readFile(archivePath);
  const entries = parseZipEntries(buf, limits);
  const realStageDir = await fs.realpath(stageDir);
  let actualTotalBytes = 0;

  for (const entry of entries) {
    const destPath = path.resolve(realStageDir, ...entry.segments);
    if (!isPathInsideDir(realStageDir, destPath)) {
      throw Error(`检测到路径穿越，已拒绝写入：${entry.rawName}`);
    }

    if (entry.isDir) {
      await fs.mkdir(destPath, {recursive: true});
      const st = await fs.lstat(destPath);
      if (st.isSymbolicLink() || !st.isDirectory()) {
        throw Error(`解压目标目录异常（非普通目录）：${entry.rawName}`);
      }
      const realDest = await fs.realpath(destPath);
      if (!isPathInsideDir(realStageDir, realDest)) {
        throw Error(`解压后目录真实路径越界：${entry.rawName}`);
      }
      continue;
    }

    if (entry.localHeaderOffset + 30 > buf.length || buf.readUInt32LE(entry.localHeaderOffset) !== 0x04034b50) {
      throw Error(`ZIP 本地文件头无效：${entry.rawName}`);
    }
    const localNameLen = buf.readUInt16LE(entry.localHeaderOffset + 26);
    const localExtraLen = buf.readUInt16LE(entry.localHeaderOffset + 28);
    const dataStart = entry.localHeaderOffset + 30 + localNameLen + localExtraLen;
    const dataEnd = dataStart + entry.compSize;
    if (dataEnd > buf.length) {
      throw Error(`ZIP 条目数据越界损坏：${entry.rawName}`);
    }

    const remainingBudget = limits.maxTotalBytes - actualTotalBytes;
    const allowedMax = Math.min(limits.maxFileBytes, remainingBudget);
    if (allowedMax < 0) {
      throw Error(`ZIP 解压总大小超出安全上限（> ${limits.maxTotalBytes} bytes）`);
    }

    const compSlice = buf.subarray(dataStart, dataEnd);
    let fileData;
    if (entry.method === 0) {
      if (compSlice.length > allowedMax) {
        throw Error(`ZIP 解压体积超出安全上限（疑似压缩炸弹）：${entry.rawName}`);
      }
      fileData = compSlice;
    } else if (entry.method === 8) {
      if (allowedMax === 0) {
        let probe;
        try {
          probe = zlib.inflateRawSync(compSlice, {maxOutputLength: 1});
        } catch (err) {
          if (err?.code === 'ERR_BUFFER_TOO_LARGE') {
            throw Error(`ZIP 解压实际体积超出安全上限（疑似压缩炸弹）：${entry.rawName}`);
          }
          throw Error(`ZIP 解压失败（${entry.rawName}）：${err?.message || err}`);
        }
        if (probe.length > 0) {
          throw Error(`ZIP 解压实际体积超出安全上限（疑似压缩炸弹）：${entry.rawName}`);
        }
        fileData = probe;
      } else {
        try {
          fileData = zlib.inflateRawSync(compSlice, {maxOutputLength: allowedMax});
        } catch (err) {
          if (err?.code === 'ERR_BUFFER_TOO_LARGE') {
            throw Error(`ZIP 解压实际体积超出安全上限（疑似压缩炸弹）：${entry.rawName}`);
          }
          throw Error(`ZIP 解压失败（${entry.rawName}）：${err?.message || err}`);
        }
      }
    } else {
      throw Error(`不支持的 ZIP 压缩算法（method=${entry.method}）：${entry.rawName}`);
    }

    if (fileData.length !== entry.uncompSize) throw Error('ZIP 解压长度与目录声明不一致');
    if (typeof zlib.crc32 === 'function') {
      const actualCrc = zlib.crc32(fileData) >>> 0;
      if (actualCrc !== (entry.crc32 >>> 0)) {
        throw Error(`ZIP 条目 CRC-32 校验失败：${entry.rawName}`);
      }
    }

    actualTotalBytes += fileData.length;
    if (actualTotalBytes > limits.maxTotalBytes) {
      throw Error(`ZIP 解压总大小超出安全上限（> ${limits.maxTotalBytes} bytes）`);
    }

    const parentDir = path.dirname(destPath);
    await fs.mkdir(parentDir, {recursive: true});
    const realParent = await fs.realpath(parentDir);
    if (!isPathInsideDir(realStageDir, realParent, {allowSame: true})) {
      throw Error(`解压父目录真实路径越界：${entry.rawName}`);
    }

    try {
      const existing = await fs.lstat(destPath);
      if (existing.isSymbolicLink() || existing.isDirectory()) {
        throw Error(`解压目标路径存在非法占位对象：${entry.rawName}`);
      }
    } catch (e) {
      if (e?.code !== 'ENOENT') throw e;
    }

    await fs.writeFile(destPath, fileData);
    const writtenStat = await fs.lstat(destPath);
    if (writtenStat.isSymbolicLink() || !writtenStat.isFile()) {
      throw Error(`解压后文件类型异常：${entry.rawName}`);
    }
    const realWritten = await fs.realpath(destPath);
    if (!isPathInsideDir(realStageDir, realWritten)) {
      throw Error(`解压后文件真实路径越界：${entry.rawName}`);
    }
    if (process.platform !== 'win32' && entry.unixMode && (entry.unixMode & 0o111) !== 0) {
      await fs.chmod(destPath, 0o755);
    }
  }
}

function parseTarOctal(buf, start, length) {
  const raw = buf.subarray(start, start + length).toString('ascii').replace(/\0.*$/, '').trim();
  if (!raw) return 0;
  const val = parseInt(raw, 8);
  if (!Number.isFinite(val) || val < 0) {
    throw Error(`TAR 头数值字段无效：${raw}`);
  }
  return val;
}

function parsePaxRecords(buf) {
  const out = {};
  const text = buf.toString('utf8');
  let pos = 0;
  while (pos < text.length) {
    const sp = text.indexOf(' ', pos);
    if (sp < 0) break;
    const len = parseInt(text.slice(pos, sp), 10);
    if (!Number.isFinite(len) || len <= 0) break;
    const rec = text.slice(sp + 1, pos + len).replace(/\n$/, '');
    const eq = rec.indexOf('=');
    if (eq > 0) {
      out[rec.slice(0, eq)] = rec.slice(eq + 1);
    }
    pos += len;
  }
  return out;
}

async function extractTarGzSafely(archivePath, stageDir, limits) {
  const gzBuf = await fs.readFile(archivePath);
  let tarBuf;
  try {
    // Allow modest tar header overhead over payload byte budget
    tarBuf = zlib.gunzipSync(gzBuf, {maxOutputLength: limits.maxTotalBytes + 64 * 1024 * 1024});
  } catch (err) {
    if (err?.code === 'ERR_BUFFER_TOO_LARGE') {
      throw Error(`TAR.GZ 解压体积超出安全上限（> ${limits.maxTotalBytes} bytes）`);
    }
    throw Error(`TAR.GZ 解压失败：${err?.message || err}`);
  }

  const realStageDir = await fs.realpath(stageDir);
  let offset = 0;
  let entryCount = 0;
  let totalBytes = 0;
  let nextPax = null;
  let nextGnuLongName = null;

  while (offset + 512 <= tarBuf.length) {
    const header = tarBuf.subarray(offset, offset + 512);
    offset += 512;
    if (header.every(b => b === 0)) break;

    const rawNameField = header.subarray(0, 100).toString('utf8').replace(/\0.*$/, '');
    const prefixField = header.subarray(345, 500).toString('utf8').replace(/\0.*$/, '');
    const mode = parseTarOctal(header, 100, 8);
    let size = parseTarOctal(header, 124, 12);
    const typeFlag = String.fromCharCode(header[156] || 0);

    if (typeFlag !== 'x' && typeFlag !== 'g' && typeFlag !== 'L' && nextPax?.size !== undefined) {
      const paxSize = Number(nextPax.size);
      if (!Number.isFinite(paxSize) || paxSize < 0) {
        throw Error(`TAR PAX size 字段无效：${nextPax.size}`);
      }
      size = paxSize;
    }

    const dataStart = offset;
    const padded = Math.ceil(size / 512) * 512;
    if (dataStart + size > tarBuf.length) {
      throw Error('TAR 归档条目数据截断损坏');
    }
    const payload = tarBuf.subarray(dataStart, dataStart + size);
    offset += padded;

    if (typeFlag === 'x' || typeFlag === 'g') {
      if (typeFlag === 'x') nextPax = parsePaxRecords(payload);
      continue;
    }
    if (typeFlag === 'L') {
      nextGnuLongName = payload.toString('utf8').replace(/\0+$/, '');
      continue;
    }

    const entryName = nextPax?.path || nextGnuLongName || (prefixField ? `${prefixField}/${rawNameField}` : rawNameField);
    nextPax = null;
    nextGnuLongName = null;

    if (typeFlag === '1' || typeFlag === '2') {
      throw Error(`拒绝 TAR 归档中的硬链接/符号链接条目：${entryName}`);
    }
    if (typeFlag !== '0' && typeFlag !== '\0' && typeFlag !== '5') {
      throw Error(`拒绝 TAR 归档中的特殊文件条目（type=${typeFlag}）：${entryName}`);
    }

    entryCount += 1;
    if (entryCount > limits.maxEntries) {
      throw Error(`TAR 条目数超出安全上限（> ${limits.maxEntries}）`);
    }

    const isDir = typeFlag === '5' || entryName.endsWith('/');
    if (isDir && /^\.?\/?$/.test(entryName)) {
      continue;
    }
    const validated = validateArchiveEntryPath(
      isDir && !entryName.endsWith('/') ? `${entryName}/` : entryName,
      {stripLeadingDotSlash: true}
    );
    const destPath = path.resolve(realStageDir, ...validated.segments);
    if (!isPathInsideDir(realStageDir, destPath)) {
      throw Error(`检测到路径穿越，已拒绝写入：${entryName}`);
    }

    if (isDir) {
      await fs.mkdir(destPath, {recursive: true});
      const dirStat = await fs.lstat(destPath);
      if (dirStat.isSymbolicLink() || !dirStat.isDirectory()) {
        throw Error(`解压目标目录异常（非普通目录）：${entryName}`);
      }
      const realDest = await fs.realpath(destPath);
      if (!isPathInsideDir(realStageDir, realDest)) {
        throw Error(`解压后目录真实路径越界：${entryName}`);
      }
      continue;
    }

    if (payload.length > limits.maxFileBytes) {
      throw Error(`TAR 单文件体积超出安全上限：${entryName}`);
    }
    totalBytes += payload.length;
    if (totalBytes > limits.maxTotalBytes) {
      throw Error(`TAR 解压总大小超出安全上限（> ${limits.maxTotalBytes} bytes）`);
    }

    const parentDir = path.dirname(destPath);
    await fs.mkdir(parentDir, {recursive: true});
    const realParent = await fs.realpath(parentDir);
    if (!isPathInsideDir(realStageDir, realParent, {allowSame: true})) {
      throw Error(`解压父目录真实路径越界：${entryName}`);
    }

    await fs.writeFile(destPath, payload);
    const st = await fs.lstat(destPath);
    if (st.isSymbolicLink() || !st.isFile()) {
      throw Error(`解压后文件类型异常：${entryName}`);
    }
    const realWritten = await fs.realpath(destPath);
    if (!isPathInsideDir(realStageDir, realWritten)) {
      throw Error(`解压后文件真实路径越界：${entryName}`);
    }
    if (process.platform !== 'win32' && (mode & 0o111) !== 0) {
      await fs.chmod(destPath, 0o755);
    }
  }
}

export async function extractArchiveSafely(
  archivePath,
  destDir,
  {
    maxEntries = PSD2LIVE_ARCHIVE_MAX_ENTRIES,
    maxTotalBytes = PSD2LIVE_ARCHIVE_MAX_TOTAL_BYTES,
    maxFileBytes = PSD2LIVE_ARCHIVE_MAX_FILE_BYTES,
  } = {}
) {
  await fs.mkdir(destDir, {recursive: true});
  const limits = {maxEntries, maxTotalBytes, maxFileBytes};
  if (/\.zip$/i.test(archivePath)) {
    await extractZipSafely(archivePath, destDir, limits);
    return;
  }
  if (/\.(tar\.gz|tgz)$/i.test(archivePath)) {
    await extractTarGzSafely(archivePath, destDir, limits);
    return;
  }
  throw Error(`不支持的归档格式：${path.basename(archivePath)}`);
}

export async function promoteStagedPsd2LiveInstall({
  stageDir,
  managedDir,
  metaBuilder,
  chmodHook = null,
  backupRenameHook = null,
  rollbackRenameHook = null,
}) {
  await fs.mkdir(path.dirname(managedDir), {recursive: true});
  const backupDir = `${managedDir}.bak-${Date.now()}-${crypto.randomBytes(3).toString('hex')}`;
  let hadPrev = false;
  try {
    await fs.access(managedDir);
    hadPrev = true;
  } catch (accErr) {
    if (accErr?.code === 'ENOENT') {
      hadPrev = false;
    } else {
      throw Error(`无法访问受管目录 ${managedDir}，已中止替换（原有安装未改动）：${accErr?.message || accErr}`);
    }
  }
  if (hadPrev) {
    try {
      if (typeof backupRenameHook === 'function') {
        await backupRenameHook(managedDir, backupDir);
      } else {
        await fs.rename(managedDir, backupDir);
      }
    } catch (renErr) {
      throw Error(
        `备份旧版受管目录失败（可能正被进程占用），已中止安装且未改动原有目录：${renErr?.message || renErr}`
      );
    }
  }

  let binPath = null;
  let installMeta = null;
  try {
    await fs.cp(stageDir, managedDir, {recursive: true, force: true});

    binPath = await scanDirForPsd2LiveBin(managedDir, {ignoreMeta: true});
    if (!binPath || !isPathInsideDir(managedDir, binPath)) {
      throw Error(`已解压至 ${managedDir}，但未找到受管目录内可执行的 psd2live 启动程序`);
    }

    if (typeof chmodHook === 'function') {
      await chmodHook(binPath);
    } else if (process.platform !== 'win32' && !/\.jar$/i.test(binPath)) {
      await fs.chmod(binPath, 0o755);
    }

    installMeta = await metaBuilder(binPath);
    if (!installMeta?.sha256Verified) {
      throw Error('拒绝写入未通过 SHA-256 校验的 install-meta.json');
    }
    await atomicWrite(
      path.join(managedDir, 'install-meta.json'),
      Buffer.from(JSON.stringify(installMeta, null, 2) + '\n', 'utf8')
    );

    const verifiedBin = await scanDirForPsd2LiveBin(managedDir, {requireVerifiedMeta: true});
    if (!verifiedBin) {
      throw Error('install-meta.json 写入后自检失败，已回滚');
    }
  } catch (installErr) {
    await fs.rm(managedDir, {recursive: true, force: true}).catch(() => {});
    if (hadPrev) {
      try {
        if (typeof rollbackRenameHook === 'function') {
          await rollbackRenameHook(backupDir, managedDir);
        } else {
          await fs.rename(backupDir, managedDir);
        }
      } catch (rbErr) {
        throw Error(
          `安装失败（${installErr?.message || installErr}），且恢复旧版备份失败（${rbErr?.message || rbErr}）；旧版备份已保留于 ${backupDir}`
        );
      }
    }
    throw installErr;
  }

  if (hadPrev) {
    await fs.rm(backupDir, {recursive: true, force: true}).catch(() => {});
  }
  return {binPath, installMeta};
}

// pipeline propagates filesystem errors even during backpressure or a pending network read.
export async function streamPsd2LiveAsset(body, writer, idleTimeout, onChunk) {
  let downloaded = 0;
  try {
    await pipeline(body, async function* (source) {
      for await (const chunk of source) {
        if (!chunk.byteLength) continue;
        idleTimeout?.touch();
        downloaded += chunk.byteLength;
        if (downloaded > PSD2LIVE_MAX_DOWNLOAD_BYTES) throw installError(413, '安装包体积超出安全下载上限');
        onChunk(chunk, downloaded);
        yield chunk;
      }
    }, writer, {signal: idleTimeout?.signal});
    return downloaded;
  } catch (err) {
    if (idleTimeout?.isTimedOut()) throw idleTimeout.getReason();
    idleTimeout?.abort(err);
    throw err;
  } finally {
    idleTimeout?.clear();
  }
}

function installError(status, message) {
  return Object.assign(Error(message), {status});
}

function validateArchiveName(name) {
  if (typeof name !== 'string' || name.length > 200 || name.includes('..') ||
      !/^[a-z0-9][a-z0-9_.+-]*\.(?:zip|tar\.gz|tgz)$/i.test(name) ||
      /[\r\n]/.test(name) || /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])\./i.test(name)) {
    throw installError(400, '无效的官方归档文件名，请选择原始 .zip、.tar.gz 或 .tgz 文件');
  }
  const platform = name.match(/-(windows|linux|macos)-(x64|x86_64|arm64)(?=[.-])/i);
  if (platform && (platform[1].toLowerCase() !== ({win32: 'windows', linux: 'linux', darwin: 'macos'})[process.platform] ||
      platform[2].toLowerCase().replace('x86_64', 'x64') !== process.arch)) {
    throw installError(400, '归档与当前操作系统或处理器架构不匹配');
  }
  return name;
}

async function officialInstallInfo(localName) {
  const expectedSuffix = getExpectedPsd2LiveAssetSuffix();
  const versionInName = localName?.match(/^psd2live[-_]v?(\d+\.\d+(?:\.\d+)*(?:-(?:rc|alpha|beta)[\d.]*)?)(?=[-_.])/i)?.[1];
  const fetchMeta = tag => fetch(tag
    ? PSD2LIVE_RELEASES_API.replace(/latest$/, 'tags/' + encodeURIComponent(tag))
    : PSD2LIVE_RELEASES_API, {
    headers: {'User-Agent': 'MorphoGem-Studio-Updater', Accept: 'application/vnd.github+json'},
    redirect: 'error',
    signal: AbortSignal.timeout(30000),
  });
  let requested = versionInName ? 'v' + versionInName : null;
  let metaResp = await fetchMeta(requested);
  if (requested && metaResp.status === 404) {
    await metaResp.body?.cancel();
    requested = versionInName;
    metaResp = await fetchMeta(requested);
  }
  if (!metaResp.ok) {
    throw Error(`无法访问 GitHub Releases（HTTP ${metaResp.status}），请检查网络或代理设置`);
  }
  const release = await metaResp.json();
  const version = validatePsd2LiveReleaseMeta(release);
  if (requested && version !== requested) throw Error('Release 版本与本地归档不匹配');
  const assets = Array.isArray(release?.assets) ? release.assets : [];

  const targetAsset = assets.find(a =>
    localName ? a?.name === localName : String(a?.name || '').toLowerCase().endsWith(expectedSuffix.toLowerCase())
  );
  if (!targetAsset?.browser_download_url || !targetAsset?.name) {
    throw Error(`在 PSD2Live ${version} 中未找到适配当前平台的官方发布包（${localName || expectedSuffix}）`);
  }
  const safeAssetName = validateArchiveName(targetAsset.name);
  const officialTargetUrl = validateOfficialPsd2LiveDownloadUrl(
    targetAsset.browser_download_url,
    version,
    safeAssetName
  );

  // Mandatory SHA256SUMS.txt fetch & parse — abort if missing, unreachable, or entry absent
  const sumsAsset = assets.find(a => /^sha256sums\.txt$/i.test(String(a?.name || '')));
  if (!sumsAsset?.browser_download_url || !sumsAsset?.name) {
    throw Error(`PSD2Live ${version} 缺少官方 SHA256SUMS.txt 校验文件，已拒绝安装`);
  }
  const safeSumsName = assertSafeSingleSegment(sumsAsset.name, 'SHA256SUMS name');
  const officialSumsUrl = validateOfficialPsd2LiveDownloadUrl(
    sumsAsset.browser_download_url,
    version,
    safeSumsName
  );
  const {response: sumsResp} = await fetchOfficialPsd2LiveAsset(officialSumsUrl, {
    expectedTag: version,
    expectedAssetName: safeSumsName,
    headers: {'User-Agent': 'MorphoGem-Studio-Updater'},
    timeoutMs: 30000,
  });
  if (!sumsResp.ok) {
    throw Error(`下载官方 SHA256SUMS.txt 失败（HTTP ${sumsResp.status}），已拒绝安装`);
  }
  const expectedSha256 = parseSha256Sums(await sumsResp.text(), safeAssetName);
  if (!expectedSha256 || !/^[a-f0-9]{64}$/.test(expectedSha256)) {
    throw Error(`SHA256SUMS.txt 中未找到 ${safeAssetName} 的有效 SHA-256 摘要，已拒绝安装`);
  }

  return {version, safeAssetName, officialTargetUrl, expectedSha256, totalBytes: Number(targetAsset.size) || 0};
}

// Keep the HTTP socket writable for the JSON error response after a rejected upload.
async function saveArchive(tmpDir, name, body, contentLen, idleTimeout, local) {
  const archivePath = path.join(tmpDir, name);
  const hash = crypto.createHash('sha256');
  const state = local ? 'uploading' : 'downloading';
  updatePsd2LiveInstallState({state, percent: 5, totalBytes: contentLen, assetName: name});
  const relay = local ? new PassThrough() : null;
  const onError = err => relay.destroy(err);
  if (local) {
    body.once('error', onError);
    body.pipe(relay);
  }
  try {
    const downloaded = await streamPsd2LiveAsset(relay || body, createWriteStream(archivePath, {flags: 'wx'}),
      idleTimeout, (chunk, count) => {
        hash.update(chunk);
        const percent = contentLen > 0 ? Math.min(84, Math.round(5 + count / contentLen * 79))
          : Math.min(80, 10 + Math.round(count / (1024 * 1024)));
        updatePsd2LiveInstallState({state, percent, downloadedBytes: count});
      });
    if (!downloaded || (local && contentLen && downloaded !== contentLen)) {
      throw installError(400, '归档为空或上传不完整');
    }
    return {archivePath, downloaded, actualSha256: hash.digest('hex')};
  } finally {
    if (local) {
      body.unpipe(relay);
      body.off('error', onError);
    }
  }
}

async function installPsd2LiveHeadless(upload = null) {
  if (activePsd2LiveInstallPromise) throw installError(409, '已有 PSD2Live 安装任务正在进行');
  const run = async () => {
    const managedDir = getManagedPsd2LiveDir();
    let tmpDir;
    try {
      updatePsd2LiveInstallState({
        state: 'fetching_meta', percent: 2, downloadedBytes: 0, totalBytes: 0,
        version: null, assetName: null, sha256Verified: false, binPath: null, error: null,
      });
      const localName = upload ? validateArchiveName(upload.headers['x-archive-name']) : null;
      const declared = Number(upload?.headers['content-length'] ?? 0);
      if (declared > PSD2LIVE_MAX_DOWNLOAD_BYTES) throw installError(413, '安装包体积超出安全下载上限');
      if (!Number.isSafeInteger(declared) || declared < 0) throw installError(400, '非法的上传长度');
      tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'morphogem-psd2live-dl-'));
      let saved;
      if (upload) {
        if (upload.destroyed || upload.aborted) throw installError(400, '上传已中断');
        saved = await saveArchive(tmpDir, localName, upload, declared,
          createIdleTimeoutController(PSD2LIVE_DOWNLOAD_IDLE_TIMEOUT_MS, '上传超时'), true);
        updatePsd2LiveInstallState({state: 'fetching_meta', percent: 85});
      }
      const {version, safeAssetName, officialTargetUrl, expectedSha256, totalBytes} = await officialInstallInfo(localName);
      updatePsd2LiveInstallState({version, assetName: safeAssetName});
      if (!upload) {
        const {response, idleTimeout} = await fetchOfficialPsd2LiveAsset(officialTargetUrl, {
          expectedTag: version, expectedAssetName: safeAssetName,
          headers: {'User-Agent': 'MorphoGem-Studio-Updater'},
          idleTimeoutMs: PSD2LIVE_DOWNLOAD_IDLE_TIMEOUT_MS,
        });
        if (!response.ok || !response.body) {
          idleTimeout?.abort();
          throw Error(`下载 ${safeAssetName} 失败（HTTP ${response.status}）`);
        }
        saved = await saveArchive(tmpDir, safeAssetName, response.body,
          Number(response.headers.get('content-length')) || totalBytes, idleTimeout, false);
      }
      const {archivePath, downloaded, actualSha256} = saved;
      updatePsd2LiveInstallState({state: 'verifying', percent: 86, totalBytes: downloaded});
      if (actualSha256 !== expectedSha256) {
        throw Error(
          `SHA-256 校验失败！预期 ${expectedSha256.slice(0, 16)}…，实际 ${actualSha256.slice(0, 16)}…，已中止安装。`
        );
      }
      const sha256Verified = true;

      updatePsd2LiveInstallState({state: 'extracting', percent: 90, sha256Verified});
      const stageDir = path.join(tmpDir, 'extracted');
      await fs.mkdir(stageDir, {recursive: true});
      await extractArchiveSafely(archivePath, stageDir);

      const stageIntegrity = await verifyPsd2LiveInstallIntegrity(stageDir);
      if (!stageIntegrity.ok) {
        throw Error(
          stageIntegrity.reason ||
            `下载的 ${safeAssetName} 缺少内置算法插件 runtime.jar，已拒绝安装（原有目录未改动）`
        );
      }

      const {binPath, installMeta} = await promoteStagedPsd2LiveInstall({
        stageDir,
        managedDir,
        metaBuilder: resolvedBinPath => ({
          version,
          assetName: safeAssetName,
          sizeBytes: downloaded,
          sha256: actualSha256,
          sha256Verified: true,
          binPath: resolvedBinPath,
          managedDir,
          sourceUrl: officialTargetUrl,
          source: upload ? 'local' : 'download',
          license: 'GPL-3.0 (external on-demand user tool, not bundled in MorphoGem)',
          installedAt: new Date().toISOString(),
        }),
      });

      updatePsd2LiveInstallState({
        state: 'done',
        percent: 100,
        downloadedBytes: downloaded,
        totalBytes: downloaded,
        version,
        assetName: safeAssetName,
        sha256Verified: true,
        binPath,
        error: null,
      });

      return {
        ok: true,
        installed: true,
        ...installMeta,
        sizeMB: Math.round((downloaded / (1024 * 1024)) * 100) / 100,
      };
    } catch (err) {
      updatePsd2LiveInstallState({
        state: 'error',
        error: err?.message || String(err),
      });
      throw err;
    } finally {
      if (tmpDir) {
        await fs.rm(tmpDir, {recursive: true, force: true, maxRetries: 3}).catch(err => {
          console.warn('PSD2Live temporary directory cleanup failed', err.message);
        });
      }
    }
  };

  activePsd2LiveInstallPromise = run().finally(() => {
    activePsd2LiveInstallPromise = null;
  });
  return activePsd2LiveInstallPromise;
}

function callTripoDaemon(port, token, action, params) {
  return new Promise((resolve, reject) => {
    const body = Buffer.from(JSON.stringify({action, params}), 'utf8');
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        path: '/rpc',
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': body.length,
          'x-tripo-token': token,
        },
        timeout: 45 * 60 * 1000,
      },
      res => {
        const chunks = [];
        res.on('data', c => chunks.push(c));
        res.on('end', () => {
          try {
            const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
            if (res.statusCode === 200 && parsed.ok) resolve(parsed.result);
            else reject(Error(parsed?.error || `Tripo RPC failed (${res.statusCode})`));
          } catch (e) {
            reject(e);
          }
        });
      }
    );
    req.on('error', reject);
    req.on('timeout', () => req.destroy(Error('Tripo RPC timed out')));
    req.write(body);
    req.end();
  });
}

async function ensureTripoDaemonState() {
  const candidates = [
    process.env.TRIPO_DAEMON_STATE_FILE,
    DAEMON_STATE_FILE,
    process.env.MORPHOGEM_USERDATA_DIR ? path.join(process.env.MORPHOGEM_USERDATA_DIR, 'tripo-daemon-state.json') : null,
  ].filter(Boolean);

  for (const f of candidates) {
    try {
      const st = JSON.parse(await fs.readFile(f, 'utf8'));
      const ping = await callTripoDaemon(st.port, st.token, 'ping', {});
      if (ping?.ok) return st;
    } catch {
      // try next
    }
  }
  throw Error('未检测到运行中的 Tripo 守护服务。请使用 MorphoGem.exe 桌面端打开并在「Tripo 账号工作区」登录邮箱账号后再试。');
}

async function readBodyBuffer(req, maxBytes = 2 * 1024 ** 3 - 65536) {
  const chunks = [];
  let total = 0;
  for await (const c of req) {
    total += c.length;
    if (total > maxBytes) throw Error('请求内容过大');
    chunks.push(c);
  }
  return Buffer.concat(chunks);
}

export async function runGraphExportBlender(kitBytes, assemblyNodeId = '') {
  const blender = await findBlender();
  if (!blender) throw Error('尚未配置 Blender 路径！请点击右上角「⚙ 设置」（或桌面端顶栏的 Blender 按钮）指定本机的 blender.exe 后再导出。');
  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-export-'));
  try {
    const inputKit = path.join(tmp, 'input.mgem');
    await fs.writeFile(inputKit, kitBytes);
    await new Promise((resolve, reject) => {
      const args = [
        '--background',
        '--factory-startup',
        '--disable-autoexec',
        '--python-exit-code', '1',
        '--python', path.join(root, 'scripts/export-node-graph.py'),
        '--', inputKit, tmp,
      ];
      if (assemblyNodeId) args.push('--assembly-node', assemblyNodeId);
      const child = spawn(blender, args, {windowsHide: true, shell: false, stdio: ['ignore', 'pipe', 'pipe']});
      let log = '';
      const collect = d => { log = (log + d).slice(-6000); };
      child.stdout.on('data', collect);
      child.stderr.on('data', collect);
      const timer = setTimeout(() => {
        child.kill();
        reject(Error('最终模型合并导出超时'));
      }, 600000);
      child.on('error', e => { clearTimeout(timer); reject(e); });
      child.on('close', code => {
        clearTimeout(timer);
        code === 0 ? resolve() : reject(Error(log || `Blender export failed (${code})`));
      });
    });

    const [fbxBytes, glbBytes, blendBytes] = await Promise.all([
      fs.readFile(path.join(tmp, 'merged.fbx')),
      fs.readFile(path.join(tmp, 'merged.glb')),
      fs.readFile(path.join(tmp, 'merged.blend')),
    ]);
    return {fbxBytes, glbBytes, blendBytes};
  } finally {
    await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
  }
}

let rigExportBusy = false;

let cachedPythonExe = null;
let cachedPythonEnvVal = undefined;

function probePythonExecutable(exe, checkPil = false) {
  return new Promise(resolve => {
    if (!exe) { resolve(null); return; }
    const code = checkPil
      ? 'import sys, PIL; print(sys.executable)'
      : 'import sys; print(sys.executable)';
    const child = spawn(exe, ['-c', code], {
      windowsHide: true,
      shell: false,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let out = '';
    child.stdout.on('data', d => { out += d; });
    const timer = setTimeout(() => {
      try { child.kill(); } catch {}
      resolve(null);
    }, 4000);
    child.on('error', () => { clearTimeout(timer); resolve(null); });
    child.on('close', exitCode => {
      clearTimeout(timer);
      const trimmed = out.trim();
      resolve(exitCode === 0 && trimmed ? exe : null);
    });
  });
}

export async function findPythonExecutable() {
  const envPy = process.env.PYTHON || '';
  if (cachedPythonExe && cachedPythonEnvVal === envPy) {
    return cachedPythonExe;
  }
  const bundled = await findBundledPython().catch(() => null);
  const rawCandidates = [
    envPy || null,
    ...(process.platform === 'win32' ? ['python', 'python3'] : ['python3', 'python']),
    bundled,
  ].filter(Boolean);

  const uniqueCandidates = [...new Set(rawCandidates)];
  let firstWorking = null;
  for (const cand of uniqueCandidates) {
    const hasPil = await probePythonExecutable(cand, true);
    if (hasPil) {
      cachedPythonExe = hasPil;
      cachedPythonEnvVal = envPy;
      return hasPil;
    }
    if (!firstWorking) {
      const ok = await probePythonExecutable(cand, false);
      if (ok) firstWorking = ok;
    }
  }
  if (firstWorking) {
    cachedPythonExe = firstWorking;
    cachedPythonEnvVal = envPy;
    return firstWorking;
  }
  throw Error('未检测到可用的 Python 3 环境。请安装 Python 3（或通过环境变量 PYTHON 指定可执行路径）后再试。');
}

// Keep URI-encoded response metadata below common HTTP header budgets.
// Full filenames and diagnostics remain in vts_export_report.json.
export function encodeVtsSummary(summary) {
  const encoded = encodeURIComponent(JSON.stringify(summary));
  if (encoded.length <= 8192) return encoded;
  const {compiledMoc3, mode, layerCount, psdFilename, compileError} = summary;
  return encodeURIComponent(JSON.stringify({
    compiledMoc3, mode, layerCount, psdFilename, compileError, truncated: true,
  }));
}

function parseTrailingJson(text) {
  const trimmed = String(text || '').trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    const first = trimmed.indexOf('{');
    const last = trimmed.lastIndexOf('}');
    if (first >= 0 && last > first) {
      try {
        return JSON.parse(trimmed.slice(first, last + 1));
      } catch {
        return null;
      }
    }
    return null;
  }
}

async function runLive2DPythonScript(scriptFilename, scriptArgs, {timeoutMs = 180000} = {}) {
  const pyExe = await findPythonExecutable();
  const scriptPath = path.join(root, 'scripts', 'live2d', scriptFilename);
  try {
    await fs.access(scriptPath);
  } catch {
    throw Error(`缺少 2.5D Python 脚本：scripts/live2d/${scriptFilename}`);
  }
  return new Promise((resolve, reject) => {
    const child = spawn(pyExe, [scriptPath, ...scriptArgs], {
      windowsHide: true,
      shell: false,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: {...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8'},
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', d => { stdout += d.toString('utf8'); });
    child.stderr.on('data', d => { stderr = (stderr + d.toString('utf8')).slice(-8000); });
    const timer = setTimeout(() => {
      try { child.kill(); } catch {}
      reject(Error(`2.5D 脚本执行超时：${scriptFilename}`));
    }, timeoutMs);
    child.on('error', e => { clearTimeout(timer); reject(e); });
    child.on('close', code => {
      clearTimeout(timer);
      resolve({code, stdout, stderr});
    });
  });
}

function decodeBase64OrDataUrl(raw) {
  if (typeof raw !== 'string' || !raw.trim()) throw Error('无效的 Base64 图像数据');
  const trimmed = raw.trim();
  const commaIdx = trimmed.indexOf(',');
  const b64 = trimmed.startsWith('data:') && commaIdx >= 0 ? trimmed.slice(commaIdx + 1) : trimmed;
  return Buffer.from(b64, 'base64');
}

function collectDocEntriesDeep(val, out = [], seen = new Set()) {
  if (!val || typeof val !== 'object' || seen.has(val)) return out;
  seen.add(val);
  if (Array.isArray(val)) {
    for (const item of val) collectDocEntriesDeep(item, out, seen);
    return out;
  }
  if (typeof val.path === 'string' && val.path && (typeof val.sha256 === 'string' || val.path.startsWith('documents/'))) {
    out.push(val);
    return out;
  }
  for (const child of Object.values(val)) {
    if (child && typeof child === 'object') collectDocEntriesDeep(child, out, seen);
  }
  return out;
}

function resolveSafeSubpath(baseDir, relPath) {
  const cleaned = String(relPath || '').replace(/\\/g, '/').replace(/^\/+/, '');
  if (!cleaned || cleaned.includes('..')) return null;
  const abs = path.resolve(baseDir, cleaned);
  if (abs !== baseDir && !abs.startsWith(baseDir + path.sep)) return null;
  return abs;
}

async function extractLive2DToTempDir(project, files, targetNodeId, tmpDir) {
  const g = ensureNodeGraph(project);
  const conn = connectedLive2DRigNode(g, targetNodeId || null);
  if (!conn || (!conn.rigNode && !conn.layersNode)) {
    throw Error('未找到关联的 2.5D Live2D 拆层或绑骨节点');
  }
  const {exportNode, rigNode, layersNode, sourceNode} = conn;

  await fs.mkdir(path.join(tmpDir, 'layers'), {recursive: true});
  await fs.mkdir(path.join(tmpDir, 'generated'), {recursive: true});
  await fs.mkdir(path.join(tmpDir, 'multiview'), {recursive: true});
  await fs.mkdir(path.join(tmpDir, 'lighting'), {recursive: true});

  let rigJson = null;
  if (rigNode?.data?.rigDoc?.path && files.has(rigNode.data.rigDoc.path)) {
    const rigBytes = files.get(rigNode.data.rigDoc.path);
    await fs.writeFile(path.join(tmpDir, 'rig.json'), rigBytes);
    try { rigJson = JSON.parse(Buffer.from(rigBytes).toString('utf8')); } catch {}
  }

  if (rigNode?.data?.manifestDoc?.path && files.has(rigNode.data.manifestDoc.path)) {
    await fs.writeFile(path.join(tmpDir, 'manifest.json'), files.get(rigNode.data.manifestDoc.path));
  }

  const masterDoc = layersNode?.data?.masterImage || sourceNode?.data?.image || null;
  if (masterDoc?.path && files.has(masterDoc.path)) {
    await fs.writeFile(path.join(tmpDir, 'generated', 'base_neutral.png'), files.get(masterDoc.path));
  }

  const rigSrcById = new Map();
  if (Array.isArray(rigJson?.layers)) {
    for (const rl of rigJson.layers) {
      if (rl?.id && rl?.src) rigSrcById.set(rl.id, rl.src);
    }
  }

  const layersArr = Array.isArray(layersNode?.data?.layers) ? layersNode.data.layers : [];
  for (const layer of layersArr) {
    const doc = layer?.doc;
    if (!doc?.path || !files.has(doc.path)) continue;
    const bytes = files.get(doc.path);
    const rigRel = rigSrcById.get(layer.id);
    const destFromRig = rigRel ? resolveSafeSubpath(tmpDir, rigRel) : null;
    if (destFromRig) {
      await fs.mkdir(path.dirname(destFromRig), {recursive: true});
      await fs.writeFile(destFromRig, bytes);
    } else {
      const fname = path.basename(doc.filename || `${layer.id || 'layer'}.png`);
      await fs.writeFile(path.join(tmpDir, 'layers', fname), bytes);
    }
  }

  if (rigNode?.data?.headMorphDoc?.path && files.has(rigNode.data.headMorphDoc.path)) {
    await fs.writeFile(path.join(tmpDir, 'multiview', 'head_morph.json'), files.get(rigNode.data.headMorphDoc.path));
  }
  if (layersNode?.data?.multiView) {
    for (const ref of collectDocEntriesDeep(layersNode.data.multiView)) {
      if (!files.has(ref.path)) continue;
      const fname = path.basename(ref.filename || path.basename(ref.path));
      await fs.writeFile(path.join(tmpDir, 'multiview', fname), files.get(ref.path));
    }
  }
  if (layersNode?.data?.lighting) {
    for (const ref of collectDocEntriesDeep(layersNode.data.lighting)) {
      if (!files.has(ref.path)) continue;
      const fname = path.basename(ref.filename || path.basename(ref.path));
      await fs.writeFile(path.join(tmpDir, 'lighting', fname), files.get(ref.path));
    }
  }

  const rawCharId = rigJson?.characterId || layersNode?.params?.characterId || project.name || 'character';
  const safeCharId = String(rawCharId).replace(/[\\/:*?"<>|\x00-\x1f\s]+/g, '_').trim().slice(0, 80) || 'character';
  return {charId: rawCharId, safeCharId, exportNode, rigNode, layersNode, rigJson};
}

async function findActiveSessionProjectPath(projectId) {
  const sessCandidates = [
    process.env.MORPHOGEM_SESSION_FILE,
    process.env.MORPHOGEM_USERDATA_DIR ? path.join(process.env.MORPHOGEM_USERDATA_DIR, 'session.json') : null,
    path.join(root, 'local', 'session.json'),
  ].filter(Boolean);
  for (const sf of sessCandidates) {
    try {
      const sess = JSON.parse(await fs.readFile(sf, 'utf8'));
      if (sess?.active?.id === projectId && sess?.active?.path) {
        return sess.active.path;
      }
    } catch {
      // ignore missing/invalid session file
    }
  }
  return null;
}

async function addDirectoryToZipEntries(dirPath, zipPrefix, entries) {
  try {
    const list = await fs.readdir(dirPath, {withFileTypes: true});
    for (const ent of list) {
      if (!ent.isFile()) continue;
      const bytes = await fs.readFile(path.join(dirPath, ent.name));
      entries[`${zipPrefix}/${ent.name}`] = new Uint8Array(bytes);
    }
  } catch {
    // directory absent or empty
  }
}

async function addDirectoryRecursiveToZipEntries(dirPath, zipPrefix, entries) {
  try {
    const list = await fs.readdir(dirPath, {withFileTypes: true});
    for (const ent of list) {
      const full = path.join(dirPath, ent.name);
      const nextPrefix = zipPrefix ? `${zipPrefix}/${ent.name}` : ent.name;
      if (ent.isDirectory()) {
        await addDirectoryRecursiveToZipEntries(full, nextPrefix, entries);
      } else if (ent.isFile()) {
        const bytes = await fs.readFile(full);
        entries[nextPrefix] = new Uint8Array(bytes);
      }
    }
  } catch {
    // directory absent or empty
  }
}

export async function runGraphRigExportBlender(kitBytes, assemblyNodeId = '') {
  const blender = await findBlender();
  if (!blender) throw Error('尚未配置 Blender 路径！请点击右上角「⚙ 设置」（或桌面端顶栏的 Blender 按钮）指定本机的 blender.exe 后再绑骨导出。');
  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-rig-export-'));
  const runBlenderScript = (scriptRel, scriptArgs, timeoutMs = 600000) => new Promise((resolve, reject) => {
    const args = [
      '--background', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1',
      '--python', path.join(root, scriptRel), '--', ...scriptArgs,
    ];
    const child = spawn(blender, args, {windowsHide: true, shell: false, stdio: ['ignore', 'pipe', 'pipe']});
    let log = '';
    const collect = d => { log = (log + d).slice(-6000); };
    child.stdout.on('data', collect);
    child.stderr.on('data', collect);
    const timer = setTimeout(() => { child.kill(); reject(Error('VRM 绑骨与挂发导出超时')); }, timeoutMs);
    child.on('error', e => { clearTimeout(timer); reject(e); });
    child.on('close', code => {
      clearTimeout(timer);
      code === 0 ? resolve(log) : reject(Error(log || `Blender script ${scriptRel} failed (${code})`));
    });
  });

  try {
    const inputKit = path.join(tmp, 'input.mgem');
    await fs.writeFile(inputKit, kitBytes);

    // 1. Prefer Tripo Studio cloud VRM auto-rigging (with automatic orientation dialog confirm)
    let tripoRiggedFbx = '';
    let stageManifest = null;
    let fallbackReason = '';
    try {
      const daemon = await ensureTripoDaemonState();
      const stageDir = path.join(tmp, 'stage');
      const stageArgs = [inputKit, stageDir, '--stage-only'];
      if (assemblyNodeId) stageArgs.push('--assembly-node', assemblyNodeId);
      await runBlenderScript('scripts/export-rigged-vrm-graph.py', stageArgs);
      stageManifest = JSON.parse(await fs.readFile(path.join(stageDir, 'stage-manifest.json'), 'utf8'));

      const tripoOutDir = path.join(tmp, 'tripo_rig_out');
      await fs.mkdir(tripoOutDir, {recursive: true});
      const rigRes = await callTripoDaemon(daemon.port, daemon.token, 'rig', {
        filePath: stageManifest.baldGlb,
        rotateX: 0,
        rotateY: 0,
        rotateZ: 0,
        skeletonPreset: 'VRM',
        exportPreset: 'Blender',
        outputDir: tripoOutDir,
      });
      if (rigRes?.export?.fbx) {
        tripoRiggedFbx = rigRes.export.fbx;
      } else {
        fallbackReason = 'Tripo 云端未返回绑骨 FBX 文件';
      }
    } catch (tripoErr) {
      fallbackReason = tripoErr?.message || String(tripoErr);
      console.warn('[MorphoGem] Tripo cloud VRM rig unavailable, falling back to offline Blender VRM auto-rig:', fallbackReason);
    }

    // 2. If Tripo cloud rig succeeded, attach separate hair (if any) 100% to Head bone and export final package
    if (tripoRiggedFbx) {
      const attachOut = path.join(tmp, 'attached');
      const attachArgs = ['--rigged-bald', tripoRiggedFbx, '--out-dir', attachOut];
      if (stageManifest?.hairBlend) attachArgs.push('--hair', stageManifest.hairBlend);
      await runBlenderScript('scripts/attach-hair-to-rig.py', attachArgs);
      const [fbxBytes, glbBytes, blendBytes] = await Promise.all([
        fs.readFile(path.join(attachOut, 'rigged_with_hair.fbx')),
        fs.readFile(path.join(attachOut, 'rigged_with_hair.glb')),
        fs.readFile(path.join(attachOut, 'rigged_with_hair.blend')),
      ]);
      return {fbxBytes, glbBytes, blendBytes, engine: 'tripo', fallbackReason: ''};
    }

    // 3. Fallback: offline Blender VRM Humanoid auto-rig + Head-bone hair attachment
    const fallbackArgs = [inputKit, tmp];
    if (assemblyNodeId) fallbackArgs.push('--assembly-node', assemblyNodeId);
    await runBlenderScript('scripts/export-rigged-vrm-graph.py', fallbackArgs);

    const [fbxBytes, glbBytes, blendBytes] = await Promise.all([
      fs.readFile(path.join(tmp, 'rigged.fbx')),
      fs.readFile(path.join(tmp, 'rigged.glb')),
      fs.readFile(path.join(tmp, 'rigged.blend')),
    ]);
    return {fbxBytes, glbBytes, blendBytes, engine: 'offline', fallbackReason};
  } finally {
    await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
  }
}

function presetsFilePath() {
  if (process.env.MORPHOGEM_USERDATA_DIR) {
    return path.join(path.resolve(process.env.MORPHOGEM_USERDATA_DIR), 'node-presets.json');
  }
  return path.join(root, 'local', 'node-presets.json');
}

async function loadPresetsFile() {
  try {
    const raw = JSON.parse(await fs.readFile(presetsFilePath(), 'utf8'));
    return {
      version: 1,
      templates: Array.isArray(raw?.templates) ? raw.templates.slice(0, 100) : [],
      branches: Array.isArray(raw?.branches) ? raw.branches.slice(0, 200) : [],
    };
  } catch {
    return {version: 1, templates: [], branches: []};
  }
}

export async function handleNodeGraphRequest(req, res, pathname) {
  if (!pathname.startsWith('/api/node-graph/')) return false;
  const sendJson = (code, obj) => {
    res.writeHead(code, {'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store'});
    res.end(JSON.stringify(obj));
  };
  if (!sameOrigin(req)) {
    sendJson(403, {error: 'Local access only'});
    return true;
  }

  try {
    // 0. Persistent User Templates & Custom Branch Presets Store
    if (pathname === '/api/node-graph/presets' && req.method === 'GET') {
      sendJson(200, await loadPresetsFile());
      return true;
    }
    if (pathname === '/api/node-graph/presets' && req.method === 'PUT') {
      const buf = await readBodyBuffer(req, 4 * 1024 * 1024);
      const parsed = JSON.parse(buf.toString('utf8'));
      const clean = {
        version: 1,
        templates: Array.isArray(parsed?.templates) ? parsed.templates.slice(0, 100) : [],
        branches: Array.isArray(parsed?.branches) ? parsed.branches.slice(0, 200) : [],
      };
      const file = presetsFilePath();
      await fs.mkdir(path.dirname(file), {recursive: true});
      await atomicWrite(file, Buffer.from(JSON.stringify(clean, null, 2), 'utf8'));
      sendJson(200, {ok: true, ...clean});
      return true;
    }

    // 0b. Query recent ready 3D models from the live Tripo Studio workspace (zero-credit recovery)
    if (pathname === '/api/node-graph/tripo-assets' && req.method === 'GET') {
      const daemon = await ensureTripoDaemonState();
      const st = await callTripoDaemon(daemon.port, daemon.token, 'status', {maxAssets: 16});
      const urlUuidMatch = String(st?.url || '').match(/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i);
      const activeModelId = urlUuidMatch ? urlUuidMatch[1].toLowerCase() : '';
      sendJson(200, {
        ok: true,
        activeModelId,
        exportReady: Boolean(st?.exportReady),
        credits: st?.credits ?? null,
        assets: Array.isArray(st?.assets) ? st.assets : [],
      });
      return true;
    }

    // 0c. Export an already-generated Tripo model directly into a node without spending credits
    if (pathname === '/api/node-graph/import-tripo-model' && req.method === 'POST') {
      const nodeId = req.headers['x-node-id'];
      if (!nodeId) throw Error('缺少目标节点 ID');
      const rawModelInput = String(req.headers['x-model-id'] || '').trim();
      const rawKit = await readBodyBuffer(req);
      const {project: p, files} = await unpackProject(rawKit);
      const g = ensureNodeGraph(p);
      const meshNode = getNode(g, nodeId);
      if (!meshNode || !isMeshNodeType(meshNode.type)) throw Error('目标 Tripo 节点不存在');

      const daemon = await ensureTripoDaemonState();
      let targetModelId = '';
      const explicitMatch = rawModelInput.match(/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i);
      if (explicitMatch) {
        targetModelId = explicitMatch[1].toLowerCase();
      } else {
        const st = await callTripoDaemon(daemon.port, daemon.token, 'status', {maxAssets: 16});
        const urlMatch = String(st?.url || '').match(/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i);
        const readyAssets = (st?.assets || []).filter(a => a.status === 'ready');
        targetModelId = (urlMatch && st?.exportReady ? urlMatch[1].toLowerCase() : '')
          || readyAssets[0]?.modelId
          || '';
      }
      if (!targetModelId) {
        throw Error('未在 Tripo 工作区检测到可导出的已生成模型，请先在 Tripo 生成完成或手动点开目标模型后再试');
      }

      const pvNode = resolveUpstreamViewsNode(g, meshNode.id);
      const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-import-tripo-'));
      try {
        const outModelsDir = path.join(tmp, 'exported');
        const expRes = await callTripoDaemon(daemon.port, daemon.token, 'export', {
          modelIds: [targetModelId],
          format: 'FBX',
          preset: 'Blender',
          textureResolution: meshNode.params?.textureSize === 8192 ? '8k' : '4k',
          outputDir: outModelsDir,
        });
        const items = expRes?.items || [];
        if (!items.length || !items[0]?.fbx) {
          throw Error('Tripo 未返回有效 FBX 导出文件，请确认该模型已在 Tripo 生成完毕');
        }
        const specs = items.map((item, idx) => ({
          fbx: item.fbx,
          name: `${pvNode?.params?.partName || meshNode.params?.title || 'part'}_imported${items.length > 1 ? `_${idx + 1}` : ''}.fbx`,
          resources: item.resources || [],
          modelId: item.modelId || targetModelId,
        }));
        await registerMeshCandidatesIntoNode(p, files, meshNode.id, specs, {replace: true, waitPreviewGlb: false});
        pruneUnusedGraphDocuments(p, files);
        const packed = await packProject(p, files);
        const outBytes = Buffer.from(packed.bytes);
        res.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Content-Length': outBytes.length,
          'Cache-Control': 'no-store',
        });
        res.end(outBytes);
        return true;
      } finally {
        await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
      }
    }

    // 1. Direct local execution of a `tripo_mesh` or `tripo_retexture` node using the embedded Tripo Studio browser
    if (pathname === '/api/node-graph/run-tripo' && req.method === 'POST') {
      const nodeId = req.headers['x-node-id'];
      if (!nodeId) throw Error('缺少目标节点 ID');
      const rawKit = await readBodyBuffer(req);
      const {project: p, files} = await unpackProject(rawKit);
      const g = ensureNodeGraph(p);
      const meshNode = getNode(g, nodeId);
      if (!meshNode || !isMeshNodeType(meshNode.type)) throw Error('目标 Tripo 节点不存在');

      // Branch A: Standalone `tripo_retexture` (Smart UV Unwrap + Multi-View Retexture on upstream mesh)
      if (meshNode.type === 'tripo_retexture') {
        const mEdge = incomingEdges(g, meshNode.id, 'mesh')[0];
        const upMeshNode = mEdge ? getNode(g, mEdge.fromNode) : null;
        const upCands = upMeshNode?.data?.candidates || [];
        const upCand = upCands.find(c => c.id === upMeshNode?.data?.selectedId) || upCands[0] || null;
        if (!upCand?.path || !files.has(upCand.path)) {
          throw Error('请先生成或连接上游的 3D 网格白模/原模后再执行重展开 UV 与上色');
        }

        const needRetex = meshNode.params.retexture !== false;
        const pvNode = resolveUpstreamViewsNode(g, meshNode.id);
        if (needRetex && (!pvNode || !GRAPH_VIEWS_4.every(k => pvNode.data?.views?.[k]?.path && files.has(pvNode.data.views[k].path)))) {
          throw Error('上色需要完整的四方向视图（请接入上游拆图节点，或取消勾选自动上色仅执行 Smart UV 重展开）');
        }
        if (!needRetex && meshNode.params.smartUv === false) {
          throw Error('请至少勾选「重展开 Smart UV」或「四视图上色」中的一项');
        }

        const daemon = await ensureTripoDaemonState();
        const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-retex-'));
        try {
          // Check if upstream candidate's tripoModelId is still live in Tripo workspace to avoid re-upload
          let reusableModelId = '';
          if (upCand.tripoModelId) {
            try {
              const st = await callTripoDaemon(daemon.port, daemon.token, 'status', {});
              if (Array.isArray(st?.assets) && st.assets.some(a => a.modelId === upCand.tripoModelId)) {
                reusableModelId = upCand.tripoModelId;
              }
            } catch { /* fallback to file upload */ }
          }

          let localFbxPath = '';
          if (!reusableModelId) {
            localFbxPath = path.join(tmp, path.basename(upCand.path) || 'input.fbx');
            await fs.writeFile(localFbxPath, files.get(upCand.path));
          }

          const viewPaths = {};
          if (needRetex && pvNode) {
            for (const k of GRAPH_VIEWS_4) {
              const vDoc = pvNode.data.views[k];
              const ext = path.extname(vDoc.path) || '.png';
              const outImg = path.join(tmp, `${k}${ext}`);
              await fs.writeFile(outImg, files.get(vDoc.path));
              viewPaths[k] = outImg;
            }
          }

          const outModelsDir = path.join(tmp, 'exported');
          let expItem = null;
          let finalModelId = '';

          if (needRetex) {
            const retRes = await callTripoDaemon(daemon.port, daemon.token, 'retexture', {
              ...(reusableModelId ? {modelId: reusableModelId} : {filePath: localFbxPath, rotateY: 90}),
              smartUV: meshNode.params.smartUv !== false,
              frontPng: viewPaths.front,
              leftPng: viewPaths.left,
              rightPng: viewPaths.right,
              backPng: viewPaths.back,
              textureQuality: meshNode.params.textureSize === 8192 ? '8K' : '4K',
              pbr: meshNode.params.pbr !== false,
              removeLighting: Boolean(meshNode.params.removeLighting),
              outputDir: outModelsDir,
            });
            expItem = retRes.export;
            finalModelId = retRes.modelId || '';
          } else {
            const uvRes = await callTripoDaemon(daemon.port, daemon.token, 'smart_uv', {
              ...(reusableModelId ? {modelId: reusableModelId} : {filePath: localFbxPath, rotateY: 90}),
              outputDir: outModelsDir,
            });
            expItem = uvRes.export;
            finalModelId = uvRes.modelId || '';
          }

          if (!expItem?.fbx) throw Error('Tripo 未返回重展 UV / 上色后的有效 FBX 文件');
          const specs = [{
            fbx: expItem.fbx,
            name: `${pvNode?.params?.partName || 'part'}_uv_tex.fbx`,
            resources: expItem.resources || [],
            modelId: finalModelId,
          }];

          await registerMeshCandidatesIntoNode(p, files, meshNode.id, specs, {replace: true, waitPreviewGlb: false});
          pruneUnusedGraphDocuments(p, files);
          const packed = await packProject(p, files);
          const outBytes = Buffer.from(packed.bytes);
          res.writeHead(200, {
            'Content-Type': 'application/octet-stream',
            'Content-Length': outBytes.length,
            'Cache-Control': 'no-store',
          });
          res.end(outBytes);
          return true;
        } finally {
          await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
        }
      }

      // Branch B: `tripo_mesh` generation (with integrated Smart UV + Retexture support when `quality === 'smart'`)
      const vEdge = incomingEdges(g, meshNode.id, 'views')[0];
      const pvNode = vEdge ? getNode(g, vEdge.fromNode) : null;
      if (!pvNode || !GRAPH_VIEWS_4.every(k => pvNode.data?.views?.[k]?.path && files.has(pvNode.data.views[k].path))) {
        throw Error('请先完成上游节点的四方向视图拆图');
      }

      const daemon = await ensureTripoDaemonState();
      const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-tripo-'));
      try {
        const viewPaths = {};
        for (const k of GRAPH_VIEWS_4) {
          const vDoc = pvNode.data.views[k];
          const ext = path.extname(vDoc.path) || '.png';
          const outImg = path.join(tmp, `${k}${ext}`);
          await fs.writeFile(outImg, files.get(vDoc.path));
          viewPaths[k] = outImg;
        }

        const isSmart = meshNode.params.quality === 'smart';
        const wantSmartUv = isSmart && (meshNode.params.smartUv !== false);
        const wantAutoRetex = isSmart && (meshNode.params.autoRetexture !== false);
        const count = [1, 2, 3, 4].includes(meshNode.params.candidateCount) ? meshNode.params.candidateCount : 1;
        const subdirs = Array.from({length: count}, (_, i) => `cand-${i + 1}`);
        const outModelsDir = path.join(tmp, 'exported');

        const genRes = await callTripoDaemon(daemon.port, daemon.token, 'generate_and_export', {
          mode: 'multiview',
          front: viewPaths.front,
          left: viewPaths.left,
          right: viewPaths.right,
          back: viewPaths.back,
          smartMesh: isSmart,
          smartUV: wantSmartUv,
          retextureAfterGenerate: wantAutoRetex,
          aiModel: isSmart ? 'P2.0' : (meshNode.params.aiModel === 'H3.1' ? 'H3.1' : 'H3.5'),
          topology: isSmart ? (meshNode.params.smartTopology === 'triangle' ? 'Triangle' : 'Quad') : undefined,
          polycount: meshNode.params.polyFaces,
          ultraMesh: !isSmart,
          texture: !isSmart || wantAutoRetex,
          textureQuality: (!isSmart || wantAutoRetex) && meshNode.params.textureSize === 8192 ? '8K' : '4K',
          pbr: meshNode.params.pbr !== false,
          removeLighting: Boolean(meshNode.params.removeLighting),
          count,
          format: 'FBX',
          preset: 'Blender',
          outputDir: outModelsDir,
          subdirs,
        });

        const specs = (genRes.exports || []).map((item, idx) => ({
          fbx: item.fbx,
          name: `${pvNode.params?.partName || 'part'}_c${idx + 1}.fbx`,
          resources: item.resources || [],
          modelId: item.modelId || '',
        }));
        if (!specs.length) throw Error('Tripo 未返回有效 FBX 导出结果');

        await registerMeshCandidatesIntoNode(p, files, meshNode.id, specs, {replace: true, waitPreviewGlb: false});
        pruneUnusedGraphDocuments(p, files);
        const packed = await packProject(p, files);
        const outBytes = Buffer.from(packed.bytes);
        res.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Content-Length': outBytes.length,
          'Cache-Control': 'no-store',
        });
        res.end(outBytes);
        return true;
      } finally {
        await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
      }
    }

    // 2. Merge & export all connected custom parts from an Assembly node as a ZIP (FBX + GLB + Blend)
    if (pathname === '/api/node-graph/export' && req.method === 'POST') {
      const assemblyNodeId = req.headers['x-assembly-node'] || '';
      const rawKit = await readBodyBuffer(req);
      const {project: p} = await unpackProject(rawKit);
      const g = ensureNodeGraph(p);
      const parts = connectedAssemblyMeshes(g, assemblyNodeId || null);
      if (!parts.length) throw Error('合体导出节点尚未接入任何已生成的 3D 部件');

      const {fbxBytes, glbBytes, blendBytes} = await runGraphExportBlender(rawKit, assemblyNodeId);
      const safeBase = ((p.name || 'character').replace(/[\\/:*?"<>|\x00-\x1f]/g, '_').trim().slice(0, 80) || 'character');

      // Also persist to active session's project exports/ folder on disk if session.json is present
      const sessCandidates = [
        process.env.MORPHOGEM_SESSION_FILE,
        process.env.MORPHOGEM_USERDATA_DIR ? path.join(process.env.MORPHOGEM_USERDATA_DIR, 'session.json') : null,
        path.join(root, 'local', 'session.json'),
      ].filter(Boolean);
      for (const sf of sessCandidates) {
        try {
          const sess = JSON.parse(await fs.readFile(sf, 'utf8'));
          if (sess?.active?.id === p.id && sess?.active?.path) {
            const expDir = path.join(path.dirname(sess.active.path), 'exports');
            await fs.mkdir(expDir, {recursive: true});
            await Promise.all([
              atomicWrite(path.join(expDir, `${safeBase}.fbx`), fbxBytes),
              atomicWrite(path.join(expDir, `${safeBase}.glb`), glbBytes),
              atomicWrite(path.join(expDir, `${safeBase}.blend`), blendBytes),
            ]);
            break;
          }
        } catch {
          // ignore if unsaved project
        }
      }

      const zipBlob = zipStore({
        [`${safeBase}.fbx`]: new Uint8Array(fbxBytes),
        [`${safeBase}.glb`]: new Uint8Array(glbBytes),
        [`${safeBase}.blend`]: new Uint8Array(blendBytes),
      });
      const zipBuf = Buffer.from(await zipBlob.arrayBuffer());
      res.writeHead(200, {
        'Content-Type': 'application/zip',
        'Content-Length': zipBuf.length,
        'Content-Disposition': `attachment; filename*=UTF-8''${encodeURIComponent(`${safeBase}-assets.zip`)}`,
        'Cache-Control': 'no-store',
      });
      res.end(zipBuf);
      return true;
    }

    // 3. One-click VRM Humanoid auto-rig (body+head) + 100% Head-bone hair attachment export
    if (pathname === '/api/node-graph/export-rigged' && req.method === 'POST') {
      if (rigExportBusy) {
        sendJson(409, {error: '已有 VRM 绑骨导出任务正在执行中，请等待当前任务完成后再试。'});
        return true;
      }
      rigExportBusy = true;
      try {
        const assemblyNodeId = req.headers['x-assembly-node'] || '';
        const rawKit = await readBodyBuffer(req);
        const {project: p} = await unpackProject(rawKit);
        const g = ensureNodeGraph(p);
        const parts = connectedAssemblyMeshes(g, assemblyNodeId || null);
        if (!parts.length) throw Error('合体导出节点尚未接入任何已生成的 3D 部件');

        const {fbxBytes, glbBytes, blendBytes, engine, fallbackReason} = await runGraphRigExportBlender(rawKit, assemblyNodeId);
        const safeBase = ((p.name || 'character').replace(/[\\/:*?"<>|\x00-\x1f]+/g, '_').trim().slice(0, 80) || 'character');

        const sessCandidates = [
          process.env.MORPHOGEM_SESSION_FILE,
          process.env.MORPHOGEM_USERDATA_DIR ? path.join(process.env.MORPHOGEM_USERDATA_DIR, 'session.json') : null,
          path.join(root, 'local', 'session.json'),
        ].filter(Boolean);
        for (const sf of sessCandidates) {
          try {
            const sess = JSON.parse(await fs.readFile(sf, 'utf8'));
            if (sess?.active?.id === p.id && sess?.active?.path) {
              const expDir = path.join(path.dirname(sess.active.path), 'exports');
              await fs.mkdir(expDir, {recursive: true});
              await Promise.all([
                atomicWrite(path.join(expDir, `${safeBase}-vrm-rigged.fbx`), fbxBytes),
                atomicWrite(path.join(expDir, `${safeBase}-vrm-rigged.glb`), glbBytes),
                atomicWrite(path.join(expDir, `${safeBase}-vrm-rigged.blend`), blendBytes),
              ]);
              break;
            }
          } catch {
            // ignore if unsaved project
          }
        }

        const zipBlob = zipStore({
          [`${safeBase}-vrm-rigged.fbx`]: new Uint8Array(fbxBytes),
          [`${safeBase}-vrm-rigged.glb`]: new Uint8Array(glbBytes),
          [`${safeBase}-vrm-rigged.blend`]: new Uint8Array(blendBytes),
        });
        const zipBuf = Buffer.from(await zipBlob.arrayBuffer());
        res.writeHead(200, {
          'Content-Type': 'application/zip',
          'Content-Length': zipBuf.length,
          'Content-Disposition': `attachment; filename*=UTF-8''${encodeURIComponent(`${safeBase}-vrm-rigged.zip`)}`,
          'X-Rig-Engine': engine || 'offline',
          'X-Rig-Fallback-Reason': encodeURIComponent((fallbackReason || '').slice(0, 300)),
          'Cache-Control': 'no-store',
        });
        res.end(zipBuf);
        return true;
      } finally {
        rigExportBusy = false;
      }
    }

    // 4. 2.5D Live2D Rig Quality Audit (`audit_rig.py`) & persist updated manifest/audit back to active `.mgem`
    if (pathname === '/api/node-graph/live2d/audit' && req.method === 'POST') {
      const nodeId = String(req.headers['x-node-id'] || '').trim();
      const rawKit = await readBodyBuffer(req);
      const {project: p, files} = await unpackProject(rawKit);
      const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-l2d-audit-'));
      try {
        const {rigNode} = await extractLive2DToTempDir(p, files, nodeId, tmp);
        const run = await runLive2DPythonScript('audit_rig.py', ['--character-dir', tmp, '--json']);
        const parsed = parseTrailingJson(run.stdout);
        if (run.code !== 0 && !parsed?.cubismAudit) {
          throw Error(parsed?.error || run.stderr || `audit_rig.py failed (${run.code})`);
        }
        let manifest = parsed;
        let manifestBytes = null;
        try {
          manifestBytes = new Uint8Array(await fs.readFile(path.join(tmp, 'manifest.json')));
          if (!manifest) manifest = JSON.parse(Buffer.from(manifestBytes).toString('utf8'));
        } catch {
          if (manifest) manifestBytes = new Uint8Array(Buffer.from(JSON.stringify(manifest, null, 2), 'utf8'));
        }
        const audit = manifest?.cubismAudit || manifest?.audit || manifest || null;

        let manifestDoc = null;
        if (rigNode) {
          rigNode.data ??= {};
          rigNode.data.audit = audit;
          if (manifestBytes) {
            const doc = await registerGraphDocument(p, files, 'manifest.json', manifestBytes, `l2d-manifest-${rigNode.id}`);
            manifestDoc = {...doc, mime: 'application/json'};
            rigNode.data.manifestDoc = manifestDoc;
          }
          pruneUnusedGraphDocuments(p, files);
          const activePath = await findActiveSessionProjectPath(p.id);
          if (activePath) {
            const packed = await packProject(p, files);
            await atomicWrite(activePath, Buffer.from(packed.bytes));
          }
        }

        sendJson(200, {
          ok: true,
          audit,
          manifest,
          manifestDoc,
          rigNodeId: rigNode?.id || null,
        });
        return true;
      } finally {
        await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
      }
    }

    // 5. 2.5D Live2D Cubism PSD + Full Rig Bundle ZIP Export (`pack_cubism_psd.py` + `audit_rig.py`)
    if (pathname === '/api/node-graph/live2d/export-psd' && req.method === 'POST') {
      const nodeId = String(req.headers['x-node-id'] || '').trim();
      const rawKit = await readBodyBuffer(req);
      const {project: p, files} = await unpackProject(rawKit);
      const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-l2d-psd-'));
      try {
        const {safeCharId} = await extractLive2DToTempDir(p, files, nodeId, tmp);
        const psdFilename = `${safeCharId}-cubism.psd`;
        const psdOutPath = path.join(tmp, 'export', psdFilename);

        const psdRun = await runLive2DPythonScript('pack_cubism_psd.py', [
          '--character-dir', tmp,
          '--out', psdOutPath,
        ]);
        const psdInfo = parseTrailingJson(psdRun.stdout);
        if (psdRun.code !== 0 || psdInfo?.ok === false) {
          const detail = psdInfo?.error || psdRun.stderr || `pack_cubism_psd.py failed (${psdRun.code})`;
          const fix = psdInfo?.fix ? ` (${psdInfo.fix})` : '';
          throw Error(`${detail}${fix}`);
        }

        // Run audit_rig.py so manifest.json reflects the freshly packed PSD & audit score
        await runLive2DPythonScript('audit_rig.py', ['--character-dir', tmp, '--json']).catch(() => {});

        const zipEntries = {};
        const psdBytes = await fs.readFile(psdOutPath);
        zipEntries[psdFilename] = new Uint8Array(psdBytes);

        for (const rootFile of ['rig.json', 'manifest.json']) {
          try {
            const b = await fs.readFile(path.join(tmp, rootFile));
            zipEntries[rootFile] = new Uint8Array(b);
          } catch {
            // optional
          }
        }
        await addDirectoryToZipEntries(path.join(tmp, 'layers'), 'layers', zipEntries);
        await addDirectoryToZipEntries(path.join(tmp, 'multiview'), 'multiview', zipEntries);
        await addDirectoryToZipEntries(path.join(tmp, 'lighting'), 'lighting', zipEntries);

        const activePath = await findActiveSessionProjectPath(p.id);
        if (activePath) {
          try {
            const expDir = path.join(path.dirname(activePath), 'exports');
            await fs.mkdir(expDir, {recursive: true});
            await atomicWrite(path.join(expDir, psdFilename), psdBytes);
          } catch {
            // ignore disk mirror errors
          }
        }

        const zipBlob = zipStore(zipEntries);
        const zipBuf = Buffer.from(await zipBlob.arrayBuffer());
        res.writeHead(200, {
          'Content-Type': 'application/zip',
          'Content-Length': zipBuf.length,
          'Content-Disposition': `attachment; filename*=UTF-8''${encodeURIComponent(`${safeCharId}-live2d-cubism.zip`)}`,
          'Cache-Control': 'no-store',
        });
        res.end(zipBuf);
        return true;
      } finally {
        await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
      }
    }

    // 5b. 2.5D Live2D -> VTube Studio (PSD2Live) Auto-Compile & Bundle Export (`export_psd2live.py`)
    if (pathname === '/api/node-graph/live2d/export-vts' && req.method === 'POST') {
      const nodeId = String(req.headers['x-node-id'] || '').trim();
      const rawVtsMode = String(req.headers['x-vts-mode'] || 'auto').trim().toLowerCase();
      const psdOnly = rawVtsMode === 'psd-only' || rawVtsMode === 'psd_only' || rawVtsMode === 'psd';
      const allVisibleHeader = String(req.headers['x-all-visible'] || '').trim().toLowerCase();
      const allVisible = allVisibleHeader === '1' || allVisibleHeader === 'true';

      const rawKit = await readBodyBuffer(req);
      const {project: p, files} = await unpackProject(rawKit);
      const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-l2d-vts-'));
      try {
        const {safeCharId} = await extractLive2DToTempDir(p, files, nodeId, tmp);
        // Reserve a fresh directory after unpacking project-controlled layer paths.
        const outDir = await fs.mkdtemp(path.join(tmp, 'vts_out-'));

        const vtsArgs = ['--character-dir', tmp, '--out-dir', outDir];
        if (psdOnly) vtsArgs.push('--psd-only');
        if (allVisible) vtsArgs.push('--all-visible');

        const vtsRun = await runLive2DPythonScript('export_psd2live.py', vtsArgs, {timeoutMs: 300000});
        const vtsReport = parseTrailingJson(vtsRun.stdout);
        if (vtsRun.code !== 0 || vtsReport?.ok !== true) {
          const detail = vtsReport?.error || vtsRun.stderr || `export_psd2live.py failed (${vtsRun.code})`;
          const fix = vtsReport?.fix ? ` (${vtsReport.fix})` : '';
          throw Error(`${detail}${fix}`);
        }

        // Keep the README command and ZIP entry identical even for a sanitized character ID.
        const reportedName = vtsReport?.psdFilename;
        const psdFilename = typeof reportedName === 'string' && /^[\p{L}\p{N}_][\p{L}\p{N}_.-]{0,79}-psd2live\.psd$/u.test(reportedName)
          ? reportedName : 'character-psd2live.psd';
        let psdFilePath = vtsReport?.psdPath ? path.resolve(vtsReport.psdPath) : '';
        if (!psdFilePath || !psdFilePath.startsWith(tmp + path.sep)) {
          const outList = await fs.readdir(outDir);
          const foundPsd = outList.find(n => n.toLowerCase().endsWith('-psd2live.psd'));
          psdFilePath = foundPsd ? path.join(outDir, foundPsd) : '';
        }
        if (!psdFilePath) {
          throw Error('export_psd2live.py 未生成有效的 PSD2Live PSD 文件');
        }

        const zipEntries = {};
        const psdBytes = await fs.readFile(psdFilePath);
        zipEntries[psdFilename] = new Uint8Array(psdBytes);

        const reportFilePath = path.join(outDir, 'vts_export_report.json');
        try {
          zipEntries['vts_export_report.json'] = new Uint8Array(await fs.readFile(reportFilePath));
        } catch {
          zipEntries['vts_export_report.json'] = new Uint8Array(
            Buffer.from(JSON.stringify(vtsReport, null, 2) + '\n', 'utf8')
          );
        }

        const readmeFilePath = path.join(outDir, 'README_VTS_PSD2LIVE.txt');
        try {
          zipEntries['README_VTS_PSD2LIVE.txt'] = new Uint8Array(await fs.readFile(readmeFilePath));
        } catch {
          // README only emitted when not compiled into .moc3 or in psd-only mode
        }

        if (vtsReport?.compiledMoc3 === true) {
          await addDirectoryRecursiveToZipEntries(path.join(outDir, 'vts'), 'vts', zipEntries);
        }

        const activePath = await findActiveSessionProjectPath(p.id);
        if (activePath) {
          try {
            const expDir = path.join(path.dirname(activePath), 'exports');
            await fs.mkdir(expDir, {recursive: true});
            await atomicWrite(path.join(expDir, psdFilename), psdBytes);
          } catch {
            // ignore disk mirror errors
          }
        }

        const compiled = Boolean(vtsReport?.compiledMoc3);
        const summary = {
          compiledMoc3: compiled,
          mode: psdOnly ? 'psd-only' : 'auto',
          psdFilename,
          layerCount: Number(vtsReport?.layerCount || 0),
          moc3Files: Array.isArray(vtsReport?.generatedFiles?.moc3)
            ? vtsReport.generatedFiles.moc3.slice(0, 4)
            : [],
          model3Files: Array.isArray(vtsReport?.generatedFiles?.model3)
            ? vtsReport.generatedFiles.model3.slice(0, 4)
            : [],
          compileError: compiled ? '' : String(vtsReport?.compileError || '').slice(0, 320),
          warnings: Array.isArray(vtsReport?.warnings)
            ? vtsReport.warnings.slice(0, 6).map(w => String(w).slice(0, 300))
            : [],
          instructions: compiled ? '' : String(vtsReport?.instructions || '').slice(0, 260),
        };

        const zipBlob = zipStore(zipEntries);
        const zipBuf = Buffer.from(await zipBlob.arrayBuffer());
        const zipDownloadName = `${safeCharId}-${compiled ? 'vts-moc3' : 'psd2live-psd-only'}.zip`;
        res.writeHead(200, {
          'Content-Type': 'application/zip',
          'Content-Length': zipBuf.length,
          'Content-Disposition': `attachment; filename*=UTF-8''${encodeURIComponent(zipDownloadName)}`,
          'X-PSD2Live-Compiled': compiled ? '1' : '0',
          'X-PSD2Live-Summary': encodeVtsSummary(summary),
          'Cache-Control': 'no-store',
        });
        res.end(zipBuf);
        return true;
      } finally {
        await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
      }
    }

    // 6. 2.5D Multi-View Optical-Flow Head Morph (+ Optional Dynamic Lighting Maps) Builder
    if (pathname === '/api/node-graph/live2d/build-morph' && req.method === 'POST') {
      const rawBuf = await readBodyBuffer(req, 128 * 1024 * 1024);
      const body = JSON.parse(rawBuf.toString('utf8') || '{}');
      const viewsInput = body?.views && typeof body.views === 'object' ? body.views : null;
      if (!viewsInput || !viewsInput.front) {
        throw Error('build-morph 请求缺少有效的 views.front 图像数据');
      }

      const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'ng-l2d-morph-'));
      try {
        const rawViewsDir = path.join(tmp, 'raw_views');
        await fs.mkdir(rawViewsDir, {recursive: true});
        const viewPairs = [];
        for (const [rawKey, rawVal] of Object.entries(viewsInput)) {
          if (!rawVal || typeof rawVal !== 'string') continue;
          const safeKey = String(rawKey).trim().toLowerCase().replace(/[^a-z0-9_]/g, '');
          if (!safeKey) continue;
          const outPng = path.join(rawViewsDir, `${safeKey}.png`);
          await fs.writeFile(outPng, decodeBase64OrDataUrl(rawVal));
          viewPairs.push(`${safeKey}=${outPng}`);
        }
        if (viewPairs.length < 2) {
          throw Error('build-morph 至少需要 front 与 1 个其他方向视角图片');
        }

        let bboxArg = 'auto';
        if (Array.isArray(body.bbox) && body.bbox.length === 4) {
          bboxArg = body.bbox.map(v => Math.round(Number(v) || 0)).join(',');
        } else if (body.bbox && typeof body.bbox === 'object' && Number.isFinite(Number(body.bbox.x))) {
          const bw = body.bbox.width ?? body.bbox.w ?? 0;
          const bh = body.bbox.height ?? body.bbox.h ?? 0;
          bboxArg = `${Math.round(Number(body.bbox.x))},${Math.round(Number(body.bbox.y))},${Math.round(Number(bw))},${Math.round(Number(bh))}`;
        } else if (typeof body.bbox === 'string' && body.bbox.trim()) {
          bboxArg = body.bbox.trim();
        }

        const morphArgs = [
          '--character-dir', tmp,
          '--bbox', bboxArg,
          '--views', viewPairs.join(','),
          '--no-verify-sheet',
        ];
        if (Array.isArray(body.meshGrid) && body.meshGrid.length === 2) {
          morphArgs.push('--grid', `${Math.round(Number(body.meshGrid[0]))}x${Math.round(Number(body.meshGrid[1]))}`);
        } else if (typeof body.meshGrid === 'string' && /^\d+x\d+$/i.test(body.meshGrid.trim())) {
          morphArgs.push('--grid', body.meshGrid.trim());
        }
        if (Array.isArray(body.bakedLayers) && body.bakedLayers.length) {
          morphArgs.push('--baked', body.bakedLayers.map(String).join(','));
        }
        if (Array.isArray(body.overlayLayers) && body.overlayLayers.length) {
          morphArgs.push('--overlay', body.overlayLayers.map(String).join(','));
        }
        if (body.landmarks && typeof body.landmarks === 'object' && Object.keys(body.landmarks).length) {
          const lmPath = path.join(tmp, 'landmarks.json');
          await fs.writeFile(lmPath, JSON.stringify(body.landmarks), 'utf8');
          morphArgs.push('--landmarks', lmPath);
        }

        const morphRun = await runLive2DPythonScript('build_morph.py', morphArgs, {timeoutMs: 300000});
        const morphMeta = parseTrailingJson(morphRun.stdout);
        if (morphRun.code !== 0 || morphMeta?.ok === false) {
          throw Error(morphMeta?.error || morphRun.stderr || `build_morph.py failed (${morphRun.code})`);
        }

        const headMorph = JSON.parse(await fs.readFile(path.join(tmp, 'multiview', 'head_morph.json'), 'utf8'));
        const viewsOut = {};
        const mvFiles = await fs.readdir(path.join(tmp, 'multiview'));
        for (const fname of mvFiles) {
          if (!/\.png$/i.test(fname)) continue;
          const stem = fname.replace(/\.png$/i, '');
          const cleanKey = stem.startsWith('head_') ? stem.slice(5) : stem;
          const buf = await fs.readFile(path.join(tmp, 'multiview', fname));
          viewsOut[cleanKey] = buf.toString('base64');
        }

        let lightingOut = null;
        const hasRawNormal = Boolean(body.normalMap && typeof body.normalMap === 'string');
        const wantBakeSurface = Boolean(body.bakeSurface);
        if (hasRawNormal || wantBakeSurface) {
          const rawLightDir = path.join(tmp, 'raw_lighting');
          await fs.mkdir(rawLightDir, {recursive: true});
          await fs.mkdir(path.join(tmp, 'generated'), {recursive: true});

          const basePath = path.join(tmp, 'generated', 'base_neutral.png');
          await fs.writeFile(
            basePath,
            decodeBase64OrDataUrl(typeof body.baseImage === 'string' && body.baseImage ? body.baseImage : viewsInput.front)
          );

          const ltArgs = ['--character-dir', tmp, '--base', basePath];
          if (hasRawNormal) {
            const rawNormalPath = path.join(rawLightDir, 'normal.png');
            await fs.writeFile(rawNormalPath, decodeBase64OrDataUrl(body.normalMap));
            ltArgs.push('--normal', rawNormalPath);
          } else {
            ltArgs.push('--bake-surface');
          }
          if (body.depthMap && typeof body.depthMap === 'string') {
            const rawDepthPath = path.join(rawLightDir, 'depth.png');
            await fs.writeFile(rawDepthPath, decodeBase64OrDataUrl(body.depthMap));
            ltArgs.push('--depth', rawDepthPath);
          }

          const ltRun = await runLive2DPythonScript('build_lighting.py', ltArgs, {timeoutMs: 180000});
          const ltMeta = parseTrailingJson(ltRun.stdout);
          if (ltRun.code !== 0 || ltMeta?.ok === false) {
            throw Error(ltMeta?.error || ltRun.stderr || `build_lighting.py failed (${ltRun.code})`);
          }

          lightingOut = {meta: ltMeta?.lighting || {}};
          const readB64IfExists = async rel => {
            try { return (await fs.readFile(path.join(tmp, rel))).toString('base64'); } catch { return null; }
          };
          const normB64 = await readB64IfExists('lighting/normal_map.png');
          const specB64 = await readB64IfExists('lighting/specular_mask.png');
          const depthB64 = await readB64IfExists('lighting/depth_base.png');
          const flowB64 = await readB64IfExists('lighting/hair_flow.png');
          if (normB64) lightingOut.normalMap = normB64;
          if (specB64) lightingOut.specularMask = specB64;
          if (depthB64) lightingOut.depthMapBase = depthB64;
          if (flowB64) lightingOut.hairFlowMap = flowB64;
        }

        sendJson(200, {
          ok: true,
          headMorph,
          views: viewsOut,
          ...(morphMeta ? {meta: morphMeta} : {}),
          ...(lightingOut ? {lighting: lightingOut} : {}),
        });
        return true;
      } finally {
        await fs.rm(tmp, {recursive: true, force: true}).catch(() => {});
      }
    }

    // 6.5 On-Demand PSD2Live Headless Engine Status / Progress / One-Click Installer (GPL-3.0 external tool)
    if (pathname === '/api/node-graph/live2d/psd2live/status' && req.method === 'GET') {
      const status = await probeLocalPsd2LiveStatus();
      sendJson(200, status);
      return true;
    }

    if (pathname === '/api/node-graph/live2d/psd2live/progress' && req.method === 'GET') {
      sendJson(200, {ok: true, ...psd2liveInstallState});
      return true;
    }

    const localInstall = pathname === '/api/node-graph/live2d/psd2live/install-local';
    if ((localInstall || pathname === '/api/node-graph/live2d/psd2live/install') && req.method === 'POST') {
      try {
        const result = await installPsd2LiveHeadless(localInstall ? req : null);
        sendJson(200, result);
      } catch (err) {
        if (localInstall && !req.complete) res.setHeader('Connection', 'close');
        sendJson([400, 409, 413].includes(err.status) ? err.status : 500, {error: err.message});
      }
      return true;
    }

    sendJson(404, {error: 'Not found'});
    return true;
  } catch (err) {
    sendJson(500, {error: err?.message || String(err)});
    return true;
  }
}

import fs from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import os from 'node:os';
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {findBlender, sameOrigin, atomicWrite} from './server-blender.mjs';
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
  pruneUnusedGraphDocuments,
} from './public/node-graph.mjs';
import {registerMeshCandidatesIntoNode} from './scripts/node-graph-cli.mjs';
import {DAEMON_STATE_FILE} from './tripo_mcp/daemon.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));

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

function buildUnityUniVrmGuideMd(safeBase, engine = 'tripo') {
  return [
    `# ${safeBase} — Unity + UniVRM 转换指南 (Movable VRM Doll Guide)`,
    '',
    `> 绑骨引擎 / Rig Engine: **${engine === 'tripo' ? 'Tripo Cloud Auto-Rig (VRM)' : 'Offline Blender VRM Humanoid Auto-Rig'}**`,
    '> 推荐完整链路 / Recommended Pipeline:',
    '> `图像 → Tripo Smart Mesh (Quad 四边面) → Auto Rig (VRM) → FBX → Unity + UniVRM → .vrm`',
    '',
    '## 一、导入 Unity 并生成 .vrm 步骤',
    `1. 将本包内的 \`${safeBase}-vrm-rigged.fbx\` 拖入已安装 **UniVRM (VRM 0.x 或 VRM 1.0)** 插件的 Unity 工程。`,
    '2. 选中 FBX 文件，在 Inspector → **Rig** 页签：',
    '   - `Animation Type` 设为 **Humanoid**',
    '   - `Avatar Definition` 设为 **Create From This Model**',
    '   - 点击 **Apply** → **Configure**，核对骨骼映射（可对照同目录 `vrm_humanoid_meta.json`）。',
    '3. 在 **Materials** 页签点击 **Extract Textures / Extract Materials**，将材质 Shader 切换为 **VRM/MToon**（或 **VRM10/MToon10**）获得二次元赛璐璐效果。',
    '4. 将角色 Prefab 拖入场景，按需添加：',
    '   - **VRM 元数据**：标题、作者、版权与许可设置',
    '   - **表情（Expressions / BlendShapes）**：眨眼、口型（A/I/U/E/O）、喜怒哀乐',
    '   - **头发物理（VRM SpringBone）**：若使用「拆发精修」模板，独立头发网格已 100% 绑定至 `Head` 骨骼，可直接挂接头发飘动弹簧骨而无肩部拉扯。',
    '5. 顶部菜单点击 **VRM0 → Export to VRM 0.x**（或 **VRM1 → Export VRM 1.0**）即可导出标准可动 `.vrm` 角色文件！',
    '',
    '## 二、Blender 用户提示',
    `- 同目录的 \`${safeBase}-vrm-rigged.blend\` 已打包全部贴图与骨骼权重；若安装了 **VRM Add-on for Blender**，也可直接在 Blender 中编辑人形映射与导出 \`.vrm\`。`,
    '',
  ].join('\n');
}

export async function runGraphRigExportBlender(kitBytes, assemblyNodeId = '', directCloudModelId = '') {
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

    // 1. Prefer Tripo Studio cloud VRM auto-rigging:
    //    - Whole-body Smart Mesh reuse: if single non-hair candidate already exists live in Tripo Studio, rig directly by modelId (0 re-upload, 100% quad topology preserved).
    //    - Multi-part split: stage bald body+head (FBX for Quad Smart Mesh, GLB otherwise), upload + auto-rig, then attach independent hair 100% to Head bone.
    let tripoRiggedFbx = '';
    let stageManifest = null;
    let fallbackReason = '';
    try {
      const daemon = await ensureTripoDaemonState();
      const tripoOutDir = path.join(tmp, 'tripo_rig_out');
      await fs.mkdir(tripoOutDir, {recursive: true});

      let reusedLiveId = '';
      if (directCloudModelId) {
        try {
          const st = await callTripoDaemon(daemon.port, daemon.token, 'status', {maxAssets: 24});
          if (Array.isArray(st?.assets) && st.assets.some(a => a.modelId === directCloudModelId && a.status === 'ready')) {
            reusedLiveId = directCloudModelId;
          }
        } catch { /* fall through to staged upload */ }
      }

      let rigRes = null;
      if (reusedLiveId) {
        rigRes = await callTripoDaemon(daemon.port, daemon.token, 'rig', {
          modelId: reusedLiveId,
          skeletonPreset: 'VRM',
          exportPreset: 'Blender',
          outputDir: tripoOutDir,
        });
      } else {
        const stageDir = path.join(tmp, 'stage');
        const stageArgs = [inputKit, stageDir, '--stage-only'];
        if (assemblyNodeId) stageArgs.push('--assembly-node', assemblyNodeId);
        await runBlenderScript('scripts/export-rigged-vrm-graph.py', stageArgs);
        stageManifest = JSON.parse(await fs.readFile(path.join(stageDir, 'stage-manifest.json'), 'utf8'));

        const useQuadFbx = Boolean(stageManifest.isQuadSmartMesh && stageManifest.baldFbx);
        rigRes = await callTripoDaemon(daemon.port, daemon.token, 'rig', {
          filePath: useQuadFbx ? stageManifest.baldFbx : stageManifest.baldGlb,
          rotateX: 0,
          rotateY: useQuadFbx ? 90 : 0,
          rotateZ: 0,
          skeletonPreset: 'VRM',
          exportPreset: 'Blender',
          outputDir: tripoOutDir,
        });
      }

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
      const [fbxBytes, glbBytes, blendBytes, metaBytes] = await Promise.all([
        fs.readFile(path.join(attachOut, 'rigged_with_hair.fbx')),
        fs.readFile(path.join(attachOut, 'rigged_with_hair.glb')),
        fs.readFile(path.join(attachOut, 'rigged_with_hair.blend')),
        fs.readFile(path.join(attachOut, 'vrm_humanoid_meta.json')).catch(() => Buffer.from('{}')),
      ]);
      return {fbxBytes, glbBytes, blendBytes, metaBytes, engine: 'tripo', fallbackReason: ''};
    }

    // 3. Fallback: offline Blender VRM Humanoid auto-rig + Head-bone hair attachment
    const fallbackArgs = [inputKit, tmp];
    if (assemblyNodeId) fallbackArgs.push('--assembly-node', assemblyNodeId);
    await runBlenderScript('scripts/export-rigged-vrm-graph.py', fallbackArgs);

    const [fbxBytes, glbBytes, blendBytes, metaBytes] = await Promise.all([
      fs.readFile(path.join(tmp, 'rigged.fbx')),
      fs.readFile(path.join(tmp, 'rigged.glb')),
      fs.readFile(path.join(tmp, 'rigged.blend')),
      fs.readFile(path.join(tmp, 'vrm_humanoid_meta.json')).catch(() => Buffer.from('{}')),
    ]);
    return {fbxBytes, glbBytes, blendBytes, metaBytes, engine: 'offline', fallbackReason};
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
          textureQuality: meshNode.params.textureSize === 8192 ? '8K' : '4K',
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

    // 3. One-click VRM Humanoid auto-rig (Smart Mesh whole-body direct cloud rig or bald+Head-hair split) + Unity/UniVRM package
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

        // Direct cloud rig optimization: single non-hair whole-body part with a live Tripo modelId skips re-upload
        const HAIR_RE = /(头发|发饰|假发|刘海|hair|wig|bangs|ponytail|twintail)/i;
        let directCloudModelId = '';
        if (parts.length === 1 && !HAIR_RE.test(String(parts[0].partLabel || ''))) {
          directCloudModelId = String(parts[0].candidate?.tripoModelId || '').trim().toLowerCase();
        }

        const {fbxBytes, glbBytes, blendBytes, metaBytes, engine, fallbackReason} = await runGraphRigExportBlender(
          rawKit,
          assemblyNodeId,
          directCloudModelId
        );
        const safeBase = ((p.name || 'character').replace(/[\\/:*?"<>|\x00-\x1f]+/g, '_').trim().slice(0, 80) || 'character');
        const guideBytes = Buffer.from(buildUnityUniVrmGuideMd(safeBase, engine), 'utf8');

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
                atomicWrite(path.join(expDir, 'vrm_humanoid_meta.json'), metaBytes),
                atomicWrite(path.join(expDir, 'UNITY_UNIVRM_GUIDE.md'), guideBytes),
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
          'vrm_humanoid_meta.json': new Uint8Array(metaBytes),
          'UNITY_UNIVRM_GUIDE.md': new Uint8Array(guideBytes),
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

    sendJson(404, {error: 'Not found'});
    return true;
  } catch (err) {
    sendJson(500, {error: err?.message || String(err)});
    return true;
  }
}

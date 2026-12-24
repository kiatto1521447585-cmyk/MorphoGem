---
name: morphogem-live2d-25d
description: MorphoGem 2.5D/Live2D 角色拆层、骨骼网格绑定、多视角光流转头、动态打光、Cubism PSD 打包与 .mgem 工程写回全流程规范（兼容 Kinetic2D Rig Contract v1.0）
---

# MorphoGem 2.5D / Live2D 拆层与绑骨协同工作流 (Live2D 2.5D Studio)

本规范面向 **MorphoGem 节点画布 + Antigravity / AI Agent** 协同，将任意形态的角色立绘（`humanoid` 人形、`chibi` Q 版、`mascot-blob` 团子、`quadruped` 四足宠物、`mecha` 机甲、`floating-object` 漂浮物）转化为完整可驱动的 2.5D Live2D 资产包（直通 RGBA `layers/`、`rig.json`、可选 `multiview/head_morph.json` 与 `lighting/`、分组 Cubism `.psd`、`manifest.json`），并无损注册回当前 `.mgem` 工程。

> **核心原则**：所有图像处理、锚区校验、切层、光流计算、法线/深度校准、PSD 打包与 11 项审计均由 `<MorphoGemRoot>/scripts/live2d/` 下的确定性 Python 脚本执行，严禁跳过校验或放宽阈值。

---

## 参考文档与模板导航

| 阶段 | 文件 | 内容 |
|---|---|---|
| Stage 1 & 2 | `references/pixel-locked-art.md` | 像素锁定多轮出图提示词、底层补全、多视角/法线/深度与 `align_check.py` 门禁 |
| Stage 1 ~ 5 | `references/layer-protocol.md` | 消耗分档次（0/1/2/3 档）与首选 Gemini 网页版生图指南、现成 PSD 直导、纯白/色度/RGBA 三模式、17→36 自动切分、`eyelid_skin`、`purify_sclera`、ECC 差分、PSD2Live 与 CDP 对比验收 |
| Stage 3 | `references/morphology-archetypes.md` | 6 种角色形态的分层、骨骼树、网格密度 `meshGrid`、视差与物理阻尼配方 |
| Stage 3 & 4 | `references/rig-contract.md` | `rig.json`、`head_morph.json`、`manifest.json` 与 `register-live2d.json` 完整契约 |
| QA 排障 | `references/live2d-16-terms.md` | 16 条 Live2D 拆层/绑骨/物理排障术语速查表（现象 → 术语 → 参数修法） |
| 起步模板 | `templates/rig.skeleton.humanoid.json` | 标准人形 2.5D `rig.json` 骨架模板 |
| 起步模板 | `templates/rig.skeleton.mascot.json` | 团子/吉祥物 2.5D `rig.json` 骨架模板 |
| 起步模板 | `templates/cut_plan.example.json` | `slice_layers.py` 多掩膜/减法/去空腔切层计划示例 |

---

## 确定性 Python 与 CDP 脚本管线（`<MorphoGemRoot>/scripts/live2d/`）

| 脚本 | 职责 |
|---|---|
| `doctor.py` | 环境自检（Python ≥ 3.10、Pillow、NumPy、OpenCV、psd-tools、SciPy 状态与能力矩阵 JSON） |
| `import_psd_layers.py` | 已有画师分层 `.psd` 直导入口（`pack_cubism_psd.py` 逆向）：按底到顶绘制顺序紧裁（`pad=4` + 透明区 RGB 扩边）导出 `layers/*.png`，保留原生 `clipTo` 裁剪蒙版、透明度与 `normal`/`multiply`/`screen` 混合模式，自动按中英文/Cubism/PSD2Live 层名分类并生成带防呆默认值的 `rig.json`（可选 `--base-image` 导出静息母图、默认跳过隐藏参考/草稿层、`--skip-hidden` 严格跳过所有隐藏层） |
| `align_check.py` | FFT 相位相关平移漂移（`< 1.0px`）与锚区 MAE（`< 3.0`）校验，可选输出对比图与 `align_report.json` |
| `slice_layers.py` | 支持「纯白底 0px 泛洪抠图 / 纯色色度键控去背（`bgMode: "chroma"` 支持 `#0000FF` 蓝幕、`#00FF00` 绿幕、`#FF00FF` 品红与 `auto` 边缘检测 + `despill` 溢色抑制，专为白发/白帽/白衣规避白底冲突）/ 原生 RGBA 直通（自动拦截假棋盘格）」三模式；内置外缘白/粉/最外 1px 物理深描线去白边（`dehalo_white_outer_edge`）与解耦式关节后羽化（`postFeather`，先完成外轮廓去白与净边，最后再叠肘/膝关节 Alpha 坡度防暗粉横带）；支持 `splitSide` 17→36 左右自动切分、`purifySclera` 眼白净化、`diffFrom`+`diffRoi` 锁外部 ECC 差分提取、去空腔（`cavityRois` 局部 ROI + `cavityMaxArea` 面积上限，保护纯白条纹袜/袖口/毛球）、`restoreFromOrig`（EDT 可见区像素锁回母图原画）、`underlap`（各向同性 EDT 遮挡内延）、`jointSeam`（`under` 底层实心内延 + `over` 上层单边渐变羽化，可选 `ballJoint` 球关节圆弧，消除关节 0.75 半透明暗带）与 `--update-rig`（`--only` 局部切片仅回填本次成功写入图层，绝不覆写未切层 bbox） |
| `build_morph.py` | 从多视角图（最多 9 视角，支持 AI 图与 MorphoGem 3D 视口渲染）构建 `multiview/head_morph.json`（TPS+DIS、`--tps-only` 纯 TPS 或纯 DIS 光流，支持 `--tps-smoothing` 调节 TPS 平滑度，提供 landmarks 时默认 `0.75`），输出网格雅可比 `minJacobianDet` / `maxLaplacianPx`、50/50 对角组合 `diagonals`，并在校验图 `export/_<prefix>_morph_verify.png` 底部追加左/右/上/下 50% 融合双耳 3× 放大验收条 |
| `build_lighting.py` | 生成单位化 `normal_map.png`（轮廓外严格 `(128,128,255)`）、`specular_mask.png`、校准 `depth_base.png`（轮廓外严格为 0） |
| `pack_cubism_psd.py` | 支持 `--preset standard`（Cubism 分组 PSD）与 `--preset psd2live`（扁平规范英文层名 + `--all-visible` + 隐藏层警告），自动读回校验 |
| `export_psd2live.py` | 一键打包 PSD2Live 规范 PSD，通过受信任的外部 CLI 编译 `.moc3` 与 `.model3.json`，缺少编译器或编译失败时输出 PSD 和操作说明 |
| `audit_rig.py` | 11 项 0..100 自动打分审计器，生成/更新 `manifest.json`（同时写入 `cubismAudit`、`audit`、`stabilityDiagnostics` 6 大防呆体检与 `fidelityDiagnostics` 前景印痕相关性/无遮挡区笔触保真诊断），支持 `--strict --strict-stability --strict-fidelity --json` |
| `qa_render_studio.mjs` | 零 npm 依赖无头 Edge/Chrome CDP 动态验收：输出 3×3 极限转头九宫格、全快捷表情网格、6 姿态互动压测板 `qa_stress_grid.png`、3D 亚克力拆层图、轮廓裁剪网格图、双底独显拼图 `qa_solo_inspection.png` 与 `qa_report.json`（含逐姿态可见层形变几何快照 `poseMetrics`）；支持 `--compare-report <before.json>` 与 `--fail-on-regression` 做改动前后网格翻转/回归用例/层偏移定量 Diff |

---

## 角色工作目录规范（`<charDir>`）

建议建在当前工程工作区 `<directory>/work/live2d/<characterId>/`（`characterId` 使用小写 kebab-case，如 `sakura-mage-01`）：

```text
<charDir>/
├── generated/
│   ├── base_neutral.png            # 唯一像素锁定母版（尺寸 = rig.json.canvas）
│   ├── underlayer_*.png            # 被遮挡底层（脸底、眼白、躯干核心等）
│   ├── variant_*.png / viseme_*.png# 表情与 AEIOU 口型变体
│   ├── view_*.png                  # 可选：多视角转头/转身图（AI 或 3D 视口渲染）
│   ├── regions.json                # 变体允许改动区域，供 align_check.py 使用
│   └── align_report.json           # align_check.py 输出报告
├── cut_plan.json                   # slice_layers.py 切层计划
├── layers/                         # 紧裁 + 4px bleed 的直通 RGBA 图层 PNG
├── multiview/                      # 可选：head_morph.json + head_*.png + landmarks.json
├── lighting/                       # 可选：normal_map.png / specular_mask.png / depth_*.png / lighting.json
├── rig.json                        # Kinetic2D Rig Contract v1.0 骨骼与参数配置
├── manifest.json                   # audit_rig.py 自动生成，禁止手写
└── export/<characterId>-cubism.psd # Live2D Cubism 分组 PSD
```

---

## 端到端协作流程（配合 `mgem-session.mjs` 与 `node-graph-cli.mjs`）

### Step 0 · 启动会话锁 & 环境自检

1. 启动 MorphoGem 局部节点锁会话并获取最新的 `path`（`project.mgem`）与 `directory`：
   ```bash
   node "<MorphoGemRoot>/scripts/mgem-session.mjs" begin <origin> <requestId>
   ```
   确认返回 `"saved": true`。
2. 导出上游参考图与画布中的 `live2d_layers` / `live2d_rig` 节点参数（`live2dNodes` 列表）：
   ```bash
   node "<MorphoGemRoot>/scripts/node-graph-cli.mjs" export-inputs "<path>" "<directory>/work/graph_inputs"
   ```
3. 静默检查 Python 依赖：
   ```bash
   python "<MorphoGemRoot>/scripts/live2d/doctor.py" --json
   ```
   若缺少 `scipy` 或 `psd-tools`，提示执行 `python -m pip install scipy psd-tools`（缺少 `scipy` 时 `build_morph.py` 会自动降级为 OpenCV DIS 光流）。

> **安全锁铁律**：任何阶段遇到阻塞、报错或需要暂停向用户确认，退出前**必须**立即执行：
> `node "<MorphoGemRoot>/scripts/mgem-session.mjs" fail <origin> <requestId> "<原因>"` 释放画布节点锁！

### Step 1 · 形态识别与切层蓝图

1. 用读图工具查看 `export-inputs` 导出的主立绘 `sourcePath`（及可选 `stylePath`），按 `references/morphology-archetypes.md` 确定 `morphology`（或继承节点参数 `live2dNodes[0].morphology`）。
2. 向用户确认白话蓝图（部件分组、默认表情/口型、是否开启多视角转头 `enableMultiView` 与动态打光 `enableLighting`）。复杂服装、带帽或左右不对称角色，建议先生成正/侧/背三视图对照人设验收（确认袖数、帽饰与背面结构无矛盾），再进入像素锁定拆件。
3. 汇报进度：`node "<MorphoGemRoot>/scripts/mgem-session.mjs" progress <origin> <requestId> "正在生成像素锁定母版与表情变体..."`

### Step 2 · 消耗分档次规划、首选 Gemini 网页版生图与画布锁门禁

先阅读 `references/pixel-locked-art.md` 与 `references/layer-protocol.md`，**动手前先按需求选好消耗档次**，严禁盲目全套刷付费 API 或本地重跑慢速大模型：

| 档次 | 适用场景 | 生图量 | 核心管线组合 |
|---|---|---|---|
| **0 档 · 已有分层 PSD（0 消耗）** | 手头已有画师分层 `.psd` | **0 张** | 直接运行 `import_psd_layers.py --psd <file> --character-dir <dir> --base-image` 跳过 AI 拆层，接 `build_lighting.py --bake-surface` 与审计/导出 |
| **1 档 · 轻度原型（低消耗）** | 快速验证动效、VTS 导入或单人轻量皮套 | **6–10 张** | 正面母图 + 裸头/后发/无头躯干/闭眼/张嘴核心补件；打光全走 `build_lighting.py --bake-surface`（0 生图成本） |
| **2 档 · 标准精修（推荐默认）** | 直播/日常成品皮套（画质与成本最均衡） | **12–18 张** | 17→36 对称拆件 + `eyelid_skin` + 干净眼白 + 独立高光 + 表情差分；打光优先 `--bake-surface`（或仅在主推角色上额外出法线/深度） |
| **3 档 · 旗舰四向光流（高精定制）** | 重点展示/主推 2K~4K 旗舰皮套 | **20–26 张** | 2 档基础上追加四向裸头（`left`/`right`/`up`/`down`）走 32 锚点 TPS 光流转头 + AI 法线/深度图 + `--bake-hair-flow` |

1. **首选生图通道：Gemini 网页版（`gemini.google.com`，强烈推荐）**：
   - **零 API 费、不消耗编码代理额度**：直接在浏览器打开 Gemini 网页版上传 `base_neutral.png` 母图，按 `references/pixel-locked-art.md` 分轮生成底层补绘与表情变体，原图无损保存进 `generated/` 后立即交回本机 Python 管线切层校验。
   - **白发/白帽/白衣单件技巧**：在 Gemini 网页版要求使用纯蓝幕 `#0000FF`（或绿幕 `#00FF00`）纯平背景出单件，切层时在 `cut_plan.json` 写 `"bgMode": "chroma", "bgColor": "#0000FF"` 自动去背 + 溢色抑制，无需额外返工重画。
   - **其他可选备选通道**：仅当需要批量脚本化无人值守时再选 Google AI Studio API；已有本地绘图软件/ComfyUI 也可手工放入 `generated/`。**不建议**为拆层去下载动辄 13+ GB、1280px 需 50 分钟的本地 See-through 推理权重。
2. **已有分层 PSD 快捷入口（0 档跳过拆层）**：
   ```bash
   python "<MorphoGemRoot>/scripts/live2d/import_psd_layers.py" \
     --psd "<artist_layered.psd>" --character-dir "<charDir>" --base-image
   ```
   完成后直接进入 Step 3 第 3~5 步（程序化打光烘焙、打包与 100 分审计）。
3. **三模式与画布锁**：支持「纯白 `#FFFFFF` 底件」「纯色色度键控（`bgMode: "chroma"` 蓝/绿/品红幕）」与「原生 RGBA 真透明直通」无缝混用；严禁接受 AI 画出的**伪灰白棋盘格**（`slice_layers.py` 自动运行 `detect_fake_checkerboard` 并在 `warnings` 报警）。全部底件必须与 `canvasWidth × canvasHeight` 1:1 像素锁死、四边留白 `>= 6%`。
4. **17 底件→36 层高效率备料**：双臂/双耳/双侧发/双马尾/双眼/双眉等对称部位只需出 1 张对称底件，同时准备 `eyelid_skin` 眼皮遮挡帘与干净眼白底件。
5. 编写 `generated/regions.json` 并运行漂移门禁：
   ```bash
   python "<MorphoGemRoot>/scripts/live2d/align_check.py" \
     --base "<charDir>/generated/base_neutral.png" \
     "<charDir>/generated/variant_"*.png "<charDir>/generated/underlayer_"*.png \
     --regions "<charDir>/generated/regions.json" \
     --contact-sheet "<charDir>/generated/_contact_sheet.png" \
     --out "<charDir>/generated/align_report.json"
   ```
   任何 `MAE >= 3.0` 或 `|shift| >= 1.0px` 的变体必须重绘或按 `suggestedIntegerShift` 修正后复验通过。

### Step 3 · 确定性切层（17→36 / 眼白净化 / ECC 差分）、绑骨、PSD / PSD2Live 与 100 分审计

先阅读 `references/rig-contract.md` 与 `references/layer-protocol.md`，基于 `templates/rig.skeleton.<humanoid|mascot>.json` 起草 `rig.json`：

1. 编写 `cut_plan.json`（支持 `"splitSide": "right"|"left"` + `"splitCenterX"` 左右连通域自动拆件、`"purifySclera": true` 眼白净化、`"diffFrom"` + `"diffRoi"` 锁外部 ECC 表情差分提取、`"punchCavities": true` 去空腔并可配 `"cavityRois": [[x0, y0, x1, y1], ...]` 局部 ROI 与 `"cavityMaxArea": 400` 面积上限保护纯白饰件、`"restoreFromOrig": {"source": "base", "occluders": ["layer:hair_front", ...]}` EDT 可见区锁回母图原画、`"underlap": {"into": ["layer:face_base"], "px": 48, "feather": 12}` 各向同性 EDT 遮挡内延、`"jointSeam": {"role": "under", "into": ["layer:arm_l_upper"], "px": 18, "ballJoint": {"center": [cx, cy], "radius": r}}` 底层实心内延 + 上层 `"jointSeam": {"role": "over", "against": ["layer:arm_l_lower"], "feather": 8, "ballJoint": {...}}` 单边渐变羽化），执行切层并回填 `bbox`（`--only leg_l --update-rig` 只更新本次实际写入的图层，外部手改的未切层 `bbox` 不会被旧 `_slices.json` 覆写）：
   ```bash
   python "<MorphoGemRoot>/scripts/live2d/slice_layers.py" \
     --character-dir "<charDir>" --plan "<charDir>/cut_plan.json" --update-rig --preview
   ```
   检查输出 JSON 的 `warnings`（确保无假棋盘格报警），并打开 `export/_slice_preview.png` 核验深色背景下无白边光晕、无封闭空腔、眼白无残彩边、表情差分无刘海重影。
2. （可选，开启多视角时）构建 `multiview/head_morph.json`（兼容 AI 多视角图与 MorphoGem 3D 视口渲染图）：
   ```bash
   python "<MorphoGemRoot>/scripts/live2d/build_morph.py" \
     --character-dir "<charDir>" --bbox X,Y,W,H \
     --views front=generated/base_neutral.png,left=generated/view_left.png,right=generated/view_right.png \
     --landmarks "<charDir>/multiview/landmarks.json" \
     --baked face_base \
     --overlay nose,eye_l_white,eye_l_iris,eye_r_white,eye_r_iris,mouth_closed \
     --tps-only --update-rig
   ```
   > 若使用 MorphoGem 3D 视口渲染的透明多视角图，可直接传 `--bbox auto --front ... --left ... --right ...`；仅当多视角渲染图本身已包含前发时，才把 `hair_front` 一并加入 `--baked`。
   > 严禁把 `hair_front` / `ahoge` 等头发类图层放入 `--overlay`（`build_morph.py` 会告警）：光头多视角流程中头发不放 `--baked` 也不放 `--overlay`，直接走引擎原生 3D 球面发冠变形 + 弹簧物理，`--overlay` 仅放独立 `nose` 与五官贴片。
   > 存在 TPS 网格折叠风险（`minJacobianDet <= 0`）时优先加 `--tps-only` 跳过 DIS 残差叠加，并检查 stdout JSON 的 `diagonals` 字段。含双耳裸头推荐 32 锚点（锁定双侧外耳廓 4 点 + 耳颊交界线 4 点 + 耳垂底角，并实测 `up/down` 双耳垂直偏移）、`--grid 40x44`～`52x56` 与 `--tps-smoothing 0.25~0.75`，同时打开 `export/_head_morph_verify.png` 底部「左/右/上/下 50% 融合双耳 3× 放大条」确认半转头/半点头无双耳双颊重影。
3. （可选，开启打光/景深时）归一化法线与深度图，或**零 AI 贴图一键程序化烘焙**：
   ```bash
   # 路线 A：已有 AI 生成的法线/深度底图（可追加 --bake-hair-flow 同步生成发丝流向图）
   python "<MorphoGemRoot>/scripts/live2d/build_lighting.py" \
     --character-dir "<charDir>" --normal generated/normal_raw.png \
     --depth generated/depth_raw.png --focus-box X,Y,W,H --bake-hair-flow --update-rig

   # 路线 B：无 AI 法线/深度图时，零生图成本基于各层 EDT 高度场 + 色度梯度自动烘焙法线/发丝流向/高光/深度图
   python "<MorphoGemRoot>/scripts/live2d/build_lighting.py" \
     --character-dir "<charDir>" --bake-surface --update-rig
   ```
   > `lighting/hair_flow.png` 由结构张量计算发丝切向并驱动 WebGL2 头发双层各向异性高光；若同时拆出独立高光层 `eye_l_highlight` / `eye_r_highlight`，WebGL2 基础渲染 Pass 会自动启用球面眼球视差与目光滞后（无需开启 2.5D 打光即可生效）。
4. 打包标准 Cubism 分组 PSD（必填，供 11 项审计校验）与可选 PSD2Live 一键编译 `.moc3`（进 VTube Studio）：
   ```bash
   python "<MorphoGemRoot>/scripts/live2d/pack_cubism_psd.py" --character-dir "<charDir>"
   # 可选：直出 VTube Studio (.moc3 / .model3.json / .physics3.json) 或 PSD2Live 规范扁平 PSD
   python "<MorphoGemRoot>/scripts/live2d/export_psd2live.py" \
     --character-dir "<charDir>" --out-dir "<charDir>/export/vts_bundle"
   ```
   - 工作台按平台选择默认官方归档。Windows 使用不含 FFmpeg 的 portable ZIP（约 115 MB），Linux 使用对应架构的完整 tar.gz（约 121 MB），macOS 使用 headless tar.gz。PSD2Live 是用户按需安装的独立外部工具，GPL-3.0 源码和二进制均不入仓、不随安装包分发。
   - 在安装或升级修复弹窗中，可从 GitHub Releases 在线下载，或选择「📂 导入本地官方压缩包」。保留官方原文件名，支持 `.zip`、`.tar.gz`、`.tgz`，上限 512 MiB。两种方式都必须联网获取官方 `SHA256SUMS.txt`。本地导入按文件名中的版本查询，无法识别版本时查询 latest。网络不可达、缺少对应条目、摘要不一致均中止。校验通过后才安全解压、检查插件、替换受管安装并自动编译。
   - 为避免 VTS 半眯时睫毛与眼皮挤成折皱，每眼拆成上主睫毛 `eye_*_lash`、独立下睫毛 `eye_*_lower_lash`、独立双眼皮折线 `eye_*_crease` 三层，`*` 取 `r` 或 `l`。右眼对应 `eyelash_r`、`eyelash lower_r`、`eyelash lid_r`。眼睑阴影可独立为 `eye_*_lid_shadow`。
   - 仅当最终映射名为 `mouth open`、`mouth close`、`tongue`、`tooth-t`、`tooth-b`、`eye close_r` 或 `eye close_l` 时，才把不超过 0.01 的默认不透明度提升至绑定峰值（无有效峰值时为 255）。隐藏腮红与特效保留原不透明度。显式指定 `psd2liveName` 的层不会被辅助层过滤。只有确认要展开隐藏层时才使用 `--all-visible`。
   - 首选 `export --target vtube-studio`，预期生成 `.moc3`、`.model3.json` 和 `.vtube.json`。未生成有效 `.moc3` 且退出码为 2 或出现命令用法提示时，自动回退到旧 CLI，可能需要手动配置面捕。已有 `.vtube.json` 的受支持通道强制开启 `ClampInput` 与 `ClampOutput`，保留反向映射。头部 X/Y/Z 分别限 ±30/20/25，身体各轴 ±10，视线 ±0.85，双眼开合和张嘴 0～1。
   - 默认省略可编辑的 `.cmo3`。需要时在上面的 Python 命令末尾追加 `--include-cmo3`，新版 VTS 编译成功后会额外调用 `export --target cmo3`。若已有模型，则保留旧目录。核对 `vts_export_report.json` 中的 `vtsDir`、`compiledMoc3`、`hasEditableCmo3`、`generatedFiles` 和 `warnings`。
5. 执行 11 项严格审计并启用稳定性与像素保真防呆门禁，直到拿到 **100/100** 且 `stabilityDiagnostics.warningCount == 0`、`fidelityDiagnostics.warningCount == 0`：
   ```bash
   python "<MorphoGemRoot>/scripts/live2d/audit_rig.py" --character-dir "<charDir>" --strict --strict-stability --strict-fidelity --json
   ```
   `--strict-stability` 在 6 类防呆告警（隐式弧度 `rotation`、头发进 `head_morph.overlayLayers`、光流网格雅可比倒置、躯干下手臂子骨骼未同步透视、呼吸吹气球 `breatheExpandOvershoot`（`breatheExpand` 的 `|outputRange| > 0.25`，引擎内部会乘 1.4，推荐 `[0, 0.02] ~ [0, 0.06]`，模板默认 `[0, 0.04]`）、闭眼漏条 `closedEyeLeak`（存在 `eye_l/r_closed` 时同侧 `eye_*_white` / `eye_*_iris` / `eye_*_highlight` 在 `ParamEyeL/ROpen = 0` 处无 `opacity: [0, 0.14] -> [0, 1]` 淡出仍 `>= 0.5` 不透明））任一命中时返回非零退出码；`--strict-fidelity` 在遮挡底层前景印痕相关性 `> 0.72`、无遮挡可见区笔触糊化（`lapRmsRatio < 0.72 && MAE > 1.5`）/ 暗像素膨胀（`> 1.35x` 且净增 `>= 2%`）、下巴内侧黑边（`jawInnerDarkDelta > 35`）、下巴轮廓抖动（`jawJitterPct > 10%`）或后发盖脸覆盖率不足（`backHairFaceCovPct < 75%`）任一命中时返回非零退出码。若任一项未通过，按返回 JSON 中该项的 `detail` 与 `references/live2d-16-terms.md` 修复并重新打包/审计。

### Step 4 · 写回 `.mgem` 并执行 CDP 9 宫格动态验收（必过关）

1. 编写 `<directory>/work/register-live2d.json`：
   ```json
   {
     "input": "../project.mgem",
     "layersNodeId": "<live2d_layers nodeId>",
     "rigNodeId": "<live2d_rig nodeId>",
     "characterDir": "./live2d/<characterId>"
   }
   ```
2. 注册 2.5D/Live2D 全部资产（`layers/`、`rig.json`、`multiview/`、`lighting/`、`manifest.json`）回 `.mgem`：
   ```bash
   node "<MorphoGemRoot>/scripts/node-graph-cli.mjs" register-live2d "<directory>/work/register-live2d.json" "<path>"
   ```
3. **执行零依赖无头 Edge/Chrome CDP 动态验收门禁**（必过关）：
   ```bash
   node "<MorphoGemRoot>/scripts/live2d/qa_render_studio.mjs" \
     --project "<path>" --out "<charDir>/export/qa"
   # 若为迭代修图/调参，传入上一轮 qa_report.json 做前后定量 Diff（防修 A 坏 B）：
   node "<MorphoGemRoot>/scripts/live2d/qa_render_studio.mjs" \
     --project "<path>" --out "<charDir>/export/qa_after" \
     --compare-report "<charDir>/export/qa/qa_report.json" --fail-on-regression
   ```
   核验返回退出码 `0`、`qa_report.json` 中 `runtimeExceptions` 与 `consoleErrors` 均为 `[]`（开启 `--compare-report` 时确认 `comparison.hasRegression === false` 且 `topLayerShifts` 无意外飘移），并读图复核 `qa_turn_9grid.png`（3×3 极限转头）、`qa_expressions_grid.png`（全快捷表情）、`qa_stress_grid.png`（6 姿态互动压测板：对角转头近景 / 极限眼动 / 转身抬臂双袖入镜）、`qa_exploded_cel.png`（3D 亚克力拆层）、`qa_live_mesh.png`（轮廓裁剪网格）与 `qa_solo_inspection.png`（`#9EABAD` 亮灰 / `#1E2228` 深暗双底 2×/3× 核心层独显拼图，一眼定位杂点/黑边/白边毛刺）无穿帮/撕裂/重影。
4. **零历史盲审协议（Zero-History Blind Visual Review · 交付前必检）**：
   - 在向用户交付新皮套或重大打光/转头改动前，必须新开一个**零历史、零上下文的全新只读子代理**（不传入对话历史、diff、修改记录、数值分数或“重点看哪里”的暗示，彻底消除自我夸奖与确认偏差）。
   - 仅提供 **2 张无文字标注的干净对比图**（去除 UI 边框、文字标题与前后标签）：
     1. `1:1` 原立绘 vs 中性自然光渲染半身并排对比图（核验肤色、画风、笔触与结构保真）；
     2. `>= 3x` 眼部与嘴部放大特写图（半身图易漏检瞳孔/高光粘连、睫毛白边与嘴角破洞）。
   - **硬性评审准则**：肤色偏移与笔触糊化绝不允许以“环境打光”为由豁免；同时禁止无中生有硬挑毛病——画面自然忠实原画即直接判通过。
   - **固定输出格式与防打地鼠上限**：要求盲审代理仅输出 `IMPRESSION`（1 句总评）、`DEFECTS`（0–3 条肉眼立即可见硬伤，或 `none`）与 `VERDICT: SHIP | MINOR | REJECT`。自动返工复审上限 **1–2 轮**，超限即停手向用户汇报，严禁死磕 1–3 px 细微差异。
5. 验收通过后立即完成会话并释放节点锁：
   ```bash
   node "<MorphoGemRoot>/scripts/mgem-session.mjs" complete <origin> <requestId>
   ```

---

## 视觉 QA 快速排错清单（完整 16 条见 `references/live2d-16-terms.md`）

- **深色背景白边**：纯白底确认 `slice_layers.py` 开启 `"decontaminate": true`；原生 RGBA 确认透明扩边且未被假棋盘格污染。
- **假棋盘格背景**：出现 `detect_fake_checkerboard` 警告时必须重绘为真透明 PNG 或纯 `#FFFFFF` 白底。
- **四肢/发丝间死白块 vs 纯白饰件误抠**：在 `cut_plan.json` 对对应层开启 `"punchCavities": true`，白色部位加 `"cavityKeep"`；粉白条纹袜/白袖口/白毛球等大面积纯白饰件务必用 `"cavityRois": [[x0, y0, x1, y1], ...]` 把候选空腔限制在局部 ROI 内，并用 `"cavityMaxArea": <正整数>` 跳过大面积白色色块（ROI 外像素保持 100% 不透明）。
- **眼白残留彩边 / 眨眼穿帮**：眼白层加 `"purifySclera": true`，虹膜上方睫毛下方增设 `eyelid_skin_r/l` 眼皮遮挡帘。
- **差分表情重影/带出刘海**：表情层改用 `"diffFrom": "base"` + `"diffRoi": [x0, y0, x1, y1]` 走外部锁 ECC 提取。
- **默认姿态出现接缝**：底层（`face_base`、`torso`）需由 `underlayer_*` 向内多补 15~30px，确保 `seamless_composite` 通过。
- **眼球越出眼白**：确认虹膜层声明 `"clipTo": "eye_l_white"` / `"eye_r_white"` 且眼白层 `zIndex` 更小。
- **循环待机跳帧 / 物理发散**：`loop: true` 首尾关键帧严格一致；`damping ≈ (0.5~0.7) * 2 * sqrt(stiffness)`，禁止物理反馈环。

---

## Production Quality & Anti-Footgun Rules（实战硬规范）

> 以下 8 条来自真实 4K 角色全链路踩坑沉淀，配合 `audit_rig.py --strict-stability` 与 `qa_stress_grid.png` 自动拦截。

1. **消除对角双鼻**：独立 `nose` 图层放进 `--overlay`（随头部光流平移），同时在 5 视角裸头底图（`front` / `left` / `right` / `up` / `down`）上把原画鼻子擦净并补肤，否则极限对角转头会出现重影双鼻。
2. **头发严禁进 `--overlay`**：`hair_front` / `hair_back` / `ahoge` / `bangs` 等头发类图层严禁放进 `overlayLayers`（`build_morph.py` 与 `audit_rig.py` 均会告警）。采用光头多视角底图时，头发层同时留空于 `--baked` 与 `--overlay` 之外，由引擎原生 3D 球面发冠（`isFrontHair`）+ 弹簧物理独立驱动；仅当多视角底图本身已烘焙头发时才放进 `--baked`。若有锁骨垂发，禁止横切中段，应保留完整发束避免断层。
3. **虹膜与睫毛分离提取**：虹膜用独立圆形/椭圆掩码提取（不沾眼白）；睫毛/眉毛/闭眼线用 `k2d_imaging.extract_dark_stroke_alpha(rgb, skin_ref, roi, dark_only=True)` 定向提取——`lum_diff <= min_lum_diff` 的纯白眼白像素被数学置 `0.0`，杜绝眼白内圈白边与眼角粘连。
4. **手臂/袖子、脖子/领口与帽子/头饰透视同步**：挂在 `torso` 下的 `neck`（脖子/领口）及手臂/袖子/外套等非头部附着子骨骼，以及挂在 `head` 下的独立 `hat`/头饰/兽耳子骨骼，都必须设置 `"inheritPerspective": true`（且 `neck` 图层 `depth` 与 `torso` 一致设为 `0.0`，`ParamBreath` 的 `ty` 由 `torso` 统一驱动并对齐，不再给 `neck` 叠加偏移；否则 `ParamBodyAngleX = ±10` 时领口错位、或转头时脸做 3D Yaw 压缩而帽子只平移悬空，`audit_rig.py --strict-stability` 会以 `childPerspectiveSync` 拦截）。引擎对 `hat|cap|beret|hood|headwear|crown|tiara|headband` 类图层自动启用下沿贴合颅骨球面渐变（`v->1` 处 `0.52x` 深度防悬空）。袖子枢轴放在领口转折点，肘部/关节内羽化用 `slice_layers.py` 的 `postFeather` 在外轮廓去白与深描线净边之后单独施加，彻底杜绝关节暗粉横带；白发/白帽/白衣单件可在 `cut_plan.json` 切 `"bgMode": "chroma", "bgColor": "#0000FF"`（蓝/绿/品红幕 + 自动 `despill`）避开纯白撞色。
5. **小角度旋转显式声明单位**：所有小角度 `rotation` 绑定（`|outputRange| <= 1.6`）一律写 `unit: "deg"`，绕开引擎 `magnitude <= 1.6 ? v : v * DEG` 的弧度/角度隐式阈值陷阱（例如 `outputRange: [0, 1.2]` 不写 `unit` 会被当成 1.2 弧度）。
6. **原生 4K 未遮挡区直拼 + 头光流收敛**：未遮挡区优先直拼原生 RGBA（避免二次重采样糊边）；多视角锚点避开耳朵/下颌轮廓等高噪声区；`landmarks` + SciPy 可用时优先 `--tps-only` 跳过 DIS 残差撕裂；最终必须核验 `qa_stress_grid.png`（6 姿态互动压测板）与 `qa_report.json` 的 `meshInversions` 无异常。
7. **遮挡底层隔离补画 + 可见区 EDT 锁回原画（防鬼影/防脏脸/防透缝）**：
   - 生成 `hair_back` / 无头躯干等遮挡底层若 `audit_rig.py --strict-fidelity` 报 `foregroundImprint`（相关性 `> 0.72`），必须**切断原立绘参考**，仅传挖空引导图 + 文本结构说明隔离补绘。
   - `face_base` / `neck` / `torso` 等大面积外露层在 `cut_plan.json` 中开启 `restoreFromOrig`（`occluders` 仅列静息可见上层，严禁放入 `eye_*_closed`、`mouth_open` 等非静息层）将可见区像素 100% 锁回母图原画，并按需叠加 `underlap`（如颈顶内延 40–56 px 至 `face_base` 下、衣缝内延 8 px）消除转头/呼吸细缝。
8. **关节接缝防暗纹 + 呼吸/闭眼默认值防呆**：
   - 上下臂/衣袖/腿部等水平或斜向切口若两侧同时软羽化，交界中线合成 alpha 仅约 `0.75`（深色舞台下透出笔直横向暗带）。必须用 `jointSeam`：底层写 `{"role": "under", "into": ["layer:<上层>"], "px": 18, "ballJoint": {"center": [cx, cy], "radius": r}}` 实心内延（重叠区 alpha 恒为 `1.0`，仅最末端极小收口，可选球关节圆弧避免旋转露尖角）；上层写 `{"role": "over", "against": ["layer:<底层>"], "feather": 8, "ballJoint": {...}}` 仅对切口单边做平滑渐变羽化（远离切口保持 `1.0`，外部轮廓绝不膨胀），合成 `a_over + a_under*(1-a_over)` 在重叠带内 `>= 254/255`。
   - `breatheExpand` 严禁写 `outputRange: [0, 1]`（引擎内部再乘 1.4 会像吹气球），模板 `torso` 默认 `[0, 0.04]`，`audit_rig.py --strict-stability` 对 `|outputRange| > 0.25` 报 `breatheExpandOvershoot`。
   - 存在专用 `eye_l_closed` / `eye_r_closed` 闭眼层时，同侧 `eye_*_white`、`eye_*_iris`、`eye_*_highlight` 必须自带 `{"param": "ParamEyeL/ROpen", "property": "opacity", "inputRange": [0, 0.14], "outputRange": [0, 1]}`，否则 `ParamEye=0` 时睫毛上方会漏出细条眼白/虹膜；`--strict-stability` 对不透明度 `>= 0.5` 的同侧静息可见层报 `closedEyeLeak`。

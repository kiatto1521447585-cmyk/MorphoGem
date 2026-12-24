# 2.5D / Live2D 分层工业协议：消耗分档次与 Gemini 网页版生图、现成 PSD 直导、17→36 自动拆层、PSD2Live 与 CDP 动态验收

本协议融合 MorphoGem 确定性 Python 管线与实战生产规范，覆盖从 **消耗分档次与首选 Gemini 网页版生图**、**已有画师 PSD 直接解包导入**、**纯白/色度键控/原生 RGBA 三模式防呆**、**17 张底件自动拆 36 层**、**眼白净化与锁外部 ECC 差分**，到 **PSD2Live 一键编译 `.moc3` 进 VTube Studio** 及 **无头 Edge/Chrome CDP 9 宫格 + 前后定量对比验收** 的完整落地规范。

---

## 1. 消耗分档次策略与生图接入路线（首选 Gemini 网页版）

MorphoGem 只消费 `<charDir>/generated/` 下的无损同分辨率 PNG（或由 `import_psd_layers.py` 直接解包的画师 `.psd`），把「高成本生图」与「确定性本机拆层/绑骨/渲染」彻底解耦。开始前先选定与目标匹配的消耗档次：

### 1.1 四档消耗规划（按需选择，拒绝盲刷配额）

| 档次 | 适合目标 | 生图张数 | 核心交付范围 | 省耗关键点 |
|---|---|---|---|---|
| **0 档 · 已有分层 PSD** | 画师/外包已交付分层 `.psd` | **0 张** | 直接运行 `import_psd_layers.py --psd <file> --character-dir <dir> --base-image`，秒出紧裁直通 RGBA 与可跑 `rig.json` | 零生图、零 AI 拆层误差；保留原画笔触、裁剪蒙版与混合模式 |
| **1 档 · 轻度原型** | 试跑角色动效、快速导 `.moc3` 进 VTS 测试面捕 | **6–10 张** | 母版 + 裸头/后发/无头躯干/闭眼/张嘴等最少必备补件 | 打光直接用 `build_lighting.py --bake-surface`（0 生图成本），不上四向多视角 |
| **2 档 · 标准精修（默认推荐）** | 直播/视频正式可用皮套（性价比最高） | **12–18 张** | 17→36 对称底件 + `eyelid_skin` 眼皮帘 + 干净眼白 + 独立高光 + 完整表情差分 | 优先 `--bake-surface` 自动烘焙体积法线与发丝流向；白发/白帽用蓝幕 `bgMode: "chroma"` 一次过 |
| **3 档 · 旗舰四向光流** | 主推展示 / 2K~4K 电影感旗舰皮套 | **20–26 张** | 2 档全部内容 + 四向裸头（`left`/`right`/`up`/`down`）32 锚点 TPS 光流 + AI 法线/深度图 + `--bake-hair-flow` | 仅主推角色开四向光流；先做完正/侧/背三视图验收再进拆件减少返工 |

### 1.2 生图通道对比（推荐优先级从高到低）

| 优先级与通道 | 费用/额度消耗 | 核心做法 | 优点与注意 |
|---|---|---|---|
| **① Gemini 网页版（`gemini.google.com`，强烈推荐首选）** | **0 API 费**（不烧编码 Agent / 付费生图 API 额度） | 在网页端上传 `base_neutral.png` 母图，按 `pixel-locked-art.md` 分轮生成局部补件/变体，原图下载进 `generated/` 后交给本机脚本切层 | 性价比与出图质量最优；支持多轮上下文锁定角色画风与五官；保存后确认仍为无损 PNG 且分辨率一致 |
| **② 手工绘图 / 已有分层 PSD（0 档入口）** | **0 API 费** | 已有分层 `.psd` 直接走 `import_psd_layers.py`；或在 PS / CSP / 本地工具手修后放入 `generated/` | 100% 美术可控、零重绘跑偏 |
| **③ Google Flow / 浏览器半自动** | **0 API 费** | 借助网页免费工作流或浏览器保留登录态批量出图，遇到人机校验由用户手动完成 | 适合多套表情批量探索；下载后务必核验无压缩变 JPEG |
| **④ Google AI Studio API（付费按量）** | 按张计费 | 脚本直调 API 批处理吐图进 `generated/` | 仅在确需无人值守批处理时使用，避免试错期盲烧费用 |

> **避坑提示**：不建议为了拆层在个人电脑强行部署 13+ GB 级的本地 See-through 推理模型（典型 640px 耗时 10–12 分钟、1280px 长达 ~52 分钟且显存占用极高）；用 **Gemini 网页版分件 + MorphoGem 确定性 Python 切层/净边/锁原画** 速度更快、分辨率直上 2K/4K 且零重型权重依赖。

---

## 2. 纯白底四件套 + 原生 RGBA 透明双模式与画布锁

`slice_layers.py` 与 `k2d_imaging.py` 原生支持两种输入模式无缝共存，且强制执行**画布锁（Canvas Lock）**：

### 模式 A：纯白底四件套（推荐 AI 局部编辑）
1. **标准母版**：`base_neutral.png`（纯白 `#FFFFFF`、无阴影、四边留白 `>= 6%`）。
2. **被遮挡底层**：`underlayer_face_clean.png`、`underlayer_body_core.png`、`underlayer_hair_back.png`、`underlayer_sclera.png` 等（补全边向外溢画 `15~30px`）。
3. **表情与口型变体**：`variant_eyes_closed.png`、`variant_eyes_smile.png`、`viseme_a/i/u/e/o.png`。
4. **独立部件底件**：双臂、双侧发、双马尾、双耳等对称部件（每对只需画 1 张对称底件）。
- 抠图由 `extract_fg_alpha`（0px 四边连通泛洪，天然保护眼白/牙齿/白衣）+ `decontaminate_white`（反混合去白晕 + 距离变换透明扩边）+ `punch_cavities`（封闭死白空腔打孔）确定性完成。

### 模式 B：原生 RGBA 透明直通 + 假棋盘格硬拦截
- 若源 PNG 已带真实透明通道（边界透明像素占比 `>= 10%`），`slice_layers.py` 自动走 **RGBA 直通路径**：保留原图 Alpha 柔边、默认跳过白底反混合（避免误啃彩边）、自动运行 `bleed_transparent_rgb` 补齐透明区 RGB 扩边。
- **假棋盘格硬拦截（`detect_fake_checkerboard`）**：许多生图模型被要求「transparent background」时会在 RGB 画面上画一层伪灰白棋盘格而无真实 Alpha。`slice_layers.py` 加载每个源图时默认自动检测边缘是否存在「无真透明通道 + 高比例低饱和灰白双向交替跳变」，命中即写入输出 JSON 的 `warnings` 并拒绝将其误判为真透明图（仅在极特殊纹理图才允许在 `cut_plan.json` 设 `"checkFakeCheckerboard": false`）。

### 画布锁铁律
- 所有 `sources` 必须与 `rig.json.canvas` **像素尺寸 1:1 完全一致**（尺寸不符 `slice_layers.py` 直接报错退出）。
- 表情/底层变体必须先过 `align_check.py`（锚区 `MAE < 3.0`、FFT 相位漂移 `< 1.0px`）；对极微小局部漂移，再由下文 `extract_diff_patch` 外部锁 ECC 二次消除。

---

## 3. 17 张底件 → 36 层自动拆层工艺与三大抗穿帮利器

### 3.1 对称底件自动左右切分（`splitSide` + `split_left_right`）
遵循 Live2D 国际解剖学左右约定：**角色右侧 `_R` = 画面左侧（`x < centerX`），角色左侧 `_L` = 画面右侧（`x >= centerX`）**。

只需准备 **17 张核心底件**，对双臂、双耳、双侧发、双马尾、双眼白、双虹膜、双睫毛、双闭眼、双笑眼、双上眼皮帘、双眉等对称底件，在 `cut_plan.json` 复用同一个 `source`，分别写 `"splitSide": "right"` 与 `"splitSide": "left"`（可选 `"splitCenterX"` 指定面部中轴）：

```json
{
  "id": "hair_side_r",
  "source": "hair_side_pair",
  "splitSide": "right",
  "splitCenterX": 768
},
{
  "id": "hair_side_l",
  "source": "hair_side_pair",
  "splitSide": "left",
  "splitCenterX": 768
}
```

- `split_left_right` 基于 **8 邻域连通域**：完全在单侧的部件整块归入对应侧（0 串色）；跨中线连通的部件沿 `center_x` 做 **2px 抗锯齿平滑羽化切开**，且两边自动做 `bleed_transparent_rgb` 防止切缝渗色。
- **17 底件 → 36 层典型映射**：
  - 中心独件（6 张 → 6 层）：`hair_back`、`torso`、`neck`、`face_base`、`hair_front`、`ahoge`
  - 嘴部与脸颊（4 张 → 5 层）：`mouth_closed`、`mouth_a`、`mouth_o`、`mouth_smile`、`blush`
  - 对称部件（7 张对称底件 × 2 = 14 层，或含闭眼/笑眼/眼皮帘/双腿扩展至 12 对 = 24+ 层）：`arm_r/l`、`ear_r/l`、`hair_side_r/l`、`brow_r/l`、`eye_r/l_white`、`eye_r/l_iris`、`eye_r/l_lash`、`eyelid_skin_r/l`、`eye_r/l_closed`、`eye_r/l_smile` 等，合计轻松达到 **36 层全功能 Live2D 拆层**。

### 3.2 `eyelid_skin` 眼皮肤色遮挡帘（告别眨眼锯齿与穿帮）
- 传统新手仅靠对眼白/虹膜做 `squashY` 压扁实现眨眼，在半闭眼区间容易出现网格锯齿或虹膜边缘露出。
- **标准做法**：在 `eye_r/l_iris` 与 `eye_r/l_white` **上方**、`eye_r/l_lash` **下方**插入同肤色矩形/弧形遮挡帘 `eyelid_skin_r` / `eyelid_skin_l`（贴合上眼眶肤色）。
- 眨眼时 `ParamEyeROpen / ParamEyeLOpen` 驱动上睫毛下移、同时驱动 `eyelid_skin` 向下平移覆盖眼球上半部，闭合至 `< 0.15` 时平滑淡入 `eye_r/l_closed`，全程丝滑零穿帮。

### 3.3 `purify_sclera` 眼白净化
- AI 去除虹膜生成的眼白常残留淡青/淡紫彩边或灰色暗影，导致眼球转动时眼白出现“鬼影残圈”。
- 在 `cut_plan.json` 眼白层配置 `"purifySclera": true`：
  - `purify_sclera` 自动识别眼白有效像素内 `chroma > 16` 或 `luma < 192` 的脏像素；
  - 用自然二次元眼白**上冷下暖微渐变**（顶部淡淡上睑冷灰阴影 `#EAEFF6` → 底部柔和暖白 `#FBF9F7`）平滑替换；
  - 自动经过边缘去白晕与透明区 RGB 扩边。

### 3.4 锁外部 ECC 差分提取（`diffFrom` + `diffRoi`）
- 传统像素相减提取闭眼/笑眼/张嘴补丁时，只要 AI 重绘导致整图偏移 `0.5~2px`，就会把周边刘海、脸颊轮廓一起抠出来，叠加到原图时出现重影与硬边。
- 在 `cut_plan.json` 对差分表情层改用：
  ```json
  {
    "id": "eye_r_closed",
    "source": "eyes_closed",
    "diffFrom": "base",
    "diffRoi": [560, 500, 740, 620],
    "diffLow": 14.0,
    "diffHigh": 38.0
  }
  ```
- `extract_diff_patch` 先用 `diffRoi` **外部**（头发/轮廓/背景）像素跑 `cv2.findTransformECC`（`MOTION_TRANSLATION`）做亚像素平移配准，再**严格限制在软椭圆 ROI 内**以 RGB 欧氏距离提取差分 Alpha 并剔除 1~3px 孤立噪点，彻底根治表情差分重影与带发丝问题。

---

## 4. PSD2Live 一键编译 `.moc3` 进 VTube Studio

除标准 Cubism 分组 PSD（`pack_cubism_psd.py --preset standard`）外，MorphoGem 内置对外部开源自动绑骨编译器 **PSD2Live** 的原生支持：

1. **规范层名扁平打包**：
   ```bash
   python scripts/live2d/pack_cubism_psd.py --character-dir "<charDir>" --preset psd2live
   ```
   - 自动按官方 `PSD_LAYER_SPEC` 规范将内部图层名映射为平铺顶层结构：`hair_back -> back hair`、`face_base -> face`、`torso -> topwear`、`skirt -> bottomwear`、`eye_r_white -> eyewhite_r`、`eye_r_iris -> irides_r`、`eye_r_highlight -> irides highlight_r`、`eye_r_lash -> eyelash_r`、`eye_r_lower_lash -> eyelash lower_r`、`eye_r_crease -> eyelash lid_r`、`eye_r_closed -> eye close_r`、`eyelid_skin_r -> eyelash eye-detail_r`、`brow_r -> eyebrow_r`、`mouth_closed -> mouth`、`mouth_open -> mouth open`、`tongue -> tongue`、`hair_front -> front hair`、`hair_side_r -> front hair side_r`、`blush -> facedetail`、`ahoge -> front hair 2`。
   - 仅对原生差分标签（`mouth open`/`mouth close`/`tongue`/`tooth-t`/`tooth-b`/`eye close_r`/`eye close_l`）提升默认不透明度，避免把隐藏腮红/特效误变常驻可见；非必要不传 `--all-visible`。

2. **自动探测、安全编译 `.moc3` 与 `.vtube.json` 面捕硬限幅**：
   ```bash
   python scripts/live2d/export_psd2live.py --character-dir "<charDir>" --out-dir "<outDir>"
   ```
   - 自动按 `--psd2live-bin` → 环境变量 `PSD2LIVE_BIN` → MorphoGem 托管工具目录（`%LOCALAPPDATA%\MorphoGem\tools\psd2live\` / `~/.local/share/MorphoGem/tools/psd2live/`）→ 系统 `PATH` → Windows 常见目录查找本机编译器。
   - 首选 `export --target vtube-studio` 产出 `.moc3`、`.model3.json`、`.physics3.json` 与 `.vtube.json`（旧 CLI 不支持时自动回退 `--input/--output`；追加 `--include-cmo3` 可顺带产出 `.cmo3`），并自动对 `.vtube.json` 受支持通道强制加固 `ClampInput`/`ClampOutput`（头 X/Y/Z ±30/20/25、身体 ±10、视线 ±0.85、眼嘴 0~1）。
   - **零 `.exe` 增重、零 GPL 入仓**：由于 `PSD2Live` 为 GPL-3.0 协议，MorphoGem 不随安装包分发其源码或二进制，而是通过 `/api/node-graph/live2d/psd2live/{status,progress,install,install-local}` 按需安装（Windows 选不含 FFmpeg 的 `portable` ZIP 约 115 MB，Linux 选对应架构完整 tar.gz 约 121 MB，macOS 选 `headless` tar.gz），在线下载与本地导入官方压缩包均严格核验官方 `SHA256SUMS.txt` 与内置插件完整性。
   - Web 工作室可通过 `POST /api/node-graph/live2d/export-vts`（头 `x-node-id`、`x-vts-mode: auto|psd-only`）一键触发并下载 ZIP。

---

## 5. 无头 Edge/Chrome CDP 动态验收与前后定量对比

在把 2.5D 皮套交付用户或写回 `.mgem` 完成任务前，**必须**执行动态视口验收（零 npm 依赖，自动调用本机 Edge/Chrome SwiftShader WebGL2）：

```bash
node scripts/live2d/qa_render_studio.mjs \
  --project "<path/to/project.mgem>" \
  --out "<charDir>/export/qa"

# 改动 rig/贴图后复跑，与基线 qa_report.json 做前后定量对比：
node scripts/live2d/qa_render_studio.mjs \
  --project "<path/to/project.mgem>" \
  --out "<charDir>/export/qa_after" \
  --compare-report "<charDir>/export/qa/qa_report.json" \
  --fail-on-regression
```
（无 `.mgem` 时可传 `--demo` 验证内置演示角色，或用 `--url http://127.0.0.1:8769` 连接运行中的工作室。）

脚本将自动产出并要求人工/Agent 读图复核以下交付物：
1. **`qa_turn_9grid.png`**：3×3 极限转头九宫格（`ParamAngleX: -26 / 0 / +26` × `ParamAngleY: +18 / 0 / -18`，`ParamAngleZ: ±6`）——检查极限角度是否撕裂、露底、五官错位、发丝穿模。
2. **`qa_expressions_grid.png`**：全快捷表情网格（最多 8 项）——检查闭眼/笑眼/张嘴是否存在残影、眼白脏边或参数互斥失灵。
3. **`qa_stress_grid.png`**：6 姿态互动压测板（对角中转头近景、极限眼动、转身抬臂双袖入镜）。
4. **`qa_exploded_cel.png`** 与 **`qa_live_mesh.png`**：3D 亚克力胶片拆层图与轮廓裁剪实时网格图。
5. **`qa_solo_inspection.png`**：`#9EABAD` 亮灰与 `#1E2228` 深暗双底 2×/3× 核心层独显拼图（含下巴特写），一眼定位杂点/白边/黑边毛刺。
6. **`qa_report.json`**：确认 `ok === true`，`runtimeExceptions` 与 `consoleErrors` 均为 `[]`，并附带逐姿态可见层变形几何快照 `poseMetrics`；启用 `--compare-report` 时输出 `comparison`（网格翻转增减 `inversionDelta`、回归用例修复/打坏清单、以及偏移最大的 `topLayerShifts`），`--fail-on-regression` 在发现退步时直接以退出码 `2` 拦截。

---

## 6. 多视角光流转头（`head_morph.json`）防变形与防闭眼穿帮铁律

当使用纯白底裸头（`bakedLayers: ["face_base"]`）配合 `build_morph.py --landmarks`（SciPy TPS + DIS 光流）构建 4 向转头时，必须严格遵守以下 3 条硬规则：
1. **头发严禁纳入 `overlayLayers`**：`hair_front` / `hair_back` / `ahoge` / `bangs` 等头发层绝不能放进 `head_morph.overlayLayers`（裸头光流在额顶外推畸变会导致发冠外鼓、掐腰和锯齿拉伸，`build_morph.py` 与 `audit_rig.py` 均会告警）。光头多视角流程中头发层同时留空于 `--baked` 与 `--overlay` 之外，回归引擎原生 3D 球面发冠变形 + 弹簧物理；`--overlay` 仅保留贴合脸皮的 `nose` / `eye_*` / `brow_*` / `mouth_*` / `blush`。
2. **光流算完后对 5 张 `multiview/head_*.png` 底图眼眶做平滑净肤**：生成 4 向裸头时保留空眼白与睫毛作为 TPS 精准对齐锚点；`head_morph.json` 产出后保持光流矢量不变，仅对 5 张最终纹理的眼眶内区做 Telea 净肤，确保大角度转头同时闭眼/眨眼时下方为纯净皮肤、绝不透出底图暗睫毛。
3. **禁止用无羽化硬多边形强行挖切前发/后发边缘**：局部微修必须在原始透明件边界上自然保留完整发丝弧线，切勿在头侧或鬓角硬切直线，以免在极端转头时暴露像素锯齿或水平缺口。

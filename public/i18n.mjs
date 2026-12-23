// MorphoGem Clean-Room Bilingual Helper (Simplified Chinese zh-CN & English en ONLY)

const STORAGE_KEY = 'morphogem.locale';
export const SUPPORTED_LOCALES = Object.freeze(['zh-CN', 'en']);

export function normalizeLocale(raw) {
  const s = String(raw || '').trim().toLowerCase();
  if (s.startsWith('en')) return 'en';
  return 'zh-CN';
}

let currentLocale = (() => {
  try {
    const saved = globalThis.localStorage?.getItem(STORAGE_KEY);
    if (saved) return normalizeLocale(saved);
    const nav = globalThis.navigator?.language || 'zh-CN';
    return normalizeLocale(nav);
  } catch {
    return 'zh-CN';
  }
})();

const listeners = new Set();

export function getLocale() {
  return currentLocale;
}

export function isEn() {
  return currentLocale === 'en';
}

export function setLocale(next) {
  const norm = normalizeLocale(next);
  if (norm === currentLocale) return currentLocale;
  currentLocale = norm;
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, currentLocale);
    if (globalThis.document?.documentElement) {
      globalThis.document.documentElement.lang = currentLocale;
    }
  } catch {
    // ignore in Node CLI context
  }
  for (const fn of listeners) {
    try { fn(currentLocale); } catch { /* ignore */ }
  }
  if (typeof globalThis.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
    globalThis.dispatchEvent(new CustomEvent('morphogem-locale-change', {detail: currentLocale}));
  }
  return currentLocale;
}

export function onLocaleChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function tr(zhText, enText, locale = currentLocale) {
  return normalizeLocale(locale) === 'en' ? enText : zhText;
}

export const LIVE2D_MORPHOLOGY_OPTIONS = Object.freeze([
  {id: 'humanoid', zh: '人形（标准二次元/立绘）', en: 'Humanoid (Anime / Full-Body)'},
  {id: 'chibi', zh: 'Q版 / 盲盒大头娃娃', en: 'Chibi / SD Doll'},
  {id: 'blob', zh: '团子 / 史莱姆 / 圆球吉祥物', en: 'Blob / Slime / Mascot'},
  {id: 'quadruped', zh: '四足动物 / 兽型宠', en: 'Quadruped / Beast'},
  {id: 'mecha', zh: '机甲 / 硬表面装甲体', en: 'Mecha / Armored Hard-Surface'},
  {id: 'floating', zh: '漂浮物 / 精灵 / 悬浮器物', en: 'Floating / Spirit / Object'},
]);

export function live2dMorphologyLabel(id, locale = currentLocale) {
  const hit = LIVE2D_MORPHOLOGY_OPTIONS.find(m => m.id === id);
  if (!hit) return String(id || 'humanoid');
  return tr(hit.zh, hit.en, locale);
}

export const LIVE2D_STUDIO_I18N = Object.freeze({
  flipX: { zh: '⇄ 左右换边', en: '⇄ Flip X' },
  flipXShort: { zh: '⇄ 换边', en: '⇄ Flip' },
  moreTools: { zh: '⚙ 选项', en: '⚙ More' },
  btnStickerPng: { zh: '🏷️ 表情贴纸 PNG', en: '🏷️ Sticker PNG' },
  btnMascotHtml: { zh: '🌐 官网挂件 HTML', en: '🌐 Mascot HTML' },
  btnExportVts: { zh: '🎮 导出 VTS (.moc3 / PSD2Live)', en: '🎮 Export VTS (.moc3 / PSD2Live)' },
  layerEditorTitle: { zh: '🎛️ 图层深度与枢轴微调', en: '🎛️ Layer Depth & Pivot Tweak' },
  layerEditorEmpty: { zh: '点击下方任意图层以实时调节深度、枢轴与层级', en: 'Select a layer below to tweak depth, pivot & zIndex live' },
  layerDepth: { zh: '景深 Depth', en: 'Depth' },
  layerPivotX: { zh: '枢轴 X', en: 'Pivot X' },
  layerPivotY: { zh: '枢轴 Y', en: 'Pivot Y' },
  layerZIndex: { zh: '层级 Z', en: 'Z-Index' },
  layerResetOne: { zh: '↺ 还原', en: '↺ Reset' },
  pixelOpen: { zh: '🖌️ 精修像素', en: '🖌️ Retouch' },
  pixelTitle: { zh: '单层像素精修', en: 'Retouch layer' },
  pixelFit: { zh: '适应画布', en: 'Fit' },
  pixelBrush: { zh: '画笔', en: 'Brush' },
  pixelEraser: { zh: '橡皮擦', en: 'Eraser' },
  pixelPicker: { zh: '吸管', en: 'Eyedropper' },
  pixelClone: { zh: '仿制图章', en: 'Clone Stamp' },
  pixelAlphaClean: { zh: '边缘清理', en: 'Alpha Clean' },
  pixelBlur: { zh: '柔化', en: 'Blur' },
  pixelSmudge: { zh: '涂抹', en: 'Smudge' },
  pixelUndo: { zh: '↶ 撤销', en: '↶ Undo' },
  pixelRedo: { zh: '↷ 重做', en: '↷ Redo' },
  pixelReset: { zh: '重置原图', en: 'Reset image' },
  pixelSize: { zh: '大小', en: 'Size' },
  pixelOpacity: { zh: '不透明度', en: 'Opacity' },
  pixelHardness: { zh: '硬度', en: 'Hardness' },
  pixelSoft: { zh: '柔边', en: 'Soft' },
  pixelHard: { zh: '硬边', en: 'Hard' },
  pixelColor: { zh: '颜色', en: 'Color' },
  pixelHelp: {
    zh: '滚轮缩放 · 空格加左键或中键拖动平移 · Alt 加左键取色（仿制图章下设为采样点）· 按住 C 对比原图',
    en: 'Wheel to zoom · Space + drag or middle drag to pan · Alt + click to sample color (or Clone source) · Hold C for original',
  },
  pixelCloneHint: {
    zh: '仿制图章：请先按住 Alt + 左键点击完好纹理设置采样源点，再拖动修补。',
    en: 'Clone Stamp: Hold Alt + click intact texture to set a source point first, then drag to repair.',
  },
  pixelDark: { zh: '深暗', en: 'Dark' },
  pixelLight: { zh: '亮灰', en: 'Light gray' },
  pixelChecker: { zh: '棋盘格', en: 'Checkerboard' },
  pixelCompare: { zh: '原图对比', en: 'Show original' },
  pixelDownload: { zh: '导出 PNG', en: 'Export PNG' },
  pixelCancel: { zh: '取消', en: 'Cancel' },
  pixelApply: { zh: '应用精修', en: 'Apply edits' },
  pixelFailure: { zh: '无法输出精修图层。', en: 'Could not output the edited layer.' },
  pixelUnavailable: { zh: '该图层的像素不可用。', en: 'Pixels are unavailable for this layer.' },
  pixelApplied: { zh: '已应用精修。请在图层面板保存到项目。', en: 'Edits applied. Save to the project in the Layers panel.' },
  pixelStandalone: { zh: '已应用精修。可在图层面板下载修改包，或在精修窗口单独导出 PNG。', en: 'Edits applied. Download changes from Layers or export a PNG in the editor.' },
  pixelSave: { zh: '💾 保存微调与精修', en: '💾 Save rig & layers' },
  pixelExport: { zh: '下载修改包', en: 'Download changes' },
  pixelExported: { zh: '已导出 rig.json 与精修过的图层 PNG。', en: 'Exported rig.json and edited layer PNGs.' },
  pixelSaved: { zh: '已写回绑骨与精修图层，并触发自动保存。', en: 'Rig and layer edits saved. Autosave triggered.' },
  pixelSaveFailed: { zh: '保存失败，精修内容仍保留在视口中。', en: 'Save failed. Edits remain in the viewport.' },
  pixelConflict: { zh: '工程或图层路径已变更，无法安全写回。', en: 'The project or layer path changed. Cannot safely overwrite it.' },
  btnSaveRigTweaks: { zh: '💾 保存绑骨微调到项目', en: '💾 Save Rig Tweaks to Project' },
  explodedHint: { zh: '3D 亚克力胶片拆解 · 左键拖动旋转视角 · 双击复位', en: '3D Acrylic Cel-Sheets · Drag to Orbit · Double-click Reset' },
  seeThrough: { zh: '透刘海', en: 'See-Through' },
  seeThroughTitle: {
    zh: '切换透刘海半透明叠绘（默认仅透眉毛，可在 ⚙ 选项中独立开启透睫毛）',
    en: 'Toggle see-through bangs overlay (brows only by default; enable lashes in ⚙ More)',
  },
  seeThroughLash: { zh: '透睫毛 (0.28)', en: 'See-Through Lashes (0.28)' },
  seeThroughLashTitle: {
    zh: '允许上睫毛在厚刘海后以 0.28 透明度二次叠绘（默认关闭以防白色侧刘海灰影）',
    en: 'Overlay upper eyelashes at 0.28 opacity through bangs (off by default to avoid gray streaks on thick side bangs)',
  },
  secHeadMorphViews: { zh: '多视角裸头底图', en: 'Multi-View Head Maps' },
  headViewFront: { zh: '正面 front', en: 'Front' },
  headViewLeft: { zh: '左转 left', en: 'Left' },
  headViewRight: { zh: '右转 right', en: 'Right' },
  headViewUp: { zh: '抬头 up', en: 'Up' },
  headViewDown: { zh: '低头 down', en: 'Down' },
  debugColor: { zh: 'Color', en: 'Color' },
  debugNormals: { zh: 'Normals', en: 'Normals' },
  debugDepth: { zh: 'Depth', en: 'Depth' },
  secRenderDebug: { zh: '渲染诊断', en: 'Render Debug' },
  pickTitle: { zh: '像素反查 · 命中图层', en: 'Pixel Pick · Hit Layers' },
  pickEmpty: { zh: '该位置没有命中任何可见图层（可先确认当前姿态与网格已渲染）', en: 'No visible layer hit at this point (make sure the current pose is rendered)' },
  pickClose: { zh: '关闭', en: 'Close' },
  layerSolo: { zh: '独显该层', en: 'Solo this layer' },
  layerOpacityTitle: { zh: '单层临时透明度（双击滑块复位 100%）', en: 'Temporary layer opacity (double-click slider to reset 100%)' },
  sliderResetHint: { zh: '双击滑块复位默认值', en: 'Double-click slider to reset to default' },
});

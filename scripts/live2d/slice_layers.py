#!/usr/bin/env python3
"""Slice pixel-locked source images into tight-cropped straight-RGBA layers (MIT License).

Driven by a `cut_plan.json` (Kinetic2D Contract v1.0):
{
  "bgThreshold": 244,
  "defaults": {"pad": 4, "decontaminate": true, "feather": 0.8},
  "sources": {"base": "generated/base_neutral.png", "eyes_closed": "generated/variant_eyes_closed.png"},
  "layers": [
    {
      "id": "body",
      "source": "base",
      "mask": {"type": "polygon", "points": [[x, y], ...]},
      "subtract": ["layer:arm_l", {"type": "ellipse", "cx": 0, "cy": 0, "rx": 10, "ry": 10}],
      "punchCavities": true,
      "cavityMinArea": 64
    }
  ]
}

Supported mask types (canonical canvas pixels):
  polygon   {"points": [[x, y], ...]}
  rect      {"x": ..., "y": ..., "w": ..., "h": ...}
  ellipse   {"cx": ..., "cy": ..., "rx": ..., "ry": ..., "angle": 0?}
  image     {"path": "masks/x.png"}   (white = keep)
  diff      {"against": "<source key>", "threshold": 18, "within": <mask>?}
  union     {"items": [<mask>, ...]}
  intersect {"items": [<mask>, ...]}

Outputs `layers/<id>.png`, `layers/_slices.json`, and with `--update-rig` backfills exact
`bbox` and `src` into matching layers in `rig.json`. `--preview` writes `export/_slice_preview.png`.

Examples:
  python scripts/live2d/slice_layers.py --character-dir ./my-char --plan ./my-char/cut_plan.json --update-rig
  python scripts/live2d/slice_layers.py --character-dir ./my-char --plan ./my-char/cut_plan.json --only eye_l_iris --preview
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k2d_imaging import (  # noqa: E402
    apply_joint_seam_blend,
    bleed_transparent_rgb,
    configure_stdio_utf8,
    decontaminate_chroma,
    dehalo_white_outer_edge,
    detect_border_chroma_color,
    detect_fake_checkerboard,
    extend_underlap_edt,
    extract_chroma_alpha,
    extract_diff_patch,
    extract_fg_alpha,
    load_rgb,
    make_rgba,
    on_background,
    parse_hex_rgb,
    punch_cavities,
    punch_chroma_cavities,
    purify_sclera,
    restore_visible_from_orig,
    save_rgba,
    split_left_right,
    tight_crop,
)


_SKIP_DEHALO_WHITE_RE = re.compile(
    r"(?:white|sclera|highlight|catchlight|sparkle|shine|blush|cheek|shadow|glow|teeth|tooth)",
    re.IGNORECASE,
)


class PlanError(ValueError):
    """Raised when cut_plan.json contains invalid references or geometry."""


def _resolve_path(char_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (char_dir / p)


def render_mask(spec: dict, shape: tuple[int, int], ctx: "Context") -> np.ndarray:
    h, w = shape
    mtype = spec.get("type")
    m = np.zeros((h, w), dtype=np.float32)

    if mtype == "polygon":
        pts = np.array([[round(x), round(y)] for x, y in spec["points"]], dtype=np.int32)
        cv2.fillPoly(m, [pts], 1.0, lineType=cv2.LINE_AA)
    elif mtype == "rect":
        x, y = int(round(spec["x"])), int(round(spec["y"]))
        bw, bh = int(round(spec["w"])), int(round(spec["h"]))
        m[max(0, y) : max(0, y + bh), max(0, x) : max(0, x + bw)] = 1.0
    elif mtype == "ellipse":
        cv2.ellipse(
            m,
            (int(round(spec["cx"])), int(round(spec["cy"]))),
            (int(round(spec["rx"])), int(round(spec["ry"]))),
            float(spec.get("angle", 0.0)),
            0,
            360,
            1.0,
            -1,
            lineType=cv2.LINE_AA,
        )
    elif mtype == "image":
        mask_path = _resolve_path(ctx.char_dir, spec["path"])
        if not mask_path.exists():
            raise PlanError(f"mask image not found: {mask_path}")
        im = Image.open(mask_path).convert("L")
        if im.size != (w, h):
            raise PlanError(f"mask image {spec['path']} is {im.size}, expected {(w, h)}")
        m = np.asarray(im, dtype=np.float32) / 255.0
    elif mtype == "diff":
        a = ctx.source(ctx.current_source).astype(np.float32)
        b = ctx.source(spec["against"]).astype(np.float32)
        d = np.abs(a - b).max(axis=2)
        thr = float(spec.get("threshold", 18.0))
        m = np.clip((d - thr * 0.5) / max(1.0, thr * 0.5), 0.0, 1.0)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if "within" in spec:
            m *= render_mask(spec["within"], shape, ctx)
    elif mtype in ("union", "intersect"):
        items = [render_mask(s, shape, ctx) for s in spec.get("items", [])]
        if not items:
            raise PlanError(f"{mtype} mask requires non-empty 'items'")
        m = items[0]
        for item in items[1:]:
            m = np.maximum(m, item) if mtype == "union" else np.minimum(m, item)
    else:
        raise PlanError(f"unknown mask type: {mtype!r}")

    sigma = float(spec.get("feather", 0.0))
    if sigma > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigma)
    return np.clip(m, 0.0, 1.0)


class Context:
    def __init__(self, char_dir: Path, plan: dict):
        self.char_dir = char_dir
        self.plan = plan
        self.bg_thresh = int(plan.get("bgThreshold", 244))
        self.check_fake_checkerboard = bool(
            plan.get("checkFakeCheckerboard", plan.get("defaults", {}).get("checkFakeCheckerboard", True))
        )
        self._rgb: dict[str, np.ndarray] = {}
        self._alpha: dict[str, np.ndarray] = {}
        self._has_alpha: dict[str, bool] = {}
        self.layer_alpha: dict[str, np.ndarray] = {}
        self.dehalo_counts: dict[str, int] = {}
        self.chroma_meta: dict[str, dict] = {}
        self.post_feather_applied: set[str] = set()
        self.warnings: list[str] = []
        self.current_source = ""
        self.shape: tuple[int, int] | None = None

    def _source_path(self, key: str) -> Path:
        srcs = self.plan.get("sources", {})
        if key not in srcs:
            raise PlanError(f"unknown source key {key!r}; declare it in plan.sources")
        return _resolve_path(self.char_dir, srcs[key])

    def source(self, key: str) -> np.ndarray:
        if key not in self._rgb:
            p = self._source_path(key)
            if not p.exists():
                raise PlanError(f"source {key!r} not found: {p}")
            im = Image.open(p)
            has_src_alpha = False
            checker_detected = False
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
                if self.check_fake_checkerboard:
                    chk = detect_fake_checkerboard(rgba)
                    if chk["detected"]:
                        checker_detected = True
                        self.warnings.append(
                            f"source '{key}' ({p.name}) appears to contain an AI-painted fake gray/white "
                            f"checkerboard instead of real transparency (confidence={chk['confidence']}); "
                            "regenerate with true RGBA alpha or pure #FFFFFF white background."
                        )
                if int(rgba[:, :, 3].min()) < 255 and not checker_detected:
                    has_src_alpha = True
                    rgb = rgba[:, :, :3].copy()
                    self._alpha[key] = rgba[:, :, 3].astype(np.float32) / 255.0
                else:
                    rgb = rgba[:, :, :3].copy()
            else:
                rgb = load_rgb(p)
                if self.check_fake_checkerboard:
                    chk = detect_fake_checkerboard(rgb)
                    if chk["detected"]:
                        self.warnings.append(
                            f"source '{key}' ({p.name}) appears to contain an AI-painted fake gray/white "
                            f"checkerboard background (confidence={chk['confidence']}); "
                            "regenerate with true RGBA alpha or pure #FFFFFF white background."
                        )

            if self.shape is None:
                self.shape = rgb.shape[:2]
            elif rgb.shape[:2] != self.shape:
                raise PlanError(
                    f"source {key!r} is {rgb.shape[1]}x{rgb.shape[0]}, expected "
                    f"{self.shape[1]}x{self.shape[0]} (all sources must share the canonical pixel grid)"
                )
            self._rgb[key] = rgb
            self._has_alpha[key] = has_src_alpha
        return self._rgb[key]

    def fg_alpha(self, key: str) -> np.ndarray:
        rgb = self.source(key)
        if key not in self._alpha:
            self._alpha[key] = extract_fg_alpha(rgb, self.bg_thresh)
        return self._alpha[key]


def _parse_finite_num(value: object, layer_id: str, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PlanError(f"layer {layer_id}: {field} must be a finite number, got {value!r}")
    fv = float(value)
    if not np.isfinite(fv):
        raise PlanError(f"layer {layer_id}: {field} must be finite")
    return fv


def apply_post_feather(rgba: np.ndarray, cfg: object, ctx: Context, layer_id: str) -> np.ndarray:
    """Apply interior joint feathering strictly to alpha AFTER white-bg decontamination & outer dehalo.

    Decouples interior joint alpha ramps from white-background decontamination so pink/colored
    sleeves and limbs never darken along feathered elbow/knee/waist cuts.
    """
    if cfg is None or cfg is False:
        return rgba
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0

    if isinstance(cfg, (int, float)) and not isinstance(cfg, bool):
        sigma = _parse_finite_num(cfg, layer_id, "postFeather")
        if sigma < 0.0:
            raise PlanError(f"layer {layer_id}: postFeather sigma must be >= 0")
        if sigma == 0.0:
            return rgba
        alpha = np.clip(np.minimum(alpha, cv2.GaussianBlur(alpha, (0, 0), sigma) * 1.02), 0.0, 1.0)
        out = rgba.copy()
        out[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
        return bleed_transparent_rgb(out) if bool((out[:, :, 3] == 0).any()) else out

    items = cfg if isinstance(cfg, list) else [cfg]
    if not items:
        return rgba

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    applied_any = False
    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            raise PlanError(f"layer {layer_id}: postFeather[{idx}] must be an object or positive number")
        ptype = str(raw.get("type") or ("linear" if any(k in raw for k in ("edge", "axis", "from", "to", "cut")) else "")).strip().lower()
        if ptype == "linear":
            edge = str(raw.get("edge") or "").strip().lower()
            if edge:
                if edge not in ("bottom", "top", "left", "right"):
                    raise PlanError(f"layer {layer_id}: postFeather[{idx}].edge must be bottom|top|left|right")
                cut_val = _parse_finite_num(raw.get("cut"), layer_id, f"postFeather[{idx}].cut")
                width_raw = raw.get("px", raw.get("width"))
                width_val = _parse_finite_num(width_raw, layer_id, f"postFeather[{idx}].px")
                if width_val <= 0.0:
                    raise PlanError(f"layer {layer_id}: postFeather[{idx}].px must be > 0")
                if edge == "bottom":
                    axis, f_val, t_val = "y", cut_val - width_val, cut_val
                elif edge == "top":
                    axis, f_val, t_val = "y", cut_val + width_val, cut_val
                elif edge == "right":
                    axis, f_val, t_val = "x", cut_val - width_val, cut_val
                else:
                    axis, f_val, t_val = "x", cut_val + width_val, cut_val
            else:
                axis = str(raw.get("axis", "y")).strip().lower()
                if axis not in ("x", "y"):
                    raise PlanError(f"layer {layer_id}: postFeather[{idx}].axis must be 'x' or 'y'")
                f_val = _parse_finite_num(raw.get("from", raw.get("start")), layer_id, f"postFeather[{idx}].from")
                t_val = _parse_finite_num(raw.get("to", raw.get("end")), layer_id, f"postFeather[{idx}].to")
                if abs(t_val - f_val) < 1e-6:
                    raise PlanError(f"layer {layer_id}: postFeather[{idx}] from/to must differ")

            coord = yy if axis == "y" else xx
            t = np.clip((coord - f_val) / (t_val - f_val), 0.0, 1.0)
            easing = str(raw.get("easing", "smooth")).strip().lower()
            if easing not in ("smooth", "linear"):
                raise PlanError(f"layer {layer_id}: postFeather[{idx}].easing must be 'smooth' or 'linear'")
            fade = (1.0 - (t * t * (3.0 - 2.0 * t))) if easing == "smooth" else (1.0 - t)
            if "within" in raw and raw["within"] is not None:
                within = render_mask(raw["within"], (h, w), ctx)
                mult = 1.0 - within * (1.0 - fade)
            else:
                mult = fade
            alpha *= mult
            applied_any = True
        elif ptype == "inward":
            sigma = _parse_finite_num(raw.get("sigma", raw.get("feather", 0.0)), layer_id, f"postFeather[{idx}].sigma")
            if sigma < 0.0:
                raise PlanError(f"layer {layer_id}: postFeather[{idx}].sigma must be >= 0")
            if sigma > 0.0:
                alpha = np.clip(np.minimum(alpha, cv2.GaussianBlur(alpha, (0, 0), sigma) * 1.02), 0.0, 1.0)
                applied_any = True
        elif ptype == "mask":
            m_spec = raw.get("mask")
            if not isinstance(m_spec, dict):
                raise PlanError(f"layer {layer_id}: postFeather[{idx}].mask must be a mask spec object")
            alpha *= render_mask(m_spec, (h, w), ctx)
            applied_any = True
        elif ptype in ("polygon", "rect", "ellipse", "image", "diff", "union", "intersect"):
            alpha *= render_mask(raw, (h, w), ctx)
            applied_any = True
        else:
            raise PlanError(f"layer {layer_id}: unknown postFeather[{idx}].type {ptype!r}")

    if not applied_any:
        return rgba
    out = rgba.copy()
    out[:, :, 3] = np.clip(np.round(np.clip(alpha, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    if bool((out[:, :, 3] == 0).any()):
        out = bleed_transparent_rgb(out)
    return out


def slice_layer(spec: dict, ctx: Context, defaults: dict) -> tuple[np.ndarray, int]:
    opt = {**defaults, **spec}
    key = opt.get("source")
    if not key:
        raise PlanError(f"layer {spec.get('id')}: missing 'source'")
    ctx.current_source = key
    rgb = ctx.source(key)
    shape = rgb.shape[:2]

    bg_mode = str(opt.get("bgMode") or "white").strip().lower()
    if bg_mode not in ("white", "chroma"):
        raise PlanError(f"layer {spec['id']}: invalid bgMode {bg_mode!r} (expected 'white' or 'chroma')")
    chroma_key_rgb: tuple[int, int, int] | None = None
    chroma_tol_low = 38.0
    chroma_tol_high = 92.0
    despill_strength = 0.85

    is_diff_patch = False
    if opt.get("diffFrom"):
        base_key = str(opt["diffFrom"])
        diff_roi = opt.get("diffRoi")
        if not (isinstance(diff_roi, (list, tuple)) and len(diff_roi) == 4):
            raise PlanError(
                f"layer {spec.get('id')}: 'diffFrom' requires 'diffRoi' as [x0, y0, x1, y1]"
            )
        base_rgb = ctx.source(base_key)
        patch_rgba = extract_diff_patch(
            base_rgb,
            rgb,
            diff_roi,
            d_low=float(opt.get("diffLow", 14.0)),
            d_high=float(opt.get("diffHigh", 38.0)),
            align_first=bool(opt.get("diffAlign", True)),
        )
        rgb_work = patch_rgba[:, :, :3]
        alpha = patch_rgba[:, :, 3].astype(np.float32) / 255.0
        is_diff_patch = True
    else:
        rgb_work = rgb
        if not opt.get("useSourceAlpha", True):
            alpha = np.ones(shape, dtype=np.float32)
        elif bg_mode == "chroma" and not ctx._has_alpha.get(key, False):
            raw_col = opt.get("bgColor", opt.get("chromaColor", "auto"))
            chroma_tol_low = _parse_finite_num(opt.get("chromaTolLow", 38.0), str(spec["id"]), "chromaTolLow")
            chroma_tol_high = _parse_finite_num(opt.get("chromaTolHigh", 92.0), str(spec["id"]), "chromaTolHigh")
            despill_strength = _parse_finite_num(opt.get("despillStrength", 0.85), str(spec["id"]), "despillStrength")
            if despill_strength < 0.0 or despill_strength > 1.0:
                raise PlanError(f"layer {spec['id']}: despillStrength must be within [0, 1]")
            try:
                if raw_col is None or (isinstance(raw_col, str) and raw_col.strip().lower() in ("", "auto")):
                    chroma_key_rgb = detect_border_chroma_color(rgb_work)
                else:
                    chroma_key_rgb = parse_hex_rgb(raw_col)
                alpha = extract_chroma_alpha(
                    rgb_work,
                    chroma_key_rgb,
                    tol_low=chroma_tol_low,
                    tol_high=chroma_tol_high,
                    border_flood=bool(opt.get("chromaBorderFlood", True)),
                )
            except ValueError as exc:
                raise PlanError(f"layer {spec['id']}: {exc}") from exc
            ctx.chroma_meta[spec["id"]] = {
                "bgMode": "chroma",
                "bgColor": "#{:02X}{:02X}{:02X}".format(*chroma_key_rgb),
            }
        else:
            alpha = ctx.fg_alpha(key).copy()

    if "mask" in opt and opt["mask"] is not None:
        alpha *= render_mask(opt["mask"], shape, ctx)

    for sub in opt.get("subtract", []):
        if isinstance(sub, str) and sub.startswith("layer:"):
            other = sub.split(":", 1)[1]
            if other not in ctx.layer_alpha:
                raise PlanError(
                    f"layer {spec['id']}: subtract {sub!r} must reference an earlier layer in plan.layers"
                )
            sm = ctx.layer_alpha[other]
        elif isinstance(sub, dict):
            sm = render_mask(sub, shape, ctx)
        else:
            raise PlanError(f"layer {spec['id']}: invalid subtract entry {sub!r}")
        alpha *= 1.0 - sm

    feather = float(opt.get("feather", 0.0))
    if feather > 0:
        # Feather cut seams inward without blooming the original outer outline.
        alpha = np.minimum(alpha, cv2.GaussianBlur(alpha, (0, 0), feather) * 1.02)
        alpha = np.clip(alpha, 0.0, 1.0)

    punched = 0
    if opt.get("punchCavities"):
        keep = render_mask(opt["cavityKeep"], shape, ctx) > 0.5 if "cavityKeep" in opt else None
        rois_raw = opt.get("cavityRois")
        rois = None
        if rois_raw is not None:
            if not isinstance(rois_raw, (list, tuple)) or len(rois_raw) == 0:
                raise PlanError(
                    f"layer {spec['id']}: 'cavityRois' must be a non-empty list of [x0, y0, x1, y1] rectangles"
                )
            rois = []
            for idx, rect in enumerate(rois_raw):
                if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                    raise PlanError(
                        f"layer {spec['id']}: cavityRois[{idx}] must be [x0, y0, x1, y1], got {rect!r}"
                    )
                coords: list[int] = []
                for v in rect:
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        raise PlanError(
                            f"layer {spec['id']}: cavityRois[{idx}] has non-numeric coordinate {v!r}"
                        )
                    if not np.isfinite(float(v)):
                        raise PlanError(f"layer {spec['id']}: cavityRois[{idx}] has non-finite coordinate")
                    coords.append(int(round(float(v))))
                x0, y0, x1, y1 = coords
                if x1 <= x0 or y1 <= y0:
                    raise PlanError(
                        f"layer {spec['id']}: cavityRois[{idx}] must satisfy x1 > x0 and y1 > y0, got {coords}"
                    )
                rois.append((x0, y0, x1, y1))
        max_area_raw = opt.get("cavityMaxArea")
        max_area = None
        if max_area_raw is not None:
            if isinstance(max_area_raw, bool) or not isinstance(max_area_raw, (int, float)):
                raise PlanError(
                    f"layer {spec['id']}: 'cavityMaxArea' must be a positive integer, got {max_area_raw!r}"
                )
            if not np.isfinite(float(max_area_raw)) or float(max_area_raw) != int(max_area_raw) or int(max_area_raw) <= 0:
                raise PlanError(
                    f"layer {spec['id']}: 'cavityMaxArea' must be a positive integer, got {max_area_raw!r}"
                )
            max_area = int(max_area_raw)
        try:
            if chroma_key_rgb is not None:
                alpha, punched = punch_chroma_cavities(
                    rgb_work,
                    alpha,
                    chroma_key_rgb,
                    tol_low=float(opt.get("cavityChromaTol", chroma_tol_low + 4.0)),
                    min_area=int(opt.get("cavityMinArea", 64)),
                    keep=keep,
                    rois=rois,
                    max_area=max_area,
                )
            else:
                alpha, punched = punch_cavities(
                    rgb_work,
                    alpha,
                    min_area=int(opt.get("cavityMinArea", 64)),
                    white_thresh=int(opt.get("cavityWhiteThreshold", 246)),
                    keep=keep,
                    rois=rois,
                    max_area=max_area,
                )
        except ValueError as exc:
            raise PlanError(f"layer {spec['id']}: {exc}") from exc

    if "decontaminate" in spec:
        do_decontam = bool(spec["decontaminate"])
    elif is_diff_patch or ctx._has_alpha.get(key, False):
        do_decontam = False
    else:
        do_decontam = bool(defaults.get("decontaminate", True))

    if chroma_key_rgb is not None:
        if do_decontam:
            color_clean = decontaminate_chroma(
                rgb_work,
                alpha,
                chroma_key_rgb,
                despill_strength=despill_strength,
            )
            a_u8 = np.clip(np.round(np.clip(alpha, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
            rgba = np.dstack([color_clean, a_u8])
        else:
            rgba = make_rgba(rgb_work, alpha, decontaminate=False)
            rgba = bleed_transparent_rgb(rgba)
    else:
        rgba = make_rgba(rgb_work, alpha, decontaminate=do_decontam)
        if not do_decontam and (ctx._has_alpha.get(key, False) or is_diff_patch):
            rgba = bleed_transparent_rgb(rgba)

    if "dehaloWhiteEdge" in spec:
        do_dehalo_white = bool(spec["dehaloWhiteEdge"])
    else:
        default_dehalo = bool(defaults.get("dehaloWhiteEdge", True))
        do_dehalo_white = bool(
            default_dehalo
            and do_decontam
            and chroma_key_rgb is None
            and not opt.get("purifySclera")
            and feather <= 0.5
            and not _SKIP_DEHALO_WHITE_RE.search(str(spec.get("id") or ""))
        )
    if do_dehalo_white:
        rgba, dehalo_px = dehalo_white_outer_edge(rgba)
        if dehalo_px > 0:
            ctx.dehalo_counts[spec["id"]] = dehalo_px

    post_feather_cfg = opt.get("postFeather")
    if post_feather_cfg is not None and post_feather_cfg is not False:
        rgba = apply_post_feather(rgba, post_feather_cfg, ctx, str(spec["id"]))
        ctx.post_feather_applied.add(str(spec["id"]))

    split_side = opt.get("splitSide")
    if split_side is not None:
        side_norm = str(split_side).strip().lower()
        if side_norm not in ("right", "left"):
            raise PlanError(
                f"layer {spec['id']}: invalid splitSide {split_side!r} (expected 'right' or 'left')"
            )
        viewer_left_r, viewer_right_l = split_left_right(rgba, center_x=opt.get("splitCenterX"))
        rgba = viewer_left_r if side_norm == "right" else viewer_right_l

    if opt.get("purifySclera"):
        rgba = purify_sclera(
            rgba,
            chroma_thresh=float(opt.get("scleraChromaThreshold", 16.0)),
            luma_thresh=float(opt.get("scleraLumaThreshold", 192.0)),
            decontaminate=bool(opt.get("scleraDecontaminate", True)),
        )

    ctx.layer_alpha[spec["id"]] = rgba[:, :, 3].astype(np.float32) / 255.0
    return rgba, punched


def _resolve_mask_union(
    entries: object,
    shape: tuple[int, int],
    ctx: Context,
    layer_id: str,
    field_name: str,
) -> np.ndarray | None:
    """Resolve a single or list of `layer:<id>` references / mask dicts into a float32 union mask."""
    if entries is None:
        return None
    items = entries if isinstance(entries, list) else [entries]
    if not items:
        return None
    union = np.zeros(shape, dtype=np.float32)
    for item in items:
        if isinstance(item, str) and item.startswith("layer:"):
            other = item.split(":", 1)[1]
            if other not in ctx.layer_alpha:
                raise PlanError(
                    f"layer {layer_id}: {field_name} references unknown layer {item!r}"
                )
            m = ctx.layer_alpha[other]
        elif isinstance(item, dict):
            m = render_mask(item, shape, ctx)
        else:
            raise PlanError(f"layer {layer_id}: invalid {field_name} entry {item!r}")
        union = np.maximum(union, m)
    return union


def apply_post_slice_refinements(
    spec: dict,
    rgba: np.ndarray,
    ctx: Context,
    defaults: dict,
) -> tuple[np.ndarray, dict]:
    """Run Pass-2 cross-layer refinements (`restoreFromOrig` / `underlap`) once all layer alphas exist."""
    opt = {**defaults, **spec}
    shape = rgba.shape[:2]
    lid = str(spec["id"])
    meta: dict = {}

    # 1. Lock unoccluded interior RGB back to the original master artwork before underlap extension.
    restore_cfg = opt.get("restoreFromOrig")
    if restore_cfg is None and opt.get("restoreFrom") is not None:
        restore_cfg = {
            "source": opt["restoreFrom"],
            "occluders": opt.get("restoreOccluders"),
        }
    if restore_cfg:
        if restore_cfg is True:
            rc: dict = {"source": "base"}
        elif isinstance(restore_cfg, str):
            rc = {"source": restore_cfg}
        elif isinstance(restore_cfg, dict):
            rc = dict(restore_cfg)
        else:
            raise PlanError(f"layer {lid}: invalid restoreFromOrig config {restore_cfg!r}")

        orig_key = str(rc.get("source") or "base")
        orig_rgb = ctx.source(orig_key)
        occ_entries = rc.get("occluders", opt.get("restoreOccluders"))
        occ_mask = _resolve_mask_union(occ_entries, shape, ctx, lid, "restoreOccluders")
        rgba = restore_visible_from_orig(
            rgba,
            orig_rgb,
            occ_mask,
            pad_px=float(rc.get("pad", 2.0)),
            feather_px=float(rc.get("feather", 5.0)),
            edge_margin_px=float(rc.get("edgeMargin", 1.0)),
            occ_thresh=float(rc.get("occThresh", 0.05)),
            align_sigma=float(rc.get("alignSigma", 12.0)),
            align_bias=bool(rc.get("alignBias", True)),
        )
        meta["restoredFrom"] = orig_key

    # 2. Isotropic EDT underlap seam extension into specified occluders (inherits clean restored RGB).
    underlap_cfg = opt.get("underlap")
    if underlap_cfg:
        if not isinstance(underlap_cfg, dict):
            raise PlanError(f"layer {lid}: 'underlap' must be an object with 'into' and 'px'")
        into_entries = underlap_cfg.get("into", underlap_cfg.get("occluders"))
        occ_mask = _resolve_mask_union(into_entries, shape, ctx, lid, "underlap.into")
        if occ_mask is None:
            raise PlanError(f"layer {lid}: 'underlap' requires non-empty 'into' mask/layer reference(s)")
        reach_px = float(underlap_cfg.get("px", 12.0))
        feather_px = float(underlap_cfg.get("feather", 1.5))
        rgba = extend_underlap_edt(
            rgba,
            occ_mask,
            max_px=reach_px,
            feather_px=feather_px,
            opaque_at=float(underlap_cfg.get("opaqueAt", 0.5)),
        )
        meta["underlapPx"] = reach_px

    # 3. Joint seam anti-dark-band blend (solid under-extension + one-sided over feather).
    joint_cfg = opt.get("jointSeam")
    if joint_cfg is not None:
        if not isinstance(joint_cfg, dict):
            raise PlanError(f"layer {lid}: 'jointSeam' must be an object with 'role' and targets")
        role = str(joint_cfg.get("role", "")).strip().lower()
        if role not in ("under", "over"):
            raise PlanError(
                f"layer {lid}: jointSeam.role must be 'under' or 'over', got {joint_cfg.get('role')!r}"
            )
        if role == "under":
            entries = joint_cfg.get("into", joint_cfg.get("against"))
            field_name = "jointSeam.into"
            px_raw = joint_cfg.get("px", joint_cfg.get("overlapPx", 18.0))
            feather_raw = 0.0
        else:
            entries = joint_cfg.get("against", joint_cfg.get("into"))
            field_name = "jointSeam.against"
            px_raw = 0.0
            feather_raw = joint_cfg.get("feather", 8.0)
        target = _resolve_mask_union(entries, shape, ctx, lid, field_name)
        if target is None:
            raise PlanError(f"layer {lid}: 'jointSeam' requires non-empty 'into' (under) or 'against' (over) layer refs")
        # Guard against self-reference / unknown layers (already checked by _resolve_mask_union).
        for item in (entries if isinstance(entries, list) else [entries]):
            if isinstance(item, str) and item.startswith("layer:") and item.split(":", 1)[1] == lid:
                raise PlanError(f"layer {lid}: jointSeam {field_name} cannot reference itself")
        try:
            px_val = float(px_raw)
            feather_val = float(feather_raw)
        except (TypeError, ValueError, OverflowError):
            raise PlanError(f"layer {lid}: jointSeam numeric fields must be finite numbers")
        if not np.isfinite(px_val) or px_val < 0.0 or not np.isfinite(feather_val) or feather_val < 0.0:
            raise PlanError(f"layer {lid}: jointSeam 'px'/'feather' must be non-negative finite numbers")
        ball = joint_cfg.get("ballJoint")
        if ball is not None:
            if not isinstance(ball, dict) or "center" not in ball or "radius" not in ball:
                raise PlanError(f"layer {lid}: jointSeam.ballJoint must be {{'center': [cx, cy], 'radius': r}}")
            try:
                radius_val = float(ball.get("radius"))
            except (TypeError, ValueError, OverflowError):
                raise PlanError(f"layer {lid}: jointSeam.ballJoint.radius must be a number")
            if not np.isfinite(radius_val) or radius_val <= 0.0:
                raise PlanError(f"layer {lid}: jointSeam.ballJoint.radius must be > 0")
        cut_y = joint_cfg.get("cutY")
        try:
            rgba = apply_joint_seam_blend(
                rgba,
                role,
                target,
                px=px_val,
                feather=feather_val,
                ball_joint=ball,
                cut_y=cut_y,
            )
        except ValueError as exc:
            raise PlanError(f"layer {lid}: {exc}") from exc
        meta["jointSeamRole"] = role
        meta["jointSeamPx"] = px_val if role == "under" else feather_val
        if ball is not None:
            meta["jointSeamBallJoint"] = True

    return rgba, meta


def main() -> int:
    configure_stdio_utf8()
    ap = argparse.ArgumentParser(
        description="Slice pixel-locked source images into tight-cropped straight-RGBA layers.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--character-dir", required=True, type=Path, help="Character folder")
    ap.add_argument("--plan", required=True, type=Path, help="Cut plan JSON path")
    ap.add_argument(
        "--only",
        default="",
        help="Comma-separated layer ids to (re)slice; earlier layers still compute for layer: subtractions",
    )
    ap.add_argument("--update-rig", action="store_true", help="Backfill exact bbox and src into rig.json")
    ap.add_argument("--preview", action="store_true", help="Write export/_slice_preview.png on a dark slate background")
    args = ap.parse_args()

    char_dir = args.character_dir
    if not args.plan.exists():
        print(json.dumps({"ok": False, "error": f"cut plan not found: {args.plan}"}, ensure_ascii=False))
        return 1

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    defaults = {"pad": 4, "decontaminate": True, "feather": 0.0, **plan.get("defaults", {})}
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    plan_layers = plan.get("layers", [])
    ids = [l.get("id") for l in plan_layers]
    if not ids or len(set(ids)) != len(ids) or not all(ids):
        print(json.dumps({"ok": False, "error": "layer ids in plan must be present and unique"}, ensure_ascii=False))
        return 1

    ctx = Context(char_dir, plan)
    out_dir = char_dir / "layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    slices_path = out_dir / "_slices.json"
    slices: dict = json.loads(slices_path.read_text(encoding="utf-8")) if slices_path.exists() else {}
    report: list[dict] = []
    preview_layers: list[tuple[np.ndarray, dict]] = []

    try:
        # Pass 1: base slice all layers so ctx.layer_alpha is populated for cross-order refinements.
        staged: list[tuple[dict, np.ndarray, int]] = []
        for spec in plan_layers:
            rgba, punched = slice_layer(spec, ctx, defaults)
            staged.append((spec, rgba, punched))

        # Pass 2: cross-layer restoreFromOrig & EDT underlap refinements (read Pass-1 alphas cleanly).
        refined_alphas: dict[str, np.ndarray] = {}
        for spec, rgba, punched in staged:
            rgba, refine_meta = apply_post_slice_refinements(spec, rgba, ctx, defaults)
            refined_alphas[spec["id"]] = rgba[:, :, 3].astype(np.float32) / 255.0
            if only and spec["id"] not in only:
                continue
            pad = int({**defaults, **spec}.get("pad", 4))
            cropped = tight_crop(rgba, pad=pad)
            if cropped is None:
                report.append({"id": spec["id"], "ok": False, "error": "empty layer (mask selected 0 pixels)"})
                continue
            img, bbox = cropped
            rel = f"layers/{spec['id']}.png"
            save_rgba(img, char_dir / rel)
            slices[spec["id"]] = {"src": rel, "bbox": bbox}
            dehalo_px = ctx.dehalo_counts.get(spec["id"], 0)
            report.append(
                {
                    "id": spec["id"],
                    "ok": True,
                    "src": rel,
                    "bbox": bbox,
                    "cavitiesPunched": punched,
                    **({"whiteEdgeDehaloPx": dehalo_px} if dehalo_px > 0 else {}),
                    **(ctx.chroma_meta.get(spec["id"], {})),
                    **({"postFeatherApplied": True} if spec["id"] in ctx.post_feather_applied else {}),
                    **refine_meta,
                }
            )
            preview_layers.append((img, bbox))
        ctx.layer_alpha.update(refined_alphas)
    except PlanError as exc:
        print(json.dumps({"ok": False, "error": str(exc), "done": report}, indent=2, ensure_ascii=False))
        return 1

    slices_path.write_text(json.dumps(slices, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    updated: list[str] = []
    rig_path = char_dir / "rig.json"
    written_ids = {r["id"] for r in report if r.get("ok")}
    if args.update_rig and rig_path.exists():
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        for layer in rig.get("layers", []):
            lid = layer.get("id")
            # `--only <subset> --update-rig` must never overwrite untouched layers from stale history.
            if lid in written_ids and lid in slices:
                layer["bbox"] = slices[lid]["bbox"]
                layer["src"] = slices[lid]["src"]
                updated.append(lid)
        rig_path.write_text(json.dumps(rig, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    preview_path: str | None = None
    if args.preview and ctx.shape:
        h, w = ctx.shape
        canvas = on_background(np.zeros((h, w, 4), dtype=np.uint8)).astype(np.float32)
        for img, b in preview_layers:
            x0, y0 = b["x"], b["y"]
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(w, x0 + b["width"]), min(h, y0 + b["height"])
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            sub = img[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0].astype(np.float32)
            a = sub[:, :, 3:4] / 255.0
            canvas[sy0:sy1, sx0:sx1] = sub[:, :, :3] * a + canvas[sy0:sy1, sx0:sx1] * (1.0 - a)
        exp_dir = char_dir / "export"
        exp_dir.mkdir(parents=True, exist_ok=True)
        out_prev = exp_dir / "_slice_preview.png"
        Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(str(out_prev), format="PNG")
        preview_path = str(out_prev)

    missing_in_rig = (
        [r["id"] for r in report if r.get("ok") and r["id"] not in updated] if args.update_rig else []
    )
    ok_all = all(r["ok"] for r in report)
    print(
        json.dumps(
            {
                "ok": ok_all,
                "layers": report,
                "rigUpdated": updated,
                "notInRig": missing_in_rig,
                "warnings": ctx.warnings,
                **({"preview": preview_path} if preview_path else {}),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

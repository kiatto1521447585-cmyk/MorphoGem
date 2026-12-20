#!/usr/bin/env python3
"""Post-process raw normal / depth / sheen maps OR auto-bake 2.5D lighting maps (MIT License).

Outputs canvas-aligned lighting maps into `<character-dir>/lighting/`:
  * `normal_map.png`    Unit-normalized OpenGL tangent-space normals (R=+X right, G=+Y up,
                        B=+Z viewer). Outside the silhouette is strictly flat `(128, 128, 255)`.
  * `hair_flow.png`     Optional/auto-baked hair strand tangent map (R,G = unit image-space
                        strand tangent encoded in [0..255], B = hair coverage mask; outside
                        hair layers is `(128, 128, 0)`). Drives dual anisotropic hair sheen.
  * `specular_mask.png` R = gloss (uniform `--gloss`, `--gloss-mask`, or part-aware baked),
                        G = effect sheen (brightening diff from `--sheen-variant` or baked hair sheen),
                        B = rim curvature (`clip((1 - nz) * 1.8, 0, 1)`), masked by silhouette.
  * `depth_base.png`    Calibrated Z-depth for pose A (white = near, strictly 0 outside
                        silhouette; median depth inside `--focus-box` mapped to `--focus-depth`).
  * `depth_guard.png`   Calibrated Z-depth for alternate pose B when `--depth-b` is supplied.

Two workflows:
  1. AI-map post-processing: supply `--normal` (and optional `--depth`, `--bake-hair-flow`).
  2. Zero-AI procedural bake: supply `--bake-surface` to synthesize volume normals (EDT contour
     dome + subtle luminance/chroma relief), structure-tensor hair strand flow, material-aware
     specular mask, and layer-depth Z-map directly from `rig.json` + `layers/*.png` / `--base`.

Examples:
  python scripts/live2d/build_lighting.py --character-dir ./my-char \
      --normal generated/normal_map_raw.png --depth generated/depth_raw.png \
      --focus-box 640,160,260,220 --update-rig

  python scripts/live2d/build_lighting.py --character-dir ./my-char \
      --bake-surface --update-rig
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
from k2d_imaging import configure_stdio_utf8, extract_fg_alpha, load_rgb  # noqa: E402

HAIR_LAYER_RE = re.compile(
    r"(?:^|_)(?:hair|bangs|twintail|ponytail|ahoge|sidelock|backhair|fronthair)(?:$|_|\d)",
    re.IGNORECASE,
)
FACE_LAYER_RE = re.compile(r"(?:^|_)(?:face|face_base|head_base|ear)(?:$|_|\d)", re.IGNORECASE)
EYE_LAYER_RE = re.compile(r"(?:^|_)(?:eye|iris|pupil|sclera|highlight)(?:$|_|\d)", re.IGNORECASE)
MOUTH_LAYER_RE = re.compile(r"(?:^|_)(?:mouth|lip|tongue|tooth|teeth)(?:$|_|\d)", re.IGNORECASE)
DECAL_INHERIT_RE = re.compile(
    r"(?:^|_)(?:blush|cheek|brow|eyebrow|lash|eyelash|crease|nose|mouth|lip|tongue|tooth|teeth|tear|sweat)(?:$|_|\d)",
    re.IGNORECASE,
)


def _resolve_path(char_dir: Path, raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (char_dir / p)


def _safe_child(root: Path, rel: str) -> Path | None:
    if not isinstance(rel, str) or not rel.strip():
        return None
    if rel.startswith("/") or rel.startswith("\\") or ":" in rel:
        return None
    raw = root / rel
    try:
        resolved_root = root.resolve()
        resolved = raw.resolve()
        resolved.relative_to(resolved_root)
    except (OSError, ValueError):
        return None
    if raw.is_symlink():
        return None
    return resolved


def parse_box(s: str) -> tuple[int, int, int, int]:
    vals = [int(round(float(x))) for x in s.split(",")]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("box must be X,Y,W,H")
    return vals[0], vals[1], vals[2], vals[3]


def find_base(char_dir: Path) -> Path | None:
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = char_dir / f"generated/base_neutral.{ext}"
        if p.exists():
            return p
    return None


def load_base_and_fg(path: Path, bg_thresh: int = 244) -> tuple[np.ndarray, np.ndarray]:
    """Load base RGB and float32 [0,1] silhouette mask (respecting existing RGBA alpha if present)."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            if int(rgba[:, :, 3].min()) < 255:
                return rgba[:, :, :3].copy(), rgba[:, :, 3].astype(np.float32) / 255.0
    rgb = load_rgb(path)
    return rgb, extract_fg_alpha(rgb, bg_thresh=bg_thresh)


def load_sized(path: Path, size: tuple[int, int], gray: bool = False) -> np.ndarray:
    im = Image.open(path).convert("L" if gray else "RGB")
    if im.size != size:
        print(
            f"WARNING: {path.name} is {im.size}, resizing to {size} (regenerate at canvas size if possible)",
            file=sys.stderr,
        )
        im = im.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def calibrate_depth(
    raw: np.ndarray,
    fg: np.ndarray,
    focus: tuple[int, int, int, int] | None,
    focus_depth: float,
    max_depth: float,
) -> np.ndarray:
    if focus:
        x, y, bw, bh = focus
        h, w = raw.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        region = raw[y0:y1, x0:x1][fg[y0:y1, x0:x1] > 0.5]
    else:
        region = raw[fg > 0.5]
    med = float(np.median(region)) if region.size else 0.5
    cal = np.clip(raw * (focus_depth / max(0.25, med)), 0.0, max_depth)
    cal = cv2.GaussianBlur(cal, (5, 5), 1.0)
    # Hard zero outside the silhouette prevents background depth bleed and bokeh halos.
    cal *= (fg > 0.12).astype(np.float32)
    return np.clip(np.round(cal * 255.0), 0, 255).astype(np.uint8)


def _classify_layer_material(layer_id: str, group: str = "") -> tuple[str, float, float, float]:
    """Return `(kind, dome_strength, default_gloss, relief_weight)` for procedural surface baking."""
    tag = f"{layer_id} {group}"
    if HAIR_LAYER_RE.search(layer_id) or re.search(r"\bhair\b", group, re.IGNORECASE):
        return ("hair", 0.85, 0.68, 0.22)
    if EYE_LAYER_RE.search(layer_id):
        return ("eye", 0.65, 0.78, 0.05)
    if MOUTH_LAYER_RE.search(layer_id):
        return ("mouth", 0.45, 0.42, 0.05)
    if FACE_LAYER_RE.search(layer_id) or re.search(r"\bface\b|\bhead\b", tag, re.IGNORECASE):
        return ("face", 1.05, 0.24, 0.08)
    return ("body", 0.82, 0.42, 0.18)


def _load_resting_layers(char_dir: Path, rig: dict | None, w: int, h: int) -> list[dict]:
    """Load resting visible RGBA layers clipped safely to canvas `(w, h)` sorted by zIndex."""
    if not isinstance(rig, dict):
        return []
    raw_layers = rig.get("layers")
    if not isinstance(raw_layers, list):
        return []

    out: list[dict] = []
    for ldef in raw_layers:
        if not isinstance(ldef, dict):
            continue
        lid = str(ldef.get("id") or "").strip()
        src = ldef.get("src")
        if not lid or not isinstance(src, str):
            continue
        if ldef.get("defaultVisible") is False or ldef.get("stanceGroup") == "guard":
            continue
        try:
            def_op = float(ldef.get("defaultOpacity", 1.0))
        except (TypeError, ValueError):
            def_op = 1.0
        if def_op <= 0.05:
            continue
        p = _safe_child(char_dir, src)
        if p is None or not p.is_file():
            continue
        bbox = ldef.get("bbox")
        if not isinstance(bbox, dict):
            continue
        try:
            x0 = int(round(float(bbox.get("x", 0))))
            y0 = int(round(float(bbox.get("y", 0))))
            z_idx = float(ldef.get("zIndex", 0.0))
            depth = float(ldef.get("depth", 0.0))
        except (TypeError, ValueError):
            continue
        with Image.open(p) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        lh, lw = rgba.shape[:2]
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x0 + lw), min(h, y0 + lh)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        sub = rgba[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
        out.append({
            "id": lid,
            "group": str(ldef.get("group") or ""),
            "zIndex": z_idx,
            "depth": depth,
            "defaultOpacity": float(np.clip(def_op, 0.0, 1.0)),
            "sx0": sx0,
            "sy0": sy0,
            "sx1": sx1,
            "sy1": sy1,
            "rgba": sub,
        })
    out.sort(key=lambda item: item["zIndex"])
    return out


def _compute_edt_dome_normal_and_height(
    rgb_f32: np.ndarray,
    alpha_f32: np.ndarray,
    *,
    dome_strength: float,
    relief_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth OpenGL tangent normal `(H, W, 3)` and normalized dome height `(H, W)` from alpha EDT + RGB."""
    sh, sw = alpha_f32.shape[:2]
    fg_bin = (alpha_f32 >= 0.35).astype(np.uint8)
    if not bool(fg_bin.any()):
        n_flat = np.zeros((sh, sw, 3), dtype=np.float32)
        n_flat[:, :, 2] = 1.0
        return n_flat, np.zeros((sh, sw), dtype=np.float32)

    dist = cv2.distanceTransform(fg_bin, cv2.DIST_L2, 5).astype(np.float32)
    fg_vals = dist[fg_bin > 0]
    ref_r = max(8.0, float(np.percentile(fg_vals, 95)) * 1.15) if fg_vals.size else 16.0
    r_norm = np.clip(dist / ref_r, 0.0, 1.0)
    # Spherical cap height profile h(r) = sqrt(2r - r^2): smooth rounded volume with gentle apex
    dome = np.sqrt(np.clip(2.0 * r_norm - r_norm * r_norm, 0.0, 1.0)).astype(np.float32)
    blur_sigma = float(np.clip(min(sh, sw) * 0.025, 1.5, 9.0))
    dome_s = cv2.GaussianBlur(dome, (0, 0), blur_sigma)

    gx = cv2.Sobel(dome_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(dome_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    # Scale contour gradient relative to local part scale so edges roll smoothly to ~40-55 deg
    slope_scale = float(dome_strength) * float(np.clip(ref_r * 0.42, 4.0, 26.0))
    nx = -gx * slope_scale
    ny = gy * slope_scale  # OpenGL +Y is up while image y increases downward

    # Blend subtle luminance + chromatic relief so folds and strands catch light without noisy ink bevels
    if relief_weight > 0.001 and rgb_f32.shape[:2] == (sh, sw):
        luma = (0.299 * rgb_f32[:, :, 0] + 0.587 * rgb_f32[:, :, 1] + 0.114 * rgb_f32[:, :, 2]) / 255.0
        chroma = (np.max(rgb_f32, axis=2) - np.min(rgb_f32, axis=2)) / 255.0
        surf_sig = cv2.GaussianBlur(luma + 0.30 * chroma, (0, 0), 2.2)
        rgx = cv2.Sobel(surf_sig, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        rgy = cv2.Sobel(surf_sig, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        r_gain = float(relief_weight) * 3.2
        nx = nx - rgx * r_gain
        ny = ny + rgy * r_gain

    nx = np.clip(nx, -1.6, 1.6)
    ny = np.clip(ny, -1.6, 1.6)
    nz = np.ones((sh, sw), dtype=np.float32)
    n = np.dstack([nx, ny, nz])
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-5)
    n[:, :, 2] = np.maximum(n[:, :, 2], 0.22)
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-5)
    return n, dome_s


def bake_hair_flow_map(layers: list[dict], w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute canvas-aligned hair strand tangent map `(H, W, 3) uint8` and hair coverage `(H, W) float32`.

    Uses a smoothed structure tensor on hair layers (`hair_front`, `hair_back`, `hair_side_*`,
    `bangs`, `twintail_*`, `ahoge`). Encodes unit image-space tangent `(tx, ty)` in `R, G`
    and hair coverage mask in `B`. Non-hair pixels are strictly `(128, 128, 0)`.
    """
    hair_rgb = np.zeros((h, w, 3), dtype=np.float32)
    hair_a = np.zeros((h, w), dtype=np.float32)
    has_hair = False
    for item in layers:
        kind, _, _, _ = _classify_layer_material(item["id"], item["group"])
        if kind != "hair":
            continue
        has_hair = True
        sx0, sy0, sx1, sy1 = item["sx0"], item["sy0"], item["sx1"], item["sy1"]
        sub = item["rgba"]
        la = (sub[:, :, 3].astype(np.float32) / 255.0) * item["defaultOpacity"]
        lrgb = sub[:, :, :3].astype(np.float32)
        dst_rgb = hair_rgb[sy0:sy1, sx0:sx1]
        dst_a = hair_a[sy0:sy1, sx0:sx1]
        hair_rgb[sy0:sy1, sx0:sx1] = lrgb * la[:, :, None] + dst_rgb * (1.0 - la[:, :, None])
        hair_a[sy0:sy1, sx0:sx1] = la + dst_a * (1.0 - la)

    flow_u8 = np.zeros((h, w, 3), dtype=np.uint8)
    flow_u8[:, :, 0] = 128
    flow_u8[:, :, 1] = 128
    if not has_hair or float(hair_a.max()) <= 0.02:
        return flow_u8, hair_a

    # Un-premultiply hair RGB cleanly inside hair silhouette before gradient extraction
    safe_a = np.maximum(hair_a, 1e-4)
    unpremul = np.clip(hair_rgb / safe_a[:, :, None], 0.0, 255.0)
    luma = (0.299 * unpremul[:, :, 0] + 0.587 * unpremul[:, :, 1] + 0.114 * unpremul[:, :, 2]) / 255.0
    luma_s = cv2.GaussianBlur(luma, (0, 0), 1.4)

    ix = cv2.Sobel(luma_s, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(luma_s, cv2.CV_32F, 0, 1, ksize=3)
    # Suppress outer contour boundary spike so the silhouette rim doesn't dominate interior strand flow
    inner_hair = cv2.erode((hair_a >= 0.45).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    ix *= inner_hair
    iy *= inner_hair

    jxx = cv2.GaussianBlur(ix * ix, (0, 0), 4.5)
    jxy = cv2.GaussianBlur(ix * iy, (0, 0), 4.5)
    jyy = cv2.GaussianBlur(iy * iy, (0, 0), 4.5)

    # Gradient principal axis -> strand tangent is perpendicular (+pi/2)
    theta_grad = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    theta_tan = theta_grad + (np.pi * 0.5)
    tx = np.cos(theta_tan).astype(np.float32)
    ty = np.sin(theta_tan).astype(np.float32)

    # Canonical hemisphere orientation (prefer downward ty >= 0; horizontal prefers +x)
    flip = (ty < -1e-4) | ((np.abs(ty) <= 1e-4) & (tx < 0.0))
    tx = np.where(flip, -tx, tx)
    ty = np.where(flip, -ty, ty)

    # Blend flat/low-coherence anime hair patches smoothly toward natural downward gravity strand flow (0, 1)
    trace = jxx + jyy
    coherence = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / (trace + 1e-5)
    energy = np.clip(trace / (float(np.percentile(trace[hair_a > 0.3], 75)) + 1e-5), 0.0, 1.0) if bool((hair_a > 0.3).any()) else np.zeros_like(trace)
    conf = np.clip(coherence * energy, 0.0, 1.0)

    bx = tx * conf
    by = ty * conf + (1.0 - conf)
    bx = cv2.GaussianBlur(bx, (0, 0), 3.0)
    by = cv2.GaussianBlur(by, (0, 0), 3.0)
    blen = np.maximum(np.sqrt(bx * bx + by * by), 1e-5)
    bx /= blen
    by /= blen

    mask = hair_a > 0.02
    r_ch = np.clip(np.round((bx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    g_ch = np.clip(np.round((by * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    b_ch = np.clip(np.round(np.clip(hair_a, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    flow_u8[:, :, 0] = np.where(mask, r_ch, 128)
    flow_u8[:, :, 1] = np.where(mask, g_ch, 128)
    flow_u8[:, :, 2] = np.where(mask, b_ch, 0)
    return flow_u8, hair_a


def bake_surface_maps(
    layers: list[dict],
    base_rgb: np.ndarray,
    fg: np.ndarray,
    *,
    gloss_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize `(normal_f32, gloss_f32, sheen_f32, raw_depth_f32, hair_flow_u8)` with zero AI inputs."""
    h, w = fg.shape[:2]
    if not layers:
        # Standalone fallback when only a flat portrait master (`--base`) is available
        n_full, dome_full = _compute_edt_dome_normal_and_height(
            base_rgb.astype(np.float32), fg, dome_strength=0.92, relief_weight=0.16
        )
        gloss = np.full((h, w), float(np.clip(0.45 * gloss_scale, 0.0, 1.0)), dtype=np.float32) * fg
        sheen = np.zeros((h, w), dtype=np.float32)
        depth_raw = np.clip(0.35 + 0.50 * dome_full, 0.0, 1.0) * fg
        flow_u8 = np.zeros((h, w, 3), dtype=np.uint8)
        flow_u8[:, :, 0] = 128
        flow_u8[:, :, 1] = 128
        return n_full, gloss, sheen, depth_raw, flow_u8

    n_acc = np.zeros((h, w, 3), dtype=np.float32)
    n_acc[:, :, 2] = 1.0
    gloss_acc = np.zeros((h, w), dtype=np.float32)
    sheen_acc = np.zeros((h, w), dtype=np.float32)
    depth_acc = np.zeros((h, w), dtype=np.float32)
    cov_acc = np.zeros((h, w), dtype=np.float32)

    depths = [item["depth"] for item in layers]
    d_min = min(depths) if depths else -0.5
    d_max = max(depths) if depths else 0.5
    d_span = max(1e-4, d_max - d_min)

    for item in layers:
        sx0, sy0, sx1, sy1 = item["sx0"], item["sy0"], item["sx1"], item["sy1"]
        sub = item["rgba"]
        la = (sub[:, :, 3].astype(np.float32) / 255.0) * item["defaultOpacity"]
        if float(la.max()) <= 0.01:
            continue
        kind, dome_str, part_gloss, relief_w = _classify_layer_material(item["id"], item["group"])
        is_decal = bool(DECAL_INHERIT_RE.search(item["id"]))

        if is_decal:
            # Decals (blush, brows, lashes, mouth) inherit underlying face dome normal to prevent bump halos
            part_n = n_acc[sy0:sy1, sx0:sx1]
            dome_h = np.full(la.shape, 0.72, dtype=np.float32)
        else:
            part_n, dome_h = _compute_edt_dome_normal_and_height(
                sub[:, :, :3].astype(np.float32),
                la,
                dome_strength=dome_str,
                relief_weight=relief_w,
            )

        a3 = la[:, :, None]
        if not is_decal:
            n_acc[sy0:sy1, sx0:sx1] = part_n * a3 + n_acc[sy0:sy1, sx0:sx1] * (1.0 - a3)

        g_val = float(np.clip(part_gloss * gloss_scale, 0.0, 1.0))
        gloss_acc[sy0:sy1, sx0:sx1] = g_val * la + gloss_acc[sy0:sy1, sx0:sx1] * (1.0 - la)

        if kind == "hair":
            # Soft crown sheen band on upper-middle hair volume
            sheen_local = np.clip(dome_h * 0.45, 0.0, 0.55)
            sheen_acc[sy0:sy1, sx0:sx1] = sheen_local * la + sheen_acc[sy0:sy1, sx0:sx1] * (1.0 - la)
        else:
            sheen_acc[sy0:sy1, sx0:sx1] = sheen_acc[sy0:sy1, sx0:sx1] * (1.0 - la)

        # Combine semantic layer z-depth with per-part EDT dome volume
        d_norm = float(np.clip((item["depth"] - d_min) / d_span, 0.0, 1.0))
        d_local = np.clip(0.28 + 0.48 * d_norm + 0.22 * dome_h, 0.0, 1.0)
        depth_acc[sy0:sy1, sx0:sx1] = d_local * la + depth_acc[sy0:sy1, sx0:sx1] * (1.0 - la)
        cov_acc[sy0:sy1, sx0:sx1] = la + cov_acc[sy0:sy1, sx0:sx1] * (1.0 - la)

    # Gentle cross-part normal feathering so boundaries between hair/face/torso transition smoothly
    n_acc[:, :, 0] = cv2.GaussianBlur(n_acc[:, :, 0], (0, 0), 1.4)
    n_acc[:, :, 1] = cv2.GaussianBlur(n_acc[:, :, 1], (0, 0), 1.4)
    n_acc[:, :, 2] = np.maximum(cv2.GaussianBlur(n_acc[:, :, 2], (0, 0), 1.4), 0.20)
    n_acc /= np.maximum(np.linalg.norm(n_acc, axis=2, keepdims=True), 1e-5)

    flow_u8, _ = bake_hair_flow_map(layers, w, h)
    return n_acc, gloss_acc, sheen_acc, depth_acc, flow_u8


def _composite_layers_as_base(layers: list[dict], w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite resting layers over white when `base_neutral.*` is absent in `--bake-surface` mode."""
    rgb = np.full((h, w, 3), 255.0, dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)
    for item in layers:
        sx0, sy0, sx1, sy1 = item["sx0"], item["sy0"], item["sx1"], item["sy1"]
        sub = item["rgba"]
        la = (sub[:, :, 3].astype(np.float32) / 255.0) * item["defaultOpacity"]
        lrgb = sub[:, :, :3].astype(np.float32)
        rgb[sy0:sy1, sx0:sx1] = lrgb * la[:, :, None] + rgb[sy0:sy1, sx0:sx1] * (1.0 - la[:, :, None])
        alpha[sy0:sy1, sx0:sx1] = la + alpha[sy0:sy1, sx0:sx1] * (1.0 - la)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8), np.clip(alpha, 0.0, 1.0)


def main() -> int:
    configure_stdio_utf8()
    ap = argparse.ArgumentParser(
        description="Build normalized normal_map, hair_flow, specular_mask, and calibrated depth maps.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--character-dir", required=True, type=Path, help="Character folder")
    ap.add_argument("--normal", help="Raw normal map path (relative to character-dir or absolute)")
    ap.add_argument(
        "--bake-surface",
        action="store_true",
        help="Synthesize normal_map, hair_flow, specular_mask, and depth_base with zero AI maps",
    )
    ap.add_argument(
        "--bake-hair-flow",
        action="store_true",
        help="Also synthesize lighting/hair_flow.png strand tangent map alongside an AI --normal map",
    )
    ap.add_argument("--depth", help="Raw depth map for default pose (white = near)")
    ap.add_argument("--depth-b", help="Raw depth map for alternate pose B")
    ap.add_argument("--base", help="Silhouette source for default pose (default: generated/base_neutral.*)")
    ap.add_argument("--base-b", help="Silhouette source for pose B (default: --base)")
    ap.add_argument("--focus-box", type=parse_box, help="X,Y,W,H region whose median depth maps to --focus-depth")
    ap.add_argument("--focus-depth", type=float, default=0.76, help="Calibrated focus depth 0..1 (default 0.76)")
    ap.add_argument("--max-depth", type=float, default=0.90, help="Depth ceiling 0..1 for pose A (default 0.90)")
    ap.add_argument("--gloss", type=float, default=0.45, help="Uniform gloss 0..1 when no --gloss-mask")
    ap.add_argument("--gloss-mask", help="Grayscale gloss mask (white = glossy)")
    ap.add_argument("--sheen-variant", help="Variant image whose brightening vs base drives sheen (G)")
    ap.add_argument("--bg-threshold", type=int, default=244, help="White background threshold (default 244)")
    ap.add_argument("--update-rig", action="store_true", help="Write rig.json lighting paths")
    args = ap.parse_args()

    if not args.normal and not args.bake_surface:
        print(json.dumps({"ok": False, "error": "either --normal or --bake-surface is required"}, ensure_ascii=False))
        return 1

    cd = args.character_dir
    rig_path = cd / "rig.json"
    rig_data: dict | None = None
    if rig_path.exists():
        try:
            loaded_rig = json.loads(rig_path.read_text(encoding="utf-8"))
            if isinstance(loaded_rig, dict):
                rig_data = loaded_rig
        except (OSError, json.JSONDecodeError) as exc:
            print(json.dumps({"ok": False, "error": f"failed to parse rig.json: {exc}"}, ensure_ascii=False))
            return 1

    base_path = _resolve_path(cd, args.base) if args.base else find_base(cd)
    resting_layers: list[dict] = []

    if base_path is not None and base_path.exists():
        base, fg = load_base_and_fg(base_path, bg_thresh=args.bg_threshold)
        h, w = base.shape[:2]
        if rig_data is not None and isinstance(rig_data.get("canvas"), dict):
            cv_ = rig_data["canvas"]
            if (int(cv_["width"]), int(cv_["height"])) != (w, h):
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "error": f"base {w}x{h} != rig canvas {cv_['width']}x{cv_['height']}",
                        },
                        ensure_ascii=False,
                    )
                )
                return 1
        if args.bake_surface or args.bake_hair_flow:
            resting_layers = _load_resting_layers(cd, rig_data, w, h)
    elif args.bake_surface and rig_data is not None and isinstance(rig_data.get("canvas"), dict):
        w = int(rig_data["canvas"]["width"])
        h = int(rig_data["canvas"]["height"])
        resting_layers = _load_resting_layers(cd, rig_data, w, h)
        if not resting_layers:
            print(json.dumps({"ok": False, "error": "no base image and no resting rig layers found"}, ensure_ascii=False))
            return 1
        base, fg = _composite_layers_as_base(resting_layers, w, h)
    else:
        print(json.dumps({"ok": False, "error": "base image not found; pass --base"}, ensure_ascii=False))
        return 1

    if args.normal:
        normal_path = _resolve_path(cd, args.normal)
        if not normal_path.exists():
            print(json.dumps({"ok": False, "error": f"normal map not found: {normal_path}"}, ensure_ascii=False))
            return 1
    else:
        normal_path = None

    out = cd / "lighting"
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}

    baked_gloss: np.ndarray | None = None
    baked_sheen: np.ndarray | None = None
    baked_depth: np.ndarray | None = None
    flow_u8: np.ndarray | None = None

    # 1. Unit-normalized OpenGL tangent-space normal map, strictly (128, 128, 255) outside silhouette
    if normal_path is not None:
        n = load_sized(normal_path, (w, h)) * 2.0 - 1.0
        n[:, :, 2] = np.maximum(n[:, :, 2], 0.15)
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-5)
        if args.bake_hair_flow and resting_layers:
            flow_u8, _ = bake_hair_flow_map(resting_layers, w, h)
    else:
        gloss_scale = float(np.clip(args.gloss / 0.45, 0.25, 2.0))
        n, baked_gloss, baked_sheen, baked_depth, flow_u8 = bake_surface_maps(
            resting_layers, base, fg, gloss_scale=gloss_scale
        )

    flat = np.zeros_like(n)
    flat[:, :, 2] = 1.0
    n = n * fg[:, :, None] + flat * (1.0 - fg[:, :, None])
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-5)

    normal_u8 = np.clip(np.round((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    outside = fg <= 0.004
    normal_u8[outside] = (128, 128, 255)
    Image.fromarray(normal_u8, "RGB").save(str(out / "normal_map.png"), format="PNG")
    result["normalMap"] = "lighting/normal_map.png"

    # 1b. Optional / auto-baked hair strand flow map (R,G = unit strand tangent, B = hair mask)
    if flow_u8 is not None:
        Image.fromarray(flow_u8, "RGB").save(str(out / "hair_flow.png"), format="PNG")
        result["hairFlowMap"] = "lighting/hair_flow.png"

    # 2. Specular mask (R=gloss, G=sheen, B=rim)
    if args.gloss_mask:
        gloss = load_sized(_resolve_path(cd, args.gloss_mask), (w, h), gray=True)
    elif baked_gloss is not None:
        gloss = baked_gloss
    else:
        gloss = np.full((h, w), float(np.clip(args.gloss, 0.0, 1.0)), dtype=np.float32)
    gloss *= fg

    sheen = baked_sheen.copy() if baked_sheen is not None else np.zeros((h, w), dtype=np.float32)
    if args.sheen_variant:
        var = load_sized(_resolve_path(cd, args.sheen_variant), (w, h)) * 255.0
        b_f32 = base.astype(np.float32)
        diff = np.abs(var - b_f32).mean(axis=2)
        bright = var.mean(axis=2) - b_f32.mean(axis=2)
        sheen = np.clip((diff - 10.0) / 28.0, 0.0, 1.0) * np.clip((bright + 12.0) / 26.0, 0.0, 1.0)
        sheen = cv2.GaussianBlur(sheen, (3, 3), 0.6)
    sheen *= fg

    rim = np.clip((1.0 - n[:, :, 2]) * 1.8, 0.0, 1.0) * fg
    spec = np.dstack([gloss, sheen, rim])
    Image.fromarray(np.clip(np.round(spec * 255.0), 0, 255).astype(np.uint8), "RGB").save(
        str(out / "specular_mask.png"), format="PNG"
    )
    result["specularMask"] = "lighting/specular_mask.png"

    # 3. Calibrated Z-depth maps (white = near, 0 outside silhouette)
    if args.depth:
        depth_path = _resolve_path(cd, args.depth)
        if not depth_path.exists():
            print(json.dumps({"ok": False, "error": f"depth map not found: {depth_path}"}, ensure_ascii=False))
            return 1
        d_base = calibrate_depth(
            load_sized(depth_path, (w, h), gray=True), fg, args.focus_box, args.focus_depth, args.max_depth
        )
        Image.fromarray(d_base, "L").convert("RGB").save(str(out / "depth_base.png"), format="PNG")
        result["depthMapBase"] = "lighting/depth_base.png"
    elif baked_depth is not None:
        d_base = calibrate_depth(baked_depth, fg, args.focus_box, args.focus_depth, args.max_depth)
        Image.fromarray(d_base, "L").convert("RGB").save(str(out / "depth_base.png"), format="PNG")
        result["depthMapBase"] = "lighting/depth_base.png"

    if args.depth_b:
        depth_b_path = _resolve_path(cd, args.depth_b)
        if not depth_b_path.exists():
            print(json.dumps({"ok": False, "error": f"depth-b map not found: {depth_b_path}"}, ensure_ascii=False))
            return 1
        fg_b = fg
        if args.base_b:
            _, fg_b = load_base_and_fg(_resolve_path(cd, args.base_b), bg_thresh=args.bg_threshold)
        d_guard = calibrate_depth(
            load_sized(depth_b_path, (w, h), gray=True), fg_b, args.focus_box, args.focus_depth, 1.0
        )
        Image.fromarray(d_guard, "L").convert("RGB").save(str(out / "depth_guard.png"), format="PNG")
        result["depthMapGuard"] = "lighting/depth_guard.png"

    lighting_meta = {"canvas": {"width": w, "height": h}, "mode": "baked" if args.bake_surface else "raw", **result}
    (out / "lighting.json").write_text(
        json.dumps(lighting_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if args.update_rig and rig_path.exists():
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        rig["lighting"] = {**(rig.get("lighting") or {}), **result}
        rig_path.write_text(json.dumps(rig, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {"ok": True, "mode": lighting_meta["mode"], "lighting": result, "canvas": [w, h]},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

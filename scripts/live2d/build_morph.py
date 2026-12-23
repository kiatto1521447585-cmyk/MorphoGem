#!/usr/bin/env python3
"""Build a multi-view optical-flow morph bundle (`multiview/head_morph.json`) (MIT License).

Compatible with Kinetic2D Rig Contract v1.0 and MorphoGem 3D viewport multi-view renders.
Supports up to 9 views (`front` + any subset of `left`, `right`, `up`, `down`,
`up_left`, `up_right`, `down_left`, `down_right`).

For each non-front view, computes:
  * `fwdFlow`: front -> view displacement sampled on `(cols + 1) x (rows + 1)` mesh vertices
  * `revFlow`: view  -> front displacement sampled on the same mesh grid

Flow estimation:
  * With `--landmarks` AND SciPy installed: thin-plate-spline (TPS) prior from matched landmarks
    + clamped OpenCV DIS optical-flow residual (locks eyes, nose, mouth, and silhouette).
  * Without landmarks, OR when SciPy is unavailable (graceful degradation): OpenCV DIS optical flow.

Accepts both standard Kinetic2D CLI (`--views front=...,left=...,right=... --bbox X,Y,W,H`)
and MorphoGem 3D-viewport convenience options (`--bbox auto` or individual `--front`/`--left`/
`--right`/`--up`/`--down` flags with absolute or relative paths).

Examples:
  python scripts/live2d/build_morph.py --character-dir ./my-char --bbox 600,80,420,520 \
      --views front=generated/base_neutral.png,left=generated/view_left.png,right=generated/view_right.png \
      --landmarks ./my-char/multiview/landmarks.json --baked face_base,hair_front \
      --overlay eye_l,eye_r,mouth --update-rig

  python scripts/live2d/build_morph.py --character-dir ./my-char --bbox auto \
      --front D:/renders/head_front.png --left D:/renders/head_left.png --right D:/renders/head_right.png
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
    configure_stdio_utf8,
    decontaminate_white,
    extract_fg_alpha,
    load_rgb,
    on_background,
)

VIEW_KEYS = ["left", "right", "up", "down", "up_left", "up_right", "down_left", "down_right"]
DIAGONAL_PAIRS = [("left", "up"), ("left", "down"), ("right", "up"), ("right", "down")]
HAIR_OVERLAY_RE = re.compile(
    r"^(hair_front|hair_back|front_hair|back_hair|bangs|ahoge|hair_side_|side_hair_)", re.IGNORECASE
)


def _resolve_path(char_dir: Path, raw: str) -> Path:
    p = Path(raw.strip())
    return p if p.is_absolute() else (char_dir / p)


def parse_bbox_opt(s: str) -> tuple[int, int, int, int] | None:
    if s.strip().lower() == "auto":
        return None
    vals = [int(round(float(x))) for x in s.split(",")]
    if len(vals) != 4 or vals[2] <= 0 or vals[3] <= 0:
        raise argparse.ArgumentTypeError("bbox must be 'auto' or X,Y,W,H with positive width/height")
    return vals[0], vals[1], vals[2], vals[3]


def parse_grid(s: str) -> tuple[int, int]:
    parts = s.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("grid must be COLSxROWS, e.g. 22x26")
    cols, rows = int(parts[0]), int(parts[1])
    if cols < 1 or rows < 1:
        raise argparse.ArgumentTypeError("grid cols and rows must be >= 1")
    return cols, rows


def _extract_raw_alpha(path: Path, bg_thresh: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return (rgb_u8, alpha_f32, had_source_alpha) for an image."""
    with Image.open(path) as im:
        has_alpha = False
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            if int(rgba[:, :, 3].min()) < 255:
                has_alpha = True
                return rgba[:, :, :3].copy(), rgba[:, :, 3].astype(np.float32) / 255.0, True
            rgb = rgba[:, :, :3].copy()
        else:
            rgb = load_rgb(path)
    return rgb, extract_fg_alpha(rgb, bg_thresh), has_alpha


def compute_auto_bbox(views: dict[str, Path], bg_thresh: int, pad: int = 4) -> tuple[int, int, int, int]:
    """Compute union non-empty foreground bbox across all full-canvas views."""
    x0_min, y0_min = None, None
    x1_max, y1_max = None, None
    canvas_w, canvas_h = None, None

    for name, path in views.items():
        rgb, alpha, _ = _extract_raw_alpha(path, bg_thresh)
        h, w = rgb.shape[:2]
        if canvas_w is None:
            canvas_w, canvas_h = w, h
        elif (w, h) != (canvas_w, canvas_h):
            raise ValueError(
                f"auto bbox requires all views to share canvas size; {name} is {w}x{h} != {canvas_w}x{canvas_h}"
            )
        ys, xs = np.where(alpha >= (16.0 / 255.0))
        if len(xs) == 0:
            continue
        vx0, vx1 = int(xs.min()), int(xs.max()) + 1
        vy0, vy1 = int(ys.min()), int(ys.max()) + 1
        x0_min = vx0 if x0_min is None else min(x0_min, vx0)
        y0_min = vy0 if y0_min is None else min(y0_min, vy0)
        x1_max = vx1 if x1_max is None else max(x1_max, vx1)
        y1_max = vy1 if y1_max is None else max(y1_max, vy1)

    if x0_min is None or canvas_w is None or canvas_h is None:
        raise ValueError("no opaque pixels found in any view for auto bbox")

    bx0 = max(0, x0_min - pad)
    by0 = max(0, y0_min - pad)
    bx1 = min(canvas_w, x1_max + pad)
    by1 = min(canvas_h, y1_max + pad)
    return bx0, by0, max(1, bx1 - bx0), max(1, by1 - by0)


def load_view(path: Path, bbox: tuple[int, int, int, int], poly: list | None, bg_thresh: int) -> np.ndarray:
    x0, y0, bw, bh = bbox
    full_rgb, full_alpha, has_alpha = _extract_raw_alpha(path, bg_thresh)
    h, w = full_rgb.shape[:2]
    if (w, h) == (bw, bh):
        rgb = full_rgb
        alpha = full_alpha
    else:
        if x0 < 0 or y0 < 0 or x0 + bw > w or y0 + bh > h:
            raise ValueError(f"bbox {bbox} exceeds image {w}x{h} for {path}")
        rgb = full_rgb[y0 : y0 + bh, x0 : x0 + bw].copy()
        alpha = full_alpha[y0 : y0 + bh, x0 : x0 + bw].copy()

    if poly:
        m = np.zeros((bh, bw), dtype=np.float32)
        cv2.fillPoly(m, [np.array(poly, dtype=np.int32)], 1.0, lineType=cv2.LINE_AA)
        alpha *= cv2.GaussianBlur(m, (3, 3), 0.75)

    color = rgb if has_alpha else decontaminate_white(rgb, alpha)
    return np.dstack([color, np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)])


def to_gray(rgba: np.ndarray) -> np.ndarray:
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = rgba[:, :, :3].astype(np.float32) * a + 32.0 * (1.0 - a)
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def dis_flow(src_gray: np.ndarray, dst_gray: np.ndarray) -> np.ndarray:
    if hasattr(cv2, "DISOpticalFlow_create"):
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    else:
        dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setPatchSize(10)
    dis.setPatchStride(3)
    dis.setGradientDescentIterations(24)
    dis.setVariationalRefinementIterations(6)
    return dis.calc(src_gray, dst_gray, None).astype(np.float32)


def compute_flow(
    src: np.ndarray,
    dst: np.ndarray,
    lm_src: list | None,
    lm_dst: list | None,
    max_flow: float,
    residual_clamp: float,
    allow_scipy: bool = True,
    tps_only: bool = False,
    tps_smoothing: float = 0.75,
) -> tuple[np.ndarray, str]:
    """Compute displacement field in `src` coords: pixel p in `src` moves to `p + flow(p)` in `dst`.

    Returns `(flow_hw2, method)` where `method` is `"tps+dis"`, `"tps"`, `"dis"`, or `"dis_fallback"`.
    When `tps_only=True` and landmarks + SciPy are available, skips the DIS residual overlay and
    returns the pure smooth C-infinity thin-plate-spline warp (`"tps"`).
    """
    h, w = src.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    use_tps = bool(lm_src and lm_dst and allow_scipy)
    method = "dis"
    if use_tps:
        try:
            from scipy.interpolate import RBFInterpolator  # optional dependency

            corners = [(0.0, 0.0), (w - 1.0, 0.0), (0.0, h - 1.0), (w - 1.0, h - 1.0)]
            ps = np.array([tuple(p) for p in lm_src] + corners, dtype=np.float64)
            pd = np.array([tuple(p) for p in lm_dst] + corners, dtype=np.float64)
            disp = pd - ps
            grid = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
            smooth_val = max(0.0, float(tps_smoothing))

            def tps(pts: np.ndarray, vals: np.ndarray) -> np.ndarray:
                return (
                    RBFInterpolator(pts, vals, kernel="thin_plate_spline", smoothing=smooth_val)(grid)
                    .reshape(h, w)
                    .astype(np.float32)
                )

            base_fx, base_fy = tps(ps, disp[:, 0]), tps(ps, disp[:, 1])
            if tps_only:
                flow = np.dstack([base_fx, base_fy])
                method = "tps"
            else:
                inv_fx, inv_fy = tps(pd, -disp[:, 0]), tps(pd, -disp[:, 1])
                warped = cv2.remap(
                    src,
                    xx + inv_fx,
                    yy + inv_fy,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0, 0),
                )
                res = np.clip(dis_flow(to_gray(warped), to_gray(dst)), -residual_clamp, residual_clamp)
                res[:, :, 0] = cv2.GaussianBlur(res[:, :, 0], (9, 9), 2.2)
                res[:, :, 1] = cv2.GaussianBlur(res[:, :, 1], (9, 9), 2.2)
                # Residual lives in dst coords; sample back to src coords at p + base(p).
                rx = cv2.remap(res[:, :, 0], xx + base_fx, yy + base_fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                ry = cv2.remap(res[:, :, 1], xx + base_fx, yy + base_fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                flow = np.dstack([base_fx + rx, base_fy + ry])
                method = "tps+dis"
        except ImportError:
            method = "dis_fallback"
            flow = dis_flow(to_gray(src), to_gray(dst))
            flow[:, :, 0] = cv2.GaussianBlur(flow[:, :, 0], (15, 15), 4.0)
            flow[:, :, 1] = cv2.GaussianBlur(flow[:, :, 1], (15, 15), 4.0)
    else:
        if lm_src and lm_dst and not allow_scipy:
            method = "dis_fallback"
        flow = dis_flow(to_gray(src), to_gray(dst))
        flow[:, :, 0] = cv2.GaussianBlur(flow[:, :, 0], (15, 15), 4.0)
        flow[:, :, 1] = cv2.GaussianBlur(flow[:, :, 1], (15, 15), 4.0)

    flow[:, :, 0] = cv2.GaussianBlur(flow[:, :, 0], (5, 5), 1.2)
    flow[:, :, 1] = cv2.GaussianBlur(flow[:, :, 1], (5, 5), 1.2)
    return np.clip(flow, -max_flow, max_flow), method


def sample_grid(flow: np.ndarray, cols: int, rows: int) -> list[float]:
    h, w = flow.shape[:2]
    out: list[float] = []
    for r in range(rows + 1):
        py = min(h - 1, int(round(r / rows * (h - 1))))
        for c in range(cols + 1):
            px = min(w - 1, int(round(c / cols * (w - 1))))
            out.extend([round(float(flow[py, px, 0]), 2), round(float(flow[py, px, 1]), 2)])
    return out


def compute_grid_metrics(
    sampled_flow: list[float], cols: int, rows: int, bbox_w: float, bbox_h: float
) -> dict[str, float]:
    """Compute normalized triangle Jacobian determinant & internal discrete Laplacian on a sampled grid.

    `sampled_flow` is the flattened `(cols+1)*(rows+1)*2` displacement array (pixels) in bbox space.
    - `minJacobianDet`: minimum area-weighted determinant of the two triangles per quad relative to
      the rest grid (values <= 0 indicate local mesh folding/inversion).
    - `maxLaplacianPx`: maximum magnitude of the discrete Laplacian of the displacement field at
      interior grid vertices (pixels).
    """
    dx = float(bbox_w) / max(1, cols)
    dy = float(bbox_h) / max(1, rows)
    f = np.asarray(sampled_flow, dtype=np.float64).reshape(rows + 1, cols + 1, 2)
    xs = np.arange(cols + 1, dtype=np.float64)[None, :] * dx + f[:, :, 0]
    ys = np.arange(rows + 1, dtype=np.float64)[:, None] * dy + f[:, :, 1]
    unit_area = max(1e-9, dx * dy)
    min_det = float("inf")
    for r in range(rows):
        for c in range(cols):
            x00, y00 = xs[r, c], ys[r, c]
            x10, y10 = xs[r, c + 1], ys[r, c + 1]
            x01, y01 = xs[r + 1, c], ys[r + 1, c]
            x11, y11 = xs[r + 1, c + 1], ys[r + 1, c + 1]
            d1 = ((x10 - x00) * (y01 - y00) - (y10 - y00) * (x01 - x00)) / unit_area
            d2 = ((x11 - x10) * (y01 - y10) - (y11 - y10) * (x01 - x10)) / unit_area
            if d1 < min_det:
                min_det = d1
            if d2 < min_det:
                min_det = d2
    if not np.isfinite(min_det):
        min_det = 1.0
    if rows >= 3 and cols >= 3:
        lap = 4.0 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:]
        max_lap = float(np.hypot(lap[:, :, 0], lap[:, :, 1]).max())
    else:
        max_lap = 0.0
    return {"minJacobianDet": round(float(min_det), 4), "maxLaplacianPx": round(max_lap, 4)}


def warp_rgba(rgba: np.ndarray, flow: np.ndarray, t: float) -> np.ndarray:
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(
        rgba,
        xx - t * flow[:, :, 0],
        yy - t * flow[:, :, 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def build_ear_verify_strip(
    front_rgba: np.ndarray,
    cardinal_mids: dict[str, np.ndarray],
    target_width: int,
    front_landmarks: list | None = None,
    zoom: int = 3,
) -> tuple[np.ndarray | None, list[str]]:
    """Render a 4-way (left/right/up/down) 50%-blend 3x double-ear close-up inspection strip.

    Exposes ear/cheek double-image ghosting at 50/50 mid-turn and mid-nod poses directly inside
    `export/_<prefix>_morph_verify.png`.
    """
    dirs = [d for d in ("left", "right", "up", "down") if d in cardinal_mids]
    if not dirs:
        return None, []

    bh, bw = front_rgba.shape[:2]
    ys, xs = np.where(front_rgba[:, :, 3] >= 16)
    if len(xs) > 0:
        fx0, fx1 = int(xs.min()), int(xs.max()) + 1
        fy0, fy1 = int(ys.min()), int(ys.max()) + 1
    else:
        fx0, fy0, fx1, fy1 = 0, 0, bw, bh
    fw = max(1, fx1 - fx0)
    fh = max(1, fy1 - fy0)

    n_slots = len(dirs)
    total_w = max(int(target_width), n_slots * 24)
    slot_w = max(24, total_w // n_slots)
    z = max(1, int(zoom))

    # Size each ear crop so both ears fit side-by-side at true 3x zoom whenever slot width permits.
    max_ear_w_for_z = max(4, (slot_w - 14) // (2 * z))
    ear_w = min(bw, max(6, min(max_ear_w_for_z, int(round(fw * 0.22)))))
    ear_h = min(bh, max(8, int(round(fh * 0.36))))

    lx_c = fx0 + int(round(fw * 0.08))
    rx_c = fx1 - int(round(fw * 0.08))
    ly_c = fy0 + int(round(fh * 0.52))
    ry_c = ly_c

    if front_landmarks and len(front_landmarks) >= 4:
        pts = np.asarray(front_landmarks, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] >= 2:
            y_ok = (pts[:, 1] >= fy0 + fh * 0.22) & (pts[:, 1] <= fy0 + fh * 0.82)
            left_pts = pts[y_ok & (pts[:, 0] <= fx0 + fw * 0.26)]
            right_pts = pts[y_ok & (pts[:, 0] >= fx1 - fw * 0.26)]
            if len(left_pts) >= 2:
                lx_c = int(round(float(np.median(left_pts[:, 0]))))
                ly_c = int(round(float(np.median(left_pts[:, 1]))))
            if len(right_pts) >= 2:
                rx_c = int(round(float(np.median(right_pts[:, 0]))))
                ry_c = int(round(float(np.median(right_pts[:, 1]))))

    def _clamp_box(cx: int, cy: int) -> tuple[int, int]:
        x0 = max(0, min(bw - ear_w, cx - ear_w // 2))
        y0 = max(0, min(bh - ear_h, cy - ear_h // 2))
        return x0, y0

    lx0, ly0 = _clamp_box(lx_c, ly_c)
    rx0, ry0 = _clamp_box(rx_c, ry_c)

    zoom_w = ear_w * z
    zoom_h = ear_h * z
    gap = 4
    if 2 * zoom_w + gap + 8 > slot_w:
        scale = max(0.1, (slot_w - gap - 8) / float(2 * ear_w))
        zoom_w = max(2, int(round(ear_w * scale)))
        zoom_h = max(2, int(round(ear_h * scale)))

    banner_h = 26
    label_h = 20
    pad_y = 8
    strip_h = banner_h + label_h + zoom_h + pad_y * 2
    strip = np.full((strip_h, total_w, 3), (18, 22, 32), dtype=np.uint8)
    strip[:banner_h, :] = (26, 33, 48)
    strip[banner_h - 1 : banner_h, :] = (56, 72, 102)

    title = f"50% Blend Double-Ear {z}x Verify Strip: " + " / ".join(d.upper() for d in dirs)
    cv2.putText(strip, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)

    for idx, d in enumerate(dirs):
        sx = idx * slot_w
        if idx > 0:
            strip[banner_h:, sx : sx + 1] = (52, 66, 92)
        mid_bg = on_background(cardinal_mids[d])
        l_crop = mid_bg[ly0 : ly0 + ear_h, lx0 : lx0 + ear_w]
        r_crop = mid_bg[ry0 : ry0 + ear_h, rx0 : rx0 + ear_w]
        l_up = cv2.resize(l_crop, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)
        r_up = cv2.resize(r_crop, (zoom_w, zoom_h), interpolation=cv2.INTER_NEAREST)

        pair_w = zoom_w * 2 + gap
        px0 = sx + max(2, (slot_w - pair_w) // 2)
        py0 = banner_h + label_h + pad_y
        label = f"{d.upper()} 50% (L|R {z}x)"
        cv2.putText(
            strip,
            label,
            (sx + 8, banner_h + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (148, 197, 255),
            1,
            cv2.LINE_AA,
        )
        if px0 + zoom_w <= total_w and py0 + zoom_h <= strip_h:
            strip[py0 : py0 + zoom_h, px0 : px0 + zoom_w] = l_up
        rx_dst = px0 + zoom_w + gap
        if rx_dst + zoom_w <= total_w and py0 + zoom_h <= strip_h:
            strip[py0 : py0 + zoom_h, rx_dst : rx_dst + zoom_w] = r_up
        div_x = px0 + zoom_w + gap // 2
        if 0 <= div_x < total_w:
            strip[py0 : py0 + zoom_h, div_x : min(total_w, div_x + 1)] = (72, 88, 118)

    return strip, dirs


def _collect_views(args: argparse.Namespace, char_dir: Path) -> dict[str, Path]:
    views: dict[str, Path] = {}
    if args.views:
        for item in args.views.split(","):
            if not item.strip():
                continue
            name, sep, raw = item.partition("=")
            if not sep:
                raise ValueError(f"invalid --views entry {item!r}; expected name=path")
            name = name.strip()
            if name != "front" and name not in VIEW_KEYS:
                raise ValueError(f"unknown view name {name!r}")
            views[name] = _resolve_path(char_dir, raw)

    # Individual view CLI flags (convenient for MorphoGem 3D viewport renders)
    flag_map = {
        "front": args.front,
        "left": args.left,
        "right": args.right,
        "up": args.up,
        "down": args.down,
        "up_left": args.up_left,
        "up_right": args.up_right,
        "down_left": args.down_left,
        "down_right": args.down_right,
    }
    for name, raw in flag_map.items():
        if raw:
            views[name] = _resolve_path(char_dir, raw)

    return views


def main() -> int:
    configure_stdio_utf8()
    ap = argparse.ArgumentParser(
        description="Build multiview/head_morph.json (multi-view optical-flow morph bundle).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--character-dir", required=True, type=Path, help="Character folder")
    ap.add_argument(
        "--bbox",
        default="auto",
        type=parse_bbox_opt,
        help="Shared region X,Y,W,H in canvas px, or 'auto' to compute union foreground bbox (default auto)",
    )
    ap.add_argument(
        "--views",
        default="",
        help=f"Comma list name=path (relative to character-dir or absolute). Names: front,{','.join(VIEW_KEYS)}",
    )
    ap.add_argument("--front", default="", help="Optional direct path for front view")
    ap.add_argument("--left", default="", help="Optional direct path for left view")
    ap.add_argument("--right", default="", help="Optional direct path for right view")
    ap.add_argument("--up", default="", help="Optional direct path for up view")
    ap.add_argument("--down", default="", help="Optional direct path for down view")
    ap.add_argument("--up-left", dest="up_left", default="", help="Optional direct path for up_left view")
    ap.add_argument("--up-right", dest="up_right", default="", help="Optional direct path for up_right view")
    ap.add_argument("--down-left", dest="down_left", default="", help="Optional direct path for down_left view")
    ap.add_argument("--down-right", dest="down_right", default="", help="Optional direct path for down_right view")
    ap.add_argument("--landmarks", type=Path, help="landmarks.json (local bbox coords, same count/order per view)")
    ap.add_argument("--masks", type=Path, help="JSON {view: [[x,y],...]} polygon cut per view (local coords)")
    ap.add_argument("--grid", type=parse_grid, default=(22, 26), help="Mesh cols x rows (default 22x26)")
    ap.add_argument("--bone", default="head", help="Bone id carrying the morph (default head)")
    ap.add_argument("--baked", default="", help="Comma layer ids baked into view images (hidden while morphing)")
    ap.add_argument("--overlay", default="", help="Comma layer ids kept live on top and shifted with the morph")
    ap.add_argument("--max-flow", type=float, default=52.0, help="Clamp displacement in px (default 52)")
    ap.add_argument("--residual-clamp", type=float, default=7.0, help="Clamp DIS residual in px (default 7)")
    ap.add_argument(
        "--tps-only",
        action="store_true",
        help="Use pure C-infinity TPS displacement only (skip DIS residual overlay) when landmarks + SciPy exist",
    )
    ap.add_argument(
        "--tps-smoothing",
        type=float,
        default=0.75,
        help="TPS RBFInterpolator smoothing when --landmarks is supplied (default 0.75; lower e.g. 0.25 locks tight ear/jaw contours)",
    )
    ap.add_argument("--bg-threshold", type=int, default=244, help="White background threshold (default 244)")
    ap.add_argument("--prefix", default="head", help="Output file prefix (default head -> head_morph.json)")
    ap.add_argument("--update-rig", action="store_true", help="Write rig.json multiViewHead path")
    ap.add_argument("--no-verify-sheet", action="store_true", help="Skip writing export/_<prefix>_morph_verify.png")
    args = ap.parse_args()

    char_dir = args.character_dir
    try:
        views = _collect_views(args, char_dir)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1

    if "front" not in views or len(views) < 2:
        print(json.dumps({"ok": False, "error": "need 'front' plus at least one other view"}, ensure_ascii=False))
        return 1

    missing = [f"{k}={p}" for k, p in views.items() if not p.exists()]
    if missing:
        print(json.dumps({"ok": False, "error": f"missing view images: {missing}"}, ensure_ascii=False))
        return 1

    if not np.isfinite(args.tps_smoothing) or args.tps_smoothing < 0.0:
        print(json.dumps({"ok": False, "error": "--tps-smoothing must be a finite number >= 0"}, ensure_ascii=False))
        return 1

    baked_layers = [s.strip() for s in args.baked.split(",") if s.strip()]
    overlay_layers = [s.strip() for s in args.overlay.split(",") if s.strip()]
    if set(baked_layers) & set(overlay_layers):
        print(json.dumps({"ok": False, "error": "--baked and --overlay must not overlap"}, ensure_ascii=False))
        return 1

    landmarks: dict = json.loads(args.landmarks.read_text(encoding="utf-8")) if args.landmarks else {}
    masks: dict = json.loads(args.masks.read_text(encoding="utf-8")) if args.masks else {}

    scipy_available = True
    warnings: list[str] = []
    if landmarks:
        counts = {k: len(v) for k, v in landmarks.items()}
        if len(set(counts.values())) > 1:
            print(json.dumps({"ok": False, "error": f"landmark counts differ per view: {counts}"}, ensure_ascii=False))
            return 1
        try:
            import scipy.interpolate  # noqa: F401
        except ImportError:
            scipy_available = False
            msg = "SciPy is not installed; falling back from landmark TPS+DIS to OpenCV DIS optical flow."
            warnings.append(msg)
            print(f"WARNING: {msg}", file=sys.stderr)

    tps_only_effective = bool(args.tps_only and landmarks and scipy_available)
    if args.tps_only:
        if not landmarks:
            msg = "--tps-only requested but --landmarks was not supplied; falling back to OpenCV DIS optical flow."
            warnings.append(msg)
            print(f"WARNING: {msg}", file=sys.stderr)
        elif not scipy_available:
            msg = "--tps-only requested but SciPy is unavailable; falling back to OpenCV DIS optical flow."
            warnings.append(msg)
            print(f"WARNING: {msg}", file=sys.stderr)

    for ol in overlay_layers:
        if HAIR_OVERLAY_RE.search(ol):
            msg = (
                f"overlay layer '{ol}' looks like hair: putting hair in --overlay overrides the engine's native "
                "3D spherical hair-crown morph and may shear/distort from bare-head optical-flow extrapolation. "
                "Keep hair in --baked and use a dedicated nose overlay instead."
            )
            warnings.append(msg)
            print(f"WARNING: {msg}", file=sys.stderr)

    try:
        bbox = args.bbox if args.bbox is not None else compute_auto_bbox(views, args.bg_threshold)
        cut = {name: load_view(path, bbox, masks.get(name), args.bg_threshold) for name, path in views.items()}
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1

    out_dir = char_dir / "multiview"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols, rows = args.grid
    for name, rgba in cut.items():
        Image.fromarray(rgba, mode="RGBA").save(str(out_dir / f"{args.prefix}_{name}.png"), format="PNG")

    front = cut["front"]
    view_data: dict = {}
    verify_rows: list[np.ndarray] = []
    cardinal_mids: dict[str, np.ndarray] = {}
    stats: dict = {}
    sampled_fwd: dict[str, list[float]] = {}
    for name, target in cut.items():
        if name == "front":
            continue
        lf, lt = landmarks.get("front"), landmarks.get(name)
        fwd, method = compute_flow(
            front,
            target,
            lf,
            lt,
            args.max_flow,
            args.residual_clamp,
            allow_scipy=scipy_available,
            tps_only=tps_only_effective,
            tps_smoothing=args.tps_smoothing,
        )
        rev, _ = compute_flow(
            target,
            front,
            lt,
            lf,
            args.max_flow,
            args.residual_clamp,
            allow_scipy=scipy_available,
            tps_only=tps_only_effective,
            tps_smoothing=args.tps_smoothing,
        )
        fwd_grid = sample_grid(fwd, cols, rows)
        sampled_fwd[name] = fwd_grid
        view_data[name] = {
            "src": f"multiview/{args.prefix}_{name}.png",
            "fwdFlow": fwd_grid,
            "revFlow": sample_grid(rev, cols, rows),
        }
        mid = warp_rgba(front, fwd, 0.5).astype(np.float32) * 0.5 + warp_rgba(target, rev, 0.5).astype(np.float32) * 0.5
        mid_u8 = np.clip(mid, 0, 255).astype(np.uint8)
        if name in ("left", "right", "up", "down"):
            cardinal_mids[name] = mid_u8
        err = float(np.abs(to_gray(warp_rgba(front, fwd, 1.0)).astype(np.float32) - to_gray(target)).mean())
        metrics = compute_grid_metrics(fwd_grid, cols, rows, bbox[2], bbox[3])
        if metrics["minJacobianDet"] <= 0:
            msg = (
                f"view '{name}' mesh has inverted/folded quads: minJacobianDet={metrics['minJacobianDet']} <= 0. "
                "Increase --grid density, smooth landmarks, or try --tps-only."
            )
            warnings.append(msg)
            print(f"WARNING: {msg}", file=sys.stderr)
        stats[name] = {
            "roundTripGrayMAE": round(err, 2),
            "maxFlowPx": round(float(np.abs(fwd).max()), 1),
            "landmarks": bool(lf and lt and scipy_available),
            "flowMethod": method,
            "minJacobianDet": metrics["minJacobianDet"],
            "maxLaplacianPx": metrics["maxLaplacianPx"],
        }
        verify_rows.append(np.hstack([on_background(front), on_background(mid_u8), on_background(target)]))

    diagonals: dict[str, dict[str, float]] = {}
    for vh, vv in DIAGONAL_PAIRS:
        if vh in sampled_fwd and vv in sampled_fwd:
            blended = [0.5 * a + 0.5 * b for a, b in zip(sampled_fwd[vh], sampled_fwd[vv])]
            dkey = f"{vh}+{vv}"
            dmetrics = compute_grid_metrics(blended, cols, rows, bbox[2], bbox[3])
            diagonals[dkey] = dmetrics
            if dmetrics["minJacobianDet"] <= 0:
                msg = (
                    f"diagonal combination '{dkey}' has inverted/folded quads: "
                    f"minJacobianDet={dmetrics['minJacobianDet']} <= 0. Reduce head-turn flow or smooth landmarks."
                )
                warnings.append(msg)
                print(f"WARNING: {msg}", file=sys.stderr)

    sheet_path: str | None = None
    ear_strip_dirs: list[str] = []
    if not args.no_verify_sheet and verify_rows:
        strip_w = int(verify_rows[0].shape[1])
        ear_strip, ear_strip_dirs = build_ear_verify_strip(
            front,
            cardinal_mids,
            strip_w,
            front_landmarks=landmarks.get("front"),
            zoom=3,
        )
        all_rows = list(verify_rows)
        if ear_strip is not None and ear_strip.shape[1] == strip_w:
            all_rows.append(ear_strip)
        sp = char_dir / "export" / f"_{args.prefix}_morph_verify.png"
        sp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(all_rows)).save(str(sp), format="PNG")
        sheet_path = str(sp)

    x0, y0, bw, bh = bbox
    bundle = {
        "version": "1.0",
        "boneId": args.bone,
        "bbox": {"x": x0, "y": y0, "width": bw, "height": bh},
        "meshGrid": [cols, rows],
        "frontSrc": f"multiview/{args.prefix}_front.png",
        "views": view_data,
        "bakedLayers": baked_layers,
        "overlayLayers": overlay_layers,
    }
    bundle_path = out_dir / f"{args.prefix}_morph.json"
    bundle_path.write_text(json.dumps(bundle, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    rel = bundle_path.relative_to(char_dir).as_posix()
    if args.update_rig and (char_dir / "rig.json").exists():
        rig_path = char_dir / "rig.json"
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        rig["multiViewHead"] = rel
        rig_path.write_text(json.dumps(rig, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "bundle": rel,
                "bbox": bundle["bbox"],
                "sizeKB": round(bundle_path.stat().st_size / 1024.0, 1),
                "grid": [cols, rows],
                "tpsSmoothing": float(args.tps_smoothing),
                "scipyAvailable": scipy_available,
                "warnings": warnings,
                "views": stats,
                "diagonals": diagonals,
                **(
                    {"earVerifyStrip": {"directions": ear_strip_dirs, "zoom": 3, "includedInVerifySheet": True}}
                    if sheet_path and ear_strip_dirs
                    else {}
                ),
                **({"verifySheet": sheet_path} if sheet_path else {}),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

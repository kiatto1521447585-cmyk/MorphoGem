#!/usr/bin/env python3
"""MorphoGem 2.5D/Live2D Shared Imaging Helpers (MIT License, Kinetic2D Contract v1.0).

Not a standalone CLI. Imported by sibling scripts in `scripts/live2d/`:
`slice_layers.py`, `build_morph.py`, `build_lighting.py`, `align_check.py`, `audit_rig.py`.

All images are handled as NumPy uint8 arrays in RGB or straight (non-premultiplied) RGBA order.
Alpha masks passed between helpers are float32 in [0.0, 1.0].
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def configure_stdio_utf8() -> None:
    """Force UTF-8 stdout/stderr on Windows so JSON output never garbles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_rgb(path: Path | str) -> np.ndarray:
    """Load any image as HxWx3 uint8 RGB. Transparent pixels are composited onto pure white."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def load_rgba(path: Path | str) -> np.ndarray:
    """Load any image as HxWx4 uint8 straight RGBA."""
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8).copy()


def has_meaningful_alpha(path: Path | str) -> bool:
    """Return True if the source file carries real transparency (alpha < 255)."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            return bool(int(arr[:, :, 3].min()) < 255)
    return False


def save_rgba(rgba: np.ndarray, path: Path | str) -> None:
    """Save HxWx4 uint8 straight RGBA image to PNG, creating parent folders if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(str(out), format="PNG", optimize=True)


def extract_fg_alpha(rgb: np.ndarray, bg_thresh: int = 244) -> np.ndarray:
    """Compute soft [0, 1] foreground alpha for art on a pure white background.

    Only near-white regions connected to the image border are treated as background,
    so enclosed white areas (eye whites, teeth, white clothing, and trapped cavities)
    remain opaque. Use `punch_cavities` to remove trapped background cavities cleanly.
    """
    is_white = np.all(rgb > bg_thresh, axis=2)
    _, labels = cv2.connectedComponents(is_white.astype(np.uint8), connectivity=4)
    border = np.unique(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )
    border = border[border != 0]
    hard_bg = np.isin(labels, border) & is_white
    hard_fg = ~hard_bg

    fg_u8 = hard_fg.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(fg_u8, kernel)
    dilated = cv2.dilate(fg_u8, kernel)
    band = (dilated > 0) & (eroded == 0)

    alpha = fg_u8.astype(np.float32)
    min_ch = rgb.min(axis=2).astype(np.float32)
    est = np.clip((252.0 - min_ch) / 68.0, 0.0, 1.0)
    alpha[band] = np.where(hard_fg[band], np.maximum(est[band], 0.35), est[band] * 0.85)
    alpha[hard_bg & ~band] = 0.0
    smooth = cv2.GaussianBlur(alpha, (3, 3), 0.65)
    alpha[band] = smooth[band]
    return np.clip(alpha, 0.0, 1.0)


_NAMED_CHROMA_COLORS: dict[str, tuple[int, int, int]] = {
    "blue": (0, 0, 255),
    "green": (0, 255, 0),
    "magenta": (255, 0, 255),
    "cyan": (0, 255, 255),
    "red": (255, 0, 0),
    "white": (255, 255, 255),
}


def parse_hex_rgb(color: object) -> tuple[int, int, int]:
    """Parse a named chroma screen ('blue'/'green'/'magenta'), '#RRGGBB'/'#RGB', or [r, g, b]."""
    if isinstance(color, str):
        s = color.strip().lower()
        if s in _NAMED_CHROMA_COLORS:
            return _NAMED_CHROMA_COLORS[s]
        if s.startswith("#"):
            hx = s[1:]
            if len(hx) == 3 and all(c in "0123456789abcdef" for c in hx):
                return (int(hx[0] * 2, 16), int(hx[1] * 2, 16), int(hx[2] * 2, 16))
            if len(hx) == 6 and all(c in "0123456789abcdef" for c in hx):
                return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        raise ValueError(f"invalid chroma color {color!r}; expected 'blue'|'green'|'magenta', '#RRGGBB', or [r,g,b]")
    if isinstance(color, (list, tuple)) and len(color) == 3:
        vals: list[int] = []
        for v in color:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ValueError(f"invalid RGB channel {v!r} in chroma color {color!r}")
            fv = float(v)
            if not np.isfinite(fv) or fv < 0.0 or fv > 255.0:
                raise ValueError(f"RGB channel out of 0..255 in chroma color {color!r}")
            vals.append(int(round(fv)))
        return (vals[0], vals[1], vals[2])
    raise ValueError(f"invalid chroma color {color!r}")


def detect_border_chroma_color(rgb: np.ndarray, border_px: int = 2) -> tuple[int, int, int]:
    """Estimate the dominant chroma screen RGB from the 4 outer border strips of an image."""
    h, w = rgb.shape[:2]
    b = max(1, min(int(border_px), h // 2, w // 2))
    strips = np.concatenate(
        [
            rgb[:b, :, :].reshape(-1, 3),
            rgb[h - b :, :, :].reshape(-1, 3),
            rgb[:, :b, :].reshape(-1, 3),
            rgb[:, w - b :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(strips, axis=0)
    return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))


def _classify_chroma_screen(key_rgb: tuple[int, int, int]) -> tuple[str, float]:
    """Classify dominant primary/secondary key screen ('blue'|'green'|'magenta'|'generic') and strength."""
    kr, kg, kb = float(key_rgb[0]), float(key_rgb[1]), float(key_rgb[2])
    if kb >= 160.0 and (kb - max(kr, kg)) >= 70.0:
        return "blue", max(1.0, kb - max(kr, kg))
    if kg >= 160.0 and (kg - max(kr, kb)) >= 70.0:
        return "green", max(1.0, kg - max(kr, kb))
    if kr >= 160.0 and kb >= 160.0 and (min(kr, kb) - kg) >= 70.0:
        return "magenta", max(1.0, min(kr, kb) - kg)
    return "generic", 1.0


def extract_chroma_alpha(
    rgb: np.ndarray,
    key_rgb: tuple[int, int, int],
    *,
    tol_low: float = 38.0,
    tol_high: float = 92.0,
    border_flood: bool = True,
) -> np.ndarray:
    """Compute soft [0, 1] foreground alpha for artwork on a solid chroma-key backdrop.

    Ideal for white hair, white hats, white collars, and white striped clothing where a
    pure-white backdrop collides with foreground art. Uses border-connected flood fill so
    interior clothing/eye colors matching the screen key remain 100% opaque, and physical
    key-channel spill alpha along the narrow outer anti-aliased transition band.
    """
    if tol_low < 0.0 or tol_high <= tol_low:
        raise ValueError(f"chroma tolerances must satisfy 0 <= tol_low < tol_high, got ({tol_low}, {tol_high})")
    src = rgb.astype(np.float32)
    k = np.array(key_rgb, dtype=np.float32)
    dist = np.linalg.norm(src - k[None, None, :], axis=2)

    is_key = dist <= float(tol_low)
    if border_flood:
        _, labels = cv2.connectedComponents(is_key.astype(np.uint8), connectivity=4)
        border = np.unique(
            np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
        )
        border = border[border != 0]
        hard_bg = np.isin(labels, border) & is_key
    else:
        hard_bg = is_key
    hard_fg = ~hard_bg

    fg_u8 = hard_fg.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(fg_u8, kernel)
    dilated = cv2.dilate(fg_u8, kernel)
    band = (dilated > 0) & (eroded == 0)

    screen_kind, key_strength = _classify_chroma_screen(key_rgb)
    if screen_kind == "blue":
        spill = np.maximum(0.0, src[:, :, 2] - np.maximum(src[:, :, 0], src[:, :, 1]))
        est = np.clip(1.0 - spill / key_strength, 0.0, 1.0)
    elif screen_kind == "green":
        spill = np.maximum(0.0, src[:, :, 1] - np.maximum(src[:, :, 0], src[:, :, 2]))
        est = np.clip(1.0 - spill / key_strength, 0.0, 1.0)
    elif screen_kind == "magenta":
        spill = np.maximum(0.0, np.minimum(src[:, :, 0], src[:, :, 2]) - src[:, :, 1])
        est = np.clip(1.0 - spill / key_strength, 0.0, 1.0)
    else:
        est = np.clip((dist - float(tol_low)) / max(1.0, float(tol_high) - float(tol_low)), 0.0, 1.0)

    alpha = fg_u8.astype(np.float32)
    alpha[band] = np.where(hard_fg[band], est[band], est[band] * 0.85)
    alpha[hard_bg & ~band] = 0.0
    # Clear isolated 1px chroma residual pixels adjacent to hard_bg that still have tiny est
    alpha = np.where(alpha < 0.02, 0.0, alpha)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def decontaminate_chroma(
    rgb: np.ndarray,
    alpha: np.ndarray,
    key_rgb: tuple[int, int, int],
    *,
    opaque_at: float = 0.92,
    despill_strength: float = 0.85,
    edge_despill_px: int = 3,
) -> np.ndarray:
    """Remove chroma-key backdrop color from semi-transparent edges + suppress rim color spill.

    1. Unmixes semi-transparent boundary pixels `(src - (1 - a) * key_rgb) / a` and blends
       towards nearest opaque foreground RGB via distance transform.
    2. Suppresses residual key-screen color spill (`despill`) strictly within `edge_despill_px`
       of transparency so interior blue/green eyes or clothing keep 100% original hue.
    3. Bleeds nearest opaque foreground RGB into fully transparent pixels for halo-free filtering.
    """
    src = rgb.astype(np.float32)
    k = np.array(key_rgb, dtype=np.float32)
    opaque = (alpha >= float(opaque_at)).astype(np.uint8)
    if int(opaque.sum()) == 0:
        return rgb.copy()
    _, labels = cv2.distanceTransformWithLabels(
        1 - opaque, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    oy, ox = np.where(opaque > 0)
    idx = np.clip(labels - 1, 0, len(oy) - 1)
    nearest = src[oy[idx], ox[idx]]

    a3 = alpha[:, :, None]
    unmixed = np.clip((src - (1.0 - a3) * k[None, None, :]) / np.maximum(a3, 0.08), 0.0, 255.0)
    w_near = np.clip((float(opaque_at) - alpha) / 0.85, 0.0, 1.0)[:, :, None] * 0.45 + 0.12
    blended = nearest * w_near + unmixed * (1.0 - w_near)

    out = src.copy()
    edge = (alpha > 0.01) & (alpha < float(opaque_at))
    out[edge] = blended[edge]

    # Localized outer-rim spill suppression (never modifies deep interior pixels!)
    ds = float(np.clip(despill_strength, 0.0, 1.0))
    px_r = max(0, int(edge_despill_px))
    if ds > 0.0 and px_r > 0:
        screen_kind, _ = _classify_chroma_screen(key_rgb)
        if screen_kind != "generic":
            trans = (alpha < float(opaque_at)).astype(np.uint8)
            rad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (px_r * 2 + 1, px_r * 2 + 1))
            rim = (cv2.dilate(trans, rad_k) > 0) & (alpha > 0.01)
            if bool(rim.any()):
                r_c, g_c, b_c = out[:, :, 0], out[:, :, 1], out[:, :, 2]
                if screen_kind == "blue":
                    excess = np.maximum(0.0, b_c - np.maximum(r_c, g_c))
                    out[rim, 2] = np.clip(b_c[rim] - ds * excess[rim], 0.0, 255.0)
                elif screen_kind == "green":
                    excess = np.maximum(0.0, g_c - np.maximum(r_c, b_c))
                    out[rim, 1] = np.clip(g_c[rim] - ds * excess[rim], 0.0, 255.0)
                elif screen_kind == "magenta":
                    excess = np.maximum(0.0, np.minimum(r_c, b_c) - g_c)
                    out[rim, 0] = np.clip(r_c[rim] - ds * excess[rim], 0.0, 255.0)
                    out[rim, 2] = np.clip(b_c[rim] - ds * excess[rim], 0.0, 255.0)

    # Re-bleed despilled opaque colors into transparent pixels
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    clear = alpha <= 0.01
    if bool(clear.any()):
        nearest_clean = out_u8[oy[idx], ox[idx]]
        out_u8[clear] = nearest_clean[clear]
    return out_u8


def punch_chroma_cavities(
    rgb: np.ndarray,
    alpha: np.ndarray,
    key_rgb: tuple[int, int, int],
    *,
    tol_low: float = 42.0,
    min_area: int = 64,
    keep: np.ndarray | None = None,
    rois: list[tuple[int, int, int, int]] | None = None,
    max_area: int | None = None,
) -> tuple[np.ndarray, int]:
    """Punch enclosed chroma-key background holes (e.g. trapped blue/green pockets inside white ribbons)."""
    src = rgb.astype(np.float32)
    k = np.array(key_rgb, dtype=np.float32)
    dist = np.linalg.norm(src - k[None, None, :], axis=2)
    cand = (dist <= float(tol_low)) & (alpha > 0.5)
    roi_mask = _normalize_cavity_rois(rois, alpha.shape[:2])
    if roi_mask is not None:
        cand &= roi_mask
    if keep is not None:
        cand &= ~keep
    area_cap: int | None = None
    if max_area is not None:
        if isinstance(max_area, bool) or not isinstance(max_area, (int, np.integer)) or int(max_area) <= 0:
            raise ValueError("punch_chroma_cavities: 'max_area' must be a positive integer")
        area_cap = int(max_area)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=4)
    out = alpha.copy()
    punched = 0
    hole = np.zeros(alpha.shape, dtype=np.uint8)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        if area_cap is not None and area > area_cap:
            continue
        hole[labels == i] = 1
        punched += 1
    if punched:
        grown = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        soft = cv2.GaussianBlur(grown.astype(np.float32), (3, 3), 0.7)
        modified = np.where(hole > 0, 0.0, np.where(soft > 0, np.minimum(out, 1.0 - soft * 0.75), out))
        out = np.where(roi_mask, modified, out) if roi_mask is not None else modified
    return out.astype(np.float32), punched


def decontaminate_white(rgb: np.ndarray, alpha: np.ndarray, opaque_at: float = 0.92) -> np.ndarray:
    """Remove white-background contamination from semi-transparent edge pixels.

    Unmixes foreground color from white, blends with the nearest fully opaque pixel
    color via distance transform, and bleeds the nearest opaque color into fully
    transparent pixels for halo-free GPU/texture filtering. Returns straight RGB.
    """
    src = rgb.astype(np.float32)
    opaque = (alpha >= opaque_at).astype(np.uint8)
    if int(opaque.sum()) == 0:
        return rgb.copy()
    _, labels = cv2.distanceTransformWithLabels(
        1 - opaque, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    oy, ox = np.where(opaque > 0)
    # DIST_LABEL_PIXEL numbers zero pixels in row-major scan order, matching np.where.
    idx = np.clip(labels - 1, 0, len(oy) - 1)
    nearest = src[oy[idx], ox[idx]]

    a3 = alpha[:, :, None]
    unmixed = np.clip((src - (1.0 - a3) * 255.0) / np.maximum(a3, 0.08), 0.0, 255.0)
    w_near = np.clip((opaque_at - alpha) / 0.85, 0.0, 1.0)[:, :, None] * 0.65 + 0.25
    blended = nearest * w_near + unmixed * (1.0 - w_near)

    out = src.copy()
    edge = (alpha > 0.01) & (alpha < opaque_at)
    out[edge] = blended[edge]
    clear = alpha <= 0.01
    out[clear] = nearest[clear]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


_DISK1_OFFSETS = tuple(
    (dy, dx, dy * dy + dx * dx)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dy != 0 or dx != 0)
)
_DISK1_KERNEL = np.ones((3, 3), dtype=np.uint8)
_DISK2_OFFSETS = tuple(
    (dy, dx, dy * dy + dx * dx)
    for dy in range(-2, 3)
    for dx in range(-2, 3)
    if 0 < (dy * dy + dx * dx) <= 4
)
_DISK2_KERNEL = np.array(
    [[1 if (dy * dy + dx * dx) <= 4 else 0 for dx in range(-2, 3)] for dy in range(-2, 3)],
    dtype=np.uint8,
)


def dehalo_white_outer_edge(
    rgba: np.ndarray,
    *,
    alpha_min: int = 148,
    neutral_lum: float = 140.0,
    neutral_sat: float = 48.0,
    tinted_lum: float = 150.0,
    tinted_sat: float = 85.0,
    neutral_dark_delta: float = 24.0,
    tinted_dark_delta: float = 60.0,
    dark_outline_lum: float = 65.0,
    dark_outline_sat: float = 95.0,
    dark_outline_max_edge_lum: float = 68.0,
    dark_outline_min_delta: float = 28.0,
    dark_outline_edge_alpha: int = 48,
    protect_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Convert residual outer-edge white/pink/mid-gray halo beads into smooth anti-aliased lineart.

    Mirrors the Studio pixel-editor `alphaClean` White-to-Alpha tiers:
      - Neutral outer white/light-gray fringe (`lum > 140 && sat < 48`) within 2px of transparency
        (`alpha <= 16`) requires a darker opaque neighbor (`na >= 180 && lum - nLum >= 24`).
      - Tinted/warm outer fringe (`lum > 150 && sat < 85`) within 2px of transparency requires a
        clearly darker inner lineart neighbor (`na >= 180 && lum - nLum >= 60`).
      - Strict outermost 1px dark-outline mid-gray burr tier (`lum > 65 && sat < 95`, 8-adjacent to
        outer transparency/soft AA `alpha <= dark_outline_edge_alpha`): searches only 8-neighbors
        for genuine dark lineart `E` (`na >= 180 && nLum < 68 && lum - nLum >= 28`) and inverts
        physical White-to-Alpha: `t_white = clamp((lum - nLum) / max(1, 255 - nLum), 0, 0.96)`,
        `outRGB = E`, `outA = round(ca * (1 - t_white))`. Never expands to 2px depth, so 2px thin
        lineart cannot be eaten into interior fills.
      - Optional boolean `protect_mask` exempts feathered interior seams or protected regions.

    Returns `(cleaned_rgba, modified_pixel_count)`.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"dehalo_white_outer_edge expects HxWx4 RGBA array, got {getattr(rgba, 'shape', None)}")

    h, w = rgba.shape[:2]
    out = rgba.copy()
    a = rgba[:, :, 3]
    prot = None
    if protect_mask is not None:
        if protect_mask.shape[:2] != (h, w):
            raise ValueError(f"protect_mask shape {protect_mask.shape} does not match {(h, w)}")
        prot = protect_mask.astype(bool)

    zero_a = (a <= 16).astype(np.uint8)
    strict_bg = (a <= int(dark_outline_edge_alpha)).astype(np.uint8)
    if not bool(zero_a.any()) and not bool(strict_bg.any()):
        return out, 0

    rgb_f = rgba[:, :, :3].astype(np.float32)
    lum = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    sat = rgb_f.max(axis=2) - rgb_f.min(axis=2)

    near_zero = cv2.dilate(zero_a, _DISK2_KERNEL) > 0 if bool(zero_a.any()) else np.zeros((h, w), dtype=bool)
    outer = (a >= int(alpha_min)) & near_zero
    if prot is not None:
        outer &= ~prot

    neutral = outer & (lum > float(neutral_lum)) & (sat < float(neutral_sat))
    tinted = outer & (~neutral) & (lum > float(tinted_lum)) & (sat < float(tinted_sat))
    cand = neutral | tinted

    strict_1px = (cv2.dilate(strict_bg, _DISK1_KERNEL) > 0) & (a >= int(alpha_min)) if bool(strict_bg.any()) else np.zeros((h, w), dtype=bool)
    if prot is not None:
        strict_1px &= ~prot
    dark_cand = strict_1px & (~cand) & (lum > float(dark_outline_lum)) & (sat < float(dark_outline_sat))

    if not bool(cand.any()) and not bool(dark_cand.any()):
        return out, 0

    cleaned_mask = np.zeros((h, w), dtype=bool)
    modified = 0

    if bool(cand.any()):
        ys, xs = np.nonzero(cand)
        is_tinted = tinted[ys, xs]
        lum_c = lum[ys, xs]
        ca_c = a[ys, xs].astype(np.float32)
        min_delta = np.where(is_tinted, float(tinted_dark_delta), float(neutral_dark_delta))

        er = np.zeros(ys.size, dtype=np.float32)
        eg = np.zeros(ys.size, dtype=np.float32)
        eb = np.zeros(ys.size, dtype=np.float32)
        w_sum = np.zeros(ys.size, dtype=np.float32)

        for dy, dx, nd2 in _DISK2_OFFSETS:
            ny = ys + dy
            nx = xs + dx
            inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            if not bool(inb.any()):
                continue
            idx = np.nonzero(inb)[0]
            ny_v = ny[idx]
            nx_v = nx[idx]
            na = a[ny_v, nx_v].astype(np.float32)
            n_lum = lum[ny_v, nx_v]
            n_sat = sat[ny_v, nx_v]
            delta = lum_c[idx] - n_lum
            ok = (
                (na >= 180.0)
                & (delta >= min_delta[idx])
                & ~((n_lum > float(neutral_lum)) & (n_sat < float(neutral_sat)))
                & ~(is_tinted[idx] & (n_lum > float(tinted_lum)) & (n_sat < float(tinted_sat)))
            )
            if not bool(ok.any()):
                continue
            k = idx[ok]
            ny_k = ny[k]
            nx_k = nx[k]
            nw = (a[ny_k, nx_k].astype(np.float32) / 255.0) * (lum_c[k] - lum[ny_k, nx_k]) / float(nd2)
            er[k] += rgb_f[ny_k, nx_k, 0] * nw
            eg[k] += rgb_f[ny_k, nx_k, 1] * nw
            eb[k] += rgb_f[ny_k, nx_k, 2] * nw
            w_sum[k] += nw

        hit = w_sum > 0.0
        if bool(hit.any()):
            hy = ys[hit]
            hx = xs[hit]
            ws = w_sum[hit]
            er_h = er[hit] / ws
            eg_h = eg[hit] / ws
            eb_h = eb[hit] / ws
            lum_edge = 0.299 * er_h + 0.587 * eg_h + 0.114 * eb_h
            cov = np.clip((255.0 - lum_c[hit]) / np.maximum(32.0, 255.0 - lum_edge), 0.0, 1.0)
            out_a = np.clip(np.round(ca_c[hit] * cov), 0, 255).astype(np.uint8)

            out[hy, hx, 0] = np.clip(np.round(er_h), 0, 255).astype(np.uint8)
            out[hy, hx, 1] = np.clip(np.round(eg_h), 0, 255).astype(np.uint8)
            out[hy, hx, 2] = np.clip(np.round(eb_h), 0, 255).astype(np.uint8)
            out[hy, hx, 3] = out_a
            cleaned_mask[hy, hx] = True
            modified += int(hy.size)

    if bool(dark_cand.any()):
        dys, dxs = np.nonzero(dark_cand)
        lum_d = lum[dys, dxs]
        ca_d = a[dys, dxs].astype(np.float32)

        best_d2 = np.full(dys.size, 99, dtype=np.int32)
        best_lum = np.full(dys.size, 999.0, dtype=np.float32)
        best_r = np.zeros(dys.size, dtype=np.float32)
        best_g = np.zeros(dys.size, dtype=np.float32)
        best_b = np.zeros(dys.size, dtype=np.float32)

        for dy, dx, nd2 in _DISK1_OFFSETS:
            ny = dys + dy
            nx = dxs + dx
            inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            if not bool(inb.any()):
                continue
            idx = np.nonzero(inb)[0]
            ny_v = ny[idx]
            nx_v = nx[idx]
            na = a[ny_v, nx_v].astype(np.float32)
            n_lum = lum[ny_v, nx_v]
            ok = (
                (na >= 180.0)
                & (n_lum < float(dark_outline_max_edge_lum))
                & ((lum_d[idx] - n_lum) >= float(dark_outline_min_delta))
            )
            if not bool(ok.any()):
                continue
            k = idx[ok]
            n_lum_k = n_lum[ok]
            better = (nd2 < best_d2[k]) | ((nd2 == best_d2[k]) & (n_lum_k < best_lum[k]))
            if not bool(better.any()):
                continue
            kb = k[better]
            ny_b = ny[kb]
            nx_b = nx[kb]
            best_d2[kb] = nd2
            best_lum[kb] = n_lum_k[better]
            best_r[kb] = rgb_f[ny_b, nx_b, 0]
            best_g[kb] = rgb_f[ny_b, nx_b, 1]
            best_b[kb] = rgb_f[ny_b, nx_b, 2]

        dhit = best_d2 < 99
        if bool(dhit.any()):
            hy = dys[dhit]
            hx = dxs[dhit]
            e_lum = best_lum[dhit]
            t_white = np.clip((lum_d[dhit] - e_lum) / np.maximum(1.0, 255.0 - e_lum), 0.0, 0.96)
            out_a = np.clip(np.round(ca_d[dhit] * (1.0 - t_white)), 0, 255).astype(np.uint8)
            out[hy, hx, 0] = np.clip(np.round(best_r[dhit]), 0, 255).astype(np.uint8)
            out[hy, hx, 1] = np.clip(np.round(best_g[dhit]), 0, 255).astype(np.uint8)
            out[hy, hx, 2] = np.clip(np.round(best_b[dhit]), 0, 255).astype(np.uint8)
            out[hy, hx, 3] = out_a
            cleaned_mask[hy, hx] = True
            modified += int(hy.size)

    if modified > 0:
        # Refresh RGB of immediate soft outer AA pixels (0 < a <= dark_outline_edge_alpha) touching
        # newly cleaned lineart so extract_fg_alpha's 1px halo ring inherits the dark outline RGB too.
        soft_outer = (a > 0) & (a <= int(dark_outline_edge_alpha)) & (cv2.dilate(cleaned_mask.astype(np.uint8), _DISK1_KERNEL) > 0)
        if prot is not None:
            soft_outer &= ~prot
        if bool(soft_outer.any()):
            sys_, sxs = np.nonzero(soft_outer)
            sr = np.zeros(sys_.size, dtype=np.float32)
            sg = np.zeros(sys_.size, dtype=np.float32)
            sb = np.zeros(sys_.size, dtype=np.float32)
            sw = np.zeros(sys_.size, dtype=np.float32)
            out_rgb_f = out[:, :, :3].astype(np.float32)
            for dy, dx, nd2 in _DISK1_OFFSETS:
                ny = sys_ + dy
                nx = sxs + dx
                inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                if not bool(inb.any()):
                    continue
                idx = np.nonzero(inb)[0]
                ok = cleaned_mask[ny[idx], nx[idx]]
                if not bool(ok.any()):
                    continue
                k = idx[ok]
                w_k = 1.0 / float(nd2)
                sr[k] += out_rgb_f[ny[k], nx[k], 0] * w_k
                sg[k] += out_rgb_f[ny[k], nx[k], 1] * w_k
                sb[k] += out_rgb_f[ny[k], nx[k], 2] * w_k
                sw[k] += w_k
            sh = sw > 0.0
            if bool(sh.any()):
                sy_h, sx_h = sys_[sh], sxs[sh]
                out[sy_h, sx_h, 0] = np.clip(np.round(sr[sh] / sw[sh]), 0, 255).astype(np.uint8)
                out[sy_h, sx_h, 1] = np.clip(np.round(sg[sh] / sw[sh]), 0, 255).astype(np.uint8)
                out[sy_h, sx_h, 2] = np.clip(np.round(sb[sh] / sw[sh]), 0, 255).astype(np.uint8)

        if bool((out[:, :, 3] == 0).any()):
            out = bleed_transparent_rgb(out)
    return out, modified


def _normalize_cavity_rois(
    rois: list[tuple[int, int, int, int]] | None, shape: tuple[int, int]
) -> np.ndarray | None:
    """Validate optional `[x0, y0, x1, y1]` ROI rects and return a clipped boolean union mask."""
    if rois is None:
        return None
    if not isinstance(rois, (list, tuple)):
        raise ValueError("punch_cavities: 'rois' must be a list of [x0, y0, x1, y1] rectangles")
    if len(rois) == 0:
        return None
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=bool)
    for idx, rect in enumerate(rois):
        if not isinstance(rect, (list, tuple)) or len(rect) != 4:
            raise ValueError(f"punch_cavities: rois[{idx}] must be [x0, y0, x1, y1]")
        vals = []
        for v in rect:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ValueError(f"punch_cavities: rois[{idx}] has non-numeric coordinate {v!r}")
            fv = float(v)
            if not np.isfinite(fv):
                raise ValueError(f"punch_cavities: rois[{idx}] has non-finite coordinate")
            vals.append(int(round(fv)))
        x0, y0, x1, y1 = vals
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"punch_cavities: rois[{idx}] must satisfy x1 > x0 and y1 > y0")
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue  # entirely outside the canvas -> safely ignored
        mask[cy0:cy1, cx0:cx1] = True
    if not bool(mask.any()):
        raise ValueError("punch_cavities: 'rois' do not intersect the image")
    return mask


def punch_cavities(
    rgb: np.ndarray,
    alpha: np.ndarray,
    min_area: int = 64,
    white_thresh: int = 246,
    keep: np.ndarray | None = None,
    rois: list[tuple[int, int, int, int]] | None = None,
    max_area: int | None = None,
) -> tuple[np.ndarray, int]:
    """Make enclosed near-white regions (trapped background cavities) transparent.

    Returns (new_alpha, punched_component_count). `keep` is an optional boolean mask
    of regions that must never be punched (e.g. eye whites, teeth, white collars).
    `rois` optionally restricts candidate cavities to the union of `[x0, y0, x1, y1]`
    rectangles (white stripes/cuffs/pom-poms outside the ROI are never touched), and
    `max_area` (positive int) skips any white component larger than that pixel area.
    """
    white = np.all(rgb >= white_thresh, axis=2) & (alpha > 0.5)
    roi_mask = _normalize_cavity_rois(rois, alpha.shape[:2])
    if roi_mask is not None:
        white &= roi_mask
    if keep is not None:
        white &= ~keep
    area_cap: int | None = None
    if max_area is not None:
        if isinstance(max_area, bool) or not isinstance(max_area, (int, np.integer)):
            raise ValueError("punch_cavities: 'max_area' must be a positive integer")
        if int(max_area) <= 0:
            raise ValueError("punch_cavities: 'max_area' must be a positive integer")
        area_cap = int(max_area)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=4)
    out = alpha.copy()
    punched = 0
    hole = np.zeros(alpha.shape, dtype=np.uint8)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        if area_cap is not None and area > area_cap:
            continue
        hole[labels == i] = 1
        punched += 1
    if punched:
        # Grow by 1px and blur so the anti-aliased cavity rim clears cleanly too.
        grown = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        soft = cv2.GaussianBlur(grown.astype(np.float32), (3, 3), 0.7)
        rim_est = np.clip((252.0 - rgb.min(axis=2).astype(np.float32)) / 68.0, 0.0, 1.0)
        modified = np.where(
            hole > 0,
            0.0,
            np.where(soft > 0, np.minimum(out, np.maximum(rim_est, 1.0 - soft)), out),
        )
        if roi_mask is not None:
            # Never alter alpha outside the declared cavity ROI (1px grow stays clipped).
            out = np.where(roi_mask, modified, out)
        else:
            out = modified
    return out.astype(np.float32), punched


def make_rgba(rgb: np.ndarray, alpha: np.ndarray, decontaminate: bool = True) -> np.ndarray:
    """Combine RGB and float32 [0,1] alpha into straight uint8 RGBA."""
    a = np.clip(alpha, 0.0, 1.0)
    color = decontaminate_white(rgb, a) if decontaminate else rgb
    a_u8 = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([color, a_u8])


def tight_crop(
    rgba: np.ndarray, pad: int = 4, alpha_floor: int = 1
) -> tuple[np.ndarray, dict] | None:
    """Crop straight RGBA to its non-empty alpha bbox plus `pad` px of transparent bleed.

    Returns `(cropped_rgba, bbox)` with `bbox` in canonical canvas coordinates, or
    `None` when the layer is empty. Regions extending past canvas edges are filled
    with transparent pixels while preserving nearest RGB bleed inside the original crop.
    """
    ys, xs = np.where(rgba[:, :, 3] >= alpha_floor)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()) - pad, int(xs.max()) + 1 + pad
    y0, y1 = int(ys.min()) - pad, int(ys.max()) + 1 + pad
    h, w = rgba.shape[:2]
    out = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgba[sy0:sy1, sx0:sx1]
    return out, {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}


def on_background(
    rgba: np.ndarray, color: tuple[int, int, int] = (18, 22, 32)
) -> np.ndarray:
    """Composite straight RGBA over a flat RGB color (dark slate by default to expose halos)."""
    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.empty(rgba.shape[:2] + (3,), dtype=np.float32)
    bg[:] = color
    return np.clip(rgba[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)


# Backward/forward compatibility alias
punch_white_cavities = punch_cavities


def bleed_transparent_rgb(
    img: np.ndarray,
    alpha: np.ndarray | None = None,
    opaque_at: float = 0.92,
) -> np.ndarray:
    """Fill transparent pixels with the nearest opaque RGB via Euclidean distance transform.

    Accepts either:
      - an HxWx4 uint8 straight RGBA array (with `alpha=None`), returning HxWx4 uint8 RGBA; or
      - an HxWx3 uint8 RGB array plus `alpha` (float32 [0,1] or uint8 [0,255]), returning HxWx3 uint8 RGB.
    """
    is_rgba_input = alpha is None and img.ndim == 3 and img.shape[2] == 4
    if is_rgba_input:
        rgb = img[:, :, :3].copy()
        a_f = img[:, :, 3].astype(np.float32) / 255.0
    else:
        rgb = img[:, :, :3].copy() if img.ndim == 3 and img.shape[2] >= 3 else img.copy()
        if alpha is None:
            return rgb
        a_f = alpha.astype(np.float32)
        if alpha.dtype == np.uint8 or float(a_f.max(initial=0.0)) > 1.0:
            a_f = a_f / 255.0

    thr = float(opaque_at) / 255.0 if opaque_at > 1.0 else float(opaque_at)
    opaque = (a_f >= thr).astype(np.uint8)
    if int(opaque.sum()) == 0:
        opaque = (a_f >= 0.06).astype(np.uint8)
        if int(opaque.sum()) == 0:
            return img.copy()

    _, labels = cv2.distanceTransformWithLabels(
        1 - opaque, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    oy, ox = np.where(opaque > 0)
    idx = np.clip(labels - 1, 0, len(oy) - 1)
    nearest = rgb[oy[idx], ox[idx]]
    clear = a_f <= 0.02
    rgb[clear] = nearest[clear]

    if is_rgba_input:
        return np.dstack([rgb, img[:, :, 3].copy()])
    return rgb


def _count_alternations_1d(seq: np.ndarray, min_run: int = 2) -> int:
    """Count sign transitions between -1 and +1 along a 1D scanline (ignoring 0 & 1px spikes)."""
    prev_state = 0
    cur_state = 0
    cur_run = 0
    flips = 0
    for val in seq:
        v = int(val)
        if v == 0:
            continue
        if v == cur_state:
            cur_run += 1
        else:
            cur_state = v
            cur_run = 1
        if cur_run == min_run:
            if prev_state != 0 and cur_state != prev_state:
                flips += 1
            prev_state = cur_state
    return flips


def detect_fake_checkerboard(rgba_or_rgb: np.ndarray, border_frac: float = 0.08) -> dict:
    """Detect whether an image border was painted with an AI fake gray/white checkerboard.

    Returns a structured dict:
      {
        "detected": bool,
        "hasRealAlpha": bool,
        "confidence": float,
        "borderTransparentRatio": float,
        "neutralRatio": float,
        "contrast": float,
        "hAlternations": float,
        "vAlternations": float,
        "reason": str,
      }
    """
    if rgba_or_rgb.ndim != 3 or rgba_or_rgb.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 array, got shape {rgba_or_rgb.shape}")

    h, w = rgba_or_rgb.shape[:2]
    bh = max(12, min(h // 3, int(round(h * border_frac))))
    bw = max(12, min(w // 3, int(round(w * border_frac))))

    has_alpha_ch = rgba_or_rgb.shape[2] == 4
    border_trans_ratio = 0.0
    if has_alpha_ch:
        a = rgba_or_rgb[:, :, 3]
        border_a = np.concatenate(
            [a[:bh, :].ravel(), a[h - bh :, :].ravel(), a[:, :bw].ravel(), a[:, w - bw :].ravel()]
        )
        border_trans_ratio = float((border_a < 200).mean())
        if border_trans_ratio >= 0.10:
            return {
                "detected": False,
                "hasRealAlpha": True,
                "confidence": 0.0,
                "borderTransparentRatio": round(border_trans_ratio, 4),
                "neutralRatio": 0.0,
                "contrast": 0.0,
                "hAlternations": 0.0,
                "vAlternations": 0.0,
                "reason": "real_alpha_present",
            }

    rgb = rgba_or_rgb[:, :, :3].astype(np.float32)
    strips_h = [rgb[:bh, :, :], rgb[h - bh :, :, :]]
    strips_v = [rgb[:, :bw, :], rgb[:, w - bw :, :]]

    border_px = np.concatenate(
        [s.reshape(-1, 3) for s in (*strips_h, *strips_v)], axis=0
    )
    chroma_all = border_px.max(axis=1) - border_px.min(axis=1)
    luma_all = 0.299 * border_px[:, 0] + 0.587 * border_px[:, 1] + 0.114 * border_px[:, 2]
    neutral_mask = (chroma_all <= 18.0) & (luma_all >= 140.0)
    neutral_ratio = float(neutral_mask.mean())

    if neutral_ratio < 0.45:
        return {
            "detected": False,
            "hasRealAlpha": False,
            "confidence": 0.0,
            "borderTransparentRatio": round(border_trans_ratio, 4),
            "neutralRatio": round(neutral_ratio, 4),
            "contrast": 0.0,
            "hAlternations": 0.0,
            "vAlternations": 0.0,
            "reason": "non_neutral_border",
        }

    neutral_luma = luma_all[neutral_mask]
    p15, p85 = np.percentile(neutral_luma, [15.0, 85.0])
    contrast = float(p85 - p15)
    if contrast < 14.0:
        return {
            "detected": False,
            "hasRealAlpha": False,
            "confidence": 0.0,
            "borderTransparentRatio": round(border_trans_ratio, 4),
            "neutralRatio": round(neutral_ratio, 4),
            "contrast": round(contrast, 2),
            "hAlternations": 0.0,
            "vAlternations": 0.0,
            "reason": "uniform_flat_border",
        }

    mid = 0.5 * (p15 + p85)
    band = max(4.0, contrast * 0.15)
    bright_frac = float((neutral_luma >= mid + band).mean())
    gray_frac = float((neutral_luma <= mid - band).mean())
    balance = min(bright_frac, gray_frac)

    def _encode_strip(strip: np.ndarray) -> np.ndarray:
        c = strip.max(axis=2) - strip.min(axis=2)
        y = 0.299 * strip[:, :, 0] + 0.587 * strip[:, :, 1] + 0.114 * strip[:, :, 2]
        st = np.zeros(strip.shape[:2], dtype=np.int8)
        neu = (c <= 18.0) & (y >= 140.0)
        st[neu & (y >= mid + band)] = 1
        st[neu & (y <= mid - band)] = -1
        return st

    h_counts: list[int] = []
    for strip in strips_h:
        enc = _encode_strip(strip)
        row_idx = np.linspace(0, enc.shape[0] - 1, min(enc.shape[0], 12), dtype=int)
        for r in row_idx:
            h_counts.append(_count_alternations_1d(enc[r, :], min_run=2))

    v_counts: list[int] = []
    for strip in strips_v:
        enc = _encode_strip(strip)
        col_idx = np.linspace(0, enc.shape[1] - 1, min(enc.shape[1], 12), dtype=int)
        for c_i in col_idx:
            v_counts.append(_count_alternations_1d(enc[:, c_i], min_run=2))

    h_alt = float(np.median(h_counts)) if h_counts else 0.0
    v_alt = float(np.median(v_counts)) if v_counts else 0.0

    detected = bool(
        neutral_ratio >= 0.45
        and contrast >= 14.0
        and balance >= 0.20
        and h_alt >= 3.0
        and v_alt >= 3.0
    )
    conf = 0.0
    if detected:
        conf = min(
            1.0,
            min(1.0, min(h_alt, v_alt) / 8.0)
            * min(1.0, contrast / 25.0)
            * min(1.0, balance / 0.35)
            * min(1.0, neutral_ratio / 0.70),
        )
    reason = "fake_checkerboard_border" if detected else "no_checkerboard_pattern"
    return {
        "detected": detected,
        "hasRealAlpha": False,
        "confidence": round(float(conf), 4),
        "borderTransparentRatio": round(border_trans_ratio, 4),
        "neutralRatio": round(neutral_ratio, 4),
        "contrast": round(contrast, 2),
        "hAlternations": round(h_alt, 2),
        "vAlternations": round(v_alt, 2),
        "reason": reason,
    }


def purify_sclera(
    rgba: np.ndarray,
    chroma_thresh: float = 16.0,
    luma_thresh: float = 192.0,
    decontaminate: bool = True,
) -> np.ndarray:
    """Clean residual iris/pupil color fringes and dark stains out of an eye-white (sclera) RGBA layer.

    Pixels inside the active alpha with `chroma > chroma_thresh` or `luma < luma_thresh` are
    replaced smoothly with a soft, natural anime sclera vertical gradient (subtle cool lid tint
    at the top transitioning to warm clean white at the bottom), followed by edge white-halo
    decontamination and transparent RGB bleed.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"purify_sclera expects HxWx4 RGBA array, got shape {rgba.shape}")

    out = rgba.copy()
    alpha_u8 = out[:, :, 3]
    fg = alpha_u8 >= 16
    if not bool(fg.any()):
        return out

    ys, _ = np.where(fg)
    y_min, y_max = float(ys.min()), float(ys.max())
    h, w = out.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None]
    ty = np.clip((yy - y_min) / max(1.0, y_max - y_min), 0.0, 1.0)
    t_curve = np.power(ty, 0.85)[:, :, None]

    # Subtle cool top (upper eyelid shadow) -> warm clean white bottom
    top_col = np.array([234.0, 238.0, 246.0], dtype=np.float32).reshape(1, 1, 3)
    bot_col = np.array([251.0, 249.0, 247.0], dtype=np.float32).reshape(1, 1, 3)
    grad_rgb = np.broadcast_to(top_col * (1.0 - t_curve) + bot_col * t_curve, (h, w, 3))

    rgb_f = out[:, :, :3].astype(np.float32)
    chroma = rgb_f.max(axis=2) - rgb_f.min(axis=2)
    luma = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]

    w_chroma = np.clip((chroma - (chroma_thresh - 4.0)) / 4.0, 0.0, 1.0)
    w_luma = np.clip(((luma_thresh + 12.0) - luma) / 12.0, 0.0, 1.0)
    raw_w = np.maximum(w_chroma, w_luma) * fg.astype(np.float32)

    dilated_w = cv2.dilate(raw_w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    soft_w = np.maximum(raw_w, cv2.GaussianBlur(dilated_w, (3, 3), 0.8))
    hard_dirty = fg & ((chroma > chroma_thresh) | (luma < luma_thresh))
    soft_w[hard_dirty] = 1.0
    soft_w = np.clip(soft_w, 0.0, 1.0)[:, :, None]

    cleaned_rgb = np.clip(np.round(rgb_f * (1.0 - soft_w) + grad_rgb * soft_w), 0, 255).astype(np.uint8)
    alpha_f = alpha_u8.astype(np.float32) / 255.0
    if decontaminate:
        cleaned_rgb = decontaminate_white(cleaned_rgb, alpha_f)
    cleaned_rgb = bleed_transparent_rgb(cleaned_rgb, alpha_f)
    return np.dstack([cleaned_rgb, alpha_u8.copy()])


def _rgb_luma(rgb_f: np.ndarray) -> np.ndarray:
    return 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]


def _as_mask_2d(mask: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    if not isinstance(mask, np.ndarray):
        raise ValueError(f"{name} must be a numpy ndarray")
    m = mask
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[:, :, 0]
    if m.ndim == 2 and m.shape == (int(shape[0]), int(shape[1])):
        if m.dtype == bool:
            return m.astype(np.float32)
        if np.issubdtype(m.dtype, np.floating):
            return np.clip(m.astype(np.float32), 0.0, 1.0)
        return np.clip(m.astype(np.float32) / 255.0, 0.0, 1.0)
    raise ValueError(f"{name} shape {mask.shape} does not match image shape {shape}")


def norm_conv_skin_fill(
    rgba: np.ndarray,
    hole_mask: np.ndarray,
    *,
    sigmas: tuple[float, ...] = (28.0, 14.0, 7.0),
    border_erode: int = 9,
    min_lum: float = 142.0,
    min_r: float = 158.0,
    min_rb: float = 14.0,
    feather_sigma: float = 4.0,
) -> np.ndarray:
    """Fill skin holes with multi-scale normalized convolution of warm-skin pixels.

    1. Erodes the foreground silhouette (`alpha >= 0.5`) inward by `border_erode` px so dark
       outer head contours can never contaminate the warm-skin source mask or get erased.
    2. Builds a warm-skin source mask (inside the eroded foreground, outside `hole_mask`, bright
       enough `min_lum`, warm enough `min_r` / `min_rb = R - B`) so hair/outlines/eyes never bleed.
    3. Fills the entire interior `hole_mask` by multi-scale normalized Gaussian convolution
       (`sigmas` from coarse to fine) with soft feathered blending, then returns straight RGBA
       with `bleed_transparent_rgb`.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"norm_conv_skin_fill expects HxWx4 RGBA array, got {getattr(rgba, 'shape', None)}")
    h, w = rgba.shape[:2]
    hole_f = _as_mask_2d(hole_mask, (h, w), "hole_mask")
    hole_bin = hole_f > 0.5

    out_rgb = rgba[:, :, :3].astype(np.float32).copy()
    alpha_in = rgba[:, :, 3].astype(np.uint8).copy()
    if not bool(hole_bin.any()):
        return bleed_transparent_rgb(rgba.copy())

    rgb_f = out_rgb
    lum = _rgb_luma(rgb_f)
    r_ch = rgb_f[:, :, 0]
    rb = rgb_f[:, :, 0] - rgb_f[:, :, 2]
    alpha_f = alpha_in.astype(np.float32) / 255.0
    not_hole = ~hole_bin

    # Protect dark outer silhouette contours by eroding the combined foreground silhouette inward.
    fg_union = (alpha_f >= 0.5) | hole_bin
    erode_r = max(0, int(border_erode))
    if erode_r > 0 and bool((~fg_union).any()):
        k_src = 2 * erode_r + 1
        fg_in = cv2.erode(fg_union.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_src, k_src))) > 0
        if int((fg_in & not_hole).sum()) < 8:
            fg_in = fg_union
        safe_r = max(2, erode_r // 2)
        k_safe = 2 * safe_r + 1
        fg_safe = cv2.erode(fg_union.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_safe, k_safe))) > 0
        core_mask = hole_bin & fg_safe
        if not bool(core_mask.any()):
            core_mask = hole_bin
    else:
        fg_in = fg_union
        core_mask = hole_bin

    def _warm_mask(mul_lum: float, mul_r: float, mul_rb: float) -> np.ndarray:
        return (
            fg_in
            & not_hole
            & (alpha_f >= 0.5)
            & (lum >= float(min_lum) * mul_lum)
            & (r_ch >= float(min_r) * mul_r)
            & (rb >= float(min_rb) * mul_rb)
        )

    valid = _warm_mask(1.0, 1.0, 1.0)
    if int(valid.sum()) < 8:
        valid = _warm_mask(0.75, 0.75, 0.5)
    if int(valid.sum()) < 8:
        valid = fg_in & not_hole & (alpha_f >= 0.5)
    if int(valid.sum()) < 8:
        valid = not_hole & (alpha_f >= 0.5)
    if not bool(valid.any()):
        out = rgba.copy()
        out[:, :, :3][core_mask] = out_rgb[core_mask].astype(np.uint8)
        return bleed_transparent_rgb(out)

    valid_f = valid.astype(np.float32)
    valid3 = valid_f[:, :, None]
    # Feathered blend confined strictly inside hole_f (protects surrounding contours outside the hole).
    soft = cv2.GaussianBlur(
        core_mask.astype(np.float32),
        (0, 0),
        max(0.1, float(feather_sigma)),
    )
    soft = np.clip(soft, 0.0, 1.0) * hole_f
    soft = np.where(core_mask, np.maximum(soft, 0.92), soft)

    sig_list = [float(s) for s in sigmas if float(s) > 0.0]
    if not sig_list:
        sig_list = [28.0, 14.0, 7.0]

    accum = np.zeros_like(rgb_f)
    wsum = np.zeros((h, w), dtype=np.float32)
    # Coarse-to-fine normalized convolution: large scales fill broad holes smoothly, finer scales
    # restore local skin shading where confidence is already high.
    for sigma in sorted(sig_list, reverse=True):
        num = cv2.GaussianBlur(rgb_f * valid3, (0, 0), sigma)
        den = cv2.GaussianBlur(valid_f, (0, 0), sigma)
        est = num / np.maximum(den[:, :, None], 1e-5)
        if sigma == max(sig_list):
            conf = np.clip(den / 0.02, 0.0, 1.0)
        else:
            conf = np.clip(den / 0.12, 0.0, 1.0) * 0.65
        take = conf * (1.0 - wsum)
        accum += est * take[:, :, None]
        wsum += take

    # Global fallback for deep hole interiors with near-zero Gaussian support.
    mean_color = rgb_f[valid].mean(axis=0).reshape(1, 1, 3)
    need_fallback = wsum < 1e-3
    if bool(need_fallback.any()):
        accum = np.where(need_fallback[:, :, None], mean_color, accum)
        wsum = np.where(need_fallback, 1.0, wsum)
    fill_rgb = np.clip(accum / np.maximum(wsum[:, :, None], 1e-5), 0.0, 255.0)

    blend_w = np.clip(soft, 0.0, 1.0)[:, :, None]
    blended_rgb = out_rgb * (1.0 - blend_w) + fill_rgb * blend_w
    blended_rgb = np.clip(np.round(blended_rgb), 0, 255).astype(np.uint8)

    # Filled holes become opaque skin; untouched pixels keep their original alpha.
    alpha_out = np.maximum(alpha_f, np.clip(soft * 1.15, 0.0, 1.0))
    alpha_out = np.where(core_mask & (alpha_out >= 0.35), 1.0, alpha_out)
    alpha_u8 = np.clip(np.round(alpha_out * 255.0), 0, 255).astype(np.uint8)
    return bleed_transparent_rgb(np.dstack([blended_rgb, alpha_u8]))


def extract_dark_stroke_alpha(
    rgb: np.ndarray,
    skin_ref: np.ndarray,
    roi_mask: np.ndarray,
    *,
    lo: float = 18.0,
    hi: float = 56.0,
    dark_only: bool = True,
    min_lum_diff: float = 4.0,
) -> np.ndarray:
    """Extract a directional alpha mask for dark strokes (eyelashes / brows / closed-eye lines).

    `lum_diff = ref_lum - pixel_lum`. Pixels brighter than (or within `min_lum_diff` of) the
    skin reference — such as pure-white sclera rims — are forced to exactly `0.0` when
    `dark_only=True`, mathematically eliminating white fringes on the inner sclera edge.
    Returns float32 alpha in [0.0, 1.0] with the same HxW as `rgb`.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
        raise ValueError(f"extract_dark_stroke_alpha expects HxWx3 RGB array, got {getattr(rgb, 'shape', None)}")
    if not isinstance(skin_ref, np.ndarray) or skin_ref.shape[:2] != rgb.shape[:2]:
        raise ValueError(
            f"skin_ref shape {getattr(skin_ref, 'shape', None)} must match rgb {rgb.shape[:2]}"
        )
    h, w = rgb.shape[:2]
    rgb_f = rgb[:, :, :3].astype(np.float32)
    ref_f = skin_ref[:, :, :3].astype(np.float32)
    lum = _rgb_luma(rgb_f)
    ref_lum = _rgb_luma(ref_f)
    lum_diff = ref_lum - lum
    span = max(1e-3, float(hi) - float(lo))
    alpha = np.clip((lum_diff - float(lo)) / span, 0.0, 1.0)
    if dark_only:
        alpha = np.where(lum_diff <= float(min_lum_diff), 0.0, alpha)
    roi_f = _as_mask_2d(roi_mask, (h, w), "roi_mask")
    return np.clip(alpha * roi_f, 0.0, 1.0).astype(np.float32)


def clean_trapped_white_slits(
    rgba: np.ndarray,
    rgb_src: np.ndarray | None = None,
    *,
    y_min: int = 0,
    lum_thresh: float = 208.0,
    max_chroma: int = 20,
) -> np.ndarray:
    """Remove small neutral-white slits trapped between hair strands (plus their 1px white rim).

    Pixels at `y < y_min` are never touched, preserving crown/top-of-head highlights.
    Detection uses `rgb_src` (if provided) or the RGBA RGB channels, and the returned straight
    RGBA is passed through `bleed_transparent_rgb` for halo-free compositing.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"clean_trapped_white_slits expects HxWx4 RGBA array, got {getattr(rgba, 'shape', None)}")
    h, w = rgba.shape[:2]
    out = rgba.copy()
    if rgb_src is not None:
        if not isinstance(rgb_src, np.ndarray) or rgb_src.shape[:2] != (h, w):
            raise ValueError(f"rgb_src shape {getattr(rgb_src, 'shape', None)} must match rgba {rgba.shape[:2]}")
        src_f = rgb_src[:, :, :3].astype(np.float32)
    else:
        src_f = out[:, :, :3].astype(np.float32)

    alpha_u8 = out[:, :, 3]
    lum = _rgb_luma(src_f)
    chroma = src_f.max(axis=2) - src_f.min(axis=2)
    yy = np.arange(h, dtype=np.int32)[:, None]
    eligible = yy >= int(y_min)
    active = alpha_u8 > 0

    neutral_white = eligible & active & (lum >= float(lum_thresh)) & (chroma <= float(max_chroma))
    if not bool(neutral_white.any()):
        return bleed_transparent_rgb(out)

    # Identify small trapped white components ("slits" between strands / tiny enclosed gaps).
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(
        neutral_white.astype(np.uint8), connectivity=8
    )
    # Adaptive small-area cap: small relative to the image, but always allows tiny slits.
    max_area = max(96, int(round(h * w * 0.004)))
    slit_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        comp_w = int(stats[i, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[i, cv2.CC_STAT_HEIGHT])
        # Small or elongated-thin (slit-like) neutral white pockets.
        is_slit = area <= max_area or (min(comp_w, comp_h) <= 3 and area <= max_area * 3)
        if is_slit:
            slit_mask[labels == i] = 1

    clear_mask = slit_mask.copy()
    if int(clear_mask.sum()) > 0:
        # Also clear the 1px adjacent white anti-aliased rim around the slit.
        grown = cv2.dilate(slit_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        rim = (grown > 0) & (slit_mask == 0) & eligible & active
        rim &= (lum >= float(lum_thresh) - 20.0) & (chroma <= float(max_chroma) + 8.0)
        clear_mask[rim] = 1

    out[:, :, 3][clear_mask > 0] = 0
    return bleed_transparent_rgb(out)


def split_left_right(
    rgba: np.ndarray,
    center_x: int | float | None = None,
    feather_px: float = 2.0,
    min_component_area: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a symmetric RGBA layer into `(viewer_left_R, viewer_right_L)` using 8-connected components.

    Follows Live2D anatomical naming:
      - `viewer_left_R`  (first return value): character's right side (`x < center_x`).
      - `viewer_right_L` (second return value): character's left side (`x >= center_x`).

    Disconnected components wholly on one side go intact to that side; components straddling
    `center_x` are cut smoothly with `feather_px` (default 2px) anti-aliased feathering.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"split_left_right expects HxWx4 RGBA array, got shape {rgba.shape}")

    h, w = rgba.shape[:2]
    alpha_u8 = rgba[:, :, 3]
    fg = alpha_u8 > 0
    if not bool(fg.any()):
        empty = np.zeros_like(rgba)
        return empty, empty.copy()

    alpha_f = alpha_u8.astype(np.float32) / 255.0
    if center_x is None:
        ys, xs = np.where(fg)
        weights = alpha_f[ys, xs]
        cx = float((xs.astype(np.float32) * weights).sum() / max(1e-6, float(weights.sum())))
    else:
        cx = float(center_x)

    xx = np.arange(w, dtype=np.float32)[None, :]
    half_f = max(0.5, float(feather_px) * 0.5)
    t = np.clip((xx - (cx - half_f)) / (2.0 * half_f), 0.0, 1.0)
    seam_l = np.broadcast_to(t * t * (3.0 - 2.0 * t), (h, w))
    seam_r = 1.0 - seam_l

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fg.astype(np.uint8), connectivity=8
    )

    mask_r = np.zeros((h, w), dtype=np.float32)
    mask_l = np.zeros((h, w), dtype=np.float32)

    for i in range(1, n_labels):
        comp_x0 = int(stats[i, cv2.CC_STAT_LEFT])
        comp_w = int(stats[i, cv2.CC_STAT_WIDTH])
        comp_x1 = comp_x0 + comp_w - 1
        area = int(stats[i, cv2.CC_STAT_AREA])
        comp_cx = float(centroids[i][0])
        comp = labels == i

        if comp_x1 < cx:
            mask_r[comp] = 1.0
        elif comp_x0 > cx:
            mask_l[comp] = 1.0
        elif area < min_component_area:
            if comp_cx < cx:
                mask_r[comp] = 1.0
            else:
                mask_l[comp] = 1.0
        else:
            mask_r[comp] = seam_r[comp]
            mask_l[comp] = seam_l[comp]

    alpha_r_u8 = np.clip(np.round(alpha_f * mask_r * 255.0), 0, 255).astype(np.uint8)
    alpha_l_u8 = np.clip(np.round(alpha_f * mask_l * 255.0), 0, 255).astype(np.uint8)

    out_r = bleed_transparent_rgb(np.dstack([rgba[:, :, :3].copy(), alpha_r_u8]))
    out_l = bleed_transparent_rgb(np.dstack([rgba[:, :, :3].copy(), alpha_l_u8]))
    return out_r, out_l


def extract_diff_patch(
    base_rgb: np.ndarray,
    edited_rgb: np.ndarray,
    roi_box: tuple[int | float, int | float, int | float, int | float] | list[int | float],
    d_low: float = 14.0,
    d_high: float = 38.0,
    align_first: bool = True,
) -> np.ndarray:
    """Extract an expression diff patch strictly inside a soft elliptical ROI after exterior ECC alignment.

    1. When `align_first=True`, runs `cv2.findTransformECC` (MOTION_TRANSLATION) using ONLY
       pixels OUTSIDE `roi_box` (hair, silhouette, background) to remove sub-pixel drift.
    2. Computes RGB Euclidean distance inside a soft elliptical mask inscribed in
       `roi_box = [x0, y0, x1, y1]`, mapping `[d_low, d_high]` to alpha `[0, 1]`.
    3. Removes tiny 1-3px isolated speckles and bleeds transparent RGB for clean compositing.
    """
    b_rgb = base_rgb[:, :, :3] if base_rgb.ndim == 3 and base_rgb.shape[2] == 4 else base_rgb
    e_rgb = edited_rgb[:, :, :3] if edited_rgb.ndim == 3 and edited_rgb.shape[2] == 4 else edited_rgb
    if b_rgb.shape != e_rgb.shape or b_rgb.ndim != 3 or b_rgb.shape[2] != 3:
        raise ValueError(f"base_rgb {b_rgb.shape} and edited_rgb {e_rgb.shape} must match HxWx3")

    h, w = b_rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in roi_box]
    ix0 = max(0, min(w - 1, int(np.floor(x0))))
    iy0 = max(0, min(h - 1, int(np.floor(y0))))
    ix1 = max(ix0 + 1, min(w, int(np.ceil(x1))))
    iy1 = max(iy0 + 1, min(h, int(np.ceil(y1))))

    aligned_rgb = e_rgb.copy()
    if align_first:
        base_gray = cv2.cvtColor(b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        edit_gray = cv2.cvtColor(e_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        # Build exterior-only mask (exclude ROI + small safety margin)
        pad = 6
        ext_mask = np.full((h, w), 255, dtype=np.uint8)
        ext_mask[max(0, iy0 - pad) : min(h, iy1 + pad), max(0, ix0 - pad) : min(w, ix1 + pad)] = 0

        max_side = max(h, w)
        scale = 640.0 / float(max_side) if max_side > 640 else 1.0
        if scale < 1.0:
            sw = max(32, int(round(w * scale)))
            sh = max(32, int(round(h * scale)))
            tpl_g = cv2.resize(base_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            inp_g = cv2.resize(edit_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            m_g = cv2.resize(ext_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        else:
            tpl_g, inp_g, m_g = base_gray, edit_gray, ext_mask

        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4)
        try:
            if int(m_g.sum()) > 0 and float(tpl_g[m_g > 0].std()) > 1e-4:
                cv2.findTransformECC(
                    tpl_g,
                    inp_g,
                    warp,
                    cv2.MOTION_TRANSLATION,
                    criteria,
                    inputMask=m_g,
                    gaussFiltSize=5,
                )
                dx = float(warp[0, 2]) / scale
                dy = float(warp[1, 2]) / scale
                max_shift = max(32.0, 0.08 * float(max_side))
                if np.isfinite(dx) and np.isfinite(dy) and float(np.hypot(dx, dy)) <= max_shift:
                    full_warp = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                    aligned_rgb = cv2.warpAffine(
                        e_rgb,
                        full_warp,
                        (w, h),
                        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
        except cv2.error:
            pass

    diff = aligned_rgb.astype(np.float32) - b_rgb.astype(np.float32)
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    raw_alpha = np.clip((dist - float(d_low)) / max(1e-3, float(d_high) - float(d_low)), 0.0, 1.0)

    # Soft elliptical mask inscribed inside roi_box [x0, y0, x1, y1]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    rx = max(1.0, 0.5 * (x1 - x0))
    ry = max(1.0, 0.5 * (y1 - y0))
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    t_edge = np.clip((r - 0.80) / 0.20, 0.0, 1.0)
    ellipse_mask = 1.0 - (t_edge * t_edge * (3.0 - 2.0 * t_edge))

    alpha = raw_alpha * ellipse_mask

    # Remove tiny isolated 1-3px compression speckles while keeping fine 2px eyelash strokes
    active = (alpha > 0.05).astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
    for i in range(1, n_cc):
        if int(cc_stats[i, cv2.CC_STAT_AREA]) < 4:
            alpha[cc_labels == i] = 0.0

    alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    patch = np.dstack([aligned_rgb.astype(np.uint8), alpha_u8])
    return bleed_transparent_rgb(patch)


def restore_visible_from_orig(
    rgba: np.ndarray,
    orig_rgb: np.ndarray,
    occluder_mask: np.ndarray | None = None,
    *,
    pad_px: float = 2.0,
    feather_px: float = 5.0,
    edge_margin_px: float = 1.0,
    occ_thresh: float = 0.05,
    align_sigma: float = 12.0,
    align_bias: bool = True,
) -> np.ndarray:
    """Lock unoccluded interior RGB of a sliced layer back to the original master artwork.

    Uses an Euclidean distance transform (EDT) from the resting occluder union:
      - `d <= pad_px`: keeps AI-inpainted / decomposed layer RGB verbatim.
      - `pad_px < d < pad_px + feather_px`: smoothstep transitions from layer RGB to `orig_rgb`.
      - `d >= pad_px + feather_px`: locks RGB 100% back to `orig_rgb` (preventing AI skin
        muddying, brushwork blur, or color drift on exposed regions).
      - Preserves layer alpha and outer silhouette anti-aliased rims (`d_edge <= edge_margin_px`).
      - Optionally propagates a clamped low-frequency color-bias correction across the occluder
        seam so AI-inpainted regions blend into `orig_rgb` without a step edge.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"restore_visible_from_orig expects HxWx4 RGBA array, got {getattr(rgba, 'shape', None)}")
    if not isinstance(orig_rgb, np.ndarray) or orig_rgb.ndim != 3 or orig_rgb.shape[2] not in (3, 4):
        raise ValueError(f"orig_rgb must be HxWx3 or HxWx4 array, got {getattr(orig_rgb, 'shape', None)}")

    h, w = rgba.shape[:2]
    orig_src = orig_rgb[:, :, :3]
    if orig_src.shape[:2] != (h, w):
        orig_src = cv2.resize(orig_src, (w, h), interpolation=cv2.INTER_LANCZOS4)

    layer_rgb = rgba[:, :, :3].astype(np.float32)
    orig_f = orig_src.astype(np.float32)
    alpha_u8 = rgba[:, :, 3].copy()
    alpha_f = alpha_u8.astype(np.float32) / 255.0

    fg_bin = alpha_f >= 0.5
    if not bool(fg_bin.any()):
        return rgba.copy()

    pad = max(0.0, float(pad_px))
    feather = max(1e-3, float(feather_px))

    if occluder_mask is not None:
        occ_f = _as_mask_2d(occluder_mask, (h, w), "occluder_mask")
        occ_bin = occ_f >= float(occ_thresh)
    else:
        occ_bin = np.zeros((h, w), dtype=bool)

    has_occ = bool(occ_bin.any())
    if has_occ:
        d_occ = cv2.distanceTransform((~occ_bin).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        d_occ = np.full((h, w), pad + feather + 10.0, dtype=np.float32)

    t = np.clip((d_occ - pad) / feather, 0.0, 1.0)
    w_orig = t * t * (3.0 - 2.0 * t)

    edge_m = max(0.0, float(edge_margin_px))
    if edge_m > 0.0 and bool((~fg_bin).any()):
        d_edge = cv2.distanceTransform(fg_bin.astype(np.uint8), cv2.DIST_L2, 5)
        interior_ok = fg_bin & (d_edge > edge_m)
    else:
        interior_ok = fg_bin

    w_orig = np.where(interior_ok, w_orig, 0.0).astype(np.float32)

    layer_aligned = layer_rgb
    sigma = float(align_sigma)
    if align_bias and has_occ and sigma > 0.0:
        # Estimate smooth low-frequency color delta on a clean collar just outside the occluder.
        collar_outer = pad + feather + max(6.0, sigma)
        collar = interior_ok & (alpha_f >= 0.9) & (d_occ >= pad) & (d_occ <= collar_outer)
        if int(collar.sum()) >= 16:
            c_w = collar.astype(np.float32)
            delta = (orig_f - layer_rgb) * c_w[:, :, None]
            num = cv2.GaussianBlur(delta, (0, 0), sigma)
            den = cv2.GaussianBlur(c_w, (0, 0), sigma)
            # Only apply where Gaussian support is confident; clamp per-channel bias to prevent tint drift.
            bias = np.where(den[:, :, None] > 1e-3, num / np.maximum(den[:, :, None], 1e-3), 0.0)
            conf = np.clip(den / 0.08, 0.0, 1.0)[:, :, None]
            bias = np.clip(bias, -28.0, 28.0) * conf
            layer_aligned = np.clip(layer_rgb + bias, 0.0, 255.0)

    out_rgb = layer_aligned * (1.0 - w_orig[:, :, None]) + orig_f * w_orig[:, :, None]
    out_rgb_u8 = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    return bleed_transparent_rgb(np.dstack([out_rgb_u8, alpha_u8]))


def extend_underlap_edt(
    rgba: np.ndarray,
    occluder_mask: np.ndarray,
    *,
    max_px: float = 12.0,
    feather_px: float = 1.5,
    opaque_at: float = 0.5,
) -> np.ndarray:
    """Extend a layer seamlessly inside an occluding region via isotropic EDT nearest-neighbor.

    Ideal for preventing 1-3px seam gaps during head turns or breathing (e.g. extending a
    neck top 40-56px under `face_base`, or extending garment seams 8px under an overlapping limb).
    Never grows outside `occluder_mask` and leaves already-opaque layer pixels untouched.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"extend_underlap_edt expects HxWx4 RGBA array, got {getattr(rgba, 'shape', None)}")

    h, w = rgba.shape[:2]
    reach = max(0.0, float(max_px))
    if reach <= 0.0:
        return rgba.copy()

    occ_f = _as_mask_2d(occluder_mask, (h, w), "occluder_mask")
    if not bool((occ_f > 1e-3).any()):
        return rgba.copy()

    alpha_f = rgba[:, :, 3].astype(np.float32) / 255.0
    thr = float(opaque_at) / 255.0 if opaque_at > 1.0 else float(opaque_at)
    src_bin = alpha_f >= thr
    if not bool(src_bin.any()):
        return rgba.copy()

    dist, labels = cv2.distanceTransformWithLabels(
        (~src_bin).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    sy, sx = np.where(src_bin)
    idx = np.clip(labels - 1, 0, len(sy) - 1)
    nearest_rgb = rgba[sy[idx], sx[idx], :3].astype(np.float32)

    feather = max(0.0, min(reach, float(feather_px)))
    inner_reach = max(0.0, reach - feather)
    if feather > 1e-3:
        t = np.clip((dist - inner_reach) / feather, 0.0, 1.0)
        falloff = 1.0 - (t * t * (3.0 - 2.0 * t))
    else:
        falloff = (dist <= reach).astype(np.float32)

    ext_alpha = np.clip(falloff * occ_f, 0.0, 1.0)
    new_alpha = np.maximum(alpha_f, ext_alpha)
    gained = new_alpha > (alpha_f + 1e-4)

    out_rgb = rgba[:, :, :3].astype(np.float32).copy()
    if bool(gained.any()):
        old_w = np.clip(alpha_f / np.maximum(new_alpha, 1e-5), 0.0, 1.0)
        blended = out_rgb * old_w[:, :, None] + nearest_rgb * (1.0 - old_w[:, :, None])
        out_rgb[gained] = blended[gained]

    out_rgb_u8 = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    out_a_u8 = np.clip(np.round(new_alpha * 255.0), 0, 255).astype(np.uint8)
    return bleed_transparent_rgb(np.dstack([out_rgb_u8, out_a_u8]))

def make_ball_joint_mask(
    shape: tuple[int, int], center: tuple[float, float] | list[float], radius: float
) -> np.ndarray:
    """Return a float32 circular ball-joint mask (1.0 inside the circle, anti-aliased 1px rim)."""
    h, w = int(shape[0]), int(shape[1])
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        raise ValueError("ballJoint.center must be [x, y]")
    try:
        cx, cy = float(center[0]), float(center[1])
        r = float(radius)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("ballJoint requires numeric center=[x, y] and radius")
    if not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(r)) or r <= 0.0:
        raise ValueError("ballJoint center/radius must be finite and radius > 0")
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return np.clip(r + 0.5 - d, 0.0, 1.0).astype(np.float32)


def apply_joint_seam_blend(
    rgba: np.ndarray,
    role: str,
    target_mask: np.ndarray,
    *,
    px: float = 18.0,
    feather: float = 8.0,
    ball_joint: dict | None = None,
    cut_y: float | None = None,
    taper_px: float = 1.5,
) -> np.ndarray:
    """Deterministic anti-dark-seam joint blend between two adjacent sliced layers.

    The dark band at cut seams comes from feathering BOTH sides of a horizontal/diagonal cut:
    mid-seam composited alpha is only 0.5 + 0.5 * (1 - 0.5) = 0.75.

    Strategy (composited alpha = a_over + a_under * (1 - a_over) == 1.0 across the overlap band):
      * role="under": solidly extend this lower layer into `target_mask` (the adjacent upper layer)
        up to `px` pixels, keeping alpha at 1.0 through the whole overlap band and only tapering
        in the last `taper_px` at the far end. RGB is filled from the nearest opaque pixel.
        Optional `ball_joint={"center": [cx, cy], "radius": r}` clips the extension to the round
        joint contour so rotated limbs keep a smooth arc instead of a hard flat chop.
      * role="over": multiply this upper layer's alpha by a one-sided smooth ramp only within
        `feather` pixels of the seam (EDT distance from `target_mask`, or distance to `cut_y`).
        Pixels away from the seam stay at 1.0 and alpha is never increased, so the original outer
        silhouette is never bloated. Optional `ball_joint` confines/smooths the ramp along the arc.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"apply_joint_seam_blend expects HxWx4 RGBA array, got {getattr(rgba, 'shape', None)}")
    role_n = str(role).strip().lower() if isinstance(role, str) else ""
    if role_n not in ("under", "over"):
        raise ValueError(f"apply_joint_seam_blend: role must be 'under' or 'over', got {role!r}")

    h, w = rgba.shape[:2]
    target_f = _as_mask_2d(target_mask, (h, w), "target_mask")
    alpha_f = rgba[:, :, 3].astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) if cut_y is not None else (None, None)

    ball_mask = None
    if ball_joint is not None:
        if not isinstance(ball_joint, dict):
            raise ValueError("apply_joint_seam_blend: 'ball_joint' must be an object with center/radius")
        ball_mask = make_ball_joint_mask((h, w), ball_joint.get("center"), ball_joint.get("radius"))

    cut_val: float | None = None
    if cut_y is not None:
        try:
            cut_val = float(cut_y)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("apply_joint_seam_blend: 'cut_y' must be a finite number")
        if not np.isfinite(cut_val):
            raise ValueError("apply_joint_seam_blend: 'cut_y' must be a finite number")

    out_rgb = rgba[:, :, :3].astype(np.float32)
    new_alpha = alpha_f.copy()

    if role_n == "under":
        try:
            reach = float(px)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("apply_joint_seam_blend: 'px' must be a positive number")
        if not np.isfinite(reach):
            raise ValueError("apply_joint_seam_blend: 'px' must be a positive number")
        if reach <= 0.0:
            return rgba.copy()
        src_bin = alpha_f >= 0.5
        if not bool(src_bin.any()):
            return rgba.copy()
        allowed = target_f > 0.002
        if ball_mask is not None:
            allowed &= ball_mask >= 0.5
        if cut_val is not None:
            allowed &= np.abs(yy - cut_val) <= reach
        if not bool(allowed.any()):
            return rgba.copy()

        dist, labels = cv2.distanceTransformWithLabels(
            (~src_bin).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        sy, sx = np.where(src_bin)
        idx = np.clip(labels - 1, 0, len(sy) - 1)
        nearest_rgb = rgba[sy[idx], sx[idx], :3].astype(np.float32)

        try:
            taper = float(taper_px)
        except (TypeError, ValueError, OverflowError):
            taper = 1.5
        taper = max(0.0, min(taper if np.isfinite(taper) else 1.5, reach * 0.5))
        inner = max(0.0, reach - taper)
        if taper > 1e-3:
            t = np.clip((dist - inner) / taper, 0.0, 1.0)
            falloff = 1.0 - (t * t * (3.0 - 2.0 * t))
        else:
            falloff = (dist <= reach).astype(np.float32)
        ext = allowed & (dist <= reach)
        ext_alpha = np.where(ext, falloff, 0.0).astype(np.float32)
        # Core of the overlap band is strictly opaque (alpha = 1.0), eliminating any 0.75 dark band.
        # The taper only happens at the far rim of the extension (`dist > inner`), and the over
        # layer stays at full opacity wherever its composited counterpart is not yet opaque.
        core = allowed & (dist <= inner)
        ext_alpha = np.where(core, 1.0, ext_alpha).astype(np.float32)
        new_alpha = np.maximum(alpha_f, ext_alpha)
        gained = new_alpha > (alpha_f + 1e-4)
        if bool(gained.any()):
            old_w = np.clip(alpha_f / np.maximum(new_alpha, 1e-5), 0.0, 1.0)
            blended = out_rgb * old_w[:, :, None] + nearest_rgb * (1.0 - old_w[:, :, None])
            out_rgb = out_rgb.copy()
            out_rgb[gained] = blended[gained]
    else:
        try:
            feath = float(feather)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("apply_joint_seam_blend: 'feather' must be a non-negative number")
        if not np.isfinite(feath) or feath < 0.0:
            raise ValueError("apply_joint_seam_blend: 'feather' must be a non-negative number")
        if feath <= 0.0:
            return rgba.copy()
        if cut_val is not None:
            dist_to_seam = np.abs(yy - cut_val)
        else:
            target_bin = target_f > 0.5
            if not bool(target_bin.any()):
                return rgba.copy()
            # Under-extension support: the over layer may feather only where the under layer is
            # solidly opaque (or within 2px of it), guaranteeing a_over + a_under*(1-a_over) == 1.
            under_opaque = target_f >= 0.999
            if not bool(under_opaque.any()):
                return rgba.copy()
            dist_to_under = cv2.distanceTransform((~under_opaque).astype(np.uint8), cv2.DIST_L2, 5)
            dist_to_seam = cv2.distanceTransform((~target_bin).astype(np.uint8), cv2.DIST_L2, 5)
        t = np.clip(dist_to_seam / feath, 0.0, 1.0)
        ramp = t * t * (3.0 - 2.0 * t)
        if cut_val is None:
            # One-sided feather restricted to the under-extension core (2px safety collar so the
            # transition is seamless, never leaving a semi-transparent hole beyond the solid under).
            ramp = np.where(dist_to_under <= 2.0, ramp, 1.0)
        if ball_mask is not None:
            # Follow the ball-joint arc: fade only inside the circle; outside it keep alpha at 1.0
            # so we never thin the layer where no under-extension exists (prevents edge holes).
            ramp = np.where(ball_mask >= 0.5, ramp, 1.0)
        new_alpha = np.clip(alpha_f * ramp, 0.0, 1.0)

    out_rgb_u8 = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    out_a_u8 = np.clip(np.round(new_alpha * 255.0), 0, 255).astype(np.uint8)
    return bleed_transparent_rgb(np.dstack([out_rgb_u8, out_a_u8]))

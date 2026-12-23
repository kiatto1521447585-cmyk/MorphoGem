#!/usr/bin/env python3
"""Cubism-readiness 11-check automatic auditor (0..100) and manifest.json writer (MIT License).

Compatible with Kinetic2D Rig Contract v1.0. Evaluates 11 equal-weight checks:
  1. canvas_alignment      PNG dimensions == bbox; bbox inside canvas (20px tolerance)
  2. rgba_alpha            every layer is an 8-bit straight RGBA PNG
  3. cubism_naming         unique ASCII Cubism IDs starting with a letter; >= --min-groups folders
  4. rig_structure         unique ids, single root bone, no cycles, valid boneId / binding params /
                           physics / expression / motion / quickActionIds / variantToggle refs
  5. clip_masks            clipTo targets exist, are not self, and draw below the clipped layer
  6. edge_decontamination  bright-white ratio on semi-transparent edges (mean < 12%, worst < 35%)
  7. cavity_cleanup        no large pure-white enclosed blobs inside non-white layers
  8. seamless_composite    default layers re-composite base master (holes < 0.5%, MAE < 14); N/A if no master
  9. motion_coverage       >= 1 looping idle motion, >= 1 expression, loops start == end
 10. optional_assets       multiViewHead / lighting / backdropImage files exist and match contract
 11. psd_integrity         export/<characterId>-cubism.psd layer count & canvas match rig.json

Prints manifest JSON to stdout (and human checklist to stderr unless `--json` or `--json-only`).

Examples:
  python scripts/live2d/audit_rig.py --character-dir ./my-char
  python scripts/live2d/audit_rig.py --character-dir ./my-char --strict --json
  python scripts/live2d/audit_rig.py --character-dir ./my-char --allow-white eye_l_white,eye_r_white
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from psd_tools import PSDImage
except ImportError:
    PSDImage = None

BINDING_PROPS = {
    "tx",
    "ty",
    "rotation",
    "scaleX",
    "scaleY",
    "opacity",
    "skewX",
    "skewY",
    "perspectiveX",
    "perspectiveY",
    "breatheExpand",
    "swayBottom",
    "squashY",
    "arcBend",
}
PARAM_GROUPS = {"Head", "Eyes", "Brows", "Mouth", "Body", "Combat", "Action", "Physics"}
CUBISM_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
VIEW_KEYS = {"left", "right", "up", "down", "up_left", "up_right", "down_left", "down_right"}


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _safe_child(base_dir: Path, rel: object) -> Path | None:
    """Resolve `rel` strictly inside `base_dir`; reject absolute paths, drive letters and `..`."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    raw = rel.strip()
    if "\x00" in raw or raw.startswith(("/", "\\")) or ":" in raw:
        return None
    p = Path(raw)
    if p.is_absolute() or p.drive or any(part == ".." for part in p.parts):
        return None
    base = base_dir.resolve()
    try:
        target = (base / p).resolve()
        target.relative_to(base)
    except (OSError, ValueError):
        return None
    return target if target != base else None


def make_check(cid: str, label: str, passed: bool, detail: str) -> dict:
    return {"id": cid, "label": label, "passed": bool(passed), "detail": detail}


def first_existing(char_dir: Path, candidates: list[str]) -> str | None:
    for c in candidates:
        resolved = _safe_child(char_dir, c)
        if resolved is not None and resolved.is_file():
            return c
    return None


def find_base_image(char_dir: Path, manifest: dict) -> str | None:
    cands = [manifest.get("baseImage", "")]
    for ext in ("png", "jpg", "jpeg", "webp"):
        cands.append(f"generated/base_neutral.{ext}")
    return first_existing(char_dir, cands)


def is_light_layer(arr: np.ndarray) -> bool:
    """Return True when the layer itself is predominantly white/very light (sclera, white cloth)."""
    opaque = arr[:, :, 3] >= 250
    if int(opaque.sum()) < 16:
        return False
    return float(np.median(arr[:, :, :3][opaque].min(axis=1))) > 225.0


def _dict_list(value: object) -> list[dict]:
    """Return only dict entries from a list-like field; non-lists degrade to an empty list."""
    if not isinstance(value, list):
        return []
    return [x for x in value if isinstance(x, dict)]


def _num(value: object, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return num if np.isfinite(num) else default


def default_opacity_factor(layer: dict, params: dict[str, dict]) -> float:
    """Product of layer opacity bindings evaluated at parameter defaults (clamped linear)."""
    factor = 1.0
    bindings = layer.get("bindings", [])
    if not isinstance(bindings, list):
        return factor
    for bd in bindings:
        if not isinstance(bd, dict) or bd.get("property") != "opacity" or bd.get("param") not in params:
            continue
        val = _num(params[bd["param"]].get("default"), 0.0)
        in_rng, out_rng = bd.get("inputRange"), bd.get("outputRange")
        if not (isinstance(in_rng, list) and len(in_rng) == 2 and isinstance(out_rng, list) and len(out_rng) == 2):
            continue
        try:
            i0, i1 = float(in_rng[0]), float(in_rng[1])
            o0, o1 = float(out_rng[0]), float(out_rng[1])
        except (TypeError, ValueError, OverflowError):
            continue
        t = 0.0 if i1 == i0 else min(1.0, max(0.0, (val - i0) / (i1 - i0)))
        factor *= min(1.0, max(0.0, o0 + (o1 - o0) * t))
    return factor


def _asset_available(char_dir: Path, rel: object) -> bool:
    """True when a declared asset path is present inside `char_dir` (or a built-in procedural asset)."""
    if not isinstance(rel, str) or not rel.strip():
        return False
    if rel.startswith("procedural://"):
        return True
    target = _safe_child(char_dir, rel)
    return target is not None and target.is_file()


def build_capability_report(
    char_dir: Path,
    rig: dict,
    images: dict[str, np.ndarray],
    params: dict[str, dict],
) -> dict:
    """Summarize real rig capabilities and graceful fallbacks without changing the 11-check score."""
    char_dir = Path(char_dir)
    layers = _dict_list(rig.get("layers"))
    ids = [str(l.get("id", "")) for l in layers]
    ids_lower = [i.lower() for i in ids]

    def _has(patterns: tuple[str, ...]) -> list[str]:
        found: list[str] = []
        for lid, low in zip(ids, ids_lower):
            if any(re.search(p, low) for p in patterns):
                found.append(lid)
        return found

    # ---- eyeBlink ----
    closed_layers = _has((r"^eye_.*closed", r"^closed_eye", r"^eyelid.*closed"))
    eyelid_layers = _has((r"eyelid",))
    if closed_layers:
        blink_mode = "dedicated_closed_art"
        blink_detail = f"{len(closed_layers)} dedicated closed-eye art layer(s) available."
    elif eyelid_layers:
        blink_mode = "eyelid_curtain"
        blink_detail = f"{len(eyelid_layers)} eyelid curtain layer(s) cover the eyes when blinking."
    else:
        blink_mode = "squash_fallback"
        blink_detail = "No dedicated closed-eye art or eyelid curtain; blink relies on squash scaling."

    # ---- mouth ----
    mouth_layers = _has((r"mouth", r"lip", r"viseme", r"tongue", r"teeth", r"tooth", r"jaw", r"cavity"))
    has_cavity = bool(_has((r"cavity", r"mouth[_-]?(inner|interior|back)", r"throat")))
    has_tongue = bool(_has((r"tongue",)))
    has_teeth = bool(_has((r"teeth", r"tooth")))
    viseme_layers = [
        lid
        for lid, low in zip(ids, ids_lower)
        if re.search(r"viseme", low)
        or re.search(r"mouth.*(open|closed|smile|a|i|u|e|o|shape|frown|grin)$", low)
    ]
    if has_cavity and has_tongue:
        mouth_mode = "separate_cavity_and_tongue"
        mouth_detail = "Mouth cavity and tongue are separate drawable layers."
    elif len(set(viseme_layers)) >= 2 or len(mouth_layers) >= 2:
        mouth_mode = "viseme_layers"
        mouth_detail = "Multiple mouth / viseme layers are declaratively available."
    else:
        mouth_mode = "single_mouth_scale"
        mouth_detail = "Single mouth layer animated by scale / arcBend bindings."
    mouth_layers_out = list(dict.fromkeys(mouth_layers + viseme_layers))

    # ---- headTurnMorph ----
    hv_views: list[str] = []
    hv_detail = "No multiViewHead optical-flow head morph declared."
    mv_rel = rig.get("multiViewHead")
    if mv_rel:
        mv_path = _safe_child(char_dir, mv_rel)
        if mv_path is None or not mv_path.is_file():
            hv_detail = f"multiViewHead path is missing or outside the character directory: {mv_rel!r}."
        else:
            try:
                hv_meta = json.loads(mv_path.read_text(encoding="utf-8"))
                raw_views = hv_meta.get("views") if isinstance(hv_meta, dict) else None
                if isinstance(raw_views, dict):
                    hv_views = [k for k in ("left", "right", "up", "down") if k in raw_views]
                hv_detail = (
                    f"multiViewHead provides optical-flow views: {', '.join(hv_views)}."
                    if hv_views
                    else "multiViewHead declares no cardinal optical-flow views."
                )
            except (OSError, json.JSONDecodeError, AttributeError) as exc:
                hv_detail = f"multiViewHead could not be parsed: {exc}."
    has_all4 = all(k in hv_views for k in ("left", "right", "up", "down"))
    if has_all4:
        hv_mode = "4way_optical_flow"
    elif len(hv_views) >= 1:
        # Front view + at least one optical-flow view = 2-way morph (e.g. front<->left).
        hv_mode = "2way_optical_flow"
    else:
        hv_mode = "affine_25d_only"

    # ---- lighting25d ----
    lighting = rig.get("lighting") if isinstance(rig.get("lighting"), dict) else {}
    has_normal = _asset_available(char_dir, lighting.get("normalMap"))
    has_specular = _asset_available(char_dir, lighting.get("specularMask"))
    has_hair_flow = _asset_available(char_dir, lighting.get("hairFlowMap"))
    depth_keys = ("depthMap", "depthMapBase", "depthMapGuard", "depthMapSoft")
    has_depth = any(_asset_available(char_dir, lighting.get(k)) for k in depth_keys)
    lighting_out = {
        "hasNormalMap": bool(has_normal),
        "hasSpecularMask": bool(has_specular),
        "hasDepthMap": bool(has_depth),
        "hasHairFlowMap": bool(has_hair_flow),
    }

    # ---- symmetry ----
    side_pairs: dict[str, dict[str, list[str]]] = {}
    for lid, low in zip(ids, ids_lower):
        m_tail = re.match(r"^(.*)_(l|r)$", low)
        m_mid = re.match(r"^(.*)_(l|r)_(.*)$", low)
        if m_tail:
            base_key, side, suffix = m_tail.group(1), m_tail.group(2), ""
        elif m_mid:
            base_key, side, suffix = m_mid.group(1) + ("_" + m_mid.group(3) if m_mid.group(3) else ""), m_mid.group(2), m_mid.group(3)
        else:
            continue
        entry = side_pairs.setdefault(base_key, {"l": [], "r": []})
        entry[side].append(lid)
    paired_parts: list[str] = []
    unpaired_parts: list[str] = []
    for base_key in sorted(side_pairs):
        entry = side_pairs[base_key]
        if entry["l"] and entry["r"]:
            paired_parts.append(base_key)
        elif entry["l"]:
            unpaired_parts.extend(entry["l"])
        elif entry["r"]:
            unpaired_parts.extend(entry["r"])
    # Required common pairs count as missing when neither side exists only if the rig has the part on neither side?
    # We only flag asymmetric presence (one side exists without its mirror), which is the actionable defect.
    all_paired = bool(paired_parts) and not unpaired_parts
    symmetry_out = {
        "pairedParts": paired_parts,
        "unpairedParts": unpaired_parts,
        "allSymmetricPaired": all_paired,
    }

    # ---- gesturesAndPoses ----
    forearm_layers = _has((r"forearm",))
    guard_layers = [str(l.get("id", "")) for l in layers if l.get("stanceGroup") in ("guard", "relaxed")]
    hand_layers = _has((r"hand", r"gesture", r"fist", r"palm", r"finger", r"peace", r"wave", r"point"))
    has_forearm_swap = len(forearm_layers) >= 2 or any(
        re.search(r"forearm.*(swap|alt|guard|variant|flex|b$)", x) for x in ids_lower
    )
    has_variant_toggle = bool(rig.get("variantToggle")) or any(l.get("stanceGroup") == "guard" for l in layers)
    has_hand_gestures = bool(hand_layers)
    gesture_ids = list(dict.fromkeys(forearm_layers + guard_layers + hand_layers))
    gestures_out = {
        "hasForearmSwap": bool(has_forearm_swap),
        "hasVariantToggle": bool(has_variant_toggle),
        "hasHandGestureLayers": bool(has_hand_gestures),
        "layerIds": gesture_ids,
    }

    # ---- summary ----
    highlights: list[str] = []
    limitations: list[str] = []
    supported = 0
    fallback = 0

    def _tally(supported_flag: bool, ok_text: str, fallback_text: str) -> None:
        nonlocal supported, fallback
        if supported_flag:
            supported += 1
            highlights.append(ok_text)
        else:
            fallback += 1
            limitations.append(fallback_text)

    _tally(blink_mode != "squash_fallback", f"Eye blink: {blink_detail}", f"Eye blink: {blink_detail}")
    _tally(mouth_mode != "single_mouth_scale", f"Mouth: {mouth_detail}", f"Mouth: {mouth_detail}")
    _tally(hv_mode != "affine_25d_only", f"Head turn morph: {hv_detail}", f"Head turn morph: {hv_detail}")
    _tally(
        has_normal,
        "2.5D lighting: normal map present"
        + (" + specular mask" if has_specular else "")
        + (" + depth map" if has_depth else "")
        + (" + hair flow map" if has_hair_flow else ""),
        "2.5D lighting: no normal map; lighting disabled (flat shading).",
    )
    _tally(all_paired, f"Symmetry: {len(paired_parts)} paired left/right part(s).", f"Symmetry: unpaired part(s): {', '.join(unpaired_parts) or 'none detected'}.")
    _tally(
        has_variant_toggle or has_hand_gestures or has_forearm_swap,
        "Gestures & poses: " + ", ".join(gesture_ids[:8]),
        "Gestures & poses: no variant toggle, forearm swap or hand gesture layers.",
    )

    return {
        "eyeBlink": {
            "mode": blink_mode,
            "closedLayers": closed_layers,
            "eyelidLayers": eyelid_layers,
            "detail": blink_detail,
        },
        "mouth": {
            "mode": mouth_mode,
            "layers": mouth_layers_out,
            "hasCavity": has_cavity,
            "hasTongue": has_tongue,
            "hasTeeth": has_teeth,
            "detail": mouth_detail,
        },
        "headTurnMorph": {
            "available": hv_mode != "affine_25d_only",
            "mode": hv_mode,
            "views": hv_views,
            "hasAll4Cardinal": bool(has_all4),
            "detail": hv_detail,
        },
        "lighting25d": lighting_out,
        "symmetry": symmetry_out,
        "gesturesAndPoses": gestures_out,
        "summary": {
            "supportedCount": supported,
            "fallbackCount": fallback,
            "highlights": highlights,
            "limitations": limitations,
        },
    }


def _load_base_for_composite(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return `(base_rgb_on_white_f32, optional_alpha_u8)` for seamless composite comparison."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.uint8)
            if int(arr[:, :, 3].min()) < 255:
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                comp = Image.alpha_composite(bg, rgba).convert("RGB")
                return np.asarray(comp, dtype=np.float32), arr[:, :, 3].copy()
        return np.asarray(im.convert("RGB"), dtype=np.float32), None


HAIR_OVERLAY_RE = re.compile(
    r"^(hair_front|hair_back|front_hair|back_hair|bangs|ahoge|hair_side_|side_hair_)", re.IGNORECASE
)
ROTATION_UNITS = {"deg", "degree", "degrees", "rad", "radian", "radians"}
TORSO_BONE_RE = re.compile(r"torso|body|chest", re.IGNORECASE)
ARM_CHILD_RE = re.compile(r"arm|sleeve|cardigan|coat|jacket|shoulder", re.IGNORECASE)
NECK_CHILD_RE = re.compile(r"neck|collar", re.IGNORECASE)
HEAD_BONE_RE = re.compile(r"head|face|skull", re.IGNORECASE)
HEAD_CHILD_ATTACH_RE = re.compile(
    r"hat|cap|beret|hood|headwear|crown|tiara|headband|hairpin|hair_clip|ribbon|ear|horn|hair|ahoge|acc",
    re.IGNORECASE,
)
DIAGONAL_PAIRS = (("left", "up"), ("left", "down"), ("right", "up"), ("right", "down"))


def _valid_region(region: object) -> dict | None:
    if not isinstance(region, dict):
        return None
    vals = {}
    for key in ("x", "y", "width", "height"):
        try:
            v = float(region[key])
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isfinite(v):
            return None
        vals[key] = v
    if vals["width"] <= 0 or vals["height"] <= 0:
        return None
    return vals


def _regions_close(a: dict | None, b: dict | None, tol: float = 2.0) -> bool:
    if a is None or b is None:
        return False
    return all(abs(float(a[k]) - float(b[k])) <= tol for k in ("x", "y", "width", "height"))


def _grid_min_jacobian(flow: object, cols: int, rows: int, bw: float, bh: float) -> float | None:
    """Minimum normalized triangle Jacobian determinant on a `(cols+1)*(rows+1)` sampled flow grid."""
    try:
        cols, rows = int(cols), int(rows)
    except (TypeError, ValueError, OverflowError):
        return None
    if cols < 1 or rows < 1 or bw <= 0 or bh <= 0:
        return None
    need = (cols + 1) * (rows + 1) * 2
    if not isinstance(flow, list) or len(flow) != need:
        return None
    try:
        f = np.asarray(flow, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if f.ndim != 1 or not np.isfinite(f).all():
        return None
    f = f.reshape(rows + 1, cols + 1, 2)
    dx = float(bw) / cols
    dy = float(bh) / rows
    xs = np.arange(cols + 1, dtype=np.float64)[None, :] * dx + f[:, :, 0]
    ys = np.arange(rows + 1, dtype=np.float64)[:, None] * dy + f[:, :, 1]
    x00, x10, x01, x11 = xs[:-1, :-1], xs[:-1, 1:], xs[1:, :-1], xs[1:, 1:]
    y00, y10, y01, y11 = ys[:-1, :-1], ys[:-1, 1:], ys[1:, :-1], ys[1:, 1:]
    unit = max(1e-9, dx * dy)
    d1 = ((x10 - x00) * (y01 - y00) - (y10 - y00) * (x01 - x00)) / unit
    d2 = ((x11 - x10) * (y01 - y10) - (y11 - y10) * (x01 - x10)) / unit
    if not np.isfinite(d1).all() or not np.isfinite(d2).all():
        return None
    return round(float(min(float(d1.min()), float(d2.min()))), 4)


def _layer_union_bbox(bone_layers: list[dict]) -> dict | None:
    xs0, ys0, xs1, ys1 = [], [], [], []
    for l in bone_layers:
        b = l.get("bbox")
        if not isinstance(b, dict):
            continue
        try:
            x, y, w, h = float(b["x"]), float(b["y"]), float(b["width"]), float(b["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(np.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            continue
        xs0.append(x)
        ys0.append(y)
        xs1.append(x + w)
        ys1.append(y + h)
    if not xs0:
        return None
    return {"x": min(xs0), "y": min(ys0), "width": max(xs1) - min(xs0), "height": max(ys1) - min(ys0)}


def build_stability_diagnostics(char_dir: Path, rig: dict) -> dict:
    """Package-3 stability & anti-footgun diagnostics (does NOT alter the 11-check score).

    Four checks:
      1. rotationUnitAmbiguity  — rotation bindings without explicit unit whose magnitude <= 1.6
      2. headMorphOverlayHair   — head_morph.json overlayLayers containing hair-type layers
      3. headMorphJacobian      — head_morph.json view / 50-50 diagonal mesh min Jacobian det <= 0
      4. childPerspectiveSync   — arm/sleeve/coat children under torso without perspective sync
    """
    char_dir = Path(char_dir)
    warnings: list[dict] = []
    all_bones = [b for b in _dict_list(rig.get("bones")) if isinstance(b.get("id"), str) and b["id"]]
    all_layers = [l for l in _dict_list(rig.get("layers")) if isinstance(l.get("id"), str) and l["id"]]

    # ---- 1. rotationUnitAmbiguity ----
    rot_hits: list[dict] = []
    for owner_type, owners in (("bone", all_bones), ("layer", all_layers)):
        for owner in owners:
            bindings = owner.get("bindings")
            if not isinstance(bindings, list):
                continue
            for bd in bindings:
                if not isinstance(bd, dict) or bd.get("property") != "rotation":
                    continue
                out = bd.get("outputRange")
                if not (isinstance(out, list) and len(out) == 2):
                    continue
                try:
                    o0, o1 = float(out[0]), float(out[1])
                except (TypeError, ValueError, OverflowError):
                    continue
                if not (np.isfinite(o0) and np.isfinite(o1)):
                    continue
                mag = max(abs(o0), abs(o1))
                raw_unit = bd.get("unit")
                unit_norm = raw_unit.strip().lower() if isinstance(raw_unit, str) else ""
                if unit_norm in ROTATION_UNITS:
                    continue
                if mag <= 1.6:
                    hit = {
                        "ownerType": owner_type,
                        "ownerId": owner["id"],
                        "param": str(bd.get("param", "")),
                        "outputRange": [o0, o1],
                        "magnitude": round(mag, 4),
                    }
                    rot_hits.append(hit)
                    warnings.append({
                        "rule": "rotationUnitAmbiguity",
                        "severity": "warning",
                        "subject": f"{owner_type}:{owner['id']}",
                        "detail": (
                            f"rotation binding {hit['param']} outputRange={out} has magnitude {mag:.3f} <= 1.6 "
                            "without an explicit unit; engine will treat it as radians. Add unit: \"deg\"."
                        ),
                    })

    # ---- shared head_morph.json load ----
    hm = None
    hm_rel = rig.get("multiViewHead")
    hm_checked = False
    if isinstance(hm_rel, str) and hm_rel.strip():
        hm_path = _safe_child(char_dir, hm_rel)
        if hm_path is not None and hm_path.is_file():
            try:
                parsed = json.loads(hm_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    hm = parsed
                    hm_checked = True
            except (OSError, json.JSONDecodeError):
                hm = None

    # ---- 2. headMorphOverlayHair ----
    hair_overlays: list[str] = []
    if hm is not None:
        overlay_list = hm.get("overlayLayers")
        if isinstance(overlay_list, list):
            for lid in overlay_list:
                if isinstance(lid, str) and HAIR_OVERLAY_RE.search(lid):
                    hair_overlays.append(lid)
                    warnings.append({
                        "rule": "headMorphOverlayHair",
                        "severity": "warning",
                        "subject": f"head_morph.overlayLayers:{lid}",
                        "detail": (
                            f"hair-type layer '{lid}' is in overlayLayers: overrides native 3D spherical "
                            "hair-crown morph and may shear from bare-head optical-flow extrapolation."
                        ),
                    })

    # ---- 3. headMorphJacobian ----
    per_view: dict[str, float | None] = {}
    diagonals_out: dict[str, float | None] = {}
    inverted_views: list[str] = []
    inverted_diags: list[str] = []
    jac_checked = False
    invalid_views = []
    if hm is not None:
        grid = hm.get("meshGrid")
        bbox = hm.get("bbox")
        cols = rows = None
        if isinstance(grid, list) and len(grid) == 2:
            try:
                cols, rows = int(grid[0]), int(grid[1])
            except (TypeError, ValueError, OverflowError):
                cols = rows = None
        bw = bh = None
        if isinstance(bbox, dict):
            try:
                bw, bh = float(bbox.get("width")), float(bbox.get("height"))
            except (TypeError, ValueError, OverflowError):
                bw = bh = None
        views = hm.get("views") if isinstance(hm.get("views"), dict) else {}
        flows: dict[str, list] = {}
        if cols and rows and cols > 0 and rows > 0 and bw and bh and bw > 0 and bh > 0 and np.isfinite([bw, bh]).all():
            for vname, vdata in views.items():
                flow = vdata.get("fwdFlow") if isinstance(vdata, dict) else None
                det = _grid_min_jacobian(flow, cols, rows, bw, bh)
                if det is None:
                    invalid_views.append(str(vname))
                    continue
                per_view[str(vname)] = det
                flows[str(vname)] = flow
                if det <= 0:
                    inverted_views.append(str(vname))
                    warnings.append({
                        "rule": "headMorphJacobian",
                        "severity": "blocking",
                        "subject": f"head_morph.views.{vname}",
                        "detail": f"view '{vname}' mesh has inverted/folded quads: minJacobianDet={det} <= 0.",
                    })
            for vh, vv in DIAGONAL_PAIRS:
                if vh in flows and vv in flows and len(flows[vh]) == len(flows[vv]):
                    blended = [0.5 * float(a) + 0.5 * float(b) for a, b in zip(flows[vh], flows[vv])]
                    det_d = _grid_min_jacobian(blended, cols, rows, bw, bh)
                    if det_d is None:
                        continue
                    key = f"{vh}+{vv}"
                    diagonals_out[key] = det_d
                    if det_d <= 0:
                        inverted_diags.append(key)
                        warnings.append({
                            "rule": "headMorphJacobian",
                            "severity": "blocking",
                            "subject": f"head_morph.diagonals.{key}",
                            "detail": f"50/50 diagonal '{key}' mesh has inverted/folded quads: minJacobianDet={det_d} <= 0.",
                        })

    jac_checked = bool(per_view)
    if isinstance(hm_rel, str) and hm_rel.strip() and (not jac_checked or invalid_views):
        warnings.append({
            "rule": "headMorphJacobian", "severity": "blocking", "subject": hm_rel,
            "detail": "Missing or invalid head grid / flow data: " + ", ".join(invalid_views),
        })

    # ---- 4. childPerspectiveSync ----
    cps_issues: list[dict] = []
    bone_by_id = {b["id"]: b for b in all_bones}
    layers_by_bone: dict[str, list[dict]] = {}
    for l in all_layers:
        bid = l.get("boneId")
        if isinstance(bid, str) and bid:
            layers_by_bone.setdefault(bid, []).append(l)

    def _has_prop(owner: dict, props: tuple[str, ...]) -> bool:
        bindings = owner.get("bindings")
        if not isinstance(bindings, list):
            return False
        return any(isinstance(bd, dict) and bd.get("property") in props for bd in bindings)

    def _bone_effective_region(bone: dict) -> dict | None:
        reg = _valid_region(bone.get("region"))
        if reg is not None:
            return reg
        return _layer_union_bbox(layers_by_bone.get(bone["id"], []))

    for parent_bone in all_bones:
        is_torso_parent = bool(TORSO_BONE_RE.search(parent_bone["id"]))
        is_head_parent = bool(HEAD_BONE_RE.search(parent_bone["id"]))
        if not (is_torso_parent or is_head_parent):
            continue
        if not _has_prop(parent_bone, ("perspectiveX", "perspectiveY")):
            continue
        parent_layers = layers_by_bone.get(parent_bone["id"], [])
        parent_depths: list[float] = []
        for pl in parent_layers:
            try:
                parent_depths.append(float(pl.get("depth", 0.0)))
            except (TypeError, ValueError, OverflowError):
                parent_depths.append(0.0)
        parent_region = _bone_effective_region(parent_bone)
        for child in all_bones:
            if child.get("parentId") != parent_bone["id"]:
                continue
            child_layers = layers_by_bone.get(child["id"], [])
            if is_torso_parent:
                if HEAD_BONE_RE.search(child["id"]):
                    continue
                is_named_attach = bool(
                    ARM_CHILD_RE.search(child["id"]) or NECK_CHILD_RE.search(child["id"])
                ) or any(
                    ARM_CHILD_RE.search(str(cl.get("id", ""))) or NECK_CHILD_RE.search(str(cl.get("id", "")))
                    for cl in child_layers
                )
                is_attached = is_named_attach or bool(child_layers)
                attach_kind = "torso-attached art (arm/sleeve/neck/collar)"
            else:
                is_named_attach = bool(HEAD_CHILD_ATTACH_RE.search(child["id"])) or any(
                    HEAD_CHILD_ATTACH_RE.search(str(cl.get("id", ""))) for cl in child_layers
                )
                is_attached = is_named_attach or bool(child_layers)
                attach_kind = "head-attached art (hat/headwear/ear/hair)"
            if not is_attached:
                continue
            if _has_prop(child, ("perspectiveX", "perspectiveY")) or child.get("inheritPerspective") is True:
                continue
            child_region = _valid_region(child.get("region"))
            region_ok = False
            if child_region is not None:
                if _regions_close(child_region, _valid_region(parent_bone.get("region"))) or _regions_close(
                    child_region, parent_region
                ):
                    region_ok = True
            child_depths: list[float] = []
            for cl in child_layers:
                try:
                    child_depths.append(float(cl.get("depth", 0.0)))
                except (TypeError, ValueError, OverflowError):
                    child_depths.append(0.0)
            depth_diff = 0.0
            if child_depths and parent_depths:
                depth_diff = max(abs(a - b) for a in child_depths for b in parent_depths)
            depth_ok = depth_diff <= 0.08
            if region_ok and depth_ok:
                continue
            issue = {
                "parentBone": parent_bone["id"],
                **({"torsoBone": parent_bone["id"]} if is_torso_parent else {"headBone": parent_bone["id"]}),
                "childBone": child["id"],
                "regionConsistent": bool(region_ok),
                "depthMaxDiff": round(float(depth_diff), 4),
                "hasPerspectiveBinding": False,
                "inheritPerspective": False,
            }
            cps_issues.append(issue)
            warnings.append({
                "rule": "childPerspectiveSync",
                "severity": "warning",
                "subject": f"bone:{child['id']}",
                "detail": (
                    f"child bone '{child['id']}' under '{parent_bone['id']}' drives {attach_kind} "
                    f"without perspectiveX/Y bindings or inheritPerspective:true, and its region/depth is out of sync "
                    f"(regionConsistent={region_ok}, depthMaxDiff={depth_diff:.3f})."
                ),
            })

    has_blocking = any(w["severity"] == "blocking" for w in warnings)

    # ---- 5. breatheExpandOvershoot ----
    breathe_hits: list[dict] = []
    for owner_type, owners in (("bone", all_bones), ("layer", all_layers)):
        for owner in owners:
            bindings = owner.get("bindings")
            if not isinstance(bindings, list):
                continue
            for bd in bindings:
                if not isinstance(bd, dict) or bd.get("property") != "breatheExpand":
                    continue
                out = bd.get("outputRange")
                if not (isinstance(out, (list, tuple)) and len(out) == 2):
                    continue
                try:
                    o0, o1 = float(out[0]), float(out[1])
                except (TypeError, ValueError, OverflowError):
                    continue
                if not (np.isfinite(o0) and np.isfinite(o1)):
                    continue
                mag = max(abs(o0), abs(o1))
                if mag > 0.25:
                    hit = {
                        "ownerType": owner_type,
                        "ownerId": owner["id"],
                        "param": str(bd.get("param", "")),
                        "outputRange": [o0, o1],
                        "magnitude": round(mag, 4),
                    }
                    breathe_hits.append(hit)
                    warnings.append({
                        "rule": "breatheExpandOvershoot",
                        "severity": "warning",
                        "subject": f"{owner_type}:{owner['id']}",
                        "detail": (
                            f"breatheExpand binding {hit['param']} outputRange={list(out)} has magnitude {mag:.3f} > 0.25; "
                            "the engine multiplies breatheExpand internally by ~1.4, so [0, 1] balloons the torso like a "
                            "balloon on inhale. Use a subtle range such as [0, 0.02] ~ [0, 0.06] (template default [0, 0.04])."
                        ),
                    })

    # ---- 6. closedEyeLeak ----
    def _clamp01(v: float) -> float:
        return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)

    def _eval_binding_range(bd: dict, x: float) -> float | None:
        inp = bd.get("inputRange")
        out = bd.get("outputRange")
        if not (isinstance(inp, (list, tuple)) and len(inp) == 2 and isinstance(out, (list, tuple)) and len(out) == 2):
            return None
        try:
            i0, i1 = float(inp[0]), float(inp[1])
            o0, o1 = float(out[0]), float(out[1])
        except (TypeError, ValueError, OverflowError):
            return None
        if not all(np.isfinite(v) for v in (i0, i1, o0, o1)):
            return None
        if abs(i1 - i0) < 1e-9:
            return None
        t = (float(x) - i0) / (i1 - i0)
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        return o0 + (o1 - o0) * t

    def _opacity_at_closed(layer: dict, eye_side: str, open_param: str) -> float:
        bindings = layer.get("bindings")
        result = None
        has_opacity_binding = False
        if isinstance(bindings, list):
            for bd in bindings:
                if not isinstance(bd, dict) or bd.get("property") != "opacity":
                    continue
                if bd.get("param") != open_param:
                    continue
                val = _eval_binding_range(bd, 0.0)
                if val is None:
                    continue
                has_opacity_binding = True
                v = _clamp01(val)
                result = v if result is None else (result * v)
        if not has_opacity_binding:
            dflt = layer.get("defaultOpacity", 1.0)
            if isinstance(dflt, bool) or not isinstance(dflt, (int, float, np.integer, np.floating)):
                dflt = 1.0
            try:
                dval = float(dflt)
            except (TypeError, ValueError, OverflowError):
                dval = 1.0
            if not np.isfinite(dval):
                dval = 1.0
            return _clamp01(dval)
        return result if result is not None else 1.0

    closed_leaks: list[dict] = []
    layer_ids = {l["id"] for l in all_layers}
    for side, closed_candidates, visible_re, open_param in (
        ("l", ("eye_l_closed", "eye_closed_l"), re.compile(r"^(?:eye_l_white|eye_white_l|eye_l_iris|iris_l|eye_l_highlight|highlight_l)$", re.IGNORECASE), "ParamEyeLOpen"),
        ("r", ("eye_r_closed", "eye_closed_r"), re.compile(r"^(?:eye_r_white|eye_white_r|eye_r_iris|iris_r|eye_r_highlight|highlight_r)$", re.IGNORECASE), "ParamEyeROpen"),
    ):
        if not any(cid in layer_ids for cid in closed_candidates):
            continue
        for layer in all_layers:
            lid = layer["id"]
            if not visible_re.match(lid):
                continue
            if layer.get("defaultVisible") is False:
                continue
            op = _opacity_at_closed(layer, side, open_param)
            if op >= 0.5:
                closed_leaks.append({
                    "side": side,
                    "layerId": lid,
                    "param": open_param,
                    "opacityAtClosed": round(float(op), 4),
                    "threshold": 0.5,
                })
                warnings.append({
                    "rule": "closedEyeLeak",
                    "severity": "warning",
                    "subject": f"layer:{lid}",
                    "detail": (
                        f"dedicated closed-eye layer exists for eye '{side}' but '{lid}' stays at opacity "
                        f"{op:.2f} >= 0.5 when {open_param}=0 (no opacity fade binding); a thin sliver of "
                        f"sclera/iris/highlight will leak above the closed lash. Add "
                        f'{{"param": "{open_param}", "property": "opacity", "inputRange": [0, 0.14], '
                        '"outputRange": [0, 1]} to this layer (and clip/squash to match the lash).'
                    ),
                })

    if any(w["rule"] == "breatheExpandOvershoot" or w["rule"] == "closedEyeLeak" for w in warnings):
        has_blocking = any(w["severity"] == "blocking" for w in warnings)
    return {
        "warningCount": len(warnings),
        "hasBlockingIssue": has_blocking,
        "warnings": warnings,
        "rotationUnitAmbiguity": {
            "ok": not rot_hits,
            "count": len(rot_hits),
            "hits": rot_hits,
        },
        "headMorphOverlayHair": {
            "ok": not hair_overlays,
            "checked": bool(hm_checked),
            "path": hm_rel if isinstance(hm_rel, str) else None,
            "hairLayers": hair_overlays,
        },
        "headMorphJacobian": {
            "ok": bool(jac_checked and not invalid_views and not inverted_views and not inverted_diags),
            "invalidViews": invalid_views,
            "checked": bool(jac_checked),
            "perView": per_view,
            "diagonals": diagonals_out,
            "invertedViews": inverted_views,
            "invertedDiagonals": inverted_diags,
        },
        "childPerspectiveSync": {
            "ok": not cps_issues,
            "count": len(cps_issues),
            "issues": cps_issues,
        },
        "breatheExpandOvershoot": {
            "ok": not breathe_hits,
            "count": len(breathe_hits),
            "hits": breathe_hits,
        },
        "closedEyeLeak": {
            "ok": not closed_leaks,
            "count": len(closed_leaks),
            "leaks": closed_leaks,
        },
    }


BACK_HAIR_RE = re.compile(r"(?:^|_)(?:hair_?back|back_?hair)(?:$|_)", re.IGNORECASE)
FRONT_HAIR_RE = re.compile(r"(?:^|_)(?:hair_?front|front_?hair|bangs|hair_?side)(?:$|_)", re.IGNORECASE)
FACE_BASE_RE = re.compile(r"^(?:face|face_base|head_base)$", re.IGNORECASE)


def _layer_rect_int(ldef: dict, arr: np.ndarray, cw: int, ch: int) -> tuple[int, int, int, int, int, int] | None:
    """Return `(x0, y0, sx0, sy0, sx1, sy1)` clipped to canvas `(cw, ch)`, or None if disjoint."""
    b = ldef.get("bbox")
    if not isinstance(b, dict):
        return None
    x0 = int(round(_num(b.get("x"), 0.0)))
    y0 = int(round(_num(b.get("y"), 0.0)))
    lh, lw = arr.shape[:2]
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(cw, x0 + lw), min(ch, y0 + lh)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    return x0, y0, sx0, sy0, sx1, sy1


def _luma_f32(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def build_fidelity_diagnostics(
    rig: dict,
    images: dict[str, np.ndarray],
    params: dict[str, dict],
    *,
    base_rgb: np.ndarray | None = None,
    base_alpha: np.ndarray | None = None,
    imprint_max_corr: float = 0.72,
    min_tex_ratio: float = 0.72,
    min_tex_mae: float = 1.5,
    max_dark_inflation: float = 1.35,
    jaw_max_dark_delta: float = 35.0,
    jaw_max_jitter_pct: float = 10.0,
    min_back_hair_cov_pct: float = 75.0,
) -> dict:
    """Pixel-fidelity diagnostics (does NOT alter the 11-check Cubism audit score).

    1. `imprintCorrelation`: Detects foreground texture/shadow ghosting imprinted onto
       occluded backing layers (e.g. `hair_back` copying `hair_front` bangs). Flags when
       high-pass Pearson correlation in the opaque overlap interior exceeds `imprint_max_corr` (0.72).
    2. `visibleTextureFidelity`: When `base_rgb` (`base_neutral.*`) is present, checks every
       resting opaque normal-blend layer's unoccluded interior for AI brushwork over-smoothing
       (`lapRmsRatio < 0.72 && MAE > 1.5` where `origLapRms >= 2.0`) and muddy dark-pixel
       inflation (`darkInflation > 1.35 && netIncrease >= 2%`).
    3. `jawlineFidelity`: Quantitative chin/jawline checks on `face_base`:
       - `jawInnerDarkDelta` (`<= 35.0`): luminance drop on the interior rim band right inside
         the lower jawline relative to clean cheek/chin skin (catches muddy/dark chin seams).
       - `jawJitterPct` (`<= 10.0%`): fraction of lower jawline columns deviating > 1.5 px from
         a smooth 5-tap curve (catches sawtooth/jagged cuts without penalizing clean V-chins).
    4. `backHairCoverage`: When back-hair layers bracket `face_base` horizontally behind the head,
       verifies `backHairFaceCovPct >= 75.0%` over the eroded upper/mid face core so head turns
       do not reveal hollow cutouts behind the face.
    """
    cw = int(_num((rig.get("canvas") or {}).get("width"), 0))
    ch = int(_num((rig.get("canvas") or {}).get("height"), 0))
    layers = [l for l in _dict_list(rig.get("layers")) if isinstance(l.get("id"), str) and l["id"] in images]
    layers.sort(key=lambda l: _num(l.get("zIndex"), 0.0))
    by_id = {l["id"]: l for l in layers}

    resting: list[tuple[dict, float]] = []
    for l in layers:
        if not l.get("defaultVisible", True) or l.get("stanceGroup") == "guard":
            continue
        eff_op = float(_num(l.get("defaultOpacity"), 1.0)) * default_opacity_factor(l, params)
        if eff_op > 0.05:
            resting.append((l, eff_op))

    warnings: list[dict] = []

    # ---- 1. Foreground imprint correlation on overlapping backing/foreground pairs ----
    pair_keys: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_pair(back_id: str, front_id: str) -> None:
        if back_id == front_id or (back_id, front_id) in seen_pairs:
            return
        bl, fl = by_id.get(back_id), by_id.get(front_id)
        if bl is None or fl is None:
            return
        if _num(bl.get("zIndex"), 0.0) >= _num(fl.get("zIndex"), 0.0):
            return
        seen_pairs.add((back_id, front_id))
        pair_keys.append((back_id, front_id))

    for spec in _dict_list(rig.get("imprintChecks")):
        bid, fid = spec.get("back"), spec.get("front")
        if isinstance(bid, str) and isinstance(fid, str):
            _add_pair(bid, fid)

    resting_ids = [l["id"] for l, _ in resting]
    for bid in resting_ids:
        if BACK_HAIR_RE.search(bid):
            for fid in resting_ids:
                if FRONT_HAIR_RE.search(fid):
                    _add_pair(bid, fid)
        elif FACE_BASE_RE.search(bid):
            for fid in resting_ids:
                if FRONT_HAIR_RE.search(fid) and "side" not in fid.lower():
                    _add_pair(bid, fid)

    imprint_pairs: list[dict] = []
    max_imprint_corr = 0.0
    imprint_flagged: list[str] = []

    for bid, fid in pair_keys:
        bl, fl = by_id[bid], by_id[fid]
        barr, farr = images[bid], images[fid]
        brect = _layer_rect_int(bl, barr, cw, ch)
        frect = _layer_rect_int(fl, farr, cw, ch)
        if brect is None or frect is None:
            continue
        bx0, by0, bsx0, bsy0, bsx1, bsy1 = brect
        fx0, fy0, fsx0, fsy0, fsx1, fsy1 = frect
        ix0, iy0 = max(bsx0, fsx0), max(bsy0, fsy0)
        ix1, iy1 = min(bsx1, fsx1), min(bsy1, fsy1)
        if (ix1 - ix0) * (iy1 - iy0) < 256:
            continue
        bsub = barr[iy0 - by0 : iy1 - by0, ix0 - bx0 : ix1 - bx0]
        fsub = farr[iy0 - fy0 : iy1 - fy0, ix0 - fx0 : ix1 - fx0]
        ov = (bsub[:, :, 3] >= 204) & (fsub[:, :, 3] >= 204)
        if cv2 is not None and bool(ov.any()):
            ov = cv2.erode(ov.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ov_px = int(ov.sum())
        if ov_px < 256:
            continue

        yb = _luma_f32(bsub[:, :, :3])
        yf = _luma_f32(fsub[:, :, :3])
        if cv2 is not None:
            hpb = yb - cv2.GaussianBlur(yb, (0, 0), 6.0)
            hpf = yf - cv2.GaussianBlur(yf, (0, 0), 6.0)
        else:
            hpb = yb - float(yb[ov].mean())
            hpf = yf - float(yf[ov].mean())

        vb = hpb[ov] - float(hpb[ov].mean())
        vf = hpf[ov] - float(hpf[ov].mean())
        sb = float(np.sqrt(np.mean(vb * vb)))
        sf = float(np.sqrt(np.mean(vf * vf)))
        if sb < 2.0 or sf < 2.0:
            corr = 0.0
        else:
            corr = float(np.mean(vb * vf) / (sb * sf))
            corr = max(-1.0, min(1.0, corr))

        passed = corr <= float(imprint_max_corr)
        max_imprint_corr = max(max_imprint_corr, corr)
        rec = {
            "back": bid,
            "front": fid,
            "overlapPixels": ov_px,
            "correlation": round(corr, 4),
            "passed": passed,
        }
        imprint_pairs.append(rec)
        if not passed:
            pair_label = f"{bid}<-{fid}"
            imprint_flagged.append(pair_label)
            warnings.append({
                "rule": "foregroundImprint",
                "severity": "warning",
                "subject": pair_label,
                "detail": (
                    f"Backing layer '{bid}' shows foreground imprint correlation {corr:.3f} > "
                    f"{imprint_max_corr:.2f} with '{fid}' over {ov_px} px; regenerate backing layer "
                    "in isolation (omit full portrait from reference inputs)."
                ),
            })

    # ---- 2. Unoccluded interior brushwork fidelity & dark-pixel inflation ----
    vis_checked = False
    vis_layers_out: list[dict] = []
    vis_flagged: list[str] = []
    min_vis_tex_ratio: float | None = None
    worst_vis_tex_mae = 0.0
    max_dark_infl = 1.0

    if base_rgb is not None and cv2 is not None and base_rgb.shape[:2] == (ch, cw) and resting:
        vis_checked = True
        clip_targets = {str(l["clipTo"]) for l, _ in resting if isinstance(l.get("clipTo"), str) and l.get("clipTo")}
        clip_alpha_canvas: dict[str, np.ndarray] = {}
        for l, _ in resting:
            if l["id"] not in clip_targets:
                continue
            arr = images[l["id"]]
            rect = _layer_rect_int(l, arr, cw, ch)
            if rect is None:
                continue
            x0, y0, sx0, sy0, sx1, sy1 = rect
            ca = np.zeros((ch, cw), dtype=np.float32)
            ca[sy0:sy1, sx0:sx1] = arr[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0, 3].astype(np.float32) / 255.0
            clip_alpha_canvas[l["id"]] = ca

        k_erode5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for idx, (l, eff_op) in enumerate(resting):
            if eff_op < 0.95 or str(l.get("blendMode") or "normal") != "normal":
                continue
            arr = images[l["id"]]
            rect = _layer_rect_int(l, arr, cw, ch)
            if rect is None:
                continue
            x0, y0, sx0, sy0, sx1, sy1 = rect
            sh, sw = sy1 - sy0, sx1 - sx0
            if sh * sw < 256:
                continue

            sub = arr[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
            lay_a = sub[:, :, 3].astype(np.float32) / 255.0
            lay_fg = lay_a >= 0.92
            if not bool(lay_fg.any()):
                continue
            lay_fg_in = cv2.erode(lay_fg.astype(np.uint8), k_erode5) > 0

            above_a = np.zeros((sh, sw), dtype=np.float32)
            for up_l, up_op in resting[idx + 1 :]:
                up_arr = images[up_l["id"]]
                up_rect = _layer_rect_int(up_l, up_arr, cw, ch)
                if up_rect is None:
                    continue
                ux0, uy0, usx0, usy0, usx1, usy1 = up_rect
                ix0, iy0 = max(sx0, usx0), max(sy0, usy0)
                ix1, iy1 = min(sx1, usx1), min(sy1, usy1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                ua = up_arr[iy0 - uy0 : iy1 - uy0, ix0 - ux0 : ix1 - ux0, 3].astype(np.float32) / 255.0
                ua = ua * float(up_op)
                cid = up_l.get("clipTo")
                if isinstance(cid, str) and cid in clip_alpha_canvas:
                    ua = ua * clip_alpha_canvas[cid][iy0:iy1, ix0:ix1]
                cur = above_a[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0]
                above_a[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = cur + ua * (1.0 - cur)

            vis = lay_fg_in & (above_a < 0.05)
            if base_alpha is not None:
                vis &= base_alpha[sy0:sy1, sx0:sx1] >= 240
            vis_px = int(vis.sum())
            if vis_px < 256:
                continue

            lay_rgb = sub[:, :, :3].astype(np.float32)
            orig_sub = base_rgb[sy0:sy1, sx0:sx1]
            mae = float(np.abs(lay_rgb - orig_sub).mean(axis=2)[vis].mean())
            y_lay = _luma_f32(lay_rgb)
            y_orig = _luma_f32(orig_sub)

            lap_lay = cv2.Laplacian(y_lay, cv2.CV_32F, ksize=3)
            lap_orig = cv2.Laplacian(y_orig, cv2.CV_32F, ksize=3)
            orig_rms = float(np.sqrt(np.mean(lap_orig[vis] ** 2)))
            lay_rms = float(np.sqrt(np.mean(lap_lay[vis] ** 2)))
            tex_ratio: float | None = None
            tex_blur_fail = False
            if orig_rms >= 2.0:
                tex_ratio = lay_rms / orig_rms
                if min_vis_tex_ratio is None or tex_ratio < min_vis_tex_ratio:
                    min_vis_tex_ratio = tex_ratio
                tex_blur_fail = bool(tex_ratio < float(min_tex_ratio) and mae > float(min_tex_mae))

            p10, p90 = np.percentile(y_orig[vis], [10.0, 90.0])
            dark_thr = max(12.0, 0.25 * float(p90))
            hyst = 0.12 * max(0.0, float(p90 - p10))
            base_dark = float((y_orig[vis] <= dark_thr).mean())
            lay_dark = float((y_lay[vis] <= dark_thr).mean())
            new_dark = float(((y_lay[vis] <= dark_thr) & (y_orig[vis] > dark_thr + hyst)).mean())
            dark_infl = lay_dark / max(base_dark, 0.01)
            dark_fail = bool(
                dark_infl > float(max_dark_inflation)
                and (lay_dark - base_dark) >= 0.02
                and new_dark >= 0.015
            )

            worst_vis_tex_mae = max(worst_vis_tex_mae, mae)
            max_dark_infl = max(max_dark_infl, dark_infl)
            passed = not (tex_blur_fail or dark_fail)
            vis_layers_out.append({
                "id": l["id"],
                "unoccludedPixels": vis_px,
                "mae": round(mae, 3),
                "origLapRms": round(orig_rms, 3),
                "lapRmsRatio": round(tex_ratio, 4) if tex_ratio is not None else None,
                "darkInflation": round(dark_infl, 4),
                "darkNetIncrease": round(lay_dark - base_dark, 4),
                "passed": passed,
            })
            if not passed:
                vis_flagged.append(l["id"])
                reasons: list[str] = []
                if tex_blur_fail and tex_ratio is not None:
                    reasons.append(f"lapRmsRatio={tex_ratio:.3f} < {min_tex_ratio:.2f} (MAE={mae:.2f})")
                if dark_fail:
                    reasons.append(
                        f"darkInflation={dark_infl:.2f}x > {max_dark_inflation:.2f}x "
                        f"(+{(lay_dark - base_dark) * 100:.1f}% dark area)"
                    )
                warnings.append({
                    "rule": "visibleTextureFidelity",
                    "severity": "warning",
                    "subject": f"layer:{l['id']}",
                    "detail": (
                        f"Unoccluded interior of '{l['id']}' diverged from base master ({'; '.join(reasons)}); "
                        "enable restoreFromOrig in cut_plan.json to lock exposed pixels back to original art."
                    ),
                })

    # ---- 3. Quantitative jawline fidelity (jawInnerDarkDelta & jawJitterPct on face_base) ----
    jaw_checked = False
    jaw_layer_id: str | None = None
    jaw_inner_dark_delta: float | None = None
    jaw_jitter_pct: float | None = None
    jaw_dark_ok = True
    jaw_jitter_ok = True
    jaw_columns_checked = 0

    face_entry = next(((l, op) for l, op in resting if FACE_BASE_RE.search(l["id"])), None)
    if face_entry is not None and cv2 is not None:
        fl, _ = face_entry
        jaw_layer_id = fl["id"]
        farr = images[fl["id"]]
        fg_face = farr[:, :, 3] >= 200
        ys_f, xs_f = np.nonzero(fg_face)
        if ys_f.size >= 256:
            fy0, fy1 = int(ys_f.min()), int(ys_f.max()) + 1
            fx0, fx1 = int(xs_f.min()), int(xs_f.max()) + 1
            fh, fw = fy1 - fy0, fx1 - fx0
            if fh >= 32 and fw >= 24:
                jaw_checked = True
                crop_fg = fg_face[fy0:fy1, fx0:fx1]
                crop_luma = _luma_f32(farr[fy0:fy1, fx0:fx1, :3])
                d_in = cv2.distanceTransform(crop_fg.astype(np.uint8), cv2.DIST_L2, 5)

                yy, xx = np.mgrid[0:fh, 0:fw]
                # Lower jawline interior rim (skip outermost 2.2px intentional ink outline)
                rim_max = max(5.5, fh * 0.04)
                lower_band = (yy >= int(fh * 0.72)) & (xx >= int(fw * 0.12)) & (xx <= int(fw * 0.88))
                inner_rim = crop_fg & lower_band & (d_in >= 2.2) & (d_in <= rim_max)
                skin_min = max(7.0, fh * 0.06)
                skin_max = max(18.0, fh * 0.18)
                inner_skin = crop_fg & (yy >= int(fh * 0.50)) & (d_in >= skin_min) & (d_in <= skin_max)
                if int(inner_rim.sum()) >= 24 and int(inner_skin.sum()) >= 48:
                    skin_med = float(np.median(crop_luma[inner_skin]))
                    rim_p20 = float(np.percentile(crop_luma[inner_rim], 20.0))
                    jaw_inner_dark_delta = max(0.0, skin_med - rim_p20)
                    jaw_dark_ok = jaw_inner_dark_delta <= float(jaw_max_dark_delta)
                    if not jaw_dark_ok:
                        warnings.append({
                            "rule": "jawInnerDarkDelta",
                            "severity": "warning",
                            "subject": f"layer:{jaw_layer_id}",
                            "detail": (
                                f"Lower jawline interior rim on '{jaw_layer_id}' is {jaw_inner_dark_delta:.1f} luma "
                                f"darker than adjacent chin/cheek skin (> {jaw_max_dark_delta:.1f}); clean up dark jaw "
                                "fringe or re-cut face_base cleanly."
                            ),
                        })

                # Lower jawline contour jitter (deviation from 5-tap Gaussian curve over central 64% span)
                x_start = int(fw * 0.18)
                x_end = max(x_start + 1, int(fw * 0.82))
                y_mid = int(fh * 0.50)
                lower_fg = crop_fg[y_mid:, x_start:x_end]
                has_col = lower_fg.any(axis=0)
                # Bottom-most opaque y per column in lower half
                rev_idx = np.argmax(lower_fg[::-1, :], axis=0)
                y_bot_all = (lower_fg.shape[0] - 1 - rev_idx).astype(np.float32)

                # Longest contiguous valid column run
                best_run: tuple[int, int] = (0, 0)
                run_s = -1
                for ci, ok_c in enumerate(has_col):
                    if ok_c and run_s < 0:
                        run_s = ci
                    elif not ok_c and run_s >= 0:
                        if ci - run_s > best_run[1] - best_run[0]:
                            best_run = (run_s, ci)
                        run_s = -1
                if run_s >= 0 and len(has_col) - run_s > best_run[1] - best_run[0]:
                    best_run = (run_s, len(has_col))

                rs, re_ = best_run
                if re_ - rs >= 16:
                    y_prof = y_bot_all[rs:re_]
                    jaw_columns_checked = int(y_prof.size)
                    kern = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
                    padded = np.pad(y_prof, (2, 2), mode="edge")
                    y_smooth = np.convolve(padded, kern, mode="valid")
                    jitter_mask = np.abs(y_prof - y_smooth) > 1.5
                    jaw_jitter_pct = 100.0 * float(jitter_mask.mean())
                    jaw_jitter_ok = jaw_jitter_pct <= float(jaw_max_jitter_pct)
                    if not jaw_jitter_ok:
                        warnings.append({
                            "rule": "jawJitterPct",
                            "severity": "warning",
                            "subject": f"layer:{jaw_layer_id}",
                            "detail": (
                                f"Lower jawline contour on '{jaw_layer_id}' has {jaw_jitter_pct:.1f}% jagged columns "
                                f"(> {jaw_max_jitter_pct:.1f}% across {jaw_columns_checked} cols); smooth alpha edge."
                            ),
                        })

    # ---- 4. Back-hair coverage behind face_base (backHairFaceCovPct >= 75%) ----
    bh_checked = False
    bh_ok = True
    bh_cov_pct: float | None = None
    bh_layers_used: list[str] = []
    if face_entry is not None and cw > 0 and ch > 0:
        fl, _ = face_entry
        fz = _num(fl.get("zIndex"), 0.0)
        farr = images[fl["id"]]
        frect = _layer_rect_int(fl, farr, cw, ch)
        back_hairs = [
            l for l, _ in resting if BACK_HAIR_RE.search(l["id"]) and _num(l.get("zIndex"), 0.0) < fz
        ]
        if frect is not None and back_hairs:
            fx0_l, fy0_l, fsx0, fsy0, fsx1, fsy1 = frect
            fsub = farr[fsy0 - fy0_l : fsy1 - fy0_l, fsx0 - fx0_l : fsx1 - fx0_l]
            f_opaque = fsub[:, :, 3] >= 180
            ys_fc, xs_fc = np.nonzero(f_opaque)
            if ys_fc.size >= 256:
                ly0, ly1 = int(ys_fc.min()), int(ys_fc.max()) + 1
                lx0, lx1 = int(xs_fc.min()), int(xs_fc.max()) + 1
                lfh, lfw = ly1 - ly0, lx1 - lx0
                # Canvas band spanning horizontally beyond face sides to test if back hair surrounds head
                pad_x = max(8, int(lfw * 0.45))
                bx_s0 = max(0, fsx0 + lx0 - pad_x)
                bx_s1 = min(cw, fsx0 + lx1 + pad_x)
                by_s0 = fsy0 + ly0  # canvas y0 of face
                by_s1 = fsy0 + ly1
                bh_band = np.zeros((by_s1 - by_s0, bx_s1 - bx_s0), dtype=bool)
                for bhl in back_hairs:
                    bh_layers_used.append(bhl["id"])
                    bh_arr = images[bhl["id"]]
                    bh_rect = _layer_rect_int(bhl, bh_arr, cw, ch)
                    if bh_rect is None:
                        continue
                    bx0_l, by0_l, bsx0, bsy0, bsx1, bsy1 = bh_rect
                    ix0, iy0 = max(bx_s0, bsx0), max(by_s0, bsy0)
                    ix1, iy1 = min(bx_s1, bsx1), min(by_s1, bsy1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    bh_band[iy0 - by_s0 : iy1 - by_s0, ix0 - bx_s0 : ix1 - bx_s0] |= (
                        bh_arr[iy0 - by0_l : iy1 - by0_l, ix0 - bx0_l : ix1 - bx0_l, 3] >= 180
                    )

                face_rel_x0 = (fsx0 + lx0) - bx_s0
                face_rel_x1 = (fsx0 + lx1) - bx_s0
                face_mid_x = (face_rel_x0 + face_rel_x1) // 2
                has_left_hair = bool(bh_band[:, :face_mid_x].sum() >= 32)
                has_right_hair = bool(bh_band[:, face_mid_x:].sum() >= 32)

                face_core = f_opaque[ly0:ly1, lx0:lx1].copy()
                if cv2 is not None and min(lfh, lfw) >= 24:
                    er = max(3, int(min(lfh, lfw) * 0.04))
                    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er * 2 + 1, er * 2 + 1))
                    face_core = cv2.erode(face_core.astype(np.uint8), k_er) > 0
                # Upper & middle 80% of face (chin tip naturally rests over neck)
                face_core[int(lfh * 0.80) :, :] = False
                core_px = int(face_core.sum())
                if core_px >= 64:
                    bh_on_face = bh_band[:, face_rel_x0:face_rel_x1]
                    cov_px = int((bh_on_face & face_core).sum())
                    cov_pct = 100.0 * float(cov_px) / float(core_px)
                    # Only enforce when back hair actually frames both sides of the head or overlaps >=10%
                    if (has_left_hair and has_right_hair) or cov_pct >= 10.0:
                        bh_checked = True
                        bh_cov_pct = cov_pct
                        bh_ok = cov_pct >= float(min_back_hair_cov_pct)
                        if not bh_ok:
                            warnings.append({
                                "rule": "backHairFaceCoverage",
                                "severity": "warning",
                                "subject": f"layer:{','.join(bh_layers_used)}",
                                "detail": (
                                    f"Back hair covers only {cov_pct:.1f}% of the face core behind '{fl['id']}' "
                                    f"(< {min_back_hair_cov_pct:.1f}%); fill hollow head cutout in hair_back to prevent "
                                    "bald gaps on head turns."
                                ),
                            })

    return {
        "warningCount": len(warnings),
        "warnings": warnings,
        "imprintCorrelation": {
            "ok": not imprint_flagged,
            "checked": bool(imprint_pairs),
            "threshold": float(imprint_max_corr),
            "maxImprintCorr": round(max_imprint_corr, 4),
            "flaggedPairs": imprint_flagged,
            "pairs": imprint_pairs,
        },
        "visibleTextureFidelity": {
            "ok": not vis_flagged,
            "checked": vis_checked,
            "checkedLayers": len(vis_layers_out),
            "minVisTexRatio": round(min_vis_tex_ratio, 4) if min_vis_tex_ratio is not None else None,
            "worstVisTexMae": round(worst_vis_tex_mae, 3),
            "maxDarkInflation": round(max_dark_infl, 4),
            "flaggedLayers": vis_flagged,
            "layers": vis_layers_out,
        },
        "jawlineFidelity": {
            "ok": bool(jaw_dark_ok and jaw_jitter_ok),
            "checked": jaw_checked,
            "layerId": jaw_layer_id,
            "jawInnerDarkDelta": round(jaw_inner_dark_delta, 2) if jaw_inner_dark_delta is not None else None,
            "jawDarkThreshold": float(jaw_max_dark_delta),
            "jawDarkPassed": bool(jaw_dark_ok),
            "jawJitterPct": round(jaw_jitter_pct, 2) if jaw_jitter_pct is not None else None,
            "jawJitterThreshold": float(jaw_max_jitter_pct),
            "jawJitterPassed": bool(jaw_jitter_ok),
            "columnsChecked": jaw_columns_checked,
        },
        "backHairCoverage": {
            "ok": bool(bh_ok),
            "checked": bh_checked,
            "layers": bh_layers_used,
            "backHairFaceCovPct": round(bh_cov_pct, 2) if bh_cov_pct is not None else None,
            "threshold": float(min_back_hair_cov_pct),
        },
    }


def audit(char_dir: Path, min_groups: int, allow_white: set[str]) -> dict:
    char_dir = Path(char_dir)
    rig_path = _safe_child(char_dir, "rig.json")
    if rig_path is None or not rig_path.is_file():
        raise FileNotFoundError(f"rig.json not found in {char_dir}")
    try:
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"rig.json is not valid JSON: {exc}") from None
    if not isinstance(rig, dict):
        raise ValueError("rig.json must contain a JSON object")
    for req in ("characterId", "canvas"):
        if req not in rig:
            raise ValueError(f"rig.json is missing required field: {req}")
    if not isinstance(rig.get("canvas"), dict) or "width" not in rig["canvas"] or "height" not in rig["canvas"]:
        raise ValueError("rig.json canvas must contain width and height")
    old_manifest: dict = {}
    manifest_path = _safe_child(char_dir, "manifest.json")
    if manifest_path is None or (char_dir / "manifest.json").is_symlink():
        raise ValueError("Unsafe manifest.json path")
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            old_manifest = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            old_manifest = {}

    char_id = rig["characterId"]
    if not isinstance(char_id, str) or not char_id.strip():
        raise ValueError("rig.json characterId must be a non-empty string")
    if "/" in char_id or "\\" in char_id or ".." in char_id or ":" in char_id:
        raise ValueError("rig.json characterId must not contain path separators or traversal")
    try:
        cw, ch = int(rig["canvas"]["width"]), int(rig["canvas"]["height"])
    except (TypeError, ValueError, OverflowError):
        raise ValueError("rig.json canvas width/height must be integers") from None
    if cw <= 0 or ch <= 0:
        raise ValueError("rig.json canvas width/height must be positive")
    # Defensive normalization: malformed layer/bone/param containers degrade to empty lists
    # instead of raising AttributeError/TypeError deep inside the 11 individual checks.
    layers: list[dict] = _dict_list(rig.get("layers"))
    bones: list[dict] = _dict_list(rig.get("bones"))
    raw_params = _dict_list(rig.get("parameters"))
    params = {p["id"]: p for p in raw_params if isinstance(p.get("id"), str) and p["id"]}
    # Drop layers/bones lacking the minimum identity fields so later checks can report them cleanly.
    valid_layers: list[dict] = []
    for l in layers:
        if not isinstance(l.get("id"), str) or not l["id"]:
            continue
        bbox = l.get("bbox")
        if not isinstance(bbox, dict):
            continue
        try:
            for key in ("x", "y", "width", "height"):
                float(bbox[key])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(l.get("zIndex", 0), (int, float)):
            l = {**l, "zIndex": 0}
        valid_layers.append(l)
    layers = valid_layers
    bones = [b for b in bones if isinstance(b.get("id"), str) and b["id"]]
    checks: list[dict] = []

    # ---- 1 & 2. Per-layer image pass (canvas_alignment, rgba_alpha, edge, cavities) ----
    dim_err: list[str] = []
    rgba_err: list[str] = []
    fringe: dict[str, float] = {}
    cavities: dict[str, int] = {}
    images: dict[str, np.ndarray] = {}
    cavity_min = max(48, int(400 * (cw * ch) / (1536 * 2048)))

    for layer in layers:
        p = _safe_child(char_dir, layer.get("src"))
        if p is None:
            dim_err.append(f"unsafe-src:{layer.get('id')}")
            continue
        if not p.exists():
            dim_err.append(f"missing:{layer['id']}")
            continue
        try:
            with Image.open(p) as im:
                if im.mode != "RGBA" or p.suffix.lower() != ".png":
                    rgba_err.append(
                        f"{layer['id']}({im.mode}{'' if p.suffix.lower() == '.png' else ',' + p.suffix})"
                    )
                arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        except Exception as exc:  # corrupt/truncated PNG: report per-check, never crash
            dim_err.append(f"unreadable:{layer['id']}({type(exc).__name__})")
            continue
        images[layer["id"]] = arr
        h, w = arr.shape[:2]
        b = layer["bbox"]
        if w != int(round(float(b["width"]))) or h != int(round(float(b["height"]))):
            dim_err.append(f"{layer['id']}:{w}x{h}!={b['width']}x{b['height']}")
        bx, by = float(b["x"]), float(b["y"])
        if bx < -20 or by < -20 or bx + w > cw + 20 or by + h > ch + 20:
            dim_err.append(f"out-of-canvas:{layer['id']}")

        light = is_light_layer(arr) or layer["id"] in allow_white
        alpha = arr[:, :, 3]
        edge = (alpha > 8) & (alpha < 210)
        if not light and int(edge.sum()) > 20:
            rgb = arr[:, :, :3][edge]
            fringe[layer["id"]] = float(np.all(rgb > 242, axis=1).mean())
        if not light and cv2 is not None:
            white = (alpha >= 250) & np.all(arr[:, :, :3] >= 248, axis=2)
            if int(white.sum()) >= cavity_min:
                n_comp, _, stats, _ = cv2.connectedComponentsWithStats(
                    white.astype(np.uint8), connectivity=4
                )
                big = int(sum(1 for i in range(1, n_comp) if int(stats[i, cv2.CC_STAT_AREA]) >= cavity_min))
                if big:
                    cavities[layer["id"]] = big

    checks.append(
        make_check(
            "canvas_alignment",
            "Canvas & BBox Pixel Registration",
            not dim_err and bool(layers),
            f"All {len(layers)} layers registered on the {cw}x{ch} canvas."
            if (not dim_err and layers)
            else (f"{len(dim_err)} issue(s): {', '.join(dim_err[:6])}" if dim_err else "No layers declared."),
        )
    )
    checks.append(
        make_check(
            "rgba_alpha",
            "8-bit Straight RGBA PNG Layers",
            not rgba_err and bool(layers),
            f"All {len(layers)} layers are RGBA PNG."
            if (not rgba_err and layers)
            else (f"Not RGBA PNG: {', '.join(rgba_err[:6])}" if rgba_err else "No layers declared."),
        )
    )

    # ---- 3. Cubism naming ----
    cids = [l.get("cubismId", "") for l in layers]
    dup = sorted({c for c in cids if cids.count(c) > 1})
    bad = [c or "<empty>" for c in cids if not (c and c.isascii() and CUBISM_ID_RE.match(c))]
    groups = sorted({l.get("group", "") for l in layers if l.get("group")})
    naming_ok = not dup and not bad and len(groups) >= min_groups
    naming_detail = f"{len(layers)} unique ASCII Cubism IDs in {len(groups)} folder groups."
    if not naming_ok:
        naming_detail = "; ".join(
            x
            for x in [
                f"duplicates: {', '.join(dup[:5])}" if dup else "",
                f"invalid: {', '.join(bad[:5])}" if bad else "",
                f"only {len(groups)} groups (< {min_groups})" if len(groups) < min_groups else "",
            ]
            if x
        )
    checks.append(make_check("cubism_naming", "Cubism ID & Folder Hierarchy", naming_ok, naming_detail))

    # ---- 4. Rig structure ----
    errs: list[str] = []
    layer_ids = [l["id"] for l in layers]
    if len(set(layer_ids)) != len(layer_ids):
        errs.append("duplicate layer ids")
    bone_map = {b["id"]: b for b in bones}
    if len(bone_map) != len(bones):
        errs.append("duplicate bone ids")
    roots = [b["id"] for b in bones if b.get("parentId") is None]
    if len(roots) != 1:
        errs.append(f"{len(roots)} root bones (need exactly 1)")
    for b in bones:
        seen, cur = set(), b
        while cur and cur.get("parentId") is not None:
            if cur["id"] in seen:
                errs.append(f"bone cycle at {b['id']}")
                break
            seen.add(cur["id"])
            parent = bone_map.get(cur["parentId"])
            if parent is None:
                errs.append(f"bone {cur['id']} has unknown parent {cur['parentId']}")
                break
            cur = parent
    for l in layers:
        if l.get("boneId") not in bone_map:
            errs.append(f"layer {l['id']} -> unknown bone {l.get('boneId')}")
        if not (isinstance(l.get("meshGrid"), list) and len(l["meshGrid"]) == 2 and min(l["meshGrid"]) >= 1):
            errs.append(f"layer {l['id']} invalid meshGrid")
    for owner in list(bones) + list(layers):
        owner_bindings = owner.get("bindings", [])
        if not isinstance(owner_bindings, list):
            errs.append(f"{owner['id']}: bindings must be a list")
            continue
        for bd in owner_bindings:
            if not isinstance(bd, dict):
                errs.append(f"{owner['id']}: binding entry is not an object")
                continue
            if bd.get("param") not in params:
                errs.append(f"{owner['id']}: binding param {bd.get('param')} undeclared")
            if bd.get("property") not in BINDING_PROPS:
                errs.append(f"{owner['id']}: unknown property {bd.get('property')}")
            in_rng, out_rng = bd.get("inputRange"), bd.get("outputRange")
            if not (isinstance(in_rng, list) and len(in_rng) == 2 and isinstance(out_rng, list) and len(out_rng) == 2):
                errs.append(f"{owner['id']}: ranges must have 2 values")
    for p in params.values():
        if p.get("group") not in PARAM_GROUPS:
            errs.append(f"param {p['id']} group {p.get('group')} not in {sorted(PARAM_GROUPS)}")
        try:
            pmin, pdef, pmax = float(p["min"]), float(p["default"]), float(p["max"])
        except (KeyError, TypeError, ValueError):
            errs.append(f"param {p['id']} requires numeric min/default/max")
            continue
        if not (pmin <= pdef <= pmax):
            errs.append(f"param {p['id']} default outside [min,max]")
    physics = _dict_list(rig.get("physics"))
    for ph in physics:
        ins = ph.get("inputParams", [])
        if not isinstance(ins, list):
            errs.append(f"physics {ph.get('id')}: inputParams must be a list")
            continue
        for ip in ins:
            if not isinstance(ip, dict) or ip.get("param") not in params:
                errs.append(f"physics {ph.get('id')}: input {ip.get('param') if isinstance(ip, dict) else ip} undeclared")
        if ph.get("outputParam") not in params:
            errs.append(f"physics {ph.get('id')}: output {ph.get('outputParam')} undeclared")
    outputs = {ph.get("outputParam") for ph in physics}
    for ph in physics:
        ins = ph.get("inputParams", [])
        if not isinstance(ins, list):
            continue
        for ip in ins:
            if isinstance(ip, dict) and ip.get("param") in outputs:
                errs.append(f"physics {ph.get('id')}: input {ip['param']} is another rule's output (feedback loop)")
    expressions = _dict_list(rig.get("expressions"))
    motions = _dict_list(rig.get("motions"))
    for e in expressions:
        eparams = e.get("params", {})
        if not isinstance(eparams, dict):
            errs.append(f"expression {e.get('id')}: params must be an object")
            continue
        errs.extend(f"expression {e.get('id')}: param {k} undeclared" for k in eparams if k not in params)
    for m in motions:
        kfs = m.get("keyframes", [])
        if not isinstance(kfs, list):
            errs.append(f"motion {m.get('id')}: keyframes must be a list")
            continue
        for kf in kfs:
            if not isinstance(kf, dict):
                errs.append(f"motion {m.get('id')}: keyframe must be an object")
                continue
            kparams = kf.get("params", {})
            if not isinstance(kparams, dict):
                errs.append(f"motion {m.get('id')}: keyframe params must be an object")
                continue
            errs.extend(f"motion {m.get('id')}: param {k} undeclared" for k in kparams if k not in params)
    action_ids = {m.get("id") for m in motions} | {e.get("id") for e in expressions}
    quick_ids = rig.get("quickActionIds")
    if quick_ids is not None and not isinstance(quick_ids, list):
        errs.append("quickActionIds must be a list")
        quick_ids = []
    for q in quick_ids or []:
        if q not in action_ids:
            errs.append(f"quickActionIds: {q} is not a motion/expression id")
    has_b = any(l.get("stanceGroup") == "guard" for l in layers)
    if has_b and not rig.get("variantToggle"):
        errs.append("layers use the B variant slot ('guard') but rig.variantToggle is missing")
    vt = rig.get("variantToggle")
    if isinstance(vt, dict) and vt.get("param") and vt["param"] not in params:
        errs.append(f"variantToggle param {vt['param']} undeclared")

    errs = list(dict.fromkeys(errs))
    checks.append(
        make_check(
            "rig_structure",
            "Bone Hierarchy & Reference Integrity",
            not errs,
            f"{len(bones)} bones, {len(params)} parameters, all references resolve."
            if not errs
            else f"{len(errs)} issue(s): {'; '.join(errs[:5])}",
        )
    )

    # ---- 5. Clip masks ----
    by_id = {l["id"]: l for l in layers}
    clipped = [l for l in layers if l.get("clipTo")]
    clip_err: list[str] = []
    for l in clipped:
        target = by_id.get(l["clipTo"])
        if target is None:
            clip_err.append(f"{l['id']}->{l['clipTo']} (missing)")
        elif target["id"] == l["id"]:
            clip_err.append(f"{l['id']} clips itself")
        elif target["zIndex"] >= l["zIndex"]:
            clip_err.append(f"{l['id']}->{target['id']} (mask must draw below)")
    checks.append(
        make_check(
            "clip_masks",
            "Alpha Clipping Masks",
            not clip_err,
            (
                "No clipping masks declared (N/A for this design)."
                if not clipped
                else f"{len(clipped)} valid: " + ", ".join(f"{l['id']}->{l['clipTo']}" for l in clipped[:6])
            )
            if not clip_err
            else f"Invalid: {', '.join(clip_err[:6])}",
        )
    )

    # ---- 6 & 7. Edge decontamination & cavity cleanup ----
    mean_f = float(np.mean(list(fringe.values()))) if fringe else 0.0
    worst = sorted(fringe.items(), key=lambda kv: -kv[1])[:3]
    edge_ok = mean_f < 0.12 and (not worst or worst[0][1] < 0.35)
    checks.append(
        make_check(
            "edge_decontamination",
            "Alpha Edge White-Halo Decontamination",
            edge_ok,
            f"Mean bright-edge ratio {mean_f * 100:.2f}% (< 12%); worst: "
            + (", ".join(f"{k} {v * 100:.1f}%" for k, v in worst) or "n/a"),
        )
    )
    checks.append(
        make_check(
            "cavity_cleanup",
            "Enclosed White Cavity Cleanup",
            not cavities,
            "No trapped white background blobs found."
            if not cavities
            else "Pure-white enclosed blobs (punchCavities or --allow-white if intentional): "
            + ", ".join(f"{k}({v})" for k, v in list(cavities.items())[:6]),
        )
    )

    # ---- 8. Seamless composite ----
    base_rel = find_base_image(char_dir, old_manifest)
    base_for_fidelity: np.ndarray | None = None
    base_alpha_for_fidelity: np.ndarray | None = None
    if base_rel is None:
        checks.append(
            make_check(
                "seamless_composite",
                "Seamless Default Re-Composite",
                True,
                "N/A: no generated/base_neutral.* master found to compare against.",
            )
        )
    else:
        base_path = _safe_child(char_dir, base_rel)
        if base_path is None:
            checks.append(
                make_check(
                    "seamless_composite",
                    "Seamless Default Re-Composite",
                    False,
                    f"Base image path rejected (outside character directory): {base_rel!r}.",
                )
            )
        else:
            base, base_alpha = _load_base_for_composite(base_path)
            if base.shape[:2] != (ch, cw):
                checks.append(
                    make_check(
                        "seamless_composite",
                        "Seamless Default Re-Composite",
                        False,
                        f"Base image {base.shape[1]}x{base.shape[0]} != canvas {cw}x{ch}.",
                    )
                )
            else:
                base_for_fidelity = base
                base_alpha_for_fidelity = base_alpha
                comp_rgb = np.full((ch, cw, 3), 255.0, dtype=np.float32)
                comp_a = np.zeros((ch, cw), dtype=np.float32)
                canvas_alpha: dict[str, np.ndarray] = {}

                def place(lid: str) -> tuple[np.ndarray, np.ndarray] | None:
                    ldef = by_id[lid]
                    arr = images.get(lid)
                    if arr is None:
                        return None
                    a_full = np.zeros((ch, cw), dtype=np.float32)
                    rgb_full = np.zeros((ch, cw, 3), dtype=np.float32)
                    x0, y0 = int(round(ldef["bbox"]["x"])), int(round(ldef["bbox"]["y"]))
                    lh, lw = arr.shape[:2]
                    sx0, sy0 = max(0, x0), max(0, y0)
                    sx1, sy1 = min(cw, x0 + lw), min(ch, y0 + lh)
                    if sx1 <= sx0 or sy1 <= sy0:
                        return None
                    sub = arr[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0].astype(np.float32)
                    a_full[sy0:sy1, sx0:sx1] = sub[:, :, 3] / 255.0
                    rgb_full[sy0:sy1, sx0:sx1] = sub[:, :, :3]
                    return rgb_full, a_full

                clip_targets = {l["clipTo"] for l in clipped}
                for l in sorted(layers, key=lambda x: x["zIndex"]):
                    visible = l.get("defaultVisible", True) and l.get("stanceGroup") != "guard"
                    if not visible and l["id"] not in clip_targets:
                        continue
                    placed = place(l["id"])
                    if placed is None:
                        continue
                    rgb_l, a_l = placed
                    if l["id"] in clip_targets:
                        canvas_alpha[l["id"]] = a_l
                    if not visible:
                        continue
                    a = a_l * float(l.get("defaultOpacity", 1.0)) * default_opacity_factor(l, params)
                    if not a.any():
                        continue
                    if l.get("clipTo") and l["clipTo"] in canvas_alpha:
                        a = a * canvas_alpha[l["clipTo"]]
                    mode = l.get("blendMode", "normal")
                    if mode == "multiply":
                        src = comp_rgb * rgb_l / 255.0
                    elif mode == "screen":
                        src = 255.0 - (255.0 - comp_rgb) * (255.0 - rgb_l) / 255.0
                    else:
                        src = rgb_l
                    comp_rgb = src * a[:, :, None] + comp_rgb * (1.0 - a[:, :, None])
                    comp_a = a + comp_a * (1.0 - a)

                fg = (base_alpha >= 200) if base_alpha is not None else (base.min(axis=2) < 236.0)
                if cv2 is not None:
                    fg = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                n_fg = int(fg.sum())
                holes = float(((comp_a < 0.5) & fg).sum()) / max(1, n_fg)
                mae = float(np.abs(comp_rgb - base).mean(axis=2)[fg].mean()) if n_fg else 0.0
                ok_comp = holes < 0.005 and mae < 14.0
                checks.append(
                    make_check(
                        "seamless_composite",
                        "Seamless Default Re-Composite",
                        ok_comp,
                        f"vs {base_rel}: coverage holes {holes * 100:.2f}% (< 0.5%), MAE {mae:.2f} (< 14).",
                    )
                )
                if not ok_comp or holes > 0:
                    preview = np.clip(comp_rgb, 0, 255).astype(np.uint8)
                    preview_path = _safe_child(char_dir, f"export/{char_id}-recomposite-check.png")
                    if preview_path is None:
                        raise ValueError("Unsafe composite preview path")
                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(preview).save(str(preview_path), format="PNG")

    # ---- 9. Motion coverage ----
    idle_loops = [m for m in motions if m.get("loop") and m.get("category") == "idle"]
    loop_err: list[str] = []
    for m in motions:
        raw_kfs = m.get("keyframes", [])
        if not isinstance(raw_kfs, list):
            loop_err.append(f"{m.get('id')}(keyframes invalid)")
            continue
        kfs = sorted(
            [k for k in raw_kfs if isinstance(k, dict)], key=lambda k: _num(k.get("time"), 0.0)
        )
        if any(_num(k.get("time"), -1.0) < 0 for k in kfs):
            loop_err.append(f"{m.get('id')}(time<0)")
        if m.get("loop") and len(kfs) >= 2:
            a, b = kfs[0].get("params") or {}, kfs[-1].get("params") or {}
            if not isinstance(a, dict) or not isinstance(b, dict):
                loop_err.append(str(m.get("id")))
            elif set(a) != set(b) or any(abs(_num(a[k]) - _num(b[k])) > 1e-6 for k in a):
                loop_err.append(str(m.get("id")))
        duration = _num(m.get("duration"), 0.0)
        if any(_num(k.get("time"), -1.0) > duration + 1e-6 for k in kfs):
            loop_err.append(f"{m.get('id')}(time>duration)")
    n_expr = len(expressions)
    mot_ok = bool(idle_loops) and n_expr >= 1 and not loop_err
    checks.append(
        make_check(
            "motion_coverage",
            "Idle Loop, Expressions & Seamless Loops",
            mot_ok,
            f"{len(idle_loops)} idle loop(s), {len(motions)} motions, {n_expr} expressions"
            + (f"; loop start != end: {', '.join(loop_err[:5])}" if loop_err else "; loops seamless."),
        )
    )

    # ---- 10. Optional assets ----
    opt_err: list[str] = []
    opt_found: list[str] = []
    mv = rig.get("multiViewHead")
    if mv:
        opt_found.append("multiViewHead")
        mp = _safe_child(char_dir, mv)
        if mp is None:
            opt_err.append(f"{mv} rejected (outside character directory)")
        elif not mp.exists():
            opt_err.append(f"{mv} missing")
        else:
            try:
                hm = json.loads(mp.read_text(encoding="utf-8"))
                if not isinstance(hm, dict):
                    raise ValueError("head_morph must be a JSON object")
            except (OSError, ValueError) as exc:
                hm = None
                opt_err.append(f"head_morph unreadable: {exc}")
            if hm is not None:
                grid = hm.get("meshGrid", [0, 0])
                if isinstance(grid, list) and len(grid) == 2 and all(isinstance(x, (int, float)) for x in grid):
                    need = int((grid[0] + 1) * (grid[1] + 1) * 2)
                else:
                    need = 0
                    opt_err.append("head_morph meshGrid must be [cols, rows]")
                if hm.get("boneId") not in bone_map:
                    opt_err.append(f"head_morph boneId {hm.get('boneId')} unknown")
                front_p = _safe_child(char_dir, hm.get("frontSrc", ""))
                if front_p is None or not front_p.exists():
                    opt_err.append("head_morph frontSrc missing")
                raw_views = hm.get("views") or {}
                if not isinstance(raw_views, dict):
                    opt_err.append("head_morph views must be an object")
                    raw_views = {}
                for vk, v in raw_views.items():
                    if vk not in VIEW_KEYS:
                        opt_err.append(f"unknown view key {vk}")
                    view_p = _safe_child(char_dir, (v or {}).get("src", "")) if isinstance(v, dict) else None
                    if view_p is None or not view_p.exists():
                        opt_err.append(f"view {vk} src missing")
                    if not isinstance(v, dict):
                        v = {}
                    for fk in ("fwdFlow", "revFlow"):
                        flow = v.get(fk, [])
                        if not isinstance(flow, list) or len(flow) != need:
                            opt_err.append(
                                f"view {vk} {fk} len {len(flow) if isinstance(flow, list) else 'invalid'} != {need}"
                            )
                baked_list = hm.get("bakedLayers", [])
                overlay_list = hm.get("overlayLayers", [])
                if not isinstance(baked_list, list) or not isinstance(overlay_list, list):
                    opt_err.append("head_morph bakedLayers/overlayLayers must be lists")
                    baked_list = baked_list if isinstance(baked_list, list) else []
                    overlay_list = overlay_list if isinstance(overlay_list, list) else []
                baked = set(map(str, baked_list))
                overlay = set(map(str, overlay_list))
                unknown = (baked | overlay) - set(layer_ids)
                if unknown:
                    opt_err.append(f"head_morph unknown layer ids: {', '.join(sorted(unknown)[:4])}")
                if baked & overlay:
                    opt_err.append("bakedLayers and overlayLayers overlap")

    lighting = rig.get("lighting") or {}
    if not isinstance(lighting, dict):
        opt_err.append("lighting must be an object")
        lighting = {}
    for key, rel in lighting.items():
        if not rel:
            continue
        opt_found.append(f"lighting.{key}")
        lp = _safe_child(char_dir, rel)
        if lp is None:
            opt_err.append(f"{rel} rejected (outside character directory)")
        elif not lp.exists():
            opt_err.append(f"{rel} missing")
        else:
            with Image.open(lp) as li:
                if li.size != (cw, ch):
                    opt_err.append(f"{rel} {li.size[0]}x{li.size[1]} != canvas")
    if lighting and not lighting.get("normalMap"):
        opt_err.append("lighting.normalMap required when lighting is declared")

    if rig.get("backdropImage"):
        opt_found.append("backdropImage")
        bd = _safe_child(char_dir, rig["backdropImage"])
        if bd is None:
            opt_err.append(f"{rig['backdropImage']} rejected (outside character directory)")
        elif not bd.exists():
            opt_err.append(f"{rig['backdropImage']} missing")

    checks.append(
        make_check(
            "optional_assets",
            "Optional Multi-View / Lighting / Backdrop Assets",
            not opt_err,
            ("None declared (N/A)." if not opt_found else f"Verified: {', '.join(opt_found)}.")
            if not opt_err
            else f"{len(opt_err)} issue(s): {'; '.join(opt_err[:5])}",
        )
    )

    # ---- 11. PSD integrity ----
    psd_path = char_dir / "export" / f"{char_id}-cubism.psd"
    psd_meta = None
    if not psd_path.exists():
        checks.append(
            make_check(
                "psd_integrity",
                "Layered Cubism PSD Integrity",
                False,
                "PSD not exported yet: run scripts/live2d/pack_cubism_psd.py.",
            )
        )
    elif PSDImage is None:
        checks.append(
            make_check(
                "psd_integrity",
                "Layered Cubism PSD Integrity",
                False,
                "psd-tools not installed (python -m pip install psd-tools).",
            )
        )
    else:
        try:
            psd = PSDImage.open(str(psd_path))
            px = sum(1 for d in psd.descendants() if not d.is_group())
            grp = sum(1 for d in psd if d.is_group())
            ok_psd = bool(px == len(layers) and psd.width == cw and psd.height == ch)
            psd_meta = {
                "path": f"export/{char_id}-cubism.psd",
                "fileSizeBytes": psd_path.stat().st_size,
                "layerCount": px,
                "groupCount": grp,
                "canvas": {"width": psd.width, "height": psd.height},
                "verified": ok_psd,
            }
            checks.append(
                make_check(
                    "psd_integrity",
                    "Layered Cubism PSD Integrity",
                    ok_psd,
                    f"{px} layers in {grp} groups ({psd_meta['fileSizeBytes'] / 1048576:.2f} MB)."
                    if ok_psd
                    else f"PSD has {px} layers / {psd.width}x{psd.height}; rig has {len(layers)} / {cw}x{ch}. Re-pack.",
                )
            )
        except Exception as exc:
            checks.append(
                make_check("psd_integrity", "Layered Cubism PSD Integrity", False, f"Failed to read PSD: {exc}")
            )

    passed = sum(1 for c in checks if c["passed"])
    score = int(round(100.0 * passed / max(1, len(checks))))

    morphology = old_manifest.get("morphology")
    session = char_dir / ".kinetic2d" / "session.json"
    if session.exists():
        try:
            morphology = json.loads(session.read_text(encoding="utf-8")).get("morphology", morphology)
        except json.JSONDecodeError:
            pass

    ref_cands = [old_manifest.get("referenceImage", "")]
    ref_dir = char_dir / "reference"
    if ref_dir.is_dir():
        ref_cands.extend(
            f"reference/{p.name}"
            for p in sorted(ref_dir.iterdir())
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        )
    ref = first_existing(char_dir, ref_cands)
    base_rel_final = base_rel or ref or (layers[0]["src"] if layers else "")

    audit_summary = {
        "score": score,
        "status": "ready" if score >= 85 else "needs_attention",
        "checks": checks,
    }
    capability_report = build_capability_report(char_dir, rig, images, params)
    stability_diagnostics = build_stability_diagnostics(char_dir, rig)
    fidelity_diagnostics = build_fidelity_diagnostics(
        rig,
        images,
        params,
        base_rgb=base_for_fidelity,
        base_alpha=base_alpha_for_fidelity,
    )
    manifest = {
        "characterId": char_id,
        "name": rig.get("name", char_id),
        "subtitle": rig.get("subtitle", old_manifest.get("subtitle", "MorphoGem 2.5D Rigged Character")),
        "createdAt": old_manifest.get("createdAt") or dt.datetime.now(dt.timezone.utc).isoformat(),
        "thumbnail": first_existing(char_dir, [old_manifest.get("thumbnail", "")]) or base_rel_final,
        "referenceImage": ref or base_rel_final,
        "baseImage": base_rel_final,
        "rigFile": "rig.json",
        **({"morphology": morphology} if morphology else {}),
        "psdExport": psd_meta,
        "capabilityReport": capability_report,
        "stabilityDiagnostics": stability_diagnostics,
        "fidelityDiagnostics": fidelity_diagnostics,
        "cubismAudit": audit_summary,
        "audit": audit_summary,
    }
    return manifest


def main() -> int:
    _configure_stdio_utf8()
    ap = argparse.ArgumentParser(
        description="Audit a 2.5D/Live2D character rig (11 checks, 0..100) and write manifest.json.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--character-dir", required=True, type=Path, help="Character folder containing rig.json")
    ap.add_argument("--min-groups", type=int, default=3, help="Minimum Cubism folder groups (default 3)")
    ap.add_argument("--allow-white", default="", help="Comma-separated layer ids that are intentionally white")
    ap.add_argument("--no-write", action="store_true", help="Do not write manifest.json")
    ap.add_argument("--strict", action="store_true", help="Exit 1 unless the audit score is 100")
    ap.add_argument(
        "--strict-stability",
        action="store_true",
        help="Exit 1 when stabilityDiagnostics reports warningCount > 0 or hasBlockingIssue",
    )
    ap.add_argument(
        "--strict-fidelity",
        action="store_true",
        help="Exit 1 when fidelityDiagnostics reports foreground imprint or unoccluded brushwork/dark-inflation warnings",
    )
    ap.add_argument("--json", action="store_true", help="Print only manifest JSON to stdout (suppress stderr summary)")
    ap.add_argument("--json-only", action="store_true", help="Alias for --json")
    args = ap.parse_args()

    rig_path = args.character_dir / "rig.json"
    if not rig_path.exists():
        print(json.dumps({"ok": False, "error": f"rig.json not found in {args.character_dir}"}, ensure_ascii=False))
        return 1

    allow = {s.strip() for s in args.allow_white.split(",") if s.strip()}
    try:
        manifest = audit(args.character_dir, args.min_groups, allow)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": f"audit failed: {exc}"}, ensure_ascii=False))
        return 1
    if not args.no_write:
        try:
            (args.character_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        except OSError as exc:
            print(json.dumps({"ok": False, "error": f"failed to write manifest.json: {exc}"}, ensure_ascii=False))
            return 1

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    a = manifest["cubismAudit"]
    sd = manifest.get("stabilityDiagnostics") or {}
    fd = manifest.get("fidelityDiagnostics") or {}
    if not (args.json or args.json_only):
        print(f"\nCubism audit: {a['score']}/100 ({a['status']})", file=sys.stderr)
        for c in a["checks"]:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['id']}: {c['detail']}", file=sys.stderr)
        if sd.get("warningCount", 0) or sd.get("hasBlockingIssue"):
            print(
                f"\nStability diagnostics: {sd.get('warningCount', 0)} warning(s), "
                f"blocking={bool(sd.get('hasBlockingIssue'))}",
                file=sys.stderr,
            )
            for w in sd.get("warnings", [])[:10]:
                print(f"  [{w.get('severity', 'warning')}] {w.get('rule')}: {w.get('detail')}", file=sys.stderr)
        if fd.get("warningCount", 0):
            print(f"\nFidelity diagnostics: {fd.get('warningCount', 0)} warning(s)", file=sys.stderr)
            for w in fd.get("warnings", [])[:10]:
                print(f"  [{w.get('severity', 'warning')}] {w.get('rule')}: {w.get('detail')}", file=sys.stderr)
    stability_fail = bool(args.strict_stability) and (
        int(sd.get("warningCount", 0) or 0) > 0 or bool(sd.get("hasBlockingIssue"))
    )
    fidelity_fail = bool(args.strict_fidelity) and int(fd.get("warningCount", 0) or 0) > 0
    return 1 if (args.strict and a["score"] < 100) or stability_fail or fidelity_fail else 0


if __name__ == "__main__":
    sys.exit(main())

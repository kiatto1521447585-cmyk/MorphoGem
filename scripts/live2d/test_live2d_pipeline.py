#!/usr/bin/env python3
"""End-to-end self-verification test suite for MorphoGem align_views & 2.5D/Live2D pipeline.

Uses temporary directories and cleans up all temporary files automatically on exit.
Verifies:
  1. Upgraded `scripts/align_views.py`: white-edge decontamination (`decontaminate_white`),
     transparent RGB bleed, enclosed dark-outlined white pocket punching, preservation of
     light-bordered white areas (eye/cloth), pixel-locked vertical baseline (`topY`/`bottomY`),
     backward-compatible JSON schema, `--no-dehalo`, `--keep-pockets`, and pure-Pillow fallback.
  2. `scripts/live2d/doctor.py`: JSON environment report & capabilities.
  3. Full 2.5D Live2D pipeline end-to-end:
     synthetic pixel-locked master + variants + 3-view head turns + normal/depth maps
     -> `align_check.py` (pass & drift detection)
     -> `slice_layers.py --update-rig --preview`
     -> `build_morph.py` (TPS+DIS with landmarks, plus `--bbox auto` 3D-viewport mode & DIS fallback)
     -> `build_lighting.py` (strict `(128,128,255)` exterior normals & `0` exterior depth)
     -> `pack_cubism_psd.py` (non-empty PSD verified by `psd_tools` read-back + missing-dep error test)
     -> `audit_rig.py --strict --json` achieving 100/100 across all 11 checks!
  4. Skill template JSON structural validation.

Run:
  python scripts/live2d/test_live2d_pipeline.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

LIVE2D_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = LIVE2D_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(LIVE2D_DIR))
import align_views  # noqa: E402
import build_morph  # noqa: E402
import k2d_imaging  # noqa: E402
import pack_cubism_psd  # noqa: E402


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def run_cli(script: Path, args: list[str], expect_ok: bool = True) -> tuple[int, str, str]:
    cmd = [sys.executable, str(script), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.returncode, proc.stdout, proc.stderr


def _draw_test_view(size: tuple[int, int], scale: float, dy: int, with_pocket: bool = True) -> np.ndarray:
    """Create a white-bg test character view with AA dark edges, a dark-ringed pocket, and a light white patch."""
    w, h = size
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cx = w // 2
    cy = h // 2 + dy
    rw = int(round(110 * scale))
    rh = int(round(165 * scale))

    # Colored body ellipse with smooth anti-aliased dark outline
    cv2.ellipse(img, (cx, cy), (rw, rh), 0, 0, 360, (55, 110, 185), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (rw, rh), 0, 0, 360, (28, 30, 42), max(4, int(round(6 * scale))), lineType=cv2.LINE_AA)

    # Enclosed pure-white background pocket surrounded by dark anti-aliased linework (must be punched)
    if with_pocket:
        px, py = cx - int(round(36 * scale)), cy + int(round(20 * scale))
        pr = max(12, int(round(22 * scale)))
        cv2.circle(img, (px, py), pr, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (px, py), pr, (25, 25, 35), max(3, int(round(5 * scale))), lineType=cv2.LINE_AA)

    # Enclosed pure-white patch inside pale skin (like an eye/white cloth, NOT dark-ringed -> must NOT be punched)
    sx, sy = cx + int(round(36 * scale)), cy - int(round(35 * scale))
    sr = max(14, int(round(24 * scale)))
    cv2.circle(img, (sx, sy), sr + 10, (238, 212, 198), -1, lineType=cv2.LINE_AA)
    cv2.circle(img, (sx, sy), sr, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    return img


def test_align_views() -> dict:
    print("[1/5] Testing upgraded scripts/align_views.py ...")
    with tempfile.TemporaryDirectory(prefix="mgem_test_align_") as td:
        tmp = Path(td)
        raw_dir = tmp / "raw"
        out_dehalo = tmp / "aligned_dehalo"
        out_no_dehalo = tmp / "aligned_no_dehalo"
        out_keep_pockets = tmp / "aligned_keep_pockets"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Create 4 views with intentionally different scales and vertical positions
        specs = {
            "front": ((600, 600), 1.0, -24),
            "left": ((600, 600), 0.82, 35),
            "right": ((600, 600), 0.90, -10),
            "back": ((600, 600), 1.08, 18),
        }
        paths = {}
        for k, (sz, sc, dy) in specs.items():
            p = raw_dir / f"raw_{k}.png"
            Image.fromarray(_draw_test_view(sz, sc, dy), mode="RGB").save(str(p), format="PNG")
            paths[k] = str(p)

        # Run default (dehalo ON, punch pockets ON)
        _, stdout, _ = run_cli(
            SCRIPTS_DIR / "align_views.py",
            [
                "--front", paths["front"],
                "--left", paths["left"],
                "--right", paths["right"],
                "--back", paths["back"],
                "--out-dir", str(out_dehalo),
                "--size", "512",
                "--prefix", "hero",
            ],
        )
        res = json.loads(stdout)
        assert res["ok"] is True, "align_views JSON ok != True"
        aligned = res["aligned"]
        assert set(aligned.keys()) == {"front", "left", "right", "back"}

        tops = [aligned[k]["topY"] for k in specs]
        bots = [aligned[k]["bottomY"] for k in specs]
        assert max(tops) - min(tops) <= 2, f"topY mismatch across views: {tops}"
        assert max(bots) - min(bots) <= 2, f"bottomY mismatch across views: {bots}"

        front_rgba = np.asarray(Image.open(aligned["front"]["path"]).convert("RGBA"), dtype=np.uint8)
        assert front_rgba.shape == (512, 512, 4)

        # Verify dark-ringed pocket was punched transparent inside the bounding box
        fx0, fy0, fx1, fy1 = aligned["front"]["bbox"]
        # Pocket sits in lower-left quadrant relative to bbox center
        bcx, bcy = (fx0 + fx1) // 2, (fy0 + fy1) // 2
        pocket_sample_x = bcx - int((fx1 - fx0) * 0.16)
        pocket_sample_y = bcy + int((fy1 - fy0) * 0.06)
        pocket_alpha = int(front_rgba[pocket_sample_y, pocket_sample_x, 3])
        assert pocket_alpha < 16, f"Expected dark-ringed pocket to be punched transparent, got alpha={pocket_alpha}"

        # Verify light-bordered white patch (upper-right) remained opaque
        safe_x = bcx + int((fx1 - fx0) * 0.16)
        safe_y = bcy - int((fy1 - fy0) * 0.10)
        safe_alpha = int(front_rgba[safe_y, safe_x, 3])
        assert safe_alpha >= 240, f"Light-bordered white region was wrongly punched! alpha={safe_alpha}"

        # Verify white-edge decontamination vs --no-dehalo
        run_cli(
            SCRIPTS_DIR / "align_views.py",
            [
                "--front", paths["front"],
                "--back", paths["back"],
                "--out-dir", str(out_no_dehalo),
                "--size", "512",
                "--prefix", "hero_raw",
                "--no-dehalo",
            ],
        )
        raw_front = np.asarray(Image.open(out_no_dehalo / "hero_raw-front.png").convert("RGBA"), dtype=np.uint8)

        edge_dehalo = (front_rgba[:, :, 3] > 10) & (front_rgba[:, :, 3] < 210)
        edge_raw = (raw_front[:, :, 3] > 10) & (raw_front[:, :, 3] < 210)
        bright_dehalo = float(np.all(front_rgba[:, :, :3][edge_dehalo] > 235, axis=1).mean()) if edge_dehalo.any() else 0.0
        bright_raw = float(np.all(raw_front[:, :, :3][edge_raw] > 235, axis=1).mean()) if edge_raw.any() else 0.0
        assert bright_dehalo < 0.08, f"De-halo bright edge ratio too high: {bright_dehalo:.3f}"

        # Verify transparent bleed (transparent pixels should carry nearest foreground color, not pure 0 or 255)
        corner_rgb = tuple(int(v) for v in front_rgba[0, 0, :3])
        assert front_rgba[0, 0, 3] == 0
        assert corner_rgb != (0, 0, 0) and corner_rgb != (255, 255, 255), f"Expected RGB bleed, got {corner_rgb}"

        # Verify --keep-pockets keeps the pocket opaque
        run_cli(
            SCRIPTS_DIR / "align_views.py",
            [
                "--front", paths["front"],
                "--back", paths["back"],
                "--out-dir", str(out_keep_pockets),
                "--size", "512",
                "--prefix", "hero_kp",
                "--keep-pockets",
            ],
        )
        kp_rgba = np.asarray(Image.open(out_keep_pockets / "hero_kp-front.png").convert("RGBA"), dtype=np.uint8)
        assert int(kp_rgba[pocket_sample_y, pocket_sample_x, 3]) >= 240, "--keep-pockets failed to retain pocket"

        # Verify pure-Pillow fallback directly
        pil_out = align_views._remove_white_background_pillow(Image.open(paths["front"]).convert("RGBA"), punch_pockets=True)
        assert pil_out.mode == "RGBA" and pil_out.getpixel((0, 0))[3] == 0

        print(
            f"  PASS align_views.py: topY={tops}, bottomY={bots}, "
            f"brightEdge(dehalo={bright_dehalo*100:.2f}% vs raw={bright_raw*100:.2f}%), "
            f"pocketAlpha={pocket_alpha}, safeWhiteAlpha={safe_alpha}, bleedRGB={corner_rgb}"
        )
        return {
            "topY": tops,
            "bottomY": bots,
            "brightEdgeDehaloPct": round(bright_dehalo * 100, 2),
            "brightEdgeRawPct": round(bright_raw * 100, 2),
        }


def test_doctor() -> dict:
    print("[2/5] Testing scripts/live2d/doctor.py ...")
    _, stdout, _ = run_cli(LIVE2D_DIR / "doctor.py", ["--json"])
    rep = json.loads(stdout)
    assert rep["ok"] is True, f"doctor not ok: {rep}"
    for mod in ("PIL", "numpy", "cv2", "psd_tools", "scipy"):
        assert rep["modules"][mod]["ok"] is True, f"module {mod} not ok"
    print(
        "  PASS doctor.py: "
        + ", ".join(f"{k}={v['version']}" for k, v in rep["modules"].items())
    )
    return rep["modules"]


def _render_synthetic_character(
    size: int = 512,
    *,
    show_iris: bool = True,
    show_eyes: bool = True,
    show_mouth: bool = True,
    show_bangs: bool = True,
    eyes_closed: bool = False,
    mouth_open: bool = False,
    head_shift_x: int = 0,
    include_body_cavity: bool = True,
    hair_back_only: bool = False,
) -> np.ndarray:
    """Render a crisp, pixel-locked synthetic character on pure white #FFFFFF."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)

    # 1. Hair back (behind torso/face)
    cv2.ellipse(img, (256 + head_shift_x // 2, 182), (102, 108), 0, 0, 360, (54, 40, 92), -1, cv2.LINE_AA)
    cv2.ellipse(img, (256 + head_shift_x // 2, 182), (102, 108), 0, 0, 360, (24, 20, 42), 3, cv2.LINE_AA)
    if hair_back_only:
        return img

    # 2. Body torso (jacket)
    pts_torso = np.array([[182, 268], [330, 268], [352, 464], [160, 464]], dtype=np.int32)
    cv2.fillPoly(img, [pts_torso], (58, 106, 168), lineType=cv2.LINE_AA)
    cv2.polylines(img, [pts_torso], True, (26, 36, 56), 4, lineType=cv2.LINE_AA)

    # Optional enclosed white cavity inside body silhouette (e.g. ribbon/armpit gap) to verify cavity punching
    if include_body_cavity:
        cv2.circle(img, (206, 376), 14, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (206, 376), 14, (26, 36, 56), 3, lineType=cv2.LINE_AA)

    # 3. Face base
    fx = 256 + head_shift_x
    cv2.ellipse(img, (fx, 186), (76, 84), 0, 0, 360, (244, 210, 188), -1, cv2.LINE_AA)
    cv2.ellipse(img, (fx, 186), (76, 84), 0, 0, 360, (48, 34, 32), 3, cv2.LINE_AA)

    # 4. Eyes (left = viewer right at fx+28, right = viewer left at fx-28)
    if show_eyes:
        for ex in (fx - 28, fx + 28):
            if eyes_closed:
                cv2.ellipse(img, (ex, 186), (18, 8), 0, 10, 170, (36, 28, 38), 3, cv2.LINE_AA)
            else:
                cv2.ellipse(img, (ex, 184), (18, 14), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.ellipse(img, (ex, 184), (18, 14), 0, 0, 360, (36, 28, 38), 2, cv2.LINE_AA)
                if show_iris:
                    cv2.circle(img, (ex, 184), 8, (42, 148, 138), -1, lineType=cv2.LINE_AA)
                    cv2.circle(img, (ex, 184), 4, (24, 34, 48), -1, lineType=cv2.LINE_AA)

    # 5. Mouth
    if show_mouth:
        if mouth_open:
            cv2.ellipse(img, (fx, 224), (14, 11), 0, 0, 360, (176, 66, 82), -1, cv2.LINE_AA)
            cv2.ellipse(img, (fx, 224), (14, 11), 0, 0, 360, (48, 26, 30), 2, cv2.LINE_AA)
        else:
            cv2.ellipse(img, (fx, 222), (14, 6), 0, 15, 165, (64, 34, 38), 3, cv2.LINE_AA)

    # 6. Hair front bangs (top of head, above eyes)
    if show_bangs:
        pts_bangs = np.array(
            [[fx - 76, 156], [fx - 54, 106], [fx, 96], [fx + 54, 106], [fx + 76, 156], [fx + 38, 142], [fx, 152], [fx - 38, 142]],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts_bangs], (78, 56, 126), lineType=cv2.LINE_AA)
        cv2.polylines(img, [pts_bangs], True, (28, 22, 48), 3, lineType=cv2.LINE_AA)

    return img


def test_full_live2d_pipeline() -> dict:
    print("[3/5] Running full end-to-end 2.5D Live2D pipeline test ...")
    with tempfile.TemporaryDirectory(prefix="mgem_test_live2d_") as td:
        char_dir = Path(td) / "test-chibi-01"
        gen_dir = char_dir / "generated"
        mv_dir = char_dir / "multiview"
        gen_dir.mkdir(parents=True, exist_ok=True)
        mv_dir.mkdir(parents=True, exist_ok=True)

        # ---- Synthesize master, underlayers, variants, 3-view head turns, normal & depth ----
        base_img = _render_synthetic_character(512, show_iris=True, eyes_closed=False, mouth_open=False, include_body_cavity=False)
        hair_back_img = _render_synthetic_character(512, hair_back_only=True)
        face_clean_img = _render_synthetic_character(512, show_eyes=False, show_mouth=False, show_bangs=False, include_body_cavity=False)
        body_with_cavity = _render_synthetic_character(512, show_iris=True, eyes_closed=False, mouth_open=False, include_body_cavity=True)
        sclera_img = _render_synthetic_character(512, show_iris=False, eyes_closed=False, mouth_open=False, include_body_cavity=False)
        closed_img = _render_synthetic_character(512, show_iris=False, eyes_closed=True, mouth_open=False, include_body_cavity=False)
        mouth_open_img = _render_synthetic_character(512, show_iris=True, eyes_closed=False, mouth_open=True, include_body_cavity=False)

        # Shifted variant to confirm align_check rejects drift
        drifted_img = np.roll(closed_img, shift=5, axis=1)
        drifted_img[:, :5] = 255

        # 3-view head turns (front, left, right)
        view_left = _render_synthetic_character(512, head_shift_x=-10, include_body_cavity=False)
        view_right = _render_synthetic_character(512, head_shift_x=10, include_body_cavity=False)

        Image.fromarray(base_img).save(str(gen_dir / "base_neutral.png"), format="PNG")
        Image.fromarray(hair_back_img).save(str(gen_dir / "underlayer_hair_back.png"), format="PNG")
        Image.fromarray(face_clean_img).save(str(gen_dir / "underlayer_face_clean.png"), format="PNG")
        Image.fromarray(body_with_cavity).save(str(gen_dir / "body_with_cavity.png"), format="PNG")
        Image.fromarray(sclera_img).save(str(gen_dir / "underlayer_sclera.png"), format="PNG")
        Image.fromarray(closed_img).save(str(gen_dir / "variant_eyes_closed.png"), format="PNG")
        Image.fromarray(mouth_open_img).save(str(gen_dir / "viseme_a.png"), format="PNG")
        Image.fromarray(drifted_img).save(str(gen_dir / "variant_drifted.png"), format="PNG")
        Image.fromarray(view_left).save(str(gen_dir / "view_left.png"), format="PNG")
        Image.fromarray(view_right).save(str(gen_dir / "view_right.png"), format="PNG")

        # Synthetic normal map (sphere-like tangent normals) and Z-depth map
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        nx = np.clip((xx - 256.0) / 160.0, -0.7, 0.7)
        ny = np.clip((256.0 - yy) / 200.0, -0.7, 0.7)
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.15, 1.0))
        raw_norm = np.clip(np.round((np.dstack([nx, ny, nz]) * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        raw_depth = np.clip(np.round((0.85 - np.hypot(xx - 256.0, yy - 240.0) / 360.0) * 255.0), 30, 240).astype(np.uint8)
        Image.fromarray(raw_norm, "RGB").save(str(gen_dir / "normal_raw.png"), format="PNG")
        Image.fromarray(raw_depth, "L").save(str(gen_dir / "depth_raw.png"), format="PNG")

        # ---- Step A: align_check.py ----
        regions = {
            "*": [],
            "underlayer_sclera": [[206, 166, 100, 36]],
            "variant_eyes_closed": [[206, 166, 100, 36]],
            "viseme_*": [[236, 208, 40, 32]],
            "variant_drifted": [[206, 166, 100, 36]],
        }
        regions_path = gen_dir / "regions.json"
        regions_path.write_text(json.dumps(regions, indent=2), encoding="utf-8")

        _, align_out, _ = run_cli(
            LIVE2D_DIR / "align_check.py",
            [
                "--base", str(gen_dir / "base_neutral.png"),
                str(gen_dir / "underlayer_sclera.png"),
                str(gen_dir / "variant_eyes_closed.png"),
                str(gen_dir / "viseme_a.png"),
                "--regions", str(regions_path),
                "--contact-sheet", str(gen_dir / "_contact_sheet.png"),
                "--out", str(gen_dir / "align_report.json"),
                "--quiet",
            ],
        )
        align_rep = json.loads(align_out)
        assert align_rep["allPass"] is True, f"align_check failed: {align_rep}"
        assert (gen_dir / "_contact_sheet.png").exists()
        assert (gen_dir / "align_report.json").exists()

        # Verify drifted variant fails cleanly with suggestedIntegerShift
        rc_drift, drift_out, _ = run_cli(
            LIVE2D_DIR / "align_check.py",
            [
                "--base", str(gen_dir / "base_neutral.png"),
                str(gen_dir / "variant_drifted.png"),
                "--regions", str(regions_path),
                "--quiet",
            ],
            expect_ok=False,
        )
        drift_rep = json.loads(drift_out)
        assert rc_drift == 1 and drift_rep["allPass"] is False
        assert drift_rep["results"][0]["suggestedIntegerShift"] is not None

        # ---- Step B: Write cut_plan.json & rig.json, run slice_layers.py ----
        cut_plan = {
            "bgThreshold": 244,
            "defaults": {"pad": 4, "decontaminate": True, "feather": 0.0},
            "sources": {
                "base": "generated/base_neutral.png",
                "hair_back_src": "generated/underlayer_hair_back.png",
                "face_clean": "generated/underlayer_face_clean.png",
                "body_cav": "generated/body_with_cavity.png",
                "sclera": "generated/underlayer_sclera.png",
                "eyes_closed": "generated/variant_eyes_closed.png",
                "mouth_open": "generated/viseme_a.png",
            },
            "layers": [
                {
                    "id": "hair_back",
                    "source": "hair_back_src",
                    "mask": {"type": "ellipse", "cx": 256, "cy": 182, "rx": 106, "ry": 112},
                },
                {
                    "id": "torso",
                    "source": "body_cav",
                    "mask": {"type": "rect", "x": 150, "y": 262, "w": 212, "h": 212},
                    "punchCavities": True,
                    "cavityMinArea": 64,
                },
                {
                    "id": "torso_clean",
                    "source": "base",
                    "mask": {"type": "rect", "x": 150, "y": 262, "w": 212, "h": 212},
                },
                {
                    "id": "face_base",
                    "source": "face_clean",
                    "mask": {"type": "ellipse", "cx": 256, "cy": 186, "rx": 80, "ry": 88},
                },
                {
                    "id": "eye_l_white",
                    "source": "sclera",
                    "mask": {"type": "ellipse", "cx": 284, "cy": 184, "rx": 20, "ry": 16},
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "eye_l_iris",
                    "source": "base",
                    "mask": {
                        "type": "diff",
                        "against": "sclera",
                        "threshold": 18,
                        "within": {"type": "ellipse", "cx": 284, "cy": 184, "rx": 18, "ry": 14},
                    },
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "eye_l_closed",
                    "source": "eyes_closed",
                    "mask": {"type": "rect", "x": 262, "y": 172, "w": 44, "h": 26},
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "eye_r_white",
                    "source": "sclera",
                    "mask": {"type": "ellipse", "cx": 228, "cy": 184, "rx": 20, "ry": 16},
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "eye_r_iris",
                    "source": "base",
                    "mask": {
                        "type": "diff",
                        "against": "sclera",
                        "threshold": 18,
                        "within": {"type": "ellipse", "cx": 228, "cy": 184, "rx": 18, "ry": 14},
                    },
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "eye_r_closed",
                    "source": "eyes_closed",
                    "mask": {"type": "rect", "x": 206, "y": 172, "w": 44, "h": 26},
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "mouth_closed",
                    "source": "base",
                    "mask": {"type": "rect", "x": 238, "y": 214, "w": 36, "h": 18},
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "mouth_open",
                    "source": "mouth_open",
                    "mask": {"type": "rect", "x": 238, "y": 208, "w": 36, "h": 30},
                    "decontaminate": False,
                    "pad": 2,
                },
                {
                    "id": "hair_front",
                    "source": "base",
                    "mask": {
                        "type": "polygon",
                        "points": [[176, 160], [200, 102], [256, 92], [312, 102], [336, 160], [294, 146], [256, 156], [218, 146]],
                    },
                },
            ],
        }
        plan_path = char_dir / "cut_plan.json"
        plan_path.write_text(json.dumps(cut_plan, indent=2), encoding="utf-8")

        dummy_bbox = {"x": 0, "y": 0, "width": 10, "height": 10}
        rig = {
            "version": "1.0",
            "characterId": "test-chibi-01",
            "name": "Test Chibi",
            "subtitle": "MorphoGem Automated Pipeline Verification",
            "canvas": {"width": 512, "height": 512},
            "bones": [
                {"id": "root", "name": "Root", "parentId": None, "pivot": {"x": 256, "y": 464}, "bindings": []},
                {
                    "id": "torso",
                    "name": "Torso",
                    "parentId": "root",
                    "pivot": {"x": 256, "y": 360},
                    "bindings": [
                        {"param": "ParamBodyAngleX", "property": "tx", "inputRange": [-10, 10], "outputRange": [-6, 6]}
                    ],
                },
                {
                    "id": "head",
                    "name": "Head",
                    "parentId": "torso",
                    "pivot": {"x": 256, "y": 265},
                    "bindings": [
                        {"param": "ParamAngleX", "property": "perspectiveX", "inputRange": [-30, 30], "outputRange": [-0.6, 0.6]},
                        {"param": "ParamAngleY", "property": "perspectiveY", "inputRange": [-30, 30], "outputRange": [-0.5, 0.5]},
                        {"param": "ParamAngleZ", "property": "rotation", "inputRange": [-30, 30], "outputRange": [-10, 10]},
                    ],
                },
            ],
            "layers": [
                {"id": "hair_back", "cubismId": "ArtMeshHairBack", "name": "Hair Back", "group": "Hair_Back", "src": "layers/hair_back.png",
                 "zIndex": 10, "depth": -0.6, "bbox": dummy_bbox, "pivot": {"x": 256, "y": 182}, "boneId": "head", "meshGrid": [8, 10], "defaultVisible": True,
                 "bindings": [{"param": "ParamHairBack", "property": "swayBottom", "inputRange": [-1, 1], "outputRange": [-0.08, 0.08]}]},
                {"id": "torso_clean", "cubismId": "ArtMeshTorso", "name": "Torso", "group": "Body", "src": "layers/torso_clean.png",
                 "zIndex": 20, "depth": 0.0, "bbox": dummy_bbox, "pivot": {"x": 256, "y": 360}, "boneId": "torso", "meshGrid": [10, 12], "defaultVisible": True,
                 "bindings": [{"param": "ParamBreath", "property": "breatheExpand", "inputRange": [0, 1], "outputRange": [0, 1]}]},
                {"id": "face_base", "cubismId": "ArtMeshFace", "name": "Face", "group": "Face", "src": "layers/face_base.png",
                 "zIndex": 30, "depth": 0.3, "bbox": dummy_bbox, "pivot": {"x": 256, "y": 186}, "boneId": "head", "meshGrid": [12, 14], "defaultVisible": True, "bindings": []},
                {"id": "eye_l_white", "cubismId": "ArtMeshEyeLWhite", "name": "Eye L White", "group": "Eyes_L", "src": "layers/eye_l_white.png",
                 "zIndex": 40, "depth": 0.45, "bbox": dummy_bbox, "pivot": {"x": 284, "y": 184}, "boneId": "head", "meshGrid": [6, 4], "defaultVisible": True,
                 "bindings": [{"param": "ParamEyeLOpen", "property": "squashY", "inputRange": [0, 1], "outputRange": [0.9, 0]}]},
                {"id": "eye_l_iris", "cubismId": "ArtMeshEyeLIris", "name": "Eye L Iris", "group": "Eyes_L", "src": "layers/eye_l_iris.png",
                 "zIndex": 50, "depth": 0.48, "bbox": dummy_bbox, "pivot": {"x": 284, "y": 184}, "boneId": "head", "clipTo": "eye_l_white", "meshGrid": [4, 4], "defaultVisible": True,
                 "bindings": [{"param": "ParamEyeBallX", "property": "tx", "inputRange": [-1, 1], "outputRange": [-6, 6]}]},
                {"id": "eye_l_closed", "cubismId": "ArtMeshEyeLClosed", "name": "Eye L Closed", "group": "Eyes_L", "src": "layers/eye_l_closed.png",
                 "zIndex": 60, "depth": 0.5, "bbox": dummy_bbox, "pivot": {"x": 284, "y": 186}, "boneId": "head", "meshGrid": [6, 3], "defaultVisible": True,
                 "bindings": [{"param": "ParamEyeLOpen", "property": "opacity", "inputRange": [0, 0.15], "outputRange": [1, 0]}]},
                {"id": "eye_r_white", "cubismId": "ArtMeshEyeRWhite", "name": "Eye R White", "group": "Eyes_R", "src": "layers/eye_r_white.png",
                 "zIndex": 40, "depth": 0.45, "bbox": dummy_bbox, "pivot": {"x": 228, "y": 184}, "boneId": "head", "meshGrid": [6, 4], "defaultVisible": True,
                 "bindings": [{"param": "ParamEyeROpen", "property": "squashY", "inputRange": [0, 1], "outputRange": [0.9, 0]}]},
                {"id": "eye_r_iris", "cubismId": "ArtMeshEyeRIris", "name": "Eye R Iris", "group": "Eyes_R", "src": "layers/eye_r_iris.png",
                 "zIndex": 50, "depth": 0.48, "bbox": dummy_bbox, "pivot": {"x": 228, "y": 184}, "boneId": "head", "clipTo": "eye_r_white", "meshGrid": [4, 4], "defaultVisible": True,
                 "bindings": [{"param": "ParamEyeBallX", "property": "tx", "inputRange": [-1, 1], "outputRange": [-6, 6]}]},
                {"id": "eye_r_closed", "cubismId": "ArtMeshEyeRClosed", "name": "Eye R Closed", "group": "Eyes_R", "src": "layers/eye_r_closed.png",
                 "zIndex": 60, "depth": 0.5, "bbox": dummy_bbox, "pivot": {"x": 228, "y": 186}, "boneId": "head", "meshGrid": [6, 3], "defaultVisible": True,
                 "bindings": [{"param": "ParamEyeROpen", "property": "opacity", "inputRange": [0, 0.15], "outputRange": [1, 0]}]},
                {"id": "mouth_closed", "cubismId": "ArtMeshMouthClosed", "name": "Mouth Closed", "group": "Mouth", "src": "layers/mouth_closed.png",
                 "zIndex": 70, "depth": 0.55, "bbox": dummy_bbox, "pivot": {"x": 256, "y": 222}, "boneId": "head", "meshGrid": [6, 3], "defaultVisible": True,
                 "bindings": [{"param": "ParamMouthOpenY", "property": "opacity", "inputRange": [0, 0.25], "outputRange": [1, 0]}]},
                {"id": "mouth_open", "cubismId": "ArtMeshMouthOpen", "name": "Mouth Open", "group": "Mouth", "src": "layers/mouth_open.png",
                 "zIndex": 71, "depth": 0.55, "bbox": dummy_bbox, "pivot": {"x": 256, "y": 224}, "boneId": "head", "meshGrid": [6, 4], "defaultVisible": True,
                 "bindings": [{"param": "ParamMouthOpenY", "property": "opacity", "inputRange": [0, 0.25], "outputRange": [0, 1]}]},
                {"id": "hair_front", "cubismId": "ArtMeshHairFront", "name": "Hair Front", "group": "Hair_Front", "src": "layers/hair_front.png",
                 "zIndex": 80, "depth": 0.8, "bbox": dummy_bbox, "pivot": {"x": 256, "y": 124}, "boneId": "head", "meshGrid": [8, 8], "defaultVisible": True,
                 "bindings": [{"param": "ParamHairFront", "property": "swayBottom", "inputRange": [-1, 1], "outputRange": [-0.1, 0.1]}]},
            ],
            "parameters": [
                {"id": "ParamAngleX", "name": "Head Turn X", "group": "Head", "min": -30, "max": 30, "default": 0},
                {"id": "ParamAngleY", "name": "Head Turn Y", "group": "Head", "min": -30, "max": 30, "default": 0},
                {"id": "ParamAngleZ", "name": "Head Tilt", "group": "Head", "min": -30, "max": 30, "default": 0},
                {"id": "ParamEyeLOpen", "name": "Eye L Open", "group": "Eyes", "min": 0, "max": 1, "default": 1, "step": 0.01},
                {"id": "ParamEyeROpen", "name": "Eye R Open", "group": "Eyes", "min": 0, "max": 1, "default": 1, "step": 0.01},
                {"id": "ParamEyeBallX", "name": "Gaze X", "group": "Eyes", "min": -1, "max": 1, "default": 0, "step": 0.01},
                {"id": "ParamMouthOpenY", "name": "Mouth Open", "group": "Mouth", "min": 0, "max": 1, "default": 0, "step": 0.01},
                {"id": "ParamBodyAngleX", "name": "Body Turn X", "group": "Body", "min": -10, "max": 10, "default": 0},
                {"id": "ParamBreath", "name": "Breath", "group": "Body", "min": 0, "max": 1, "default": 0, "step": 0.01},
                {"id": "ParamHairFront", "name": "Hair Front Sway", "group": "Physics", "min": -1, "max": 1, "default": 0, "step": 0.01},
                {"id": "ParamHairBack", "name": "Hair Back Sway", "group": "Physics", "min": -1, "max": 1, "default": 0, "step": 0.01},
            ],
            "parameterGroups": ["Head", "Eyes", "Mouth", "Body", "Physics"],
            "physics": [
                {"id": "hair_front", "name": "Hair Front", "inputParams": [{"param": "ParamAngleX", "weight": 0.8}],
                 "outputParam": "ParamHairFront", "stiffness": 110, "damping": 12, "scale": 0.04, "min": -1, "max": 1},
                {"id": "hair_back", "name": "Hair Back", "inputParams": [{"param": "ParamAngleX", "weight": 0.6}],
                 "outputParam": "ParamHairBack", "stiffness": 70, "damping": 9, "scale": 0.05, "min": -1, "max": 1},
            ],
            "expressions": [
                {"id": "happy", "name": "Happy", "hotkey": "1", "params": {"ParamEyeLOpen": 0.5, "ParamEyeROpen": 0.5, "ParamMouthOpenY": 0.4}}
            ],
            "motions": [
                {
                    "id": "idle_breath",
                    "name": "Idle Breath",
                    "duration": 3.0,
                    "loop": True,
                    "category": "idle",
                    "keyframes": [
                        {"time": 0.0, "params": {"ParamBreath": 0.0, "ParamAngleZ": 0.0}, "easing": "easeInOut"},
                        {"time": 1.5, "params": {"ParamBreath": 1.0, "ParamAngleZ": 1.5}, "easing": "easeInOut"},
                        {"time": 3.0, "params": {"ParamBreath": 0.0, "ParamAngleZ": 0.0}},
                    ],
                }
            ],
            "quickActionIds": ["idle_breath", "happy"],
        }
        (char_dir / "rig.json").write_text(json.dumps(rig, indent=2), encoding="utf-8")

        _, slice_out, _ = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(char_dir), "--plan", str(plan_path), "--update-rig", "--preview"],
        )
        slice_rep = json.loads(slice_out)
        assert slice_rep["ok"] is True, f"slice_layers failed: {slice_rep}"
        torso_entry = next(r for r in slice_rep["layers"] if r["id"] == "torso")
        assert torso_entry["cavitiesPunched"] >= 1, "Expected punchCavities to remove body cavity"
        assert len(slice_rep["rigUpdated"]) == len(rig["layers"])
        assert (char_dir / "export" / "_slice_preview.png").exists()

        # ---- Step C: build_morph.py (TPS+DIS with landmarks + auto bbox & DIS fallback check) ----
        # Head region bbox: x=144, y=72, w=224, h=220
        landmarks = {
            "front": [[84, 112], [140, 112], [112, 150], [112, 30], [112, 198]],
            "left": [[74, 112], [130, 112], [102, 150], [102, 30], [102, 198]],
            "right": [[94, 112], [150, 112], [122, 150], [122, 30], [122, 198]],
        }
        lm_path = mv_dir / "landmarks.json"
        lm_path.write_text(json.dumps(landmarks, indent=2), encoding="utf-8")

        _, morph_out, _ = run_cli(
            LIVE2D_DIR / "build_morph.py",
            [
                "--character-dir", str(char_dir),
                "--bbox", "144,72,224,220",
                "--views", "front=generated/base_neutral.png,left=generated/view_left.png,right=generated/view_right.png",
                "--landmarks", str(lm_path),
                "--grid", "12x14",
                "--bone", "head",
                "--baked", "face_base,hair_front",
                "--overlay", "eye_l_white,eye_l_iris,eye_r_white,eye_r_iris,mouth_closed",
                "--update-rig",
            ],
        )
        morph_rep = json.loads(morph_out)
        assert morph_rep["ok"] is True and morph_rep["scipyAvailable"] is True
        assert morph_rep["views"]["left"]["flowMethod"] == "tps+dis"
        hm = json.loads((mv_dir / "head_morph.json").read_text(encoding="utf-8"))
        expected_len = (12 + 1) * (14 + 1) * 2
        assert len(hm["views"]["left"]["fwdFlow"]) == expected_len
        assert len(hm["views"]["right"]["revFlow"]) == expected_len

        # Also test --bbox auto + individual --front/--left/--right flags (3D viewport render style) + DIS fallback
        _, morph_auto_out, _ = run_cli(
            LIVE2D_DIR / "build_morph.py",
            [
                "--character-dir", str(char_dir),
                "--bbox", "auto",
                "--front", str(gen_dir / "base_neutral.png"),
                "--left", str(gen_dir / "view_left.png"),
                "--right", str(gen_dir / "view_right.png"),
                "--grid", "8x8",
                "--prefix", "viewport_auto",
                "--no-verify-sheet",
            ],
        )
        morph_auto_rep = json.loads(morph_auto_out)
        assert morph_auto_rep["ok"] is True and morph_auto_rep["views"]["left"]["flowMethod"] == "dis"

        # Test graceful DIS fallback when allow_scipy=False
        dummy_a = np.zeros((64, 64, 4), dtype=np.uint8)
        dummy_a[16:48, 16:48] = (120, 80, 180, 255)
        dummy_b = np.roll(dummy_a, 3, axis=1)
        flow_fb, method_fb = build_morph.compute_flow(
            dummy_a, dummy_b, [[32, 32], [24, 24], [40, 40]], [[35, 32], [27, 24], [43, 40]],
            max_flow=20.0, residual_clamp=5.0, allow_scipy=False,
        )
        assert method_fb == "dis_fallback" and flow_fb.shape == (64, 64, 2)

        # ---- Step D: build_lighting.py ----
        _, light_out, _ = run_cli(
            LIVE2D_DIR / "build_lighting.py",
            [
                "--character-dir", str(char_dir),
                "--normal", "generated/normal_raw.png",
                "--depth", "generated/depth_raw.png",
                "--focus-box", "180,110,150,150",
                "--update-rig",
            ],
        )
        light_rep = json.loads(light_out)
        assert light_rep["ok"] is True
        norm_arr = np.asarray(Image.open(char_dir / "lighting" / "normal_map.png").convert("RGB"), dtype=np.uint8)
        depth_arr = np.asarray(Image.open(char_dir / "lighting" / "depth_base.png").convert("L"), dtype=np.uint8)
        # Exterior corners must strictly be (128,128,255) for normal map and 0 for depth map
        assert tuple(int(v) for v in norm_arr[0, 0]) == (128, 128, 255), f"Exterior normal != (128,128,255): {norm_arr[0, 0]}"
        assert int(depth_arr[0, 0]) == 0, f"Exterior depth != 0: {depth_arr[0, 0]}"
        assert int(depth_arr[186, 256]) > 120, f"Center face depth too dark: {depth_arr[186, 256]}"

        # ---- Step E: pack_cubism_psd.py ----
        _, psd_out, _ = run_cli(LIVE2D_DIR / "pack_cubism_psd.py", ["--character-dir", str(char_dir)])
        psd_rep = json.loads(psd_out)
        assert psd_rep["verified"] is True and psd_rep["fileSizeBytes"] > 0
        psd_file = char_dir / psd_rep["path"]
        assert psd_file.exists() and psd_file.stat().st_size > 0
        # Read back directly with psd_tools to verify Cubism group & layer integrity
        reopened = PSDImage.open(str(psd_file))
        assert reopened.width == 512 and reopened.height == 512
        pixel_layers = [l for l in reopened.descendants() if not l.is_group()]
        assert len(pixel_layers) == len(rig["layers"])
        assert "ArtMeshFace" in {l.name for l in pixel_layers}

        # Verify graceful error when psd-tools is unavailable
        orig_has = pack_cubism_psd._HAS_PSD_TOOLS
        try:
            pack_cubism_psd._HAS_PSD_TOOLS = False
            try:
                pack_cubism_psd.pack(char_dir)
                raise AssertionError("Expected MissingDependencyError when _HAS_PSD_TOOLS=False")
            except pack_cubism_psd.MissingDependencyError:
                pass
        finally:
            pack_cubism_psd._HAS_PSD_TOOLS = orig_has

        # ---- Step F: audit_rig.py --strict --json (target 100/100!) ----
        _, audit_out, audit_err = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(char_dir), "--strict", "--json"],
        )
        assert audit_err.strip() == "", f"Expected clean stderr with --json, got: {audit_err!r}"
        manifest = json.loads(audit_out)
        score = manifest["cubismAudit"]["score"]
        checks = manifest["cubismAudit"]["checks"]
        assert len(checks) == 11, f"Expected 11 audit checks, got {len(checks)}"
        assert score == 100, f"Expected 100/100 audit score, got {score}:\n{json.dumps(checks, indent=2)}"
        assert manifest["audit"]["score"] == 100
        assert (char_dir / "manifest.json").exists()
        cap_full = manifest.get("capabilityReport")
        assert isinstance(cap_full, dict), "audit manifest must carry capabilityReport"
        assert set(cap_full).issuperset(
            {"eyeBlink", "mouth", "headTurnMorph", "lighting25d", "symmetry", "gesturesAndPoses", "summary"}
        )
        assert cap_full["eyeBlink"]["mode"] == "dedicated_closed_art", cap_full["eyeBlink"]
        assert sorted(cap_full["eyeBlink"]["closedLayers"]) == ["eye_l_closed", "eye_r_closed"]
        assert cap_full["mouth"]["mode"] == "viseme_layers", cap_full["mouth"]
        assert cap_full["headTurnMorph"]["mode"] == "2way_optical_flow", cap_full["headTurnMorph"]
        assert cap_full["headTurnMorph"]["available"] is True and cap_full["headTurnMorph"]["hasAll4Cardinal"] is False
        assert cap_full["lighting25d"] == {"hasNormalMap": True, "hasSpecularMask": True, "hasDepthMap": True, "hasHairFlowMap": False}
        assert cap_full["symmetry"]["allSymmetricPaired"] is True, cap_full["symmetry"]
        assert sorted(cap_full["symmetry"]["pairedParts"]) == ["eye_closed", "eye_iris", "eye_white"], cap_full["symmetry"]
        assert cap_full["gesturesAndPoses"]["hasVariantToggle"] is False
        assert cap_full["summary"]["supportedCount"] >= 4 and cap_full["summary"]["fallbackCount"] >= 1
        # capabilityReport must not alter the legacy 11-check / 100-point scoring contract
        assert len(checks) == 11 and sum(1 for c in checks if c["passed"]) == 11

        print(f"  PASS full 2.5D pipeline: audit={score}/100 ({len(checks)}/11 checks PASS), PSD={psd_rep['fileSizeBytes']} bytes ({psd_rep['layerCount']} layers / {psd_rep['groupCount']} groups)")
        return {
            "score": score,
            "checksPassed": sum(1 for c in checks if c["passed"]),
            "checksTotal": len(checks),
            "psdBytes": psd_rep["fileSizeBytes"],
            "psdLayers": psd_rep["layerCount"],
            "psdGroups": psd_rep["groupCount"],
        }


def test_whitebox_imaging_and_psd2live() -> dict:
    print("[4/5] Testing k2d_imaging upgrades, slice_layers new fields & PSD2Live export ...")

    # ---- 1. detect_fake_checkerboard ----
    h, w = 256, 256
    tile = 16
    yy, xx = np.mgrid[0:h, 0:w]
    checker_mask = ((xx // tile) + (yy // tile)) % 2 == 0
    fake_rgb = np.repeat(np.where(checker_mask[:, :, None], 255, 204).astype(np.uint8), 3, axis=2)
    cv2.circle(fake_rgb, (128, 128), 54, (75, 110, 190), -1, lineType=cv2.LINE_AA)
    res_fake_rgb = k2d_imaging.detect_fake_checkerboard(fake_rgb)
    assert res_fake_rgb["detected"] is True, f"Failed to detect fake RGB checkerboard: {res_fake_rgb}"

    fake_rgba_opaque = np.dstack([fake_rgb, np.full((h, w), 255, dtype=np.uint8)])
    res_fake_rgba = k2d_imaging.detect_fake_checkerboard(fake_rgba_opaque)
    assert res_fake_rgba["detected"] is True, f"Failed to detect fake opaque RGBA checkerboard: {res_fake_rgba}"

    real_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.circle(real_rgba, (128, 128), 54, (75, 110, 190, 255), -1, lineType=cv2.LINE_AA)
    res_real_rgba = k2d_imaging.detect_fake_checkerboard(real_rgba)
    assert res_real_rgba["detected"] is False and res_real_rgba["hasRealAlpha"] is True, (
        f"False positive on real RGBA: {res_real_rgba}"
    )

    pure_white_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.circle(pure_white_rgb, (128, 128), 54, (75, 110, 190), -1, lineType=cv2.LINE_AA)
    res_white = k2d_imaging.detect_fake_checkerboard(pure_white_rgb)
    assert res_white["detected"] is False, f"False positive on pure white bg: {res_white}"

    grad_val = np.linspace(180, 255, w, dtype=np.uint8)[None, :]
    grad_rgb = np.repeat(np.repeat(grad_val, h, axis=0)[:, :, None], 3, axis=2)
    res_grad = k2d_imaging.detect_fake_checkerboard(grad_rgb)
    assert res_grad["detected"] is False, f"False positive on smooth gradient: {res_grad}"

    # ---- 2. purify_sclera ----
    sclera = np.zeros((128, 160, 4), dtype=np.uint8)
    cv2.ellipse(sclera, (80, 64), (48, 30), 0, 0, 360, (248, 248, 250, 255), -1, lineType=cv2.LINE_AA)
    # Contaminate interior with vivid blue iris rim + dark pupil smudge
    cv2.circle(sclera, (80, 64), 16, (40, 155, 225, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(sclera, (80, 64), 7, (22, 26, 36, 255), -1, lineType=cv2.LINE_AA)
    purified = k2d_imaging.purify_sclera(sclera)
    interior = purified[:, :, 3] >= 240
    p_rgb = purified[:, :, :3].astype(np.float32)
    p_chroma = p_rgb.max(axis=2) - p_rgb.min(axis=2)
    p_luma = 0.299 * p_rgb[:, :, 0] + 0.587 * p_rgb[:, :, 1] + 0.114 * p_rgb[:, :, 2]
    assert float(p_chroma[interior].max()) <= 16.0, f"Residual sclera chroma too high: {p_chroma[interior].max()}"
    assert float(p_luma[interior].min()) >= 192.0, f"Residual sclera luma too low: {p_luma[interior].min()}"
    # Verify top cool / bottom warm micro-gradient inside cleaned zone
    top_cool_diff = float(p_rgb[46, 80, 2] - p_rgb[46, 80, 0])
    bot_cool_diff = float(p_rgb[82, 80, 2] - p_rgb[82, 80, 0])
    assert top_cool_diff > bot_cool_diff, f"Expected top cooler than bottom: top={top_cool_diff}, bot={bot_cool_diff}"
    # Verify transparent corner received RGB bleed (not pure black)
    assert tuple(int(v) for v in purified[0, 0, :3]) != (0, 0, 0), "Expected transparent RGB bleed on purified sclera"

    # ---- 3. split_left_right ----
    # 3a. Disconnected symmetric pair
    pair_rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    cv2.circle(pair_rgba, (84, 128), 26, (210, 80, 90, 255), -1, lineType=cv2.LINE_AA)   # viewer-left = R
    cv2.circle(pair_rgba, (172, 128), 26, (80, 140, 220, 255), -1, lineType=cv2.LINE_AA) # viewer-right = L
    out_r, out_l = k2d_imaging.split_left_right(pair_rgba, center_x=128)
    assert int(out_r[:, 128:, 3].max()) == 0 and int(out_r[128, 84, 3]) == 255
    assert int(out_l[:, :128, 3].max()) == 0 and int(out_l[128, 172, 3]) == 255

    # 3b. Connected component straddling center_x -> smooth 2px feathered cut
    bridge_rgba = np.zeros((128, 256, 4), dtype=np.uint8)
    cv2.rectangle(bridge_rgba, (60, 40), (196, 88), (120, 95, 175, 255), -1)
    br_r, br_l = k2d_imaging.split_left_right(bridge_rgba, center_x=128)
    assert int(br_r[64, 90, 3]) == 255 and int(br_r[64, 160, 3]) == 0
    assert int(br_l[64, 160, 3]) == 255 and int(br_l[64, 90, 3]) == 0
    seam_sum = int(br_r[64, 128, 3]) + int(br_l[64, 128, 3])
    assert 250 <= seam_sum <= 256, f"Expected seamless alpha sum at split seam, got {seam_sum}"
    assert 0 < int(br_r[64, 128, 3]) < 255, f"Expected feathered anti-aliased alpha at seam, got {br_r[64, 128, 3]}"

    # ---- 4. extract_diff_patch (external ECC alignment + soft elliptical ROI) ----
    base_e = np.full((256, 256, 3), 255, dtype=np.uint8)
    cv2.ellipse(base_e, (128, 128), (82, 96), 0, 0, 360, (242, 210, 190), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(base_e, (128, 128), (82, 96), 0, 0, 360, (30, 28, 46), 4, lineType=cv2.LINE_AA)
    cv2.rectangle(base_e, (56, 18), (200, 82), (76, 52, 132), -1)  # hair outside ROI
    edited_true = base_e.copy()
    cv2.ellipse(edited_true, (128, 168), (16, 10), 0, 0, 360, (192, 52, 74), -1, lineType=cv2.LINE_AA)
    shift_m = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -3.0]], dtype=np.float32)
    edited_shifted = cv2.warpAffine(edited_true, shift_m, (256, 256), borderMode=cv2.BORDER_REPLICATE)

    diff_patch = k2d_imaging.extract_diff_patch(
        base_e, edited_shifted, [92, 144, 164, 192], d_low=14.0, d_high=38.0, align_first=True
    )
    dys, dxs = np.where(diff_patch[:, :, 3] >= 128)
    assert len(dxs) > 100, "ECC diff patch extracted too few pixels"
    assert abs(float(dxs.mean()) - 128.0) < 0.75 and abs(float(dys.mean()) - 168.0) < 0.75, (
        f"ECC alignment failed to cancel drift: centroid=({dxs.mean():.2f}, {dys.mean():.2f})"
    )
    assert int(diff_patch[:140, :, 3].max()) == 0, "Hair/exterior leaked into diff patch outside ROI"

    # ---- 5. slice_layers new fields + pack_cubism_psd --preset psd2live + export_psd2live --psd-only ----
    with tempfile.TemporaryDirectory(prefix="mgem_test_wb_") as td:
        cdir = Path(td) / "wb-char"
        gdir = cdir / "generated"
        gdir.mkdir(parents=True, exist_ok=True)

        Image.fromarray(base_e, "RGB").save(str(gdir / "base.png"), format="PNG")
        Image.fromarray(edited_shifted, "RGB").save(str(gdir / "mouth_open_shifted.png"), format="PNG")
        Image.fromarray(pair_rgba, "RGBA").save(str(gdir / "arms_pair.png"), format="PNG")
        # Full-canvas dirty sclera pair (two symmetric eyes with iris stain)
        sclera_pair = np.zeros((256, 256, 4), dtype=np.uint8)
        for ex in (96, 160):
            cv2.ellipse(sclera_pair, (ex, 120), (20, 14), 0, 0, 360, (248, 248, 250, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(sclera_pair, (ex, 120), 7, (35, 165, 220, 255), -1, lineType=cv2.LINE_AA)
        Image.fromarray(sclera_pair, "RGBA").save(str(gdir / "sclera_pair.png"), format="PNG")
        Image.fromarray(fake_rgba_opaque, "RGBA").save(str(gdir / "fake_checker.png"), format="PNG")

        plan = {
            "bgThreshold": 244,
            "defaults": {"pad": 2, "decontaminate": True},
            "sources": {
                "base": "generated/base.png",
                "mouth_shifted": "generated/mouth_open_shifted.png",
                "arms_pair": "generated/arms_pair.png",
                "sclera_pair": "generated/sclera_pair.png",
                "fake_src": "generated/fake_checker.png",
            },
            "layers": [
                {"id": "face_base", "source": "base", "mask": {"type": "ellipse", "cx": 128, "cy": 128, "rx": 84, "ry": 98}},
                {"id": "arm_r_upper", "source": "arms_pair", "splitSide": "right", "splitCenterX": 128},
                {"id": "arm_l_upper", "source": "arms_pair", "splitSide": "left", "splitCenterX": 128},
                {"id": "eye_r_white", "source": "sclera_pair", "splitSide": "right", "splitCenterX": 128, "purifySclera": True},
                {"id": "eye_l_white", "source": "sclera_pair", "splitSide": "left", "splitCenterX": 128, "purifySclera": True},
                {
                    "id": "mouth_a",
                    "source": "mouth_shifted",
                    "diffFrom": "base",
                    "diffRoi": [92, 144, 164, 192],
                    "diffLow": 14.0,
                    "diffHigh": 38.0,
                },
                {"id": "blush", "source": "fake_src", "mask": {"type": "circle" if False else "ellipse", "cx": 128, "cy": 128, "rx": 40, "ry": 40}},
            ],
        }
        plan_path = cdir / "cut_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

        dummy_bbox = {"x": 0, "y": 0, "width": 10, "height": 10}
        wb_rig = {
            "version": "1.0",
            "characterId": "wb-char",
            "name": "Whitebox Test",
            "canvas": {"width": 256, "height": 256},
            "bones": [{"id": "root", "name": "Root", "parentId": None, "pivot": {"x": 128, "y": 240}, "bindings": []}],
            "layers": [
                {"id": "arm_r_upper", "cubismId": "ArtMeshArmR", "name": "Arm R", "group": "Body", "src": "layers/arm_r_upper.png",
                 "zIndex": 10, "depth": -0.2, "bbox": dummy_bbox, "pivot": {"x": 84, "y": 128}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
                {"id": "arm_l_upper", "cubismId": "ArtMeshArmL", "name": "Arm L", "group": "Body", "src": "layers/arm_l_upper.png",
                 "zIndex": 11, "depth": -0.2, "bbox": dummy_bbox, "pivot": {"x": 172, "y": 128}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
                {"id": "face_base", "cubismId": "ArtMeshFace", "name": "Face", "group": "Face", "src": "layers/face_base.png",
                 "zIndex": 20, "depth": 0.3, "bbox": dummy_bbox, "pivot": {"x": 128, "y": 128}, "boneId": "root", "meshGrid": [6, 6], "defaultVisible": True, "bindings": []},
                {"id": "eye_r_white", "cubismId": "ArtMeshEyeRWhite", "name": "Eye R White", "group": "Eyes_R", "src": "layers/eye_r_white.png",
                 "zIndex": 30, "depth": 0.4, "bbox": dummy_bbox, "pivot": {"x": 96, "y": 120}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
                {"id": "eye_l_white", "cubismId": "ArtMeshEyeLWhite", "name": "Eye L White", "group": "Eyes_L", "src": "layers/eye_l_white.png",
                 "zIndex": 31, "depth": 0.4, "bbox": dummy_bbox, "pivot": {"x": 160, "y": 120}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
                {"id": "mouth_a", "cubismId": "ArtMeshMouthA", "name": "Mouth Open", "group": "Mouth", "src": "layers/mouth_a.png",
                 "zIndex": 40, "depth": 0.5, "bbox": dummy_bbox, "pivot": {"x": 128, "y": 168}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": False, "bindings": []},
                {"id": "blush", "cubismId": "ArtMeshBlush", "name": "Blush", "group": "Face", "src": "layers/blush.png",
                 "zIndex": 50, "depth": 0.55, "bbox": dummy_bbox, "pivot": {"x": 128, "y": 128}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
            ],
            "parameters": [],
            "physics": [],
            "expressions": [],
            "motions": [],
        }
        (cdir / "rig.json").write_text(json.dumps(wb_rig, indent=2), encoding="utf-8")

        _, sl_out, _ = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(cdir), "--plan", str(plan_path), "--update-rig"],
        )
        sl_rep = json.loads(sl_out)
        assert sl_rep["ok"] is True, f"slice_layers new features failed: {sl_rep}"
        assert any("checkerboard" in w.lower() for w in sl_rep.get("warnings", [])), (
            f"Expected fake checkerboard warning in slice_layers output: {sl_rep.get('warnings')}"
        )

        # Verify splitSide bboxes landed on opposite sides of x=128
        by_id = {r["id"]: r for r in sl_rep["layers"]}
        assert by_id["arm_r_upper"]["bbox"]["x"] + by_id["arm_r_upper"]["bbox"]["width"] <= 130
        assert by_id["arm_l_upper"]["bbox"]["x"] >= 126

        # Verify purifySclera removed blue stain from sliced eye_r_white.png
        ew_r = np.asarray(Image.open(cdir / "layers" / "eye_r_white.png").convert("RGBA"), dtype=np.float32)
        ew_int = ew_r[:, :, 3] >= 240
        assert float((ew_r[:, :, :3].max(axis=2) - ew_r[:, :, :3].min(axis=2))[ew_int].max()) <= 16.0

        # Test pack_cubism_psd.py --preset psd2live (without --all-visible -> hiddenLayerWarning)
        _, p2l_out, _ = run_cli(
            LIVE2D_DIR / "pack_cubism_psd.py",
            ["--character-dir", str(cdir), "--preset", "psd2live", "--no-composite"],
        )
        p2l_rep = json.loads(p2l_out)
        assert p2l_rep["ok"] is True and p2l_rep["preset"] == "psd2live"
        assert p2l_rep["groupCount"] == 0, f"Expected flat PSD2Live PSD (0 groups), got {p2l_rep['groupCount']}"
        assert "hiddenLayerWarning" in p2l_rep and "mouth_a" in p2l_rep.get("hiddenLayers", [])
        expected_names = {"handwear_r", "handwear_l", "face", "eyewhite_r", "eyewhite_l", "mouth open", "facedetail"}
        reopened_p2l = PSDImage.open(str(cdir / p2l_rep["path"]))
        actual_names = {l.name for l in reopened_p2l if not l.is_group()}
        assert expected_names == actual_names, f"PSD2Live mapped names mismatch: {actual_names} != {expected_names}"
        # Verify official PSD_LAYER_SPEC critical mappings (irides_r/l, spaced hair/eye close, aux diff skip)
        import pack_cubism_psd as _pcp  # noqa: E402
        used_tmp: set[str] = set()
        assert _pcp.map_psd2live_layer_name({"id": "eye_r_iris"}, used_tmp) == "irides_r"
        assert _pcp.map_psd2live_layer_name({"id": "eye_l_iris"}, used_tmp) == "irides_l"
        assert _pcp.map_psd2live_layer_name({"id": "eye_r_lower_lash"}, used_tmp) == "eyelash lower_r"
        assert _pcp.map_psd2live_layer_name({"id": "eye_l_crease"}, used_tmp) == "eyelash lid_l"
        assert _pcp.map_psd2live_layer_name({"id": "hair_front"}, used_tmp) == "front hair"
        assert _pcp.map_psd2live_layer_name({"id": "hair_back"}, used_tmp) == "back hair"
        assert _pcp.map_psd2live_layer_name({"id": "eye_r_closed"}, used_tmp) == "eye close_r"
        assert _pcp.map_psd2live_layer_name({"id": "torso"}, used_tmp) == "topwear"
        assert _pcp.map_psd2live_layer_name({"id": "mouth_closed"}, used_tmp, has_open_mouth=True) == "mouth close"
        assert _pcp._is_rest_invisible_aux_diff(
            {"id": "eye_r_smile", "defaultVisible": True, "bindings": [{"param": "ParamEyeRSmile", "property": "opacity", "inputRange": [0, 1], "outputRange": [0, 1]}]},
            {"ParamEyeRSmile": 0.0},
        ) is True
        # Binding-driven defaultOpacity=0.0 differential layers (mouth_cavity / eye_closed) must export opaque for PSD2Live
        assert _pcp._resolve_psd2live_layer_opacity(
            {"id": "mouth_cavity", "defaultOpacity": 0.0, "bindings": [{"param": "ParamMouthOpenY", "property": "opacity", "inputRange": [0.1, 0.3], "outputRange": [0, 1]}]}, "mouth open"
        ) == 255
        assert _pcp._resolve_psd2live_layer_opacity({"id": "shadow", "defaultOpacity": 0.5, "bindings": []}, "shadow") == 128

        # Test --all-visible clears hiddenLayerWarning and sets all layers visible
        _, p2l_vis_out, _ = run_cli(
            LIVE2D_DIR / "pack_cubism_psd.py",
            ["--character-dir", str(cdir), "--preset", "psd2live", "--all-visible", "--no-composite"],
        )
        p2l_vis_rep = json.loads(p2l_vis_out)
        assert p2l_vis_rep["ok"] is True and "hiddenLayerWarning" not in p2l_vis_rep
        reopened_vis = PSDImage.open(str(cdir / p2l_vis_rep["path"]))
        assert all(l.visible for l in reopened_vis if not l.is_group()), "Expected --all-visible to force all layers visible"

        # Test export_psd2live.py --psd-only
        vts_out_dir = Path(td) / "vts_export"
        _, exp_out, _ = run_cli(
            LIVE2D_DIR / "export_psd2live.py",
            ["--character-dir", str(cdir), "--out-dir", str(vts_out_dir), "--psd-only"],
        )
        exp_rep = json.loads(exp_out)
        assert exp_rep["ok"] is True and exp_rep["compiledMoc3"] is False
        assert Path(exp_rep["psdPath"]).exists()
        assert (vts_out_dir / "README_VTS_PSD2LIVE.txt").exists()
        assert (vts_out_dir / "vts_export_report.json").exists()
        readme_txt = (vts_out_dir / "README_VTS_PSD2LIVE.txt").read_text(encoding="utf-8")
        assert "https://github.com/tsunehimatoi/psd2live/releases" in readme_txt

        # ---- 6. Security regressions (P0-4 traversal & P1-6 trusted-only discovery / safe .bat argv) ----
        import pack_cubism_psd  # noqa: E402
        import export_psd2live  # noqa: E402

        outside_png = Path(td) / "secret_outside.png"
        Image.fromarray(base_e, "RGB").save(str(outside_png), format="PNG")
        bad_cdir = Path(td) / "bad-traversal-char"
        bad_cdir.mkdir(parents=True, exist_ok=True)
        bad_rig = json.loads((cdir / "rig.json").read_text(encoding="utf-8"))
        bad_rig["layers"][0]["src"] = "../secret_outside.png"
        (bad_cdir / "rig.json").write_text(json.dumps(bad_rig), encoding="utf-8")
        try:
            pack_cubism_psd.pack(bad_cdir, preset="psd2live", composite=False)
            raise AssertionError("Expected pack_cubism_psd to reject ../ path traversal")
        except ValueError as exc:
            assert "escapes character_dir" in str(exc) or "relative path" in str(exc)

        # Managed dir without sha256Verified install-meta.json must be rejected by default
        unverified_dir = Path(td) / "managed_unverified"
        (unverified_dir / "bin").mkdir(parents=True, exist_ok=True)
        fake_bin = unverified_dir / "bin" / ("psd2live-headless.bat" if os.name == "nt" else "psd2live-headless")
        fake_bin.write_text("@echo off\n", encoding="utf-8")
        old_managed_env = os.environ.get("MORPHOGEM_PSD2LIVE_DIR")
        old_bin_env = os.environ.get("PSD2LIVE_BIN")
        try:
            os.environ["MORPHOGEM_PSD2LIVE_DIR"] = str(unverified_dir)
            os.environ.pop("PSD2LIVE_BIN", None)
            assert export_psd2live.find_psd2live_binary() is None, "Unverified managed bin should be rejected"
            # Tampered install-meta pointing outside managed dir must also be rejected
            (unverified_dir / "install-meta.json").write_text(
                json.dumps({"sha256Verified": True, "binPath": str(outside_png)}), encoding="utf-8"
            )
            assert export_psd2live.find_psd2live_binary() is None, "Out-of-dir install-meta binPath should be rejected"
            # Verified install-meta pointing inside managed dir must be accepted
            (unverified_dir / "install-meta.json").write_text(
                json.dumps({"sha256Verified": True, "binPath": str(fake_bin)}), encoding="utf-8"
            )
            assert export_psd2live.find_psd2live_binary() == fake_bin.resolve()
        finally:
            if old_managed_env is None:
                os.environ.pop("MORPHOGEM_PSD2LIVE_DIR", None)
            else:
                os.environ["MORPHOGEM_PSD2LIVE_DIR"] = old_managed_env
            if old_bin_env is None:
                os.environ.pop("PSD2LIVE_BIN", None)
            else:
                os.environ["PSD2LIVE_BIN"] = old_bin_env

        if os.name == "nt":
            bat_cmd = export_psd2live.build_psd2live_command(fake_bin, Path(td) / "模型 in.psd", Path(td) / "vts")
            assert bat_cmd[:5] == ["cmd.exe", "/d", "/s", "/c", "call"], f"Unexpected .bat cmd: {bat_cmd}"
            for bad_name in ("bad&calc.psd", "bad(group).psd", "bad;cmd.psd", "bad%PATH%.psd"):
                try:
                    export_psd2live.build_psd2live_command(fake_bin, Path(td) / bad_name, Path(td) / "vts")
                    raise AssertionError(f"Expected build_psd2live_command to reject {bad_name}")
                except ValueError:
                    pass

        # Verify failure summarizer surfaces the root Java exception rather than tail stack frames
        fake_stack = (
            'Exception in thread "main" java.lang.IllegalArgumentException: '
            'Missing bundled file /algorithm-plugins/body-arms/runtime.jar\n'
            + "\n".join(f"\tat io.github.psd2live.Worker.step{i}(Worker.kt:{100 + i})" for i in range(40))
        )
        summary_err = export_psd2live._summarize_psd2live_failure(1, fake_stack, "")
        assert "Missing bundled file /algorithm-plugins/body-arms/runtime.jar" in summary_err, summary_err
        assert "step39" not in summary_err, summary_err

        # Verify VTube Studio .vtube.json live face-tracking clamp hardening
        vj_dir = Path(td) / "vtube_clamp_test"
        vj_dir.mkdir(parents=True, exist_ok=True)
        vj_file = vj_dir / "char.vtube.json"
        vj_file.write_text(
            json.dumps(
                {
                    "ParameterSettings": [
                        {"OutputLive2D": "ParamAngleX", "OutputRangeLower": -45.0, "OutputRangeUpper": 45.0, "ClampInput": False, "ClampOutput": False},
                        {"OutputLive2D": "ParamAngleZ", "OutputRangeLower": -30.0, "OutputRangeUpper": 30.0, "ClampInput": False, "ClampOutput": False},
                        {"OutputLive2D": "ParamEyeBallLX", "OutputRangeLower": -1.0, "OutputRangeUpper": 1.0, "ClampInput": False, "ClampOutput": True},
                    ]
                }
            ),
            encoding="utf-8",
        )
        clamped = export_psd2live._harden_vtube_json_clamps(vj_dir)
        assert clamped == ["char.vtube.json"], clamped
        vj_after = json.loads(vj_file.read_text(encoding="utf-8"))["ParameterSettings"]
        assert vj_after[0]["ClampInput"] is True and vj_after[0]["ClampOutput"] is True
        assert (vj_after[0]["OutputRangeLower"], vj_after[0]["OutputRangeUpper"]) == (-30.0, 30.0)
        assert (vj_after[1]["OutputRangeLower"], vj_after[1]["OutputRangeUpper"]) == (-25.0, 25.0)
        assert (vj_after[2]["OutputRangeLower"], vj_after[2]["OutputRangeUpper"]) == (-0.85, 0.85)

        print(
            f"  PASS whitebox imaging & PSD2Live: checker(detect=True/False), sclera(purified), "
            f"split(R/L + 2px seam), ECC diff(centroid=({dxs.mean():.1f},{dys.mean():.1f})), "
            f"psd2live({len(actual_names)} flat layers, --psd-only + security hardening ok)"
        )
        return {
            "checkerConfidence": res_fake_rgb["confidence"],
            "eccDiffPixels": int(len(dxs)),
            "psd2liveLayers": sorted(actual_names),
            "exportPsdBytes": exp_rep["psdBytes"],
        }


def test_skill_templates() -> dict:
    print("[5/5] Validating skill templates & JSON contracts ...")
    skill_dir = REPO_ROOT / "skills" / "morphogem-live2d-25d"
    required_files = [
        skill_dir / "SKILL.md",
        skill_dir / "references" / "rig-contract.md",
        skill_dir / "references" / "pixel-locked-art.md",
        skill_dir / "references" / "morphology-archetypes.md",
        skill_dir / "references" / "layer-protocol.md",
        skill_dir / "references" / "live2d-16-terms.md",
        skill_dir / "templates" / "rig.skeleton.humanoid.json",
        skill_dir / "templates" / "rig.skeleton.mascot.json",
        skill_dir / "templates" / "cut_plan.example.json",
    ]
    for rf in required_files:
        assert rf.exists() and rf.stat().st_size > 0, f"Missing skill file: {rf}"

    # Verify both skeleton rig JSONs satisfy audit_rig structural & motion rules
    import audit_rig  # noqa: E402

    for tpl_name in ("rig.skeleton.humanoid.json", "rig.skeleton.mascot.json"):
        tpl = json.loads((skill_dir / "templates" / tpl_name).read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="mgem_tpl_") as td:
            d = Path(td)
            (d / "rig.json").write_text(json.dumps(tpl), encoding="utf-8")
            m = audit_rig.audit(d, min_groups=3, allow_white=set())
            by_cid = {c["id"]: c for c in m["cubismAudit"]["checks"]}
            for cid in ("cubism_naming", "rig_structure", "clip_masks", "motion_coverage"):
                assert by_cid[cid]["passed"], f"{tpl_name} failed {cid}: {by_cid[cid]['detail']}"

    cp = json.loads((skill_dir / "templates" / "cut_plan.example.json").read_text(encoding="utf-8"))
    assert "sources" in cp and "layers" in cp and len(cp["layers"]) >= 4

    print("  PASS skill files & templates validated (humanoid + mascot skeletons pass structure/naming/clip/motion checks)")
    return {"filesVerified": len(required_files)}


def test_package2_overlap_ownership_capability() -> dict:
    """Package 2: overlap heatmap, 4-class ownership masks, capabilityReport, boundary hardening."""
    print("[P2] Testing layer overlap heatmap, 4-class ownership masks & capabilityReport ...")
    import align_check  # noqa: E402
    import audit_rig  # noqa: E402

    # ================= 1. Layer overlap heatmap =================
    with tempfile.TemporaryDirectory(prefix="mgem_test_overlap_") as td:
        tmp = Path(td)
        char_dir = tmp / "char"
        layers_dir = char_dir / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)
        for name in ("a", "b", "c", "hidden", "guard"):
            rgba = np.zeros((32, 32, 4), dtype=np.uint8)
            rgba[:, :, :3] = (200, 120, 80)
            rgba[:, :, 3] = 255
            Image.fromarray(rgba, "RGBA").save(str(layers_dir / f"{name}.png"), format="PNG")

        def _layer(lid: str, src: str, x: int, y: int, **extra) -> dict:
            return {
                "id": lid,
                "src": src,
                "zIndex": 10,
                "bbox": {"x": x, "y": y, "width": 32, "height": 32},
                **extra,
            }

        rig = {
            "characterId": "overlap-char",
            "canvas": {"width": 64, "height": 64},
            "layers": [
                _layer("a", "layers/a.png", 0, 0),
                _layer("b", "layers/b.png", 16, 0),
                _layer("c", "layers/c.png", 0, 16),
                _layer("hidden_layer", "layers/hidden.png", 0, 0, defaultVisible=False),
                _layer("guard_layer", "layers/guard.png", 0, 0, stanceGroup="guard"),
                _layer("offcanvas", "layers/hidden.png", 200, 200),
            ],
        }
        (char_dir / "rig.json").write_text(json.dumps(rig, indent=2), encoding="utf-8")
        overlap_png = tmp / "out" / "overlap.png"

        rc, out, _ = run_cli(
            LIVE2D_DIR / "align_check.py",
            [
                "--character-dir", str(char_dir),
                "--overlap-out", str(overlap_png),
                "--overlap-alpha", "128",
                "--overlap-top-n", "2",
            ],
        )
        assert rc == 0, f"overlap mode failed rc={rc}"
        rep = json.loads(out)
        ov = rep["overlap"]
        # 3 visible layers only: hidden_layer / guard_layer excluded, offcanvas skipped gracefully
        assert ov["layerCount"] == 3 and ov["layers"] == ["a", "b", "c"], f"Unexpected layers: {ov}"
        # Geometry: a(0..32,0..32) ∪ b(16..48,0..32) ∪ c(0..32,16..48)
        #   covered = 48*32 + 32*16 = 2048; overlap(>=2) = |a∩b ∪ a∩c| = 512+512-256 = 768
        #   max stack depth 3 on a∩b∩c = 16x16 = 256 px
        assert ov["coveredPixels"] == 2048, f"coveredPixels={ov['coveredPixels']}"
        assert ov["overlapPixels"] == 768, f"overlapPixels={ov['overlapPixels']}"
        assert ov["overlapRatio"] == round(768 / 2048, 4) == 0.375, f"overlapRatio={ov['overlapRatio']}"
        assert ov["maxStackDepth"] == 3, f"maxStackDepth={ov['maxStackDepth']}"
        assert rep["overlapRatio"] == ov["overlapRatio"]
        assert rep["topOverlapPairs"] == ov["topOverlapPairs"]
        assert len(ov["topOverlapPairs"]) == 2, f"top-N not applied: {ov['topOverlapPairs']}"
        assert ov["topOverlapPairs"][0] == {
            "layers": ["a", "b"], "overlapPixels": 512, "ratioOfUnion": round(512 / 1536, 4)
        }, f"unexpected top pair: {ov['topOverlapPairs'][0]}"
        assert ov["topOverlapPairs"][1]["layers"] == ["a", "c"]
        assert ov["overlapImage"] == str(overlap_png) and overlap_png.is_file()
        heat = np.asarray(Image.open(overlap_png).convert("RGB"), dtype=np.uint8)
        assert heat.shape == (64, 64, 3)
        assert tuple(int(v) for v in heat[63, 63]) == (12, 18, 34), "count==0 deep background"
        assert tuple(int(v) for v in heat[0, 0]) == (88, 114, 152), "count==1 single layer corner"
        assert tuple(int(v) for v in heat[0, 32]) == (88, 114, 152), "count==1 soft blue-gray"
        assert tuple(int(v) for v in heat[0, 16]) == (255, 176, 46), "count==2 orange highlight"
        assert tuple(int(v) for v in heat[16, 16]) == (244, 40, 104), "count>=3 magenta alarm"

        # Default --overlap-out -> <character-dir>/export/overlap.png
        rc_def, out_def, _ = run_cli(LIVE2D_DIR / "align_check.py", ["--character-dir", str(char_dir)])
        rep_def = json.loads(out_def)
        assert rc_def == 0 and rep_def["overlap"]["overlapImage"] == str(char_dir / "export" / "overlap.png")
        assert (char_dir / "export" / "overlap.png").is_file()
        assert len(rep_def["overlap"]["topOverlapPairs"]) == 3  # default top-N 10 keeps all 3 pairs

        # Partial out-of-canvas bbox clips gracefully, wholly outside is skipped, never crashes
        rig_clip = dict(rig)
        rig_clip["layers"] = [_layer("partial", "layers/a.png", -4, -4)]
        (char_dir / "rig.json").write_text(json.dumps(rig_clip), encoding="utf-8")
        rc_clip, out_clip, _ = run_cli(LIVE2D_DIR / "align_check.py", ["--character-dir", str(char_dir)])
        rep_clip = json.loads(out_clip)
        assert rc_clip == 0 and rep_clip["overlap"]["coveredPixels"] == 28 * 28
        assert any("clipped" in w for w in rep_clip["overlap"]["warnings"])

        # Path traversal `../` (and absolute / drive paths) in layer src must be rejected
        outside = tmp / "outside.png"
        Image.fromarray(np.full((32, 32, 4), 255, dtype=np.uint8), "RGBA").save(str(outside), format="PNG")
        for bad_src in ("../outside.png", str(outside).replace("\\", "/"), "C:/Windows/win.ini"):
            rig_bad = dict(rig)
            rig_bad["layers"] = [_layer("evil", bad_src, 0, 0)]
            (char_dir / "rig.json").write_text(json.dumps(rig_bad), encoding="utf-8")
            rc_bad, out_bad, _ = run_cli(LIVE2D_DIR / "align_check.py", ["--character-dir", str(char_dir)], expect_ok=False)
            rep_bad = json.loads(out_bad)
            assert rc_bad == 1 and rep_bad["overlap"]["ok"] is False
            assert rep_bad["overlap"]["layerCount"] == 0
            assert any("evil" in e for e in rep_bad["overlap"]["errors"]), rep_bad["overlap"]["errors"]

        # Empty layer list & missing rig.json & bad canvas: graceful JSON errors, no traceback
        rig_empty = dict(rig)
        rig_empty["layers"] = []
        (char_dir / "rig.json").write_text(json.dumps(rig_empty), encoding="utf-8")
        rc_e, out_e, err_e = run_cli(LIVE2D_DIR / "align_check.py", ["--character-dir", str(char_dir)])
        rep_e = json.loads(out_e)
        assert rc_e == 0 and rep_e["overlap"]["coveredPixels"] == 0 and rep_e["overlap"]["overlapRatio"] == 0.0
        assert "Traceback" not in err_e
        missing_dir = tmp / "does-not-exist"
        rc_m, out_m, err_m = run_cli(LIVE2D_DIR / "align_check.py", ["--character-dir", str(missing_dir)], expect_ok=False)
        assert rc_m == 1 and json.loads(out_m)["overlap"]["ok"] is False and "Traceback" not in err_m
        (char_dir / "rig.json").write_text("{not valid json", encoding="utf-8")
        rc_j, out_j, err_j = run_cli(LIVE2D_DIR / "align_check.py", ["--character-dir", str(char_dir)], expect_ok=False)
        assert rc_j == 1 and json.loads(out_j)["overlap"]["ok"] is False and "Traceback" not in err_j

    # ================= 2. 4-class ownership masks =================
    with tempfile.TemporaryDirectory(prefix="mgem_test_ownership_") as td:
        tmp = Path(td)
        own_dir = tmp / "own"
        own_dir.mkdir(parents=True, exist_ok=True)
        # owner: opaque everywhere on class 1; clear on class 2 pixels; both owner & other on class 3
        owner = np.zeros((20, 30, 4), dtype=np.uint8)
        owner[:, :, :3] = (180, 90, 60)
        owner[:, :, 3] = 255
        other = np.zeros((20, 30, 4), dtype=np.uint8)
        other[:, :, :3] = (60, 90, 180)
        # Class 1: rows 0..4 (30*5=150 px) -> owner alpha 255
        # Class 2: rows 5..9 (150 px) -> owner alpha must be < traceAlpha (zero)
        owner[5:10, :, 3] = 0
        # Class 3: rows 10..14 (150 px) -> other must stay < traceAlpha
        other[:, :, 3] = 0
        owner[10:15, :, 3] = 255
        # Class 0: rest ignored (owner alpha 255 everywhere else does not matter)
        mask = np.zeros((20, 30), dtype=np.uint8)
        mask[0:5, :] = 1
        mask[5:10, :] = 2
        mask[10:15, :] = 3
        Image.fromarray(owner, "RGBA").save(str(own_dir / "owner.png"), format="PNG")
        Image.fromarray(other, "RGBA").save(str(own_dir / "other.png"), format="PNG")
        Image.fromarray(mask, "L").save(str(own_dir / "mask.png"), format="PNG")

        manifest = {
            "checks": [
                {
                    "name": "clean_positive",
                    "owner": "owner.png",
                    "other": "other.png",
                    "mask": "mask.png",
                    "minAlpha": 240,
                    "traceAlpha": 12,
                    "limits": {"missing": 0, "stray": 0, "duplicate": 0},
                }
            ]
        }
        man_path = own_dir / "manifest.json"
        man_path.write_text(json.dumps(manifest), encoding="utf-8")
        rc_ok, out_ok, _ = run_cli(
            LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(man_path)]
        )
        rep_ok = json.loads(out_ok)
        assert rc_ok == 0 and rep_ok["ownership"]["allPass"] is True
        chk = rep_ok["ownership"]["checks"][0]
        assert chk["passed"] is True and chk["name"] == "clean_positive"
        assert chk["counts"] == {"missing": 0, "stray": 0, "duplicate": 0}
        assert chk["limits"] == {"missing": 0, "stray": 0, "duplicate": 0}
        assert chk["checkedPixels"] == 450

        # Negative: inject exact missing (row0, 5 px), stray (row5, 7 px), duplicate (row10, 3 px)
        bad_owner = owner.copy()
        bad_owner[0, 0:5, 3] = 100          # < minAlpha 240 -> missing 5
        bad_owner[5, 0:7, 3] = 12           # >= traceAlpha 12 -> stray 7
        bad_owner[10, 0:3, 3] = 255         # >= traceAlpha
        bad_other = other.copy()
        bad_other[10, 0:3, 3] = 13          # >= traceAlpha -> duplicate 3
        bad_other[10, 3:9, 3] = 11          # < traceAlpha -> not counted
        bad_owner[11, 0:2, 3] = 11          # below trace -> not duplicate
        bad_other[11, 0:2, 3] = 255
        Image.fromarray(bad_owner, "RGBA").save(str(own_dir / "bad_owner.png"), format="PNG")
        Image.fromarray(bad_other, "RGBA").save(str(own_dir / "bad_other.png"), format="PNG")
        manifest["checks"] = [
            {
                "name": "broken_negative",
                "owner": "bad_owner.png",
                "other": "bad_other.png",
                "mask": "mask.png",
                "minAlpha": 240,
                "traceAlpha": 12,
                "limits": {"missing": 0, "stray": 0, "duplicate": 0},
            }
        ]
        man_path.write_text(json.dumps(manifest), encoding="utf-8")
        rc_bad, out_bad, _ = run_cli(
            LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(man_path)], expect_ok=False
        )
        rep_bad = json.loads(out_bad)
        assert rc_bad == 1 and rep_bad["ownership"]["allPass"] is False
        chk_bad = rep_bad["ownership"]["checks"][0]
        assert chk_bad["counts"] == {"missing": 5, "stray": 7, "duplicate": 3}, chk_bad["counts"]
        assert chk_bad["passed"] is False

        # Limits are inclusive upper bounds: missing<=5, stray<=7, duplicate<=2 -> still fails on duplicate
        manifest["checks"][0]["limits"] = {"missing": 5, "stray": 7, "duplicate": 2}
        man_path.write_text(json.dumps(manifest), encoding="utf-8")
        rc_lim, out_lim, _ = run_cli(
            LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(man_path)], expect_ok=False
        )
        assert rc_lim == 1 and json.loads(out_lim)["ownership"]["checks"][0]["passed"] is False
        manifest["checks"][0]["limits"] = {"missing": 5, "stray": 7, "duplicate": 3}
        man_path.write_text(json.dumps(manifest), encoding="utf-8")
        rc_lim2, out_lim2, _ = run_cli(LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(man_path)])
        assert rc_lim2 == 0 and json.loads(out_lim2)["ownership"]["allPass"] is True

        # Path traversal / absolute paths in manifest must be rejected (no crash, non-zero exit)
        outside_png = tmp / "outside.png"
        Image.fromarray(owner, "RGBA").save(str(outside_png), format="PNG")
        for bad_rel in ("../outside.png", "sub/../../outside.png", str(outside_png), "C:/Windows/win.ini"):
            manifest["checks"] = [
                {
                    "name": "traversal",
                    "owner": bad_rel,
                    "mask": "mask.png",
                    "limits": {"missing": 0, "stray": 0, "duplicate": 0},
                }
            ]
            man_path.write_text(json.dumps(manifest), encoding="utf-8")
            rc_t, out_t, err_t = run_cli(
                LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(man_path)], expect_ok=False
            )
            rep_t = json.loads(out_t)
            assert rc_t == 1 and rep_t["ownership"]["allPass"] is False
            assert rep_t["ownership"]["checks"][0]["passed"] is False
            assert "Traceback" not in err_t

        # Mask size mismatch, missing 'other' for class 3, corrupt / missing manifest: graceful errors
        small_mask = np.zeros((8, 8), dtype=np.uint8)
        Image.fromarray(small_mask, "L").save(str(own_dir / "small_mask.png"), format="PNG")
        manifest["checks"] = [
            {"name": "size_mismatch", "owner": "owner.png", "mask": "small_mask.png", "limits": {}}
        ]
        man_path.write_text(json.dumps(manifest), encoding="utf-8")
        rc_s, out_s, err_s = run_cli(
            LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(man_path)], expect_ok=False
        )
        chk_s = json.loads(out_s)["ownership"]["checks"][0]
        assert rc_s == 1 and chk_s["passed"] is False and "size" in chk_s["error"] and "Traceback" not in err_s

        manifest["checks"] = [{"name": "no_other", "owner": "owner.png", "mask": "mask.png", "limits": {}}]
        man_path.write_text(json.dumps(manifest), encoding="utf-8")
        rc_o, out_o, err_o = run_cli(
            LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(man_path)], expect_ok=False
        )
        chk_o = json.loads(out_o)["ownership"]["checks"][0]
        assert rc_o == 1 and chk_o["passed"] is False and "other" in chk_o["error"] and "Traceback" not in err_o

        bad_man = own_dir / "broken.json"
        bad_man.write_text("{oops", encoding="utf-8")
        rc_bm, out_bm, err_bm = run_cli(
            LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(bad_man)], expect_ok=False
        )
        assert rc_bm == 1 and json.loads(out_bm)["ownership"]["allPass"] is False and "Traceback" not in err_bm

        # Combined mode: --base + --character-dir + --ownership-manifest in one JSON report
        base_dir = tmp / "combo"
        base_dir.mkdir()
        img = np.full((32, 32, 4), 255, dtype=np.uint8)
        Image.fromarray(img, "RGBA").save(str(base_dir / "base.png"), format="PNG")
        rc_c, out_c, _ = run_cli(
            LIVE2D_DIR / "align_check.py",
            [
                "--base", str(base_dir / "base.png"),
                "--character-dir", str(tmp / "no-such-char"),
                "--ownership-manifest", str(input_clean_manifest(own_dir)),
                "--quiet",
            ],
            expect_ok=False,
        )
        rep_c = json.loads(out_c)
        assert rc_c == 1 and "results" in rep_c and "overlap" in rep_c and "ownership" in rep_c
        assert rep_c["ownership"]["allPass"] is True and rep_c["overlap"]["ok"] is False

    # ================= 3. capabilityReport =================
    with tempfile.TemporaryDirectory(prefix="mgem_test_capability_") as td:
        tmp = Path(td)

        def _minimal_rig(layers: list[dict], extra: dict | None = None) -> dict:
            rig_out = {
                "version": "1.0",
                "characterId": "cap-char",
                "name": "Capability Test",
                "canvas": {"width": 64, "height": 64},
                "bones": [
                    {"id": "root", "name": "Root", "parentId": None, "pivot": {"x": 32, "y": 60}, "bindings": []},
                    {"id": "head", "name": "Head", "parentId": "root", "pivot": {"x": 32, "y": 28}, "bindings": []},
                ],
                "layers": layers,
                "parameters": [
                    {"id": "ParamAngleX", "name": "Angle X", "group": "Head", "min": -30, "max": 30, "default": 0},
                ],
                "physics": [],
                "expressions": [{"id": "neutral", "name": "Neutral", "params": {"ParamAngleX": 0}}],
                "motions": [
                    {
                        "id": "idle_loop",
                        "name": "Idle",
                        "duration": 2.0,
                        "loop": True,
                        "category": "idle",
                        "keyframes": [
                            {"time": 0.0, "params": {"ParamAngleX": 0}},
                            {"time": 2.0, "params": {"ParamAngleX": 0}},
                        ],
                    }
                ],
                "quickActionIds": ["idle_loop", "neutral"],
            }
            if extra:
                rig_out.update(extra)
            return rig_out

        def _mk_layer(char: Path, lid: str, group: str, z: int, bbox: tuple[int, int, int, int]) -> dict:
            x, y, w, h = bbox
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = (128, 128, 128)
            rgba[:, :, 3] = 255
            src = f"layers/{lid}.png"
            Image.fromarray(rgba, "RGBA").save(str(char / src), format="PNG")
            cub = "ArtMesh" + "".join(p.capitalize() for p in lid.split("_"))
            return {
                "id": lid,
                "cubismId": cub,
                "name": lid,
                "group": group,
                "src": src,
                "zIndex": z,
                "depth": 0.1,
                "bbox": {"x": x, "y": y, "width": w, "height": h},
                "pivot": {"x": x + w / 2, "y": y + h / 2},
                "boneId": "head",
                "meshGrid": [2, 2],
                "defaultVisible": True,
                "bindings": [],
            }

        # ---- Minimal rig: no closed-eye art, single mouth, no multi-view, no lighting, unpaired eye_l ----
        minimal_dir = tmp / "minimal"
        (minimal_dir / "layers").mkdir(parents=True, exist_ok=True)
        minimal_layers = [
            _mk_layer(minimal_dir, "face_base", "Face", 10, (8, 8, 48, 48)),
            _mk_layer(minimal_dir, "eye_l_white", "Eyes", 20, (14, 20, 14, 10)),
            _mk_layer(minimal_dir, "brow_l", "Brows", 30, (14, 14, 14, 4)),
            _mk_layer(minimal_dir, "brow_r", "Brows", 31, (36, 14, 14, 4)),
            _mk_layer(minimal_dir, "mouth_base", "Mouth", 40, (24, 38, 16, 8)),
        ]
        (minimal_dir / "rig.json").write_text(json.dumps(_minimal_rig(minimal_layers), indent=2), encoding="utf-8")
        rc_min, out_min, err_min = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(minimal_dir), "--no-write", "--json"],
        )
        assert err_min.strip() == "", err_min
        man_min = json.loads(out_min)
        assert len(man_min["capabilityReport"]) >= 7
        assert len(man_min["cubismAudit"]["checks"]) == 11, "11 checks must stay unchanged"
        cap_min = man_min["capabilityReport"]
        assert cap_min["eyeBlink"]["mode"] == "squash_fallback", cap_min["eyeBlink"]
        assert cap_min["eyeBlink"]["closedLayers"] == [] and cap_min["eyeBlink"]["eyelidLayers"] == []
        assert cap_min["mouth"]["mode"] == "single_mouth_scale", cap_min["mouth"]
        assert cap_min["mouth"]["hasCavity"] is False and cap_min["mouth"]["hasTongue"] is False
        assert cap_min["headTurnMorph"] == {
            "available": False,
            "mode": "affine_25d_only",
            "views": [],
            "hasAll4Cardinal": False,
            "detail": cap_min["headTurnMorph"]["detail"],
        }
        assert cap_min["lighting25d"] == {"hasNormalMap": False, "hasSpecularMask": False, "hasDepthMap": False, "hasHairFlowMap": False}
        assert cap_min["symmetry"]["pairedParts"] == ["brow"], cap_min["symmetry"]
        assert sorted(cap_min["symmetry"]["unpairedParts"]) == ["eye_l_white"], cap_min["symmetry"]
        assert cap_min["symmetry"]["allSymmetricPaired"] is False
        assert cap_min["gesturesAndPoses"]["hasVariantToggle"] is False
        assert cap_min["gesturesAndPoses"]["hasForearmSwap"] is False
        assert cap_min["summary"]["fallbackCount"] >= 4 and len(cap_min["summary"]["limitations"]) == cap_min["summary"]["fallbackCount"]
        # score must equal round(100 * passed / 11), exactly as before
        passed_min = sum(1 for c in man_min["cubismAudit"]["checks"] if c["passed"])
        assert man_min["cubismAudit"]["score"] == int(round(100.0 * passed_min / 11))

        # ---- Rich rig: 4-way optical flow, normal+spec+depth, cavity+tongue+teeth, variant toggle ----
        rich_dir = tmp / "rich"
        (rich_dir / "layers").mkdir(parents=True, exist_ok=True)
        (rich_dir / "multiview").mkdir(parents=True, exist_ok=True)
        (rich_dir / "lighting").mkdir(parents=True, exist_ok=True)
        rich_layers = [
            _mk_layer(rich_dir, "face_base", "Face", 10, (8, 8, 48, 48)),
            _mk_layer(rich_dir, "eye_l_closed", "Eyes", 20, (14, 20, 14, 10)),
            _mk_layer(rich_dir, "eye_r_closed", "Eyes", 21, (36, 20, 14, 10)),
            _mk_layer(rich_dir, "eye_l_white", "Eyes", 22, (14, 20, 14, 10)),
            _mk_layer(rich_dir, "eye_r_white", "Eyes", 23, (36, 20, 14, 10)),
            _mk_layer(rich_dir, "ear_l", "Ears", 24, (2, 24, 6, 10)),
            _mk_layer(rich_dir, "ear_r", "Ears", 25, (56, 24, 6, 10)),
            _mk_layer(rich_dir, "hair_side_l", "Hair", 26, (4, 12, 8, 24)),
            _mk_layer(rich_dir, "hair_side_r", "Hair", 27, (52, 12, 8, 24)),
            _mk_layer(rich_dir, "arm_l", "Body", 28, (2, 40, 8, 20)),
            _mk_layer(rich_dir, "arm_r", "Body", 29, (54, 40, 8, 20)),
            _mk_layer(rich_dir, "mouth_cavity", "Mouth", 30, (24, 38, 16, 8)),
            _mk_layer(rich_dir, "mouth_tongue", "Mouth", 31, (26, 40, 10, 5)),
            _mk_layer(rich_dir, "mouth_teeth", "Mouth", 32, (26, 38, 10, 2)),
            _mk_layer(rich_dir, "hand_gesture_wave", "Body", 33, (0, 50, 8, 8)),
            _mk_layer(rich_dir, "forearm_swap", "Body", 34, (0, 42, 8, 8)),
            {**_mk_layer(rich_dir, "arm_guard", "Body", 35, (54, 42, 8, 8)), "stanceGroup": "guard"},
        ]
        canvas_png = np.zeros((64, 64, 4), dtype=np.uint8)
        Image.fromarray(canvas_png, "RGBA").save(str(rich_dir / "multiview" / "front.png"), format="PNG")
        for vk in ("left", "right", "up", "down"):
            Image.fromarray(canvas_png, "RGBA").save(str(rich_dir / "multiview" / f"{vk}.png"), format="PNG")
            Image.fromarray(canvas_png, "RGBA").save(str(rich_dir / "lighting" / f"{vk}_n.png"), format="PNG")
        head_morph = {
            "boneId": "head",
            "meshGrid": [2, 2],
            "frontSrc": "multiview/front.png",
            "views": {
                vk: {
                    "src": f"multiview/{vk}.png",
                    "fwdFlow": [0.0] * 18,
                    "revFlow": [0.0] * 18,
                }
                for vk in ("left", "right", "up", "down")
            },
            "bakedLayers": ["face_base"],
            "overlayLayers": ["eye_l_white", "eye_r_white"],
        }
        (rich_dir / "multiview" / "head_morph.json").write_text(json.dumps(head_morph), encoding="utf-8")
        for fname in ("normal_map.png", "specular_mask.png", "depth_base.png"):
            Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8), "RGB").save(
                str(rich_dir / "lighting" / fname), format="PNG"
            )
        # 14 parameters so every layer bone binding etc. stays valid
        rich_extra = {
            "multiViewHead": "multiview/head_morph.json",
            "lighting": {
                "normalMap": "lighting/normal_map.png",
                "specularMask": "lighting/specular_mask.png",
                "depthMapBase": "lighting/depth_base.png",
            },
            "variantToggle": {"param": "ParamStance"},
            "parameters": [
                {"id": "ParamAngleX", "name": "Angle X", "group": "Head", "min": -30, "max": 30, "default": 0},
                {"id": "ParamStance", "name": "Stance", "group": "Body", "min": 0, "max": 1, "default": 0},
            ],
            "quickActionIds": ["idle_loop", "neutral"],
        }
        (rich_dir / "rig.json").write_text(
            json.dumps(_minimal_rig(rich_layers, rich_extra), indent=2), encoding="utf-8"
        )
        # audit() directly so the optional-asset check is exercised too
        man_rich = audit_rig.audit(rich_dir, min_groups=3, allow_white=set())
        cap_rich = man_rich["capabilityReport"]
        assert cap_rich["eyeBlink"]["mode"] == "dedicated_closed_art"
        assert sorted(cap_rich["eyeBlink"]["closedLayers"]) == ["eye_l_closed", "eye_r_closed"]
        assert cap_rich["mouth"]["mode"] == "separate_cavity_and_tongue", cap_rich["mouth"]
        assert cap_rich["mouth"]["hasCavity"] and cap_rich["mouth"]["hasTongue"] and cap_rich["mouth"]["hasTeeth"]
        assert cap_rich["headTurnMorph"]["mode"] == "4way_optical_flow", cap_rich["headTurnMorph"]
        assert cap_rich["headTurnMorph"]["available"] is True
        assert cap_rich["headTurnMorph"]["hasAll4Cardinal"] is True
        assert sorted(cap_rich["headTurnMorph"]["views"]) == ["down", "left", "right", "up"]
        assert cap_rich["lighting25d"] == {"hasNormalMap": True, "hasSpecularMask": True, "hasDepthMap": True, "hasHairFlowMap": False}
        assert cap_rich["symmetry"]["allSymmetricPaired"] is True, cap_rich["symmetry"]
        for pair in ("eye_closed", "eye_white", "ear", "hair_side", "arm"):
            assert pair in cap_rich["symmetry"]["pairedParts"], (pair, cap_rich["symmetry"])
        assert cap_rich["symmetry"]["unpairedParts"] == []
        assert cap_rich["gesturesAndPoses"]["hasVariantToggle"] is True
        assert cap_rich["gesturesAndPoses"]["hasHandGestureLayers"] is True
        assert "arm_guard" in cap_rich["gesturesAndPoses"]["layerIds"]
        assert cap_rich["summary"]["supportedCount"] >= 5
        by_cid_rich = {c["id"]: c for c in man_rich["cubismAudit"]["checks"]}
        assert len(by_cid_rich) == 11 and by_cid_rich["optional_assets"]["passed"] is True, by_cid_rich["optional_assets"]
        assert len(man_rich["cubismAudit"]["checks"]) == 11

        # ---- Backward compatibility: existing full pipeline manifest carries capabilityReport ----
        # (verified again in the end-to-end pipeline; here check a 2-way morph variant + eyelid curtain)
        curtain_dir = tmp / "curtain"
        (curtain_dir / "layers").mkdir(parents=True, exist_ok=True)
        (curtain_dir / "multiview").mkdir(parents=True, exist_ok=True)
        curtain_layers = [
            _mk_layer(curtain_dir, "face_base", "Face", 10, (8, 8, 48, 48)),
            _mk_layer(curtain_dir, "eyelid_skin", "Eyes", 20, (14, 18, 36, 12)),
            _mk_layer(curtain_dir, "viseme_a", "Mouth", 30, (24, 38, 16, 8)),
            _mk_layer(curtain_dir, "viseme_i", "Mouth", 31, (24, 38, 16, 8)),
        ]
        Image.fromarray(canvas_png, "RGBA").save(str(curtain_dir / "multiview" / "left.png"), format="PNG")
        hm2 = {
            "boneId": "head",
            "meshGrid": [1, 1],
            "frontSrc": "multiview/left.png",
            "views": {"left": {"src": "multiview/left.png", "fwdFlow": [0.0] * 8, "revFlow": [0.0] * 8}},
            "bakedLayers": [],
            "overlayLayers": [],
        }
        (curtain_dir / "multiview" / "head_morph.json").write_text(json.dumps(hm2), encoding="utf-8")
        curtain_extra = {"multiViewHead": "multiview/head_morph.json"}
        (curtain_dir / "rig.json").write_text(
            json.dumps(_minimal_rig(curtain_layers, curtain_extra), indent=2), encoding="utf-8"
        )
        man_curtain = audit_rig.audit(curtain_dir, min_groups=3, allow_white=set())
        cap_curtain = man_curtain["capabilityReport"]
        assert cap_curtain["eyeBlink"]["mode"] == "eyelid_curtain", cap_curtain["eyeBlink"]
        assert cap_curtain["eyeBlink"]["eyelidLayers"] == ["eyelid_skin"]
        assert cap_curtain["mouth"]["mode"] == "viseme_layers", cap_curtain["mouth"]
        assert cap_curtain["headTurnMorph"]["mode"] == "2way_optical_flow", cap_curtain["headTurnMorph"]
        assert cap_curtain["headTurnMorph"]["hasAll4Cardinal"] is False
        assert cap_curtain["headTurnMorph"]["available"] is True

        # ---- audit_rig boundary + malformed input hardening ----
        # Path traversal src must be flagged as unsafe-src, never read from outside the character dir
        outside_img = tmp / "outside_secret.png"
        Image.fromarray(np.full((8, 8, 4), 255, dtype=np.uint8), "RGBA").save(str(outside_img), format="PNG")
        evil_dir = tmp / "evil"
        (evil_dir / "layers").mkdir(parents=True, exist_ok=True)
        evil_layers = [
            _mk_layer(evil_dir, "face_base", "Face", 10, (8, 8, 16, 16)),
        ]
        evil_layers[0]["src"] = "../outside_secret.png"
        (evil_dir / "rig.json").write_text(json.dumps(_minimal_rig(evil_layers), indent=2), encoding="utf-8")
        man_evil = audit_rig.audit(evil_dir, min_groups=3, allow_white=set())
        by_cid_evil = {c["id"]: c for c in man_evil["cubismAudit"]["checks"]}
        assert by_cid_evil["canvas_alignment"]["passed"] is False
        assert "unsafe-src" in by_cid_evil["canvas_alignment"]["detail"], by_cid_evil["canvas_alignment"]
        # Malformed rig.json / empty layers never raise uncaught exceptions via CLI
        broken_dir = tmp / "broken-rig"
        broken_dir.mkdir()
        (broken_dir / "rig.json").write_text("[]", encoding="utf-8")
        rc_br, out_br, err_br = run_cli(
            LIVE2D_DIR / "audit_rig.py", ["--character-dir", str(broken_dir), "--json"], expect_ok=False
        )
        assert rc_br == 1 and json.loads(out_br)["ok"] is False and "Traceback" not in err_br
        (broken_dir / "rig.json").write_text(json.dumps({"characterId": "x"}), encoding="utf-8")
        rc_br2, out_br2, err_br2 = run_cli(
            LIVE2D_DIR / "audit_rig.py", ["--character-dir", str(broken_dir), "--json"], expect_ok=False
        )
        assert rc_br2 == 1 and json.loads(out_br2)["ok"] is False and "Traceback" not in err_br2

        # Structurally malformed rig fields degrade to empty lists / clean per-check failures
        # rather than AttributeError/TypeError; characterId traversal is rejected outright.
        malformed_variants = [
            {"characterId": "x", "canvas": {"width": 32, "height": 32}, "layers": "not-a-list"},
            {"characterId": "x", "canvas": {"width": 32, "height": 32}, "layers": [{"id": "no_bbox"}]},
            {"characterId": "x", "canvas": {"width": 32, "height": 32}, "layers": [], "parameters": "oops"},
            {"characterId": "x", "canvas": {"width": 32, "height": 32}, "layers": [], "bones": "oops"},
            {"characterId": "x", "canvas": {"width": 32, "height": 32}, "layers": [], "lighting": "oops"},
            {"characterId": "x", "canvas": {"width": 32, "height": 32}, "layers": [], "multiViewHead": 123},
            {
                "characterId": "x",
                "canvas": {"width": 32, "height": 32},
                "layers": [],
                "physics": [{"id": "p", "inputParams": "bad"}],
                "expressions": [{"id": "e", "params": "bad"}],
                "motions": [{"id": "m", "loop": True, "duration": 2.0, "keyframes": "bad"}],
            },
        ]
        for mv_rig in malformed_variants:
            (broken_dir / "rig.json").write_text(json.dumps(mv_rig), encoding="utf-8")
            man_mv = audit_rig.audit(broken_dir, min_groups=3, allow_white=set())
            assert len(man_mv["cubismAudit"]["checks"]) == 11
            assert len(man_mv["capabilityReport"]) >= 7
            assert isinstance(man_mv["cubismAudit"]["score"], int)
        for bad_id_rig in (
            {"characterId": 123, "canvas": {"width": 32, "height": 32}, "layers": []},
            {"characterId": "../evil", "canvas": {"width": 32, "height": 32}, "layers": []},
            {"characterId": "x", "canvas": {"width": "abc", "height": 32}, "layers": []},
        ):
            (broken_dir / "rig.json").write_text(json.dumps(bad_id_rig), encoding="utf-8")
            rc_id, out_id, err_id = run_cli(
                LIVE2D_DIR / "audit_rig.py", ["--character-dir", str(broken_dir), "--json"], expect_ok=False
            )
            assert rc_id == 1 and json.loads(out_id)["ok"] is False and "Traceback" not in err_id
        # Corrupt layer PNG is reported in canvas_alignment instead of raising an uncaught exception
        corrupt_dir = tmp / "corrupt-layer"
        (corrupt_dir / "layers").mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "layers" / "bad.png").write_bytes(b"not a real png")
        (corrupt_dir / "rig.json").write_text(
            json.dumps(
                _minimal_rig(
                    [
                        {
                            "id": "bad_layer",
                            "cubismId": "ArtMeshBad",
                            "name": "bad",
                            "group": "Face",
                            "src": "layers/bad.png",
                            "zIndex": 1,
                            "bbox": {"x": 0, "y": 0, "width": 8, "height": 8},
                            "boneId": "head",
                            "meshGrid": [2, 2],
                            "bindings": [],
                        }
                    ]
                )
            ),
            encoding="utf-8",
        )
        man_corrupt = audit_rig.audit(corrupt_dir, min_groups=3, allow_white=set())
        by_cid_corrupt = {c["id"]: c for c in man_corrupt["cubismAudit"]["checks"]}
        assert by_cid_corrupt["canvas_alignment"]["passed"] is False
        assert "unreadable:bad_layer" in by_cid_corrupt["canvas_alignment"]["detail"]

    # An ownership manifest with zero checks must not silently pass
    with tempfile.TemporaryDirectory(prefix="mgem_test_empty_own_") as td:
        empty_man = Path(td) / "empty.json"
        empty_man.write_text(json.dumps({"checks": []}), encoding="utf-8")
        rc_zero, out_zero, err_zero = run_cli(
            LIVE2D_DIR / "align_check.py", ["--ownership-manifest", str(empty_man)], expect_ok=False
        )
        rep_zero = json.loads(out_zero)
        assert rc_zero == 1 and rep_zero["ownership"]["allPass"] is False
        assert rep_zero["ownership"]["total"] == 0 and "Traceback" not in err_zero

    print("  PASS package 2: overlap heatmap, 4-class ownership masks, capabilityReport & boundary hardening")
    return {"overlapPixels": 768, "ownershipCases": 6, "capabilityModes": ["squash_fallback", "affine_25d_only", "4way_optical_flow"]}


def test_package3_stability_and_guards() -> dict:
    print("[P3] Testing package 3 stability & anti-footgun guards ...")
    import audit_rig  # noqa: E402

    # ================= 1. k2d_imaging: norm_conv_skin_fill =================
    h, w = 96, 96
    skin = np.zeros((h, w, 4), dtype=np.uint8)
    skin[:, :, :3] = (232, 192, 174)
    skin[:, :, 3] = 255
    hole = np.zeros((h, w), dtype=bool)
    hole[24:72, 24:72] = True
    # Dark outer contour ring surrounding the hole (must NOT be dragged into the fill)
    ring = np.zeros((h, w), dtype=bool)
    ring[16:80, 16:80] = True
    ring[24:72, 24:72] = False
    skin[ring, :3] = (24, 20, 20)
    skin[hole, :3] = (0, 0, 0)
    skin[hole, 3] = 0
    filled = k2d_imaging.norm_conv_skin_fill(skin, hole.astype(np.float32), border_erode=9)
    assert filled.shape == (h, w, 4) and filled.dtype == np.uint8
    center = filled[48, 48]
    assert int(center[3]) == 255, f"skin fill center must become opaque, got alpha={center[3]}"
    assert int(center[0]) > 180 and int(center[0]) - int(center[2]) > 15, (
        f"skin fill center must stay warm skin (not dragged dark), got RGB={center[:3].tolist()}"
    )
    assert float(k2d_imaging._rgb_luma(filled[:, :, :3].astype(np.float32))[48, 48]) > 140.0
    # Protected dark contour pixels outside the hole remain untouched
    assert tuple(int(v) for v in filled[18, 18, :3]) == (24, 20, 20)
    # Realistic head oval on transparent background: dark outer outline stays protected AND full interior hole fills cleanly
    oval = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.ellipse(oval, (48, 48), (34, 40), 0, 0, 360, (230, 190, 172, 255), -1)
    cv2.ellipse(oval, (48, 48), (34, 40), 0, 0, 360, (42, 28, 26, 255), 3)
    eye_hole = np.zeros((h, w), dtype=bool)
    eye_hole[38:58, 38:58] = True
    oval[eye_hole, :3] = (30, 20, 20)  # dark eye feature to erase completely
    oval_filled = k2d_imaging.norm_conv_skin_fill(oval, eye_hole, border_erode=6)
    # Even near the edge of the 20x20 eye hole (39, 39), dark lash pixels must be cleanly filled with warm skin!
    assert int(oval_filled[40, 40, 0]) > 195 and int(oval_filled[40, 40, 0]) - int(oval_filled[40, 40, 2]) > 20, (
        f"eye hole edge was not cleanly filled: got RGB={oval_filled[40, 40, :3].tolist()}"
    )
    # Dark head oval silhouette contour remains crisp & untouched
    assert int(oval_filled[48, 14, 0]) < 80, f"outer dark contour was erased: {oval_filled[48, 14, :3].tolist()}"
    try:
        k2d_imaging.norm_conv_skin_fill(np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((4, 4)))
        raise AssertionError("norm_conv_skin_fill must reject non-RGBA input")
    except ValueError:
        pass

    # ================= 2. k2d_imaging: extract_dark_stroke_alpha =================
    sh, sw = 32, 32
    rgb = np.zeros((sh, sw, 3), dtype=np.uint8)
    rgb[:, :16] = (255, 255, 255)  # pure-white sclera rim: must be forced to 0.0
    rgb[:, 16:] = (46, 30, 24)     # dark brown eyelash stroke: near 1.0
    ref = np.full((sh, sw, 3), (230, 190, 170), dtype=np.uint8)
    roi = np.ones((sh, sw), dtype=np.float32)
    stroke = k2d_imaging.extract_dark_stroke_alpha(rgb, ref, roi, dark_only=True)
    assert stroke.shape == (sh, sw) and stroke.dtype == np.float32
    assert float(stroke[:, :16].max()) == 0.0, f"white sclera must output exact 0.0, got {stroke[:, :16].max()}"
    assert float(stroke[:, 16:].min()) >= 0.95, f"dark brown stroke must be near 1.0, got {stroke[:, 16:].min()}"

    # ================= 3. k2d_imaging: clean_trapped_white_slits =================
    sh2, sw2 = 96, 96
    hair = np.zeros((sh2, sw2, 4), dtype=np.uint8)
    hair[:, :, :3] = (64, 42, 58)
    hair[16:88, 16:88, 3] = 255
    # Highlight ABOVE y_min (y=24..34) must be preserved
    hair[24:34, 40:52] = (250, 250, 250, 255)
    # Trapped white slit BELOW y_min (y=60..70) must be cleared
    hair[60:70, 40:47] = (252, 252, 252, 255)
    cleaned = k2d_imaging.clean_trapped_white_slits(hair, y_min=40, lum_thresh=208.0, max_chroma=20)
    assert int(cleaned[29, 46, 3]) == 255, "crown highlight above y_min must be preserved"
    assert int(cleaned[65, 43, 3]) == 0, "trapped white slit below y_min must be cleared"
    assert int(cleaned[40, 60, 3]) == 255, "opaque hair pixels must remain intact"

    # ================= 4. build_morph.py: --tps-only, metrics, diagonals, hair overlay warning =================
    def _synthetic_view(shift_x: int, shift_y: int) -> np.ndarray:
        v = np.zeros((128, 128, 4), dtype=np.uint8)
        cv2.ellipse(
            v, (64 + shift_x, 70 + shift_y), (30, 38), 0, 0, 360, (226, 186, 168, 255), -1, lineType=cv2.LINE_AA
        )
        cv2.circle(v, (56 + shift_x, 62 + shift_y), 5, (40, 30, 60, 255), -1)
        cv2.circle(v, (72 + shift_x, 62 + shift_y), 5, (40, 30, 60, 255), -1)
        return v

    with tempfile.TemporaryDirectory(prefix="mgem_test_pkg3_morph_") as td:
        td_path = Path(td)
        char = td_path / "mchar"
        (char / "generated").mkdir(parents=True)
        (char / "multiview").mkdir(parents=True)
        Image.fromarray(_synthetic_view(0, 0), "RGBA").save(str(char / "generated" / "front.png"))
        Image.fromarray(_synthetic_view(4, -2), "RGBA").save(str(char / "generated" / "left.png"))
        Image.fromarray(_synthetic_view(-2, 4), "RGBA").save(str(char / "generated" / "up.png"))
        lms = {
            "front": [[56, 62], [72, 62], [64, 76], [64, 40], [64, 100]],
            "left": [[60, 60], [76, 60], [68, 74], [68, 38], [68, 98]],
            "up": [[54, 66], [70, 66], [62, 80], [62, 44], [62, 104]],
        }
        lm_file = char / "multiview" / "landmarks.json"
        lm_file.write_text(json.dumps(lms), encoding="utf-8")
        rc_tps, out_tps, err_tps = run_cli(
            LIVE2D_DIR / "build_morph.py",
            [
                "--character-dir", str(char),
                "--bbox", "16,8,96,112",
                "--views", "front=generated/front.png,left=generated/left.png,up=generated/up.png",
                "--landmarks", str(lm_file),
                "--grid", "8x8",
                "--tps-only",
                "--baked", "face_base",
                "--overlay", "hair_front,eye_l_white",
                "--no-verify-sheet",
            ],
        )
        rep = json.loads(out_tps)
        assert rc_tps == 0 and rep["ok"] is True, rep
        assert rep["views"]["left"]["flowMethod"] == "tps", rep["views"]["left"]
        assert rep["views"]["up"]["flowMethod"] == "tps", rep["views"]["up"]
        for vk in ("left", "up"):
            assert "minJacobianDet" in rep["views"][vk] and "maxLaplacianPx" in rep["views"][vk]
            assert isinstance(rep["views"][vk]["minJacobianDet"], float)
            assert rep["views"][vk]["maxLaplacianPx"] >= 0.0
        assert "left+up" in rep["diagonals"], f"expected left+up diagonal, got {list(rep['diagonals'])}"
        assert "minJacobianDet" in rep["diagonals"]["left+up"]
        assert any("hair" in w.lower() and "hair_front" in w for w in rep["warnings"]), rep["warnings"]
        assert "hair_front" in err_tps and "WARNING" in err_tps, err_tps
        hm3 = json.loads((char / "multiview" / "head_morph.json").read_text(encoding="utf-8"))
        assert hm3["overlayLayers"] == ["hair_front", "eye_l_white"] and hm3["bakedLayers"] == ["face_base"]

        # compute_grid_metrics must flag a folded (inverted) grid with minJacobianDet <= 0
        folded = [0.0] * ((3 + 1) * (3 + 1) * 2)
        folded[2] = -60.0  # vertex (row=0, col=1) x displaced past col=0 -> folded quad
        fm = build_morph.compute_grid_metrics(folded, 3, 3, 30.0, 30.0)
        assert fm["minJacobianDet"] <= 0.0, fm

        # --tps-only without landmarks gracefully warns and falls back to DIS
        rc_nolm, out_nolm, err_nolm = run_cli(
            LIVE2D_DIR / "build_morph.py",
            [
                "--character-dir", str(char),
                "--bbox", "auto",
                "--views", "front=generated/front.png,left=generated/left.png",
                "--grid", "6x6",
                "--tps-only",
                "--prefix", "nolm",
                "--no-verify-sheet",
            ],
        )
        rep_nolm = json.loads(out_nolm)
        assert rc_nolm == 0 and rep_nolm["ok"] is True
        assert rep_nolm["views"]["left"]["flowMethod"] in ("dis", "dis_fallback")
        assert any("--tps-only" in w for w in rep_nolm["warnings"]), rep_nolm["warnings"]
        assert "WARNING" in err_nolm

    # ================= 5. audit_rig.py: stabilityDiagnostics (4 rules) + --strict-stability =================
    with tempfile.TemporaryDirectory(prefix="mgem_test_pkg3_audit_") as td:
        td_path = Path(td)

        def _write_layer(cdir: Path, lid: str, color: tuple[int, int, int]) -> dict:
            rgba = np.zeros((24, 24, 4), dtype=np.uint8)
            rgba[:, :, :3] = color
            rgba[:, :, 3] = 255
            Image.fromarray(rgba, "RGBA").save(str(cdir / "layers" / f"{lid}.png"), format="PNG")
            return {"x": 8, "y": 8, "width": 24, "height": 24}

        def _build_fixture(cdir: Path, *, fixed: bool) -> Path:
            (cdir / "layers").mkdir(parents=True, exist_ok=True)
            (cdir / "multiview").mkdir(parents=True, exist_ok=True)
            b_face = _write_layer(cdir, "face_base", (222, 184, 170))
            b_torso = _write_layer(cdir, "torso_body", (84, 124, 196))
            b_hair = _write_layer(cdir, "hair_front", (92, 58, 112))
            b_arm = _write_layer(cdir, "arm_sleeve", (150, 110, 170))
            rot_binding = {
                "param": "ParamAngleZ",
                "property": "rotation",
                "inputRange": [-30, 30],
                "outputRange": [-0.8, 0.8],
                **({"unit": "deg"} if fixed else {}),
            }
            arm_bone = {
                "id": "arm_l",
                "name": "Arm L",
                "parentId": "torso",
                "pivot": {"x": 12, "y": 22},
                "bindings": [],
                **({"inheritPerspective": True} if fixed else {}),
            }
            rig_obj = {
                "version": "1.0",
                "characterId": "pkg3-char",
                "name": "Pkg3 Stability Fixture",
                "canvas": {"width": 64, "height": 64},
                "bones": [
                    {"id": "root", "name": "Root", "parentId": None, "pivot": {"x": 32, "y": 60}, "bindings": []},
                    {
                        "id": "torso",
                        "name": "Torso",
                        "parentId": "root",
                        "pivot": {"x": 32, "y": 44},
                        "bindings": [
                            {
                                "param": "ParamAngleX",
                                "property": "perspectiveX",
                                "inputRange": [-30, 30],
                                "outputRange": [-0.8, 0.8],
                                "unit": "rad",
                            }
                        ],
                    },
                    arm_bone,
                    {
                        "id": "head",
                        "name": "Head",
                        "parentId": "torso",
                        "pivot": {"x": 32, "y": 24},
                        "bindings": [rot_binding],
                    },
                ],
                "layers": [
                    {
                        "id": "face_base", "cubismId": "ArtMeshFaceBase", "name": "Face", "group": "Face",
                        "src": "layers/face_base.png", "zIndex": 10, "depth": 0.2, "bbox": b_face,
                        "pivot": {"x": 20, "y": 20}, "boneId": "head", "meshGrid": [2, 2], "defaultVisible": True,
                        "bindings": [],
                    },
                    {
                        "id": "torso_body", "cubismId": "ArtMeshTorsoBody", "name": "Torso", "group": "Body",
                        "src": "layers/torso_body.png", "zIndex": 5, "depth": 0.0, "bbox": b_torso,
                        "pivot": {"x": 20, "y": 20}, "boneId": "torso", "meshGrid": [2, 2], "defaultVisible": True,
                        "bindings": [],
                    },
                    {
                        "id": "hair_front", "cubismId": "ArtMeshHairFront", "name": "Hair Front", "group": "Hair_Front",
                        "src": "layers/hair_front.png", "zIndex": 20, "depth": 0.4, "bbox": b_hair,
                        "pivot": {"x": 20, "y": 20}, "boneId": "head", "meshGrid": [2, 2], "defaultVisible": True,
                        "bindings": [],
                    },
                    {
                        "id": "arm_sleeve", "cubismId": "ArtMeshArmSleeve", "name": "Arm Sleeve", "group": "Body",
                        "src": "layers/arm_sleeve.png", "zIndex": 6,
                        "depth": 0.0 if fixed else 0.5, "bbox": b_arm,
                        "pivot": {"x": 20, "y": 20}, "boneId": "arm_l", "meshGrid": [2, 2], "defaultVisible": True,
                        "bindings": [],
                    },
                ],
                "parameters": [
                    {"id": "ParamAngleX", "name": "Head X", "group": "Head", "min": -30, "max": 30, "default": 0},
                    {"id": "ParamAngleZ", "name": "Head Z", "group": "Head", "min": -30, "max": 30, "default": 0},
                    {"id": "ParamBodyAngleX", "name": "Body X", "group": "Body", "min": -10, "max": 10, "default": 0},
                    {"id": "ParamEyeLOpen", "name": "Eye L", "group": "Eyes", "min": 0, "max": 1, "default": 1, "step": 0.01},
                ],
                "parameterGroups": ["Head", "Body", "Eyes"],
                "physics": [],
                "expressions": [{"id": "neutral", "name": "Neutral", "params": {"ParamEyeLOpen": 1}}],
                "motions": [
                    {
                        "id": "idle_loop", "name": "Idle", "duration": 2.0, "loop": True, "category": "idle",
                        "keyframes": [
                            {"time": 0.0, "params": {"ParamAngleZ": 0}},
                            {"time": 2.0, "params": {"ParamAngleZ": 0}},
                        ],
                    }
                ],
                "quickActionIds": ["idle_loop", "neutral"],
                "multiViewHead": "multiview/head_morph.json",
            }
            (cdir / "rig.json").write_text(json.dumps(rig_obj, indent=2), encoding="utf-8")
            view_img = np.zeros((64, 64, 4), dtype=np.uint8)
            view_img[8:56, 8:56] = (210, 170, 155, 255)
            Image.fromarray(view_img, "RGBA").save(str(cdir / "multiview" / "front.png"), format="PNG")
            Image.fromarray(view_img, "RGBA").save(str(cdir / "multiview" / "left.png"), format="PNG")
            Image.fromarray(view_img, "RGBA").save(str(cdir / "multiview" / "up.png"), format="PNG")
            # 2x2 grid impossible -> use 1x1 (4 vertices, 8 numbers)
            zero_flow = [0.0] * 8
            inverted_flow = [0.0, 0.0, -60.0, 0.0, 0.0, 0.0, 0.0, 0.0] if not fixed else [0.0] * 8
            hm_obj = {
                "boneId": "head",
                "meshGrid": [1, 1],
                "bbox": {"x": 8, "y": 8, "width": 32, "height": 32},
                "frontSrc": "multiview/front.png",
                "views": {
                    "left": {"src": "multiview/left.png", "fwdFlow": inverted_flow, "revFlow": zero_flow},
                    "up": {"src": "multiview/up.png", "fwdFlow": zero_flow, "revFlow": zero_flow},
                },
                "bakedLayers": [],
                "overlayLayers": [] if fixed else ["hair_front"],
            }
            hm_path = cdir / "multiview" / "head_morph.json"
            hm_path.write_text(json.dumps(hm_obj), encoding="utf-8")
            pack_cubism_psd.pack(cdir, composite=False)
            return cdir

        bad_dir = _build_fixture(td_path / "bad", fixed=False)
        rc_bad, out_bad, err_bad = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(bad_dir), "--strict", "--strict-stability", "--no-write", "--json"],
            expect_ok=False,
        )
        assert rc_bad == 1, f"bad rig must fail --strict-stability, rc={rc_bad}"
        assert "Traceback" not in err_bad, err_bad
        man_bad = json.loads(out_bad)
        assert man_bad["cubismAudit"]["score"] == 100, man_bad["cubismAudit"]
        sd_bad = man_bad["stabilityDiagnostics"]
        assert sd_bad["rotationUnitAmbiguity"]["count"] == 1, sd_bad["rotationUnitAmbiguity"]
        assert sd_bad["rotationUnitAmbiguity"]["hits"][0]["ownerId"] == "head"
        assert sd_bad["headMorphOverlayHair"]["hairLayers"] == ["hair_front"], sd_bad["headMorphOverlayHair"]
        assert sd_bad["headMorphJacobian"]["invertedViews"] == ["left"], sd_bad["headMorphJacobian"]
        assert sd_bad["headMorphJacobian"]["perView"]["left"] <= 0.0
        assert "left+up" in sd_bad["headMorphJacobian"]["diagonals"]
        assert sd_bad["childPerspectiveSync"]["count"] >= 1, sd_bad["childPerspectiveSync"]
        assert any(i["childBone"] == "arm_l" for i in sd_bad["childPerspectiveSync"]["issues"])
        assert sd_bad["hasBlockingIssue"] is True
        assert sd_bad["warningCount"] >= 4, sd_bad["warningCount"]
        rules_hit = {w["rule"] for w in sd_bad["warnings"]}
        assert rules_hit == {
            "rotationUnitAmbiguity", "headMorphOverlayHair", "headMorphJacobian", "childPerspectiveSync"
        }, rules_hit
        # Without --strict-stability the 100/100 score alone exits 0
        rc_loose, _, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(bad_dir), "--strict", "--no-write", "--json"],
        )
        assert rc_loose == 0, "legacy --strict score contract must stay 100/100 compatible"

        good_dir = _build_fixture(td_path / "good", fixed=True)
        rc_good, out_good, err_good = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(good_dir), "--strict", "--strict-stability", "--no-write", "--json"],
            expect_ok=False,
        )
        assert rc_good == 0, f"fixed rig must pass --strict-stability, stderr={err_good}\nout={out_good[-600:]}"
        assert err_good.strip() == "", err_good
        man_good = json.loads(out_good)
        assert man_good["cubismAudit"]["score"] == 100 and len(man_good["cubismAudit"]["checks"]) == 11
        sd_good = man_good["stabilityDiagnostics"]
        assert sd_good["warningCount"] == 0, sd_good["warnings"]
        assert sd_good["hasBlockingIssue"] is False, sd_good
        assert sd_good["rotationUnitAmbiguity"]["ok"] is True
        assert sd_good["headMorphOverlayHair"]["ok"] is True and sd_good["headMorphOverlayHair"]["checked"] is True
        assert sd_good["headMorphJacobian"]["ok"] is True and sd_good["headMorphJacobian"]["checked"] is True
        assert sd_good["headMorphJacobian"]["diagonals"].get("left+up", 0) > 0
        assert sd_good["childPerspectiveSync"]["ok"] is True

    print("  PASS package 3: skin fill / dark stroke / white slits / --tps-only metrics / stabilityDiagnostics 4 rules")
    return {
        "imagingTools": ["norm_conv_skin_fill", "extract_dark_stroke_alpha", "clean_trapped_white_slits"],
        "stabilityRules": [
            "rotationUnitAmbiguity", "headMorphOverlayHair", "headMorphJacobian", "childPerspectiveSync",
            "breatheExpandOvershoot", "closedEyeLeak",
        ],
        "strictStability": True,
    }


def input_clean_manifest(own_dir: Path) -> Path:
    """Re-write the clean positive ownership manifest inside `own_dir` and return its path."""
    manifest = {
        "checks": [
            {
                "name": "clean_positive",
                "owner": "owner.png",
                "other": "other.png",
                "mask": "mask.png",
                "minAlpha": 240,
                "traceAlpha": 12,
                "limits": {"missing": 0, "stray": 0, "duplicate": 0},
            }
        ]
    }
    p = own_dir / "clean_manifest.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    return p


def test_export_boundaries() -> dict:
    from unittest.mock import patch
    import export_psd2live as exp
    import pack_cubism_psd as pack
    import align_check
    import audit_rig

    binding = {"param": "p", "property": "opacity", "inputRange": [0, 1], "outputRange": [0, 0.8]}
    layer = {"defaultOpacity": 0, "bindings": [binding]}
    opacity = pack._resolve_psd2live_layer_opacity
    for name in ("mouth open", "mouth close", "eye close_r", "eye close_l", "tongue", "tooth-t", "tooth-b"):
        assert opacity({"defaultOpacity": 0}, name) == 255
        assert opacity(layer, name) == 204
        assert opacity(dict(layer, defaultOpacity=0.01), name) == 204
        assert opacity(dict(layer, defaultOpacity=0.5), name) == 128
    for name in ("blush", "facedetail", "sweat", "eye close_r glow", "red_eye", "mouth open 2"):
        assert opacity(dict(layer, id="mouth_a"), name) == 0
        assert opacity(dict(layer, defaultOpacity=0.01), name) == 3
    assert opacity(layer, "Tongue") == 204
    assert opacity(layer, pack.map_psd2live_layer_name({"id": "mouth_closed"}, set())) == 0
    assert opacity(layer, pack.map_psd2live_layer_name({"id": "mouth_closed"}, set(), has_open_mouth=True)) == 204
    aux = {"id": "mouth_o", "bindings": [binding]}
    assert not pack._is_rest_invisible_aux_diff(aux, {})
    assert not pack._is_rest_invisible_aux_diff(dict(aux, defaultOpacity=0, defaultVisible=False,
                                                      psd2liveName="sweat"), {})
    assert not pack._is_rest_invisible_aux_diff(aux, {"p": None})
    assert not pack._is_rest_invisible_aux_diff(dict(aux, psd2liveName="mouth open"), {"p": 0})
    assert pack._is_rest_invisible_aux_diff(dict(aux, bindings=[dict(binding, inputRange=[1, 0])]), {"p": 1})

    for ext in (".bat", ".cmd", ".exe", ".jar"):
        for name in ("--target", "@args", "x/y", ".", "..", "x&y", "x!a!", "%TEMP%", "a b", "a\n", 'a"b', "a^b"):
            try:
                exp.build_psd2live_command(Path("cli" + ext), Path("a.psd"), Path("out"), model_name=name)
            except ValueError:
                continue
            raise AssertionError(f"unsafe model name accepted: {name!r}")
        argv = exp.build_psd2live_command(Path("cli" + ext), Path("测试 a.psd"), Path("out"), model_name="小千_1")
        assert argv[-2:] == ["--name", "小千_1"]
    assert exp._safe_stem("$(invalid)&x") == "invalid_x"
    assert exp._legacy_cli_required(subprocess.CompletedProcess([], 2, "", "CLI syntax error"))
    assert exp._legacy_cli_required(subprocess.CompletedProcess([], 0, "Usage: old-cli", ""))
    assert exp._legacy_cli_required(subprocess.CompletedProcess([], 1, "", "UNRECOGNIZED flag"))
    assert not exp._legacy_cli_required(subprocess.CompletedProcess([], 1, "", "Missing bundled runtime.jar"))
    assert "--include-cmo3" in exp._build_readme_text("demo.psd", "abc")
    for ext in (".bat", ".cmd"):
        binary, psd, dest = Path("cli" + ext), Path("test a.psd"), Path("out")
        with patch.object(exp.os, "name", "nt"), patch.object(
                exp, "_assert_safe_cmd_batch_arg", wraps=exp._assert_safe_cmd_batch_arg) as validate:
            argv = exp.build_psd2live_command(binary, psd, dest, target="cmo3", model_name="小千_1")
            validate.assert_any_call("小千_1", "model_name")
            assert argv[-8:] == ["export", str(psd), "--target", "cmo3", "--output", str(dest), "--name", "小千_1"]

    assert not exp._legacy_cli_required(subprocess.CompletedProcess([], 1, "", "Failed to load PSD"))
    assert exp._legacy_cli_required(subprocess.CompletedProcess([], 1, "", "Unrecognized option --target"))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        path = root / "demo.vtube.json"
        settings = [
            {"OutputLive2D": "ParamAngleX", "OutputRangeLower": 80, "OutputRangeUpper": 60},
            {"OutputLive2D": "ParamAngleY", "OutputRangeLower": 45, "OutputRangeUpper": -45},
            {"OutputLive2D": "ParamEyeLOpen", "OutputRangeLower": False, "ClampInput": "false"},
            {"OutputLive2D": "ParamEyeROpen", "OutputRangeLower": "bad", "OutputRangeUpper": "0.6"},
            {"OutputLive2D": "ParamMouthOpenY", "OutputRangeLower": -1, "OutputRangeUpper": float("nan")},
            {"OutputLive2D": "Custom", "ClampInput": False},
        ]
        path.write_text(json.dumps({"ParameterSettings": settings}), encoding="utf-8-sig")
        (root / "other.vtube.json").write_text("[]", encoding="utf-8")
        assert exp._harden_vtube_json_clamps(root) == [path.name]
        got = json.loads(path.read_text(encoding="utf-8"))["ParameterSettings"]
        assert [(p["OutputRangeLower"], p["OutputRangeUpper"]) for p in got[:-1]] == [
            (30, 30), (20, -20), (0, 1), (0, 0.6), (0, 1)]
        assert all(p["ClampInput"] is True and p["ClampOutput"] is True for p in got[:-1])
        assert got[-1] == settings[-1] and not exp._harden_vtube_json_clamps(root)

        all_params = dict(exp._VTS_OUTPUT_SAFETY_LIMITS, ParamEyeBallLeftX=(-0.85, 0.85))
        path.write_text(json.dumps({"ParameterSettings": [
            {"OutputLive2D": key, "OutputRangeLower": 100, "OutputRangeUpper": -100, "ClampOutput": "true"}
            for key in all_params
        ]}), encoding="utf-8")
        assert exp._harden_vtube_json_clamps(root) == [path.name]
        for param in json.loads(path.read_text(encoding="utf-8"))["ParameterSettings"]:
            lo, hi = all_params[param["OutputLive2D"]]
            assert (param["OutputRangeLower"], param["OutputRangeUpper"]) == (hi, lo)
            assert param["ClampInput"] is True and param["ClampOutput"] is True

        tex = root / "layer.png"
        Image.new("RGBA", (2, 2), (20, 40, 60, 255)).save(tex)
        rig_path = root / "rig.json"
        rig = {"characterId": "小千", "canvas": {"width": 8, "height": 8},
               "parameters": [{"id": "p"}], "layers": [
                   dict(layer, id=lid, src=tex.name, zIndex=i, bbox={"x": 0, "y": 0, "width": 2, "height": 2})
                   for i, lid in enumerate(("mouth_cavity", "mouth_tongue", "blush", "eye_l_closed", "eye_r_closed"))]}
        rig_path.write_text(json.dumps(rig), encoding="utf-8")
        result = pack.pack(root, preset="psd2live", composite=False)
        reopened = pack.PSDImage.open(root / result["path"])
        assert {l.name: l.opacity for l in reopened} == {
            "mouth open": 204, "tongue": 204, "facedetail": 0, "eye close_l": 204, "eye close_r": 204}

        def fake_cli(argv, **kwargs):
            if "export" in argv:
                return subprocess.CompletedProcess(argv, 1, "", "Unknown command: export")
            dest = Path(argv[argv.index("--output") + 1])
            (dest / "mock.moc3").write_bytes(b"mock")
            (dest / "mock.model3.json").write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with patch.object(exp, "find_psd2live_binary", return_value=Path("mock.exe")), \
                patch.object(exp.subprocess, "run", side_effect=fake_cli) as run:
            first = exp.export_psd2live(root, root / "out")
            assert first["compiledMoc3"] and not first["hasEditableCmo3"] and run.call_count == 2
            assert run.call_args.args[0][1:] == ["--input", first["psdPath"], "--output", first["vtsDir"]]
            run.side_effect = None
            run.return_value = subprocess.CompletedProcess([], 0, "", "")
            second = exp.export_psd2live(root, root / "out")
            assert not second["compiledMoc3"] and second["psdOnly"] and run.call_count == 3
            assert first["vtsDir"] != second["vtsDir"]
            assert (Path(first["vtsDir"]) / "mock.moc3").read_bytes() == b"mock"

            def incomplete(argv, **kwargs):
                (Path(argv[argv.index("--output") + 1]) / "mock.moc3").write_bytes(b"x")
                return subprocess.CompletedProcess(argv, 0, "", "")

            run.side_effect = incomplete
            assert not exp.export_psd2live(root, root / "incomplete")["compiledMoc3"]

        def modern(argv, **kwargs):
            target = argv[argv.index("--target") + 1]
            dest = Path(argv[argv.index("--output") + 1])
            if target == "vtube-studio":
                (dest / "mock.moc3").write_bytes(b"ok")
                (dest / "mock.model3.json").write_text("{}", encoding="utf-8")
                if dest.parent.name == "light":
                    (dest / "extra.CMO3").write_bytes(b"unexpected")
            elif target == "cmo3":
                (dest / "edit.cmo3").write_bytes(b"editable")
                if dest.parent.name == "optional-error":
                    return subprocess.CompletedProcess(argv, 1, "", "unsupported target")
            return subprocess.CompletedProcess(argv, 0, "Usage: informational", "")

        with patch.object(exp, "find_psd2live_binary", return_value=Path("mock.exe")), \
                patch.object(exp.subprocess, "run", side_effect=modern) as run:
            light = exp.export_psd2live(root, root / "light")
            assert light["compiledMoc3"] and not light["hasEditableCmo3"] and run.call_count == 1
            assert not (Path(light["vtsDir"]) / "extra.CMO3").exists()
            assert "extra.CMO3" not in light["generatedFiles"]["all"]
            both = exp.export_psd2live(root, root / "both", include_cmo3=True)
            assert both["compiledMoc3"] and both["hasEditableCmo3"] and run.call_count == 3
            assert both["generatedFiles"]["cmo3"] == ["edit.cmo3"]
            assert run.call_args.args[0][1:] == [
                "export", both["psdPath"], "--target", "cmo3", "--output", both["vtsDir"], "--name", "小千"]
            failed = exp.export_psd2live(root, root / "optional-error", include_cmo3=True)
            assert failed["compiledMoc3"] and not failed["hasEditableCmo3"] and failed["warnings"]
            run.side_effect = fake_cli
            fallback = exp.export_psd2live(root, root / "oldcli", include_cmo3=True)
            assert fallback["compiledMoc3"] and not fallback["hasEditableCmo3"] and run.call_count == 7
            assert any("--target cmo3" in msg for msg in fallback["warnings"])
            run.side_effect = modern
            cli_out = root / "cli"
            with patch.object(exp.sys, "argv", ["export_psd2live.py", "--character-dir", str(root),
                                                 "--out-dir", str(cli_out), "--include-cmo3"]), \
                    patch("builtins.print"):
                assert exp.main() == 0
            assert json.loads((cli_out / "vts_export_report.json").read_text(encoding="utf-8"))["hasEditableCmo3"]

            def incomplete_fallback(argv, **kwargs):
                dest = Path(argv[argv.index("--output") + 1])
                if "export" in argv:
                    (dest / "partial.model3.json").write_text("{}", encoding="utf-8")
                    return subprocess.CompletedProcess(argv, 2, "", "syntax error")
                (dest / "partial.moc3").write_bytes(b"x")
                return subprocess.CompletedProcess(argv, 0, "", "")

            run.side_effect = incomplete_fallback
            assert not exp.export_psd2live(root, root / "partial")["compiledMoc3"]

        with patch.object(Path, "is_symlink", return_value=True):
            try:
                audit_rig.audit(root, 1, set())
                raise AssertionError("Linked manifest should fail the audit")
            except ValueError as exc:
                assert "manifest.json" in str(exc)
        with patch.object(align_check, "_safe_child", side_effect=ValueError("unsafe linked path")):
            assert not align_check.check_layer_overlaps(root)["ok"]

        for change in ({"characterId": "../escape"}, {"canvas": {"width": 2**30, "height": 8}}):
            rig_path.write_text(json.dumps(dict(rig, **change)), encoding="utf-8")
            try:
                pack.pack(root, preset="psd2live")
                raise AssertionError("Invalid pack output path or canvas was accepted")
            except ValueError:
                pass
        assert not align_check.check_layer_overlaps(root)["ok"]
        rig["layers"][0]["bbox"]["width"] = 2**30
        rig_path.write_text(json.dumps(rig), encoding="utf-8")
        assert not align_check.check_layer_overlaps(root)["ok"]

        manifest = root / "ownership.json"
        manifest.write_text(json.dumps({"checks": [{"owner": tex.name, "mask": "mask.png"}]}), encoding="utf-8")
        for value in (0, 255):
            Image.new("L", (2, 2), value).save(root / "mask.png")
            assert not align_check.verify_layer_ownership(manifest)["allPass"]
        pal = Image.new("P", (2, 2), 1)
        pal.putpalette([0, 0, 0, 255, 0, 0])
        pal.save(root / "mask.png")
        assert align_check.verify_layer_ownership(manifest)["allPass"]
        for flow in ([1], [[1, 2]] * 8, [float("nan")] * 8):
            hm = {"meshGrid": [1, 1], "bbox": {"width": 2, "height": 2}, "views": {"left": {"fwdFlow": flow}}}
            (root / "hm.json").write_text(json.dumps(hm), encoding="utf-8")
            diag = audit_rig.build_stability_diagnostics(root, {"multiViewHead": "hm.json"})
            assert diag["hasBlockingIssue"] and not diag["headMorphJacobian"]["ok"]
    return {"mockCli": True, "psdReadback": True, "invalidMetadata": True}


def test_s_tier_fidelity_tools() -> dict:
    """Unit & integration tests for S-tier clean-room fidelity tools:
      1. k2d_imaging.restore_visible_from_orig (EDT lock to orig + boundary bias + silhouette preservation)
      2. k2d_imaging.extend_underlap_edt (isotropic EDT seam extension confined inside occluder)
      3. slice_layers.py Pass-2 cross-order `restoreFromOrig` + `underlap` in cut_plan.json
      4. audit_rig.py `fidelityDiagnostics` & `--strict-fidelity` (imprint, blur, dark inflation, closed-loop fix)
    """
    print("[9/9] Testing S-tier pixel restore, EDT underlap & imprint/brushwork fidelity audits ...")
    import audit_rig  # noqa: E402
    import k2d_imaging  # noqa: E402

    # ---- 1. Direct restore_visible_from_orig test ----
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Textured warm skin master (fine painterly strokes + gentle shading)
    tex = 12.0 * np.sin(xx * 0.45) * np.cos(yy * 0.35) + 6.0 * np.sin((xx + yy) * 0.6)
    orig = np.full((h, w, 3), 255.0, dtype=np.float32)
    face_mask = ((xx - 128.0) / 76.0) ** 2 + ((yy - 134.0) / 88.0) ** 2 <= 1.0
    orig[face_mask, 0] = np.clip(226.0 + tex[face_mask], 0, 255)
    orig[face_mask, 1] = np.clip(192.0 + tex[face_mask] * 0.8, 0, 255)
    orig[face_mask, 2] = np.clip(174.0 + tex[face_mask] * 0.7, 0, 255)
    # Paint dark bangs on upper forehead of orig (occluded in real character)
    bangs_mask = face_mask & (yy < 110.0) & (np.abs(xx - 128.0) < 58.0)
    orig[bangs_mask] = np.array([58.0, 52.0, 74.0], dtype=np.float32)
    orig_u8 = np.clip(np.round(orig), 0, 255).astype(np.uint8)

    # Simulated AI-decomposed face layer: clean inpainted skin under bangs, BUT blurred + darkened smudge on exposed cheek
    ai_face = np.zeros((h, w, 4), dtype=np.uint8)
    ai_face[face_mask, 0] = 214  # -12 tone offset + flat (blurred brushwork)
    ai_face[face_mask, 1] = 180
    ai_face[face_mask, 2] = 162
    ai_face[face_mask, 3] = 255
    # Add muddy dark smudge on exposed lower cheek (y in [145, 195], x in [95, 165])
    smudge = face_mask & (yy >= 145) & (yy <= 195) & (xx >= 95) & (xx <= 165)
    ai_face[smudge, :3] = np.array([28, 24, 22], dtype=np.uint8)

    restored = k2d_imaging.restore_visible_from_orig(
        ai_face, orig_u8, bangs_mask, pad_px=2.0, feather_px=5.0, edge_margin_px=1.0, align_sigma=10.0
    )
    # Exposed cheek interior must lock back 100% to orig (smudge gone, texture restored)
    cheek_mae = float(np.abs(restored[smudge, :3].astype(np.float32) - orig_u8[smudge].astype(np.float32)).mean())
    assert cheek_mae < 0.1, f"Expected exposed cheek locked back to orig, got MAE={cheek_mae}"
    # Occluded forehead under bangs must keep clean skin (NOT copy dark bangs from orig)
    deep_occ = bangs_mask & (yy < 96) & (np.abs(xx - 128) < 40)
    occ_mean_r = float(restored[deep_occ, 0].mean())
    assert occ_mean_r > 205.0, f"Occluded forehead leaked bangs or darkened unexpectedly: R={occ_mean_r}"
    # Alpha must be preserved verbatim
    assert np.array_equal(restored[:, :, 3], ai_face[:, :, 3]), "restore_visible_from_orig mutated layer alpha"

    # ---- 2. Direct extend_underlap_edt test ----
    neck = np.zeros((h, w, 4), dtype=np.uint8)
    neck[180:235, 108:148, :3] = np.array([224, 188, 170], dtype=np.uint8)
    neck[180:235, 108:148, 3] = 255
    jaw_occ = np.zeros((h, w), dtype=np.float32)
    jaw_occ[130:190, 96:160] = 1.0
    neck_ext = k2d_imaging.extend_underlap_edt(neck, jaw_occ, max_px=24.0, feather_px=4.0)
    # Extended 16px upward inside jaw_occ -> fully opaque with exact neck skin tone
    assert int(neck_ext[164, 128, 3]) >= 250, f"Expected underlap solid 16px inside occ, got {neck_ext[164, 128, 3]}"
    assert tuple(int(v) for v in neck_ext[164, 128, :3]) == (224, 188, 170)
    # Beyond reach (y=148 -> 32px away > 24px) must remain transparent
    assert int(neck_ext[148, 128, 3]) == 0, f"Underlap leaked past max_px: {neck_ext[148, 128, 3]}"
    # Outside jaw_occ horizontally (x=80) must never gain opacity
    assert int(neck_ext[170, 80, 3]) == 0, "Underlap leaked outside occluder mask"

    # ---- 3. End-to-end slice_layers (cross-order restoreFromOrig + underlap) & audit_rig fidelityDiagnostics ----
    with tempfile.TemporaryDirectory(prefix="mgem_s_tier_") as td:
        cdir = Path(td) / "fidelity-char"
        gdir = cdir / "generated"
        gdir.mkdir(parents=True, exist_ok=True)

        # Build front bangs RGBA & back hair (first imprinted, later clean)
        bangs_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        strand_pat = 34.0 * np.sin(xx * 0.55) + 18.0 * np.cos(yy * 0.25)
        bangs_box = (yy >= 45) & (yy < 120) & (xx >= 66) & (xx < 190)
        bangs_rgba[bangs_box, 0] = np.clip(64 + strand_pat[bangs_box], 10, 240).astype(np.uint8)
        bangs_rgba[bangs_box, 1] = np.clip(58 + strand_pat[bangs_box], 10, 240).astype(np.uint8)
        bangs_rgba[bangs_box, 2] = np.clip(86 + strand_pat[bangs_box], 10, 240).astype(np.uint8)
        bangs_rgba[bangs_box, 3] = 255

        # Composite base_neutral = back hair -> neck -> face_orig -> bangs
        back_clean = np.zeros((h, w, 4), dtype=np.uint8)
        bh_box = (yy >= 35) & (yy < 220) & (xx >= 52) & (xx < 204)
        back_clean[bh_box, :3] = np.array([62, 56, 82], dtype=np.uint8)
        back_clean[bh_box, 3] = 255

        # Bad back hair: imprints bangs strand pattern directly onto back hair!
        back_imprinted = back_clean.copy()
        back_imprinted[bangs_box, :3] = bangs_rgba[bangs_box, :3]

        base_comp = np.full((h, w, 3), 255.0, dtype=np.float32)
        for lay_rgba in (back_clean, neck, np.dstack([orig_u8, face_mask.astype(np.uint8) * 255]), bangs_rgba):
            a = lay_rgba[:, :, 3:4].astype(np.float32) / 255.0
            base_comp = lay_rgba[:, :, :3].astype(np.float32) * a + base_comp * (1.0 - a)
        base_comp_u8 = np.clip(np.round(base_comp), 0, 255).astype(np.uint8)

        Image.fromarray(base_comp_u8, "RGB").save(str(gdir / "base_neutral.png"), format="PNG")
        Image.fromarray(ai_face, "RGBA").save(str(gdir / "ai_face.png"), format="PNG")
        Image.fromarray(neck, "RGBA").save(str(gdir / "neck.png"), format="PNG")
        Image.fromarray(bangs_rgba, "RGBA").save(str(gdir / "bangs.png"), format="PNG")
        Image.fromarray(back_imprinted, "RGBA").save(str(gdir / "back_bad.png"), format="PNG")
        Image.fromarray(back_clean, "RGBA").save(str(gdir / "back_clean.png"), format="PNG")

        # 3a. Slice WITHOUT restoreFromOrig + imprinted back hair -> audit_rig --strict-fidelity MUST catch both!
        bad_plan = {
            "sources": {
                "base": "generated/base_neutral.png",
                "face_ai": "generated/ai_face.png",
                "neck": "generated/neck.png",
                "bangs": "generated/bangs.png",
                "back_bad": "generated/back_bad.png",
            },
            "layers": [
                {"id": "hair_back", "source": "back_bad"},
                {"id": "neck", "source": "neck"},
                {"id": "face_base", "source": "face_ai"},
                {"id": "hair_front", "source": "bangs"},
            ],
        }
        (cdir / "cut_plan_bad.json").write_text(json.dumps(bad_plan, indent=2), encoding="utf-8")

        dummy_bbox = {"x": 0, "y": 0, "width": 10, "height": 10}
        rig_doc = {
            "version": "1.0",
            "characterId": "fidelity-char",
            "name": "Fidelity Test",
            "canvas": {"width": w, "height": h},
            "bones": [{"id": "root", "name": "Root", "parentId": None, "pivot": {"x": 128, "y": 240}, "bindings": []}],
            "layers": [
                {"id": "hair_back", "cubismId": "ArtMeshHairBack", "name": "Hair Back", "group": "Hair",
                 "src": "layers/hair_back.png", "zIndex": 10, "depth": -0.4, "bbox": dummy_bbox,
                 "pivot": {"x": 128, "y": 120}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
                {"id": "neck", "cubismId": "ArtMeshNeck", "name": "Neck", "group": "Body",
                 "src": "layers/neck.png", "zIndex": 20, "depth": 0.0, "bbox": dummy_bbox,
                 "pivot": {"x": 128, "y": 200}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
                {"id": "face_base", "cubismId": "ArtMeshFace", "name": "Face", "group": "Face",
                 "src": "layers/face_base.png", "zIndex": 30, "depth": 0.3, "bbox": dummy_bbox,
                 "pivot": {"x": 128, "y": 134}, "boneId": "root", "meshGrid": [6, 6], "defaultVisible": True, "bindings": []},
                {"id": "hair_front", "cubismId": "ArtMeshHairFront", "name": "Hair Front", "group": "Hair",
                 "src": "layers/hair_front.png", "zIndex": 40, "depth": 0.7, "bbox": dummy_bbox,
                 "pivot": {"x": 128, "y": 80}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
            ],
            "parameters": [{"id": "ParamBreath", "name": "Breath", "group": "Body", "min": 0, "max": 1, "default": 0}],
            "physics": [],
            "expressions": [{"id": "neutral", "name": "Neutral", "params": {"ParamBreath": 0}}],
            "motions": [{
                "id": "idle", "name": "Idle", "category": "idle", "loop": True, "duration": 2.0,
                "keyframes": [
                    {"time": 0.0, "params": {"ParamBreath": 0}},
                    {"time": 1.0, "params": {"ParamBreath": 1}},
                    {"time": 2.0, "params": {"ParamBreath": 0}},
                ],
            }],
        }
        (cdir / "rig.json").write_text(json.dumps(rig_doc, indent=2), encoding="utf-8")

        run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(cdir), "--plan", str(cdir / "cut_plan_bad.json"), "--update-rig"],
        )
        bad_rc, bad_aud_out, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(cdir), "--strict-fidelity", "--json"],
            expect_ok=False,
        )
        assert bad_rc == 1, f"Expected --strict-fidelity exit 1 on imprinted+blurred rig, got {bad_rc}"
        bad_manifest = json.loads(bad_aud_out)
        fd_bad = bad_manifest["fidelityDiagnostics"]
        assert fd_bad["imprintCorrelation"]["ok"] is False, f"Expected imprint failure: {fd_bad['imprintCorrelation']}"
        assert fd_bad["imprintCorrelation"]["maxImprintCorr"] > 0.72
        assert fd_bad["visibleTextureFidelity"]["ok"] is False, f"Expected texture/dark failure: {fd_bad['visibleTextureFidelity']}"
        assert "face_base" in fd_bad["visibleTextureFidelity"]["flaggedLayers"]

        # 3b. Fix with clean isolated back hair + Pass-2 cross-order restoreFromOrig + underlap -> MUST PASS!
        good_plan = {
            "sources": {
                "base": "generated/base_neutral.png",
                "face_ai": "generated/ai_face.png",
                "neck": "generated/neck.png",
                "bangs": "generated/bangs.png",
                "back_clean": "generated/back_clean.png",
            },
            "layers": [
                {"id": "hair_back", "source": "back_clean"},
                {
                    "id": "neck",
                    "source": "neck",
                    "restoreFromOrig": {"source": "base", "occluders": ["layer:face_base"]},
                    "underlap": {"into": ["layer:face_base"], "px": 20, "feather": 4},
                },
                {
                    "id": "face_base",
                    "source": "face_ai",
                    "restoreFromOrig": {"source": "base", "occluders": ["layer:hair_front"], "pad": 2, "feather": 5},
                },
                {"id": "hair_front", "source": "bangs"},
            ],
        }
        (cdir / "cut_plan_good.json").write_text(json.dumps(good_plan, indent=2), encoding="utf-8")
        _, sl_good_out, _ = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(cdir), "--plan", str(cdir / "cut_plan_good.json"), "--update-rig"],
        )
        sl_good = json.loads(sl_good_out)
        assert sl_good["ok"] is True
        by_sl = {r["id"]: r for r in sl_good["layers"]}
        assert by_sl["face_base"].get("restoredFrom") == "base"
        assert by_sl["neck"].get("underlapPx") == 20.0
        # Neck bbox top moved upward into face_base (was y=180 - 4 pad = 176, now <= 160)
        assert by_sl["neck"]["bbox"]["y"] <= 160, f"Expected neck underlap extended upward, bbox={by_sl['neck']['bbox']}"

        good_rc, good_aud_out, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(cdir), "--strict-fidelity", "--json"],
        )
        assert good_rc == 0, f"Expected --strict-fidelity exit 0 after restore+clean back hair, got {good_rc}"
        good_manifest = json.loads(good_aud_out)
        fd_good = good_manifest["fidelityDiagnostics"]
        assert fd_good["warningCount"] == 0, f"Expected 0 fidelity warnings, got {fd_good['warnings']}"
        assert fd_good["imprintCorrelation"]["ok"] is True
        assert fd_good["visibleTextureFidelity"]["ok"] is True

        print(
            f"  PASS S-tier fidelity tools: restore(cheekMAE={cheek_mae:.3f}, occR={occ_mean_r:.1f}), "
            f"underlap(y={by_sl['neck']['bbox']['y']}), "
            f"audit(badCorr={fd_bad['imprintCorrelation']['maxImprintCorr']:.3f}->good={fd_good['imprintCorrelation']['maxImprintCorr']:.3f}, "
            f"strict-fidelity=1->0)"
        )
        return {
            "restoreCheekMae": round(cheek_mae, 4),
            "badImprintCorr": fd_bad["imprintCorrelation"]["maxImprintCorr"],
            "goodImprintCorr": fd_good["imprintCorrelation"]["maxImprintCorr"],
            "neckUnderlapTopY": by_sl["neck"]["bbox"]["y"],
            "strictFidelityFixed": True,
        }


def test_a_tier_bake_jaw_backhair_tools() -> dict:
    """Unit & integration tests for A-tier clean-room enhancements:
      1. build_lighting.py --bake-surface (zero-AI EDT volume normals, structure-tensor hair_flow.png,
         material-aware specular_mask.png, calibrated depth_base.png, rig.json + audit_rig integration)
      2. audit_rig.py quantitative jaw & back-hair fidelity checks:
         - jawInnerDarkDelta (clean 2px ink lineart passes; 5px muddy inner jaw dark fringe fails)
         - jawJitterPct (clean smooth V-chin passes; jagged sawtooth chin fails)
         - backHairFaceCovPct (full back hair passes; hollow cutout behind face fails)
    """
    print("[10/10] Testing A-tier --bake-surface lighting/hair-flow & jaw/back-hair fidelity audits ...")
    import audit_rig  # noqa: E402

    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def _make_clean_v_face(dirty_jaw: bool = False, jagged_jaw: bool = False) -> np.ndarray:
        """Build a clean anime-style face silhouette (rounded forehead + crisp V-chin)."""
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        cx, cy = 128.0, 124.0
        # Upper ellipse (y <= 136) + crisp linear V-chin (136 < y <= 200)
        dx = np.abs(xx - cx)
        upper = ((xx - cx) / 64.0) ** 2 + ((yy - cy) / 62.0) ** 2 <= 1.0
        # At y=136, ellipse half-width ~ 62.8 -> tapers smoothly to apex at y=198
        chin_y_max = 134.0 + 64.0 * np.clip(1.0 - dx / 62.5, 0.0, 1.0)
        if jagged_jaw:
            # Sawtooth +/- 4px vertical roughness directly along the sloped V-chin boundary
            tooth = np.where((xx.astype(np.int32) // 2) % 2 == 0, 4.0, -4.0)
            lower = (yy > 134.0) & (dx <= 62.5) & (yy <= chin_y_max + tooth)
        else:
            lower = (yy > 134.0) & (dx <= 62.5) & (yy <= chin_y_max)
        fg = upper | lower
        arr[fg, :3] = np.array([232, 198, 178], dtype=np.uint8)
        arr[fg, 3] = 255

        # Intentional crisp 1.8px dark ink outline along silhouette (must NOT trigger jawInnerDarkDelta!)
        d_in = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
        ink = fg & (d_in <= 1.8)
        arr[ink, :3] = np.array([72, 54, 48], dtype=np.uint8)

        if dirty_jaw:
            # 5px muddy dark smudge inside lower jawline rim (d_in in [2.0, 6.0])
            smudge = fg & (yy >= 165.0) & (d_in >= 2.0) & (d_in <= 6.2)
            arr[smudge, :3] = np.array([96, 82, 76], dtype=np.uint8)
        return arr

    # Hair front with strong vertical strand stripes -> hair_flow tangent must point vertically (|ty| > 0.85)
    hair_front = np.zeros((h, w, 4), dtype=np.uint8)
    hf_mask = (yy >= 44) & (yy < 118) & (xx >= 58) & (xx < 198)
    stripe = 38.0 * np.sin(xx * 0.72)
    hair_front[hf_mask, 0] = np.clip(92 + stripe[hf_mask], 15, 235).astype(np.uint8)
    hair_front[hf_mask, 1] = np.clip(84 + stripe[hf_mask], 15, 235).astype(np.uint8)
    hair_front[hf_mask, 2] = np.clip(118 + stripe[hf_mask], 15, 235).astype(np.uint8)
    hair_front[hf_mask, 3] = 255

    # Full back hair covering cleanly behind head
    hair_back_full = np.zeros((h, w, 4), dtype=np.uint8)
    hb_mask = (yy >= 34) & (yy < 224) & (xx >= 42) & (xx < 214)
    hair_back_full[hb_mask, :3] = np.array([78, 70, 102], dtype=np.uint8)
    hair_back_full[hb_mask, 3] = 255

    # Hollow back hair with big bald cutout behind face core
    hair_back_hollow = hair_back_full.copy()
    cutout = ((xx - 128.0) / 56.0) ** 2 + ((yy - 122.0) / 56.0) ** 2 <= 1.0
    hair_back_hollow[cutout, 3] = 0

    clean_face = _make_clean_v_face(dirty_jaw=False, jagged_jaw=False)
    dirty_face = _make_clean_v_face(dirty_jaw=True, jagged_jaw=False)
    jagged_face = _make_clean_v_face(dirty_jaw=False, jagged_jaw=True)

    with tempfile.TemporaryDirectory(prefix="mgem_a_tier_") as td:
        cdir = Path(td) / "a-tier-char"
        ldir = cdir / "layers"
        ldir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(hair_back_full, "RGBA").save(str(ldir / "hair_back.png"), format="PNG")
        Image.fromarray(clean_face, "RGBA").save(str(ldir / "face_base.png"), format="PNG")
        Image.fromarray(hair_front, "RGBA").save(str(ldir / "hair_front.png"), format="PNG")

        rig_doc = {
            "version": "1.0",
            "characterId": "a-tier-char",
            "name": "A-Tier Test",
            "canvas": {"width": w, "height": h},
            "bones": [{"id": "root", "name": "Root", "parentId": None, "pivot": {"x": 128, "y": 240}, "bindings": []}],
            "layers": [
                {"id": "hair_back", "cubismId": "ArtMeshHairBack", "name": "Hair Back", "group": "Hair",
                 "src": "layers/hair_back.png", "zIndex": 10, "depth": -0.4,
                 "bbox": {"x": 0, "y": 0, "width": w, "height": h},
                 "pivot": {"x": 128, "y": 120}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
                {"id": "face_base", "cubismId": "ArtMeshFace", "name": "Face", "group": "Face",
                 "src": "layers/face_base.png", "zIndex": 20, "depth": 0.2,
                 "bbox": {"x": 0, "y": 0, "width": w, "height": h},
                 "pivot": {"x": 128, "y": 130}, "boneId": "root", "meshGrid": [6, 6], "defaultVisible": True, "bindings": []},
                {"id": "hair_front", "cubismId": "ArtMeshHairFront", "name": "Hair Front", "group": "Hair",
                 "src": "layers/hair_front.png", "zIndex": 30, "depth": 0.6,
                 "bbox": {"x": 0, "y": 0, "width": w, "height": h},
                 "pivot": {"x": 128, "y": 80}, "boneId": "root", "meshGrid": [4, 4], "defaultVisible": True, "bindings": []},
            ],
            "parameters": [{"id": "ParamBreath", "name": "Breath", "group": "Body", "min": 0, "max": 1, "default": 0}],
            "physics": [],
            "expressions": [{"id": "neutral", "name": "Neutral", "params": {"ParamBreath": 0}}],
            "motions": [{
                "id": "idle", "name": "Idle", "category": "idle", "loop": True, "duration": 2.0,
                "keyframes": [
                    {"time": 0.0, "params": {"ParamBreath": 0}},
                    {"time": 1.0, "params": {"ParamBreath": 1}},
                    {"time": 2.0, "params": {"ParamBreath": 0}},
                ],
            }],
        }
        (cdir / "rig.json").write_text(json.dumps(rig_doc, indent=2), encoding="utf-8")

        # 1. Run build_lighting.py --bake-surface --update-rig (ZERO AI maps & NO base_neutral.png!)
        _, lt_out, _ = run_cli(
            LIVE2D_DIR / "build_lighting.py",
            ["--character-dir", str(cdir), "--bake-surface", "--update-rig"],
        )
        lt_res = json.loads(lt_out)
        assert lt_res["ok"] is True and lt_res["mode"] == "baked"
        for key in ("normalMap", "hairFlowMap", "specularMask", "depthMapBase"):
            assert key in lt_res["lighting"], f"Missing baked lighting key {key}: {lt_res}"
            assert (cdir / lt_res["lighting"][key]).is_file()

        # Verify normal_map.png: strictly (128,128,255) outside silhouette, unit-normalized inside,
        # and face dome slopes left (-X) on left cheek and right (+X) on right cheek.
        n_u8 = np.asarray(Image.open(cdir / "lighting/normal_map.png").convert("RGB"), dtype=np.uint8)
        assert tuple(int(v) for v in n_u8[5, 5]) == (128, 128, 255), f"Outside normal not flat: {n_u8[5, 5]}"
        n_f = n_u8.astype(np.float32) / 255.0 * 2.0 - 1.0
        left_cheek_nx = float(n_f[130, 74, 0])
        right_cheek_nx = float(n_f[130, 182, 0])
        assert left_cheek_nx < -0.05 and right_cheek_nx > 0.05, (
            f"Expected rounded dome normals (-X left, +X right), got L={left_cheek_nx:.3f}, R={right_cheek_nx:.3f}"
        )

        # Verify hair_flow.png: vertical strand stripes -> unit tangent mostly vertical (|ty| > 0.85),
        # non-hair background strictly (128, 128, 0).
        hf_u8 = np.asarray(Image.open(cdir / "lighting/hair_flow.png").convert("RGB"), dtype=np.uint8)
        assert tuple(int(v) for v in hf_u8[5, 5]) == (128, 128, 0), f"Outside hair_flow not neutral: {hf_u8[5, 5]}"
        assert int(hf_u8[80, 128, 2]) >= 240, f"Expected hair mask active in hair_front, got B={hf_u8[80, 128, 2]}"
        tx = (float(hf_u8[80, 128, 0]) / 255.0) * 2.0 - 1.0
        ty = (float(hf_u8[80, 128, 1]) / 255.0) * 2.0 - 1.0
        assert abs(ty) > 0.85 and abs(tx) < 0.45, f"Expected vertical strand flow, got ({tx:.3f}, {ty:.3f})"

        # Verify specular_mask.png: hair gloss > matte face gloss
        sp_u8 = np.asarray(Image.open(cdir / "lighting/specular_mask.png").convert("RGB"), dtype=np.uint8)
        assert int(sp_u8[80, 128, 0]) > int(sp_u8[150, 128, 0]) + 40, (
            f"Expected higher gloss on hair ({sp_u8[80, 128, 0]}) than matte skin ({sp_u8[150, 128, 0]})"
        )

        # Verify depth_base.png: 0 outside silhouette, positive inside
        dp_u8 = np.asarray(Image.open(cdir / "lighting/depth_base.png").convert("L"), dtype=np.uint8)
        assert int(dp_u8[5, 5]) == 0 and int(dp_u8[130, 128]) > 80

        # Verify audit_rig recognizes hairFlowMap & passes clean jaw + clean back hair
        clean_rc, clean_out, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(cdir), "--strict-fidelity", "--json"],
        )
        assert clean_rc == 0, f"Expected clean A-tier rig to pass --strict-fidelity, got rc={clean_rc}"
        clean_man = json.loads(clean_out)
        assert clean_man["capabilityReport"]["lighting25d"]["hasHairFlowMap"] is True
        opt_chk = next(c for c in clean_man["cubismAudit"]["checks"] if c["id"] == "optional_assets")
        assert opt_chk["passed"] is True and "lighting.hairFlowMap" in opt_chk["detail"]
        fd_clean = clean_man["fidelityDiagnostics"]
        assert fd_clean["jawlineFidelity"]["ok"] is True, f"Clean V-chin failed: {fd_clean['jawlineFidelity']}"
        assert fd_clean["jawlineFidelity"]["jawInnerDarkDelta"] <= 35.0
        assert fd_clean["jawlineFidelity"]["jawJitterPct"] <= 10.0
        assert fd_clean["backHairCoverage"]["ok"] is True
        assert fd_clean["backHairCoverage"]["backHairFaceCovPct"] >= 95.0

        # 2a. Dirty jaw fringe -> caught by jawInnerDarkDelta + --strict-fidelity
        Image.fromarray(dirty_face, "RGBA").save(str(ldir / "face_base.png"), format="PNG")
        rc_dirty, out_dirty, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(cdir), "--strict-fidelity", "--json"],
            expect_ok=False,
        )
        assert rc_dirty == 1
        fd_dirty = json.loads(out_dirty)["fidelityDiagnostics"]
        assert fd_dirty["jawlineFidelity"]["jawDarkPassed"] is False
        assert fd_dirty["jawlineFidelity"]["jawInnerDarkDelta"] > 35.0

        # 2b. Jagged sawtooth jaw -> caught by jawJitterPct + --strict-fidelity
        Image.fromarray(jagged_face, "RGBA").save(str(ldir / "face_base.png"), format="PNG")
        rc_jag, out_jag, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(cdir), "--strict-fidelity", "--json"],
            expect_ok=False,
        )
        assert rc_jag == 1
        fd_jag = json.loads(out_jag)["fidelityDiagnostics"]
        assert fd_jag["jawlineFidelity"]["jawJitterPassed"] is False
        assert fd_jag["jawlineFidelity"]["jawJitterPct"] > 10.0

        # 2c. Hollow back hair behind clean face -> caught by backHairFaceCovPct + --strict-fidelity
        Image.fromarray(clean_face, "RGBA").save(str(ldir / "face_base.png"), format="PNG")
        Image.fromarray(hair_back_hollow, "RGBA").save(str(ldir / "hair_back.png"), format="PNG")
        rc_bh, out_bh, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(cdir), "--strict-fidelity", "--json"],
            expect_ok=False,
        )
        assert rc_bh == 1
        fd_bh = json.loads(out_bh)["fidelityDiagnostics"]
        assert fd_bh["backHairCoverage"]["ok"] is False
        assert fd_bh["backHairCoverage"]["backHairFaceCovPct"] < 75.0

        print(
            f"  PASS A-tier tools: baked(flowTy={ty:.2f}, cheekNx={left_cheek_nx:.2f}/{right_cheek_nx:.2f}), "
            f"jawDark({fd_clean['jawlineFidelity']['jawInnerDarkDelta']}->{fd_dirty['jawlineFidelity']['jawInnerDarkDelta']}), "
            f"jawJitter({fd_clean['jawlineFidelity']['jawJitterPct']}%->{fd_jag['jawlineFidelity']['jawJitterPct']}%), "
            f"backHairCov({fd_clean['backHairCoverage']['backHairFaceCovPct']}%->{fd_bh['backHairCoverage']['backHairFaceCovPct']}%)"
        )
        return {
            "bakedMode": lt_res["mode"],
            "hairFlowTy": round(ty, 3),
            "cleanJawDark": fd_clean["jawlineFidelity"]["jawInnerDarkDelta"],
            "dirtyJawDark": fd_dirty["jawlineFidelity"]["jawInnerDarkDelta"],
            "cleanJawJitterPct": fd_clean["jawlineFidelity"]["jawJitterPct"],
            "jaggedJawJitterPct": fd_jag["jawlineFidelity"]["jawJitterPct"],
            "cleanBackHairCovPct": fd_clean["backHairCoverage"]["backHairFaceCovPct"],
            "hollowBackHairCovPct": fd_bh["backHairCoverage"]["backHairFaceCovPct"],
        }


def main() -> int:
    _configure_stdio_utf8()
    results = {
        "alignViews": test_align_views(),
        "doctor": {k: v["version"] for k, v in test_doctor().items()},
        "live2dPipeline": test_full_live2d_pipeline(),
        "whiteboxImagingAndPsd2Live": test_whitebox_imaging_and_psd2live(),
        "exportBoundaries": test_export_boundaries(),
        "skillTemplates": test_skill_templates(),
        "package2OverlapOwnershipCapability": test_package2_overlap_ownership_capability(),
        "package3StabilityAndGuards": test_package3_stability_and_guards(),
        "sTierFidelityTools": test_s_tier_fidelity_tools(),
        "aTierBakeJawBackHair": test_a_tier_bake_jaw_backhair_tools(),
        "v3JointCavityOnlyStability": test_v3_joint_cavity_only_stability(),
        "v3Followup6Items": test_v3_followup_6items(),
        "psdDirectImportAndGuards": test_psd_direct_import_and_guards(),
    }
    print("\nALL TESTS PASSED:")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def test_v3_joint_cavity_only_stability() -> dict:
    """v3: jointSeam anti-dark-band, --only safe rig update, cavityRois/MaxArea, template + 2 new stability rules."""
    print("[11/11] Testing jointSeam anti-dark-band, --only safe update-rig, cavity ROIs & new stability rules ...")
    import audit_rig  # noqa: E402

    # ================= 1. joint seam anti-dark-band (flat cut + ballJoint arc) =================
    def _run_joint_plan(td: Path, *, ball: bool, with_joint: bool) -> tuple[np.ndarray, np.ndarray]:
        td.mkdir(parents=True, exist_ok=True)
        w = h = 200
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[20:180, 60:140, :3] = (180, 140, 110)
        rgba[20:180, 60:140, 3] = 255
        Image.fromarray(rgba, "RGBA").save(str(td / "base.png"), format="PNG")
        upper_mask: dict = {"type": "rect", "x": 60, "y": 20, "w": 80, "h": 90, "feather": 3.0}
        lower_mask: dict = {"type": "rect", "x": 60, "y": 110, "w": 80, "h": 70, "feather": 3.0}
        if ball:
            lower_mask = {
                "type": "union",
                "items": [lower_mask, {"type": "ellipse", "cx": 100, "cy": 110, "rx": 24, "ry": 24}],
            }
        upper: dict = {"id": "arm_l_upper", "source": "base", "mask": upper_mask, "decontaminate": False}
        lower: dict = {"id": "arm_l_lower", "source": "base", "mask": lower_mask, "decontaminate": False}
        if with_joint:
            bj = {"center": [100, 110], "radius": 26} if ball else None
            upper["jointSeam"] = {
                "role": "over", "against": ["layer:arm_l_lower"], "feather": 8.0,
                **({"ballJoint": bj} if bj else {}),
            }
            lower["jointSeam"] = {
                "role": "under", "into": ["layer:arm_l_upper"], "px": 18.0,
                **({"ballJoint": bj} if bj else {}),
            }
        plan = {
            "bgThreshold": 244,
            "sources": {"base": "base.png"},
            "defaults": {"pad": 0, "decontaminate": False, "feather": 0.0},
            "layers": [upper, lower],
        }
        (td / "cut_plan.json").write_text(json.dumps(plan), encoding="utf-8")
        rc, out, _ = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(td), "--plan", str(td / "cut_plan.json")],
        )
        rep = json.loads(out)
        assert rc == 0 and rep["ok"] is True, out
        by_id = {r["id"]: r for r in rep["layers"]}
        if with_joint:
            assert by_id["arm_l_upper"].get("jointSeamRole") == "over"
            assert by_id["arm_l_lower"].get("jointSeamRole") == "under"
            assert by_id["arm_l_lower"].get("jointSeamPx") == 18.0

        def _canvas(lid: str) -> np.ndarray:
            im = np.asarray(Image.open(td / "layers" / f"{lid}.png").convert("RGBA"), dtype=np.uint8)
            b = by_id[lid]["bbox"]
            full = np.zeros((h, w, 4), dtype=np.uint8)
            x0, y0 = max(0, b["x"]), max(0, b["y"])
            x1, y1 = min(w, b["x"] + b["width"]), min(h, b["y"] + b["height"])
            full[y0:y1, x0:x1] = im[y0 - b["y"] : y1 - b["y"], x0 - b["x"] : x1 - b["x"]]
            return full

        upper_c, lower_c = _canvas("arm_l_upper"), _canvas("arm_l_lower")
        a_over = upper_c[:, :, 3].astype(np.float32) / 255.0
        a_under = lower_c[:, :, 3].astype(np.float32) / 255.0
        comp = a_over + a_under * (1.0 - a_over)
        return np.round(comp * 255.0).astype(np.int32), upper_c[:, :, 3].copy()

    with tempfile.TemporaryDirectory(prefix="mgem_v3_joint_") as td:
        tp = Path(td)
        base_comp, _ = _run_joint_plan(tp / "softbase", ball=False, with_joint=False)
        # Double-sided soft feather leaks background (~191/255) along the seam midline.
        seam_base = base_comp[104:116, 72:128]
        assert int(seam_base.min()) < 230, f"double-soft baseline should leak, min={int(seam_base.min())}"

        for ball in (False, True):
            comp, up_alpha = _run_joint_plan(tp / f"joint_{ball}", ball=ball, with_joint=True)
            if not ball:
                band = comp[94:124, 72:128]
            else:
                # Inside the ball joint (r=26 around 100,110) the seam band must be fully opaque.
                yy, xx = np.mgrid[0:200, 0:200]
                inside = (xx - 100) ** 2 + (yy - 110) ** 2 <= 24 ** 2
                band = comp[inside]
            assert int(band.min()) >= 254, f"jointSeam ball={ball} overlap band min alpha={int(band.min())} < 254"
            # Over layer got one-sided fade near the seam but stays opaque further up.
            assert int(up_alpha[40, 100]) == 255, "upper layer far from seam must stay opaque"
            # Outer silhouette never bloated outside the union of soft masks.
            assert int(comp[10:16, 72:128].max()) == 0 and int(comp[184:190, 72:128].max()) == 0
            assert int(comp[20:180, 50:56].max()) == 0 and int(comp[20:180, 144:150].max()) == 0

        # Invalid jointSeam configs raise clean PlanErrors (non-zero exit, no traceback).
        bad_dir = tp / "bad_joint"
        bad_dir.mkdir()
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255
        Image.fromarray(rgba, "RGBA").save(str(bad_dir / "base.png"), format="PNG")
        for bad_joint in (
            {"role": "sideways", "against": ["layer:b"]},
            {"role": "under", "into": ["layer:a"], "px": 5},
            {"role": "under", "into": ["layer:b"], "px": -3},
            {"role": "under", "into": ["layer:b"], "ballJoint": {"center": [1, 1], "radius": 0}},
            {"role": "under", "into": []},
        ):
            bp = {
                "sources": {"base": "base.png"},
                "defaults": {"pad": 0, "decontaminate": False},
                "layers": [
                    {"id": "a", "source": "base", "jointSeam": bad_joint},
                    {"id": "b", "source": "base", "mask": {"type": "rect", "x": 0, "y": 0, "w": 10, "h": 10}},
                ],
            }
            bj_path = bad_dir / "plan.json"
            bj_path.write_text(json.dumps(bp), encoding="utf-8")
            rc_b, out_b, err_b = run_cli(
                LIVE2D_DIR / "slice_layers.py",
                ["--character-dir", str(bad_dir), "--plan", str(bj_path)],
                expect_ok=False,
            )
            assert rc_b == 1 and "Traceback" not in err_b, f"bad jointSeam not handled: {bad_joint} -> {out_b} {err_b}"
            assert json.loads(out_b)["ok"] is False

    # ================= 2. --only <subset> --update-rig must not overwrite untouched layers =================
    with tempfile.TemporaryDirectory(prefix="mgem_v3_only_") as td:
        d = Path(td)
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :] = (255, 255, 255)
        img[20:70, 20:70] = (90, 120, 200)
        img[20:70, 90:140] = (200, 120, 90)
        img[75:110, 20:70] = (120, 200, 120)
        Image.fromarray(img, "RGB").save(str(d / "base.png"), format="PNG")
        plan = {
            "sources": {"base": "base.png"},
            "defaults": {"pad": 2, "decontaminate": True},
            "layers": [
                {"id": "eyelid_skin_l", "source": "base", "mask": {"type": "rect", "x": 20, "y": 20, "w": 50, "h": 50}},
                {"id": "leg_r", "source": "base", "mask": {"type": "rect", "x": 90, "y": 20, "w": 50, "h": 50}},
                {"id": "leg_l", "source": "base", "mask": {"type": "rect", "x": 20, "y": 75, "w": 50, "h": 35}},
            ],
        }
        (d / "cut_plan.json").write_text(json.dumps(plan), encoding="utf-8")
        rig = {
            "characterId": "only-test", "canvas": {"width": 160, "height": 120},
            "layers": [
                {"id": "eyelid_skin_l", "src": "layers/eyelid_skin_l.png", "zIndex": 1, "bbox": {"x": 0, "y": 0, "width": 1, "height": 1}},
                {"id": "leg_r", "src": "layers/leg_r.png", "zIndex": 2, "bbox": {"x": 0, "y": 0, "width": 1, "height": 1}},
                {"id": "leg_l", "src": "layers/leg_l.png", "zIndex": 3, "bbox": {"x": 0, "y": 0, "width": 1, "height": 1}},
            ],
        }
        (d / "rig.json").write_text(json.dumps(rig), encoding="utf-8")
        run_cli(LIVE2D_DIR / "slice_layers.py", ["--character-dir", str(d), "--plan", str(d / "cut_plan.json"), "--update-rig"])
        rig_full = json.loads((d / "rig.json").read_text(encoding="utf-8"))
        old_leg_l = next(l for l in rig_full["layers"] if l["id"] == "leg_l")["bbox"]
        assert old_leg_l["height"] == 39, old_leg_l
        # Simulate external manual resize of an untouched layer.
        manual_eyelid = {"x": 15, "y": 12, "width": 60, "height": 77}
        manual_leg_r = {"x": 92, "y": 18, "width": 51, "height": 52}
        for l in rig_full["layers"]:
            if l["id"] == "eyelid_skin_l":
                l["bbox"] = dict(manual_eyelid)
            if l["id"] == "leg_r":
                l["bbox"] = dict(manual_leg_r)
        (d / "rig.json").write_text(json.dumps(rig_full), encoding="utf-8")
        # Grow leg_l rect in the plan so its bbox genuinely changes on re-slice.
        plan["layers"][2]["mask"] = {"type": "rect", "x": 20, "y": 75, "w": 50, "h": 40}
        (d / "cut_plan.json").write_text(json.dumps(plan), encoding="utf-8")
        rc_o, out_o, _ = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(d), "--plan", str(d / "cut_plan.json"), "--only", "leg_l", "--update-rig"],
        )
        rep_o = json.loads(out_o)
        assert rep_o["rigUpdated"] == ["leg_l"], rep_o["rigUpdated"]
        rig_after = {l["id"]: l for l in json.loads((d / "rig.json").read_text(encoding="utf-8"))["layers"]}
        leg_l_rep = next(r for r in rep_o["layers"] if r["id"] == "leg_l")
        assert rig_after["leg_l"]["bbox"] == leg_l_rep["bbox"], rig_after["leg_l"]["bbox"]
        assert rig_after["leg_l"]["bbox"]["height"] != old_leg_l["height"], "leg_l should be re-sliced with a new bbox"
        assert rig_after["eyelid_skin_l"]["bbox"] == manual_eyelid, rig_after["eyelid_skin_l"]["bbox"]
        assert rig_after["leg_r"]["bbox"] == manual_leg_r, rig_after["leg_r"]["bbox"]

    # ================= 3. cavityRois + cavityMaxArea =================
    with tempfile.TemporaryDirectory(prefix="mgem_v3_cavity_") as td:
        d = Path(td)
        img = np.zeros((120, 160, 4), dtype=np.uint8)
        img[:, :, :3] = (110, 80, 95)
        img[:, :, 3] = 255
        img[20:32, 20:32, :3] = 255          # bow interior: small, inside ROI -> must be punched
        img[20:50, 40:70, :3] = 255          # large white patch inside ROI -> skipped by maxArea
        img[20:60, 100:150, :3] = 255        # white stripe sock outside ROI -> untouched
        img[80:110, 20:70, :3] = 255         # white pom-pom outside ROI -> untouched
        Image.fromarray(img, "RGBA").save(str(d / "base.png"), format="PNG")
        plan = {
            "sources": {"base": "base.png"},
            "layers": [
                {
                    "id": "bow_tight",
                    "source": "base",
                    "useSourceAlpha": True,
                    "punchCavities": True,
                    "cavityMinArea": 16,
                    "cavityRois": [[10, 10, 80, 60]],
                    "cavityMaxArea": 400,
                    "feather": 0.0,
                }
            ],
        }
        (d / "cut_plan.json").write_text(json.dumps(plan), encoding="utf-8")
        rc_c, out_c, _ = run_cli(LIVE2D_DIR / "slice_layers.py", ["--character-dir", str(d), "--plan", str(d / "cut_plan.json")])
        rep_c = json.loads(out_c)
        assert rep_c["layers"][0]["cavitiesPunched"] == 1, rep_c
        b = rep_c["layers"][0]["bbox"]
        cropped = np.asarray(Image.open(d / "layers" / "bow_tight.png").convert("RGBA"), dtype=np.uint8)
        full = np.zeros((120, 160, 4), dtype=np.uint8)
        sx0, sy0 = max(0, b["x"]), max(0, b["y"])
        sx1, sy1 = min(160, b["x"] + b["width"]), min(120, b["y"] + b["height"])
        full[sy0:sy1, sx0:sx1] = cropped[sy0 - b["y"] : sy1 - b["y"], sx0 - b["x"] : sx1 - b["x"]]
        assert int(full[26, 26, 3]) == 0, f"bow cavity should be transparent, alpha={full[26, 26, 3]}"
        assert int(full[35, 55, 3]) == 255, "large white patch inside ROI must survive cavityMaxArea"
        assert int(full[40, 120, 3]) == 255, "white stripe outside ROI must stay opaque"
        assert int(full[95, 45, 3]) == 255, "white pom-pom outside ROI must stay opaque"

        # Invalid cavity configurations raise PlanError cleanly.
        for bad_fields in (
            {"cavityRois": [[30, 10, 10, 20]]},
            {"cavityRois": [["a", 0, 10, 10]]},
            {"cavityRois": []},
            {"cavityRois": "10,10,20,20"},
            {"cavityMaxArea": 0},
            {"cavityMaxArea": -5},
            {"cavityMaxArea": True},
        ):
            bp = {"sources": {"base": "base.png"}, "layers": [{"id": "x", "source": "base", "punchCavities": True, **bad_fields}]}
            (d / "bad.json").write_text(json.dumps(bp), encoding="utf-8")
            rc_b, out_b, err_b = run_cli(
                LIVE2D_DIR / "slice_layers.py",
                ["--character-dir", str(d), "--plan", str(d / "bad.json")],
                expect_ok=False,
            )
            assert rc_b == 1 and "Traceback" not in err_b and json.loads(out_b)["ok"] is False, f"{bad_fields}: {out_b} {err_b}"

    # ================= 4. template defaults + 2 new stability rules =================
    tpl_path = REPO_ROOT / "skills" / "morphogem-live2d-25d" / "templates" / "rig.skeleton.humanoid.json"
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    torso_layer = next(l for l in tpl["layers"] if l["id"] == "torso")
    be = [bd for bd in torso_layer["bindings"] if bd.get("property") == "breatheExpand"]
    assert be and max(abs(v) for v in be[0]["outputRange"]) <= 0.06, be
    by_lid = {l["id"]: l for l in tpl["layers"]}
    for side, op in (("l", "ParamEyeLOpen"), ("r", "ParamEyeROpen")):
        for stem in ("white", "iris", "highlight"):
            lid = f"eye_{side}_{stem}"
            assert lid in by_lid, f"template missing {lid}"
            op_bind = [
                bd for bd in by_lid[lid].get("bindings", [])
                if bd.get("property") == "opacity" and bd.get("param") == op
            ]
            assert op_bind, f"{lid} missing {op} opacity fade"
            assert op_bind[0]["outputRange"] == [0, 1] and op_bind[0]["inputRange"][0] == 0
            assert op_bind[0]["inputRange"][1] <= 0.2, op_bind[0]

    sd_tpl = audit_rig.build_stability_diagnostics(Path("."), tpl)
    assert sd_tpl["breatheExpandOvershoot"]["ok"] is True and sd_tpl["closedEyeLeak"]["ok"] is True, sd_tpl["warnings"]

    # Edge hardening: reversed inputRange, defaultOpacity, None/non-numeric fields never crash.
    edge_rig = {
        "layers": [
            {"id": "eye_l_closed", "bindings": [{"param": "ParamEyeLOpen", "property": "opacity", "inputRange": [0.1, 0], "outputRange": [0, 1]}]},
            {"id": "eye_l_white", "defaultOpacity": 0.0, "bindings": []},
            {"id": "eye_l_iris", "bindings": [{"param": "ParamEyeLOpen", "property": "opacity", "inputRange": [1, 0], "outputRange": [1, 0]}]},
            {"id": "eye_l_highlight", "defaultOpacity": 0.2, "bindings": [
                {"param": "ParamEyeLOpen", "property": "opacity", "inputRange": [None, 0.14], "outputRange": [0, 1]},
            ]},
            {"id": "eye_l_eyelid_probe", "defaultOpacity": None, "bindings": None},
            {"id": "torso", "bindings": [
                {"param": "ParamBreath", "property": "breatheExpand", "outputRange": [None, "x"]},
                {"param": "ParamBreath", "property": "breatheExpand", "outputRange": [-0.4, None]},
            ]},
        ]
    }
    sd_edge = audit_rig.build_stability_diagnostics(Path("."), edge_rig)
    assert sd_edge["closedEyeLeak"]["ok"] is True, sd_edge["closedEyeLeak"]
    assert sd_edge["breatheExpandOvershoot"]["ok"] is True, sd_edge["breatheExpandOvershoot"]
    # Missing defaultOpacity falls back to fully opaque (matching renderer `?? 1`) without crashing.
    sd_none_op = audit_rig.build_stability_diagnostics(
        Path("."),
        {"layers": [{"id": "eye_l_closed", "bindings": []}, {"id": "eye_l_white", "defaultOpacity": None, "bindings": None}]},
    )
    assert sd_none_op["closedEyeLeak"]["count"] == 1, sd_none_op["closedEyeLeak"]
    edge_hits = audit_rig.build_stability_diagnostics(
        Path("."),
        {
            "layers": [
                {"id": "eye_l_closed", "bindings": []},
                {"id": "eye_l_iris", "bindings": [{"param": "ParamEyeLOpen", "property": "opacity", "inputRange": [0.14, 0], "outputRange": [0, 1]}]},
                {"id": "eye_r_closed", "bindings": []},
                {"id": "eye_r_white", "defaultVisible": False, "bindings": []},
                {"id": "torso", "bindings": [{"param": "ParamBreath", "property": "breatheExpand", "inputRange": [0, 1], "outputRange": [0, 1]}]},
            ]
        },
    )
    assert edge_hits["closedEyeLeak"]["count"] == 1 and edge_hits["closedEyeLeak"]["leaks"][0]["layerId"] == "eye_l_iris"
    assert edge_hits["breatheExpandOvershoot"]["count"] == 1

    # CLI --strict-stability: fail on [0,1] breath, pass on [0,0.04]; fail on closed eye leak, pass on fade.
    with tempfile.TemporaryDirectory(prefix="mgem_v3_stab_") as td:
        sd_dir = Path(td)
        (sd_dir / "layers").mkdir()
        dummy = np.zeros((16, 16, 4), dtype=np.uint8)
        dummy[:, :, :3] = (180, 150, 140)
        dummy[:, :, 3] = 255

        def _prep(rig_obj: dict) -> None:
            for l in rig_obj["layers"]:
                p = sd_dir / l["src"]
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(dummy, "RGBA").save(str(p), format="PNG")
            (sd_dir / "rig.json").write_text(json.dumps(rig_obj, indent=2), encoding="utf-8")

        def _run_strict() -> tuple[int, dict]:
            rc_i, out_i, err_i = run_cli(
                LIVE2D_DIR / "audit_rig.py",
                ["--character-dir", str(sd_dir), "--strict-stability", "--no-write", "--json"],
                expect_ok=False,
            )
            assert "Traceback" not in err_i, err_i
            return rc_i, json.loads(out_i)

        base_rig = json.loads(json.dumps(tpl))
        for l in base_rig["layers"]:
            l["bbox"] = {"x": 8, "y": 8, "width": 16, "height": 16}
            l["src"] = f"layers/{l['id']}.png"
        for b in base_rig["bones"]:
            if b["id"] in ("arm_l_upper", "arm_r_upper"):
                b["inheritPerspective"] = True

        r0 = json.loads(json.dumps(base_rig))
        _prep(r0)
        rc0, m0 = _run_strict()
        assert rc0 == 0 and m0["stabilityDiagnostics"]["warningCount"] == 0, m0["stabilityDiagnostics"]["warnings"]

        r_breath = json.loads(json.dumps(base_rig))
        for l in r_breath["layers"]:
            if l["id"] == "torso":
                l["bindings"][0]["outputRange"] = [0, 1]
        _prep(r_breath)
        rc1, m1 = _run_strict()
        sd1 = m1["stabilityDiagnostics"]
        assert rc1 == 1 and sd1["breatheExpandOvershoot"]["ok"] is False
        assert any(w["rule"] == "breatheExpandOvershoot" for w in sd1["warnings"]), sd1["warnings"]
        assert len(m1["cubismAudit"]["checks"]) == 11

        r_eye = json.loads(json.dumps(base_rig))
        for l in r_eye["layers"]:
            if l["id"] in ("eye_l_white", "eye_l_iris", "eye_l_highlight", "eye_r_white", "eye_r_iris"):
                l["bindings"] = [bd for bd in l["bindings"] if bd.get("property") != "opacity"]
        _prep(r_eye)
        rc2, m2 = _run_strict()
        sd2 = m2["stabilityDiagnostics"]
        assert rc2 == 1 and sd2["closedEyeLeak"]["ok"] is False
        leak_ids = sorted(x["layerId"] for x in sd2["closedEyeLeak"]["leaks"])
        assert leak_ids == ["eye_l_highlight", "eye_l_iris", "eye_l_white", "eye_r_iris", "eye_r_white"], leak_ids
        assert any(w["rule"] == "closedEyeLeak" for w in sd2["warnings"]), sd2["warnings"]
        assert len(m2["cubismAudit"]["checks"]) == 11

        # Without --strict-stability the 100-point legacy score alone still exits 0.
        rc_loose2, out_l2, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(sd_dir), "--no-write", "--json"],
        )
        assert rc_loose2 == 0, "legacy score contract must remain decoupled from stability rules"

        # Fixing just the eye fades (keeping template breath default) passes strict stability again.
        r_fixed = json.loads(json.dumps(base_rig))
        _prep(r_fixed)
        rc3, m3 = _run_strict()
        assert rc3 == 0 and m3["stabilityDiagnostics"]["warningCount"] == 0, m3["stabilityDiagnostics"]["warnings"]

    # ---- 5. White-to-Alpha 2px outer-edge dehalo (neutral + burgundy light-pink fringe + slice_layers auto-skip) ----
    import k2d_imaging as k2d_mod  # noqa: E402

    dh_rgba = np.zeros((16, 18, 4), dtype=np.uint8)
    # x=2: light-pink outer fringe (lum=155.1, sat=66) next to dark wine-red lineart at x=3..4
    dh_rgba[2:14, 2] = [200, 134, 146, 235]
    dh_rgba[2:14, 3:5] = [118, 26, 44, 255]
    # x=5..10: interior pink highlight (must stay untouched!)
    dh_rgba[2:14, 5:11] = [246, 178, 196, 255]
    # x=11: neutral bright gray outer fringe next to dark charcoal ink at x=12..13 -> wait put ink at x=11..12, fringe at x=13
    dh_rgba[2:14, 11:13] = [40, 32, 36, 255]
    dh_rgba[2:14, 13] = [190, 190, 190, 240]
    cleaned_dh, dh_cnt = k2d_mod.dehalo_white_outer_edge(dh_rgba)
    assert dh_cnt >= 24, f"Expected both tinted and neutral outer fringes cleaned, got {dh_cnt}"
    # Light-pink fringe converted to smooth burgundy AA edge
    assert tuple(int(v) for v in cleaned_dh[8, 2, :3]) == (118, 26, 44)
    assert 100 <= int(cleaned_dh[8, 2, 3]) <= 135, int(cleaned_dh[8, 2, 3])
    # Neutral gray fringe converted to smooth charcoal AA edge
    assert tuple(int(v) for v in cleaned_dh[8, 13, :3]) == (40, 32, 36)
    assert 60 <= int(cleaned_dh[8, 13, 3]) <= 85, int(cleaned_dh[8, 13, 3])
    # Interior pink highlight untouched
    assert tuple(int(v) for v in cleaned_dh[8, 7]) == (246, 178, 196, 255)

    # End-to-end slice_layers.py check: white-bg body runs auto dehalo, while eye_l_white & soft feather skip it
    with tempfile.TemporaryDirectory(prefix="mgem_v3_dehalo_") as td:
        dh_dir = Path(td) / "dh"
        (dh_dir / "generated").mkdir(parents=True, exist_ok=True)
        # Pure-white background with dark wine-red rectangle ringed by a realistic 2px light-pink outer bead
        # (inner ring y=15 stays alpha=255 after extract_fg_alpha+decontaminate_white unless dehalo_white_outer_edge cleans it)
        wb = np.full((64, 64, 3), 255, dtype=np.uint8)
        wb[14:50, 14:50] = [212, 148, 158]  # light-pink outer bead (sat=64, lum=168.3)
        wb[16:48, 16:48] = [118, 26, 44]    # dark burgundy border
        wb[19:45, 19:45] = [246, 178, 196]  # interior pink fill
        Image.fromarray(wb, "RGB").save(str(dh_dir / "generated" / "part.png"), format="PNG")
        dh_plan = {
            "sources": {"part": "generated/part.png"},
            "layers": [
                {"id": "torso", "source": "part"},
                {"id": "eye_l_white", "source": "part"},
                {"id": "soft_ribbon", "source": "part", "feather": 2.0},
            ],
        }
        (dh_dir / "plan.json").write_text(json.dumps(dh_plan), encoding="utf-8")
        _, dh_out, _ = run_cli(LIVE2D_DIR / "slice_layers.py", ["--character-dir", str(dh_dir), "--plan", str(dh_dir / "plan.json")])
        dh_rep = {r["id"]: r for r in json.loads(dh_out)["layers"]}
        assert dh_rep["torso"].get("whiteEdgeDehaloPx", 0) > 0, dh_rep["torso"]
        assert "whiteEdgeDehaloPx" not in dh_rep["eye_l_white"], dh_rep["eye_l_white"]
        assert "whiteEdgeDehaloPx" not in dh_rep["soft_ribbon"], dh_rep["soft_ribbon"]

    print("  PASS v3: jointSeam (flat+ballJoint >=254, silhouette intact), --only safe update-rig, cavityRois/MaxArea, white-edge dehalo, template & 2 new stability rules")
    return {
        "jointSeamRules": ["under", "over", "ballJoint"],
        "jointSeamMinCompositeAlpha": 254,
        "onlyUpdateRigPreservedUntouched": True,
        "cavityRoisAndMaxArea": True,
        "whiteEdgeDehaloPx": dh_rep["torso"]["whiteEdgeDehaloPx"],
        "templateBreathMax": 0.04,
        "stabilityRulesAdded": ["breatheExpandOvershoot", "closedEyeLeak"],
    }


def test_v3_followup_6items() -> dict:
    """v3 follow-up: neck childPerspectiveSync, build_morph --tps-smoothing/52x56/ear strip,
    dehalo dark-outline mid-gray burr + decoupled postFeather + --only byte-level bbox invariance."""
    print("[12/12] Testing v3 follow-up (neck perspective guard, TPS smoothing + ear strip, dark dehalo + postFeather) ...")
    import audit_rig  # noqa: E402
    import k2d_imaging as k2d_mod  # noqa: E402

    # ================= 1. P0-2: humanoid template neck defaults + childPerspectiveSync guard =================
    tpl_path = REPO_ROOT / "skills" / "morphogem-live2d-25d" / "templates" / "rig.skeleton.humanoid.json"
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    neck_bone = next(b for b in tpl["bones"] if b["id"] == "neck")
    torso_bone = next(b for b in tpl["bones"] if b["id"] == "torso")
    neck_layer = next(l for l in tpl["layers"] if l["id"] == "neck")
    torso_layer = next(l for l in tpl["layers"] if l["id"] == "torso")
    assert neck_bone.get("inheritPerspective") is True, neck_bone
    assert float(neck_layer.get("depth", 99)) == float(torso_layer.get("depth", 0.0)) == 0.0
    assert any(bd.get("param") == "ParamBreath" and bd.get("property") == "ty" for bd in torso_bone.get("bindings", []))
    assert not any(bd.get("param") == "ParamBreath" and bd.get("property") == "ty" for bd in neck_bone.get("bindings", []))

    with tempfile.TemporaryDirectory(prefix="mgem_v3_neck_") as td:
        nd = Path(td)
        (nd / "layers").mkdir()
        px_img = np.zeros((16, 16, 4), dtype=np.uint8)
        px_img[:, :, :3] = (200, 170, 155)
        px_img[:, :, 3] = 255

        def _prep_rig(rig_obj: dict) -> None:
            for l in rig_obj["layers"]:
                p = nd / l["src"]
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(px_img, "RGBA").save(str(p), format="PNG")
            (nd / "rig.json").write_text(json.dumps(rig_obj, indent=2), encoding="utf-8")

        base_rig = json.loads(json.dumps(tpl))
        for l in base_rig["layers"]:
            l["bbox"] = {"x": 8, "y": 8, "width": 16, "height": 16}
            l["src"] = f"layers/{l['id']}.png"

        # Default template passes --strict-stability with 0 warnings out of the box!
        _prep_rig(base_rig)
        rc_ok, out_ok, err_ok = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(nd), "--strict-stability", "--no-write", "--json"],
        )
        assert rc_ok == 0 and "Traceback" not in err_ok, err_ok
        sd_ok = json.loads(out_ok)["stabilityDiagnostics"]
        assert sd_ok["warningCount"] == 0, sd_ok["warnings"]

        # Remove inheritPerspective on neck -> --strict-stability must fail with childPerspectiveSync on neck!
        bad_rig = json.loads(json.dumps(base_rig))
        for b in bad_rig["bones"]:
            if b["id"] == "neck":
                b.pop("inheritPerspective", None)
        _prep_rig(bad_rig)
        rc_bad, out_bad, err_bad = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(nd), "--strict-stability", "--no-write", "--json"],
            expect_ok=False,
        )
        assert rc_bad == 1 and "Traceback" not in err_bad, err_bad
        sd_bad = json.loads(out_bad)["stabilityDiagnostics"]
        assert sd_bad["childPerspectiveSync"]["ok"] is False
        assert any(i["childBone"] == "neck" for i in sd_bad["childPerspectiveSync"]["issues"]), sd_bad["childPerspectiveSync"]
        assert any(w["rule"] == "childPerspectiveSync" and w["subject"] == "bone:neck" for w in sd_bad["warnings"])

    # ================= 2. P1-4: build_morph.py --tps-smoothing 0.25 --grid 52x56 --tps-only + 4-way ear strip =================
    with tempfile.TemporaryDirectory(prefix="mgem_v3_morph_") as td:
        md = Path(td)
        (md / "generated").mkdir(parents=True)
        (md / "multiview").mkdir(parents=True)
        bw, bh = 160, 180

        def _draw_head_view(dx: int, dy: int) -> np.ndarray:
            arr = np.zeros((bh, bw, 4), dtype=np.uint8)
            cx, cy = 80 + dx, 90 + dy
            # Left & right ears
            cv2.ellipse(arr, (cx - 46, cy + 4), (10, 18), 0, 0, 360, (226, 188, 172, 255), -1)
            cv2.ellipse(arr, (cx + 46, cy + 4), (10, 18), 0, 0, 360, (226, 188, 172, 255), -1)
            # Bare head oval with dark outline
            cv2.ellipse(arr, (cx, cy), (44, 58), 0, 0, 360, (238, 204, 186, 255), -1)
            cv2.ellipse(arr, (cx, cy), (44, 58), 0, 0, 360, (70, 44, 48, 255), 2)
            return arr

        shifts = {"front": (0, 0), "left": (-7, 0), "right": (7, 0), "up": (0, -6), "down": (0, 6)}
        base_pts = [
            # Left ear outer helix + ear-cheek junction + earlobe
            (26, 78), (24, 90), (26, 102), (30, 110), (36, 78), (36, 94), (36, 108),
            # Right ear outer helix + ear-cheek junction + earlobe
            (134, 78), (136, 90), (134, 102), (130, 110), (124, 78), (124, 94), (124, 108),
            # Forehead, cheeks, chin
            (80, 34), (80, 146), (56, 62), (104, 62), (54, 126), (106, 126),
        ]
        lm_map = {}
        view_args = []
        for vn, (dx, dy) in shifts.items():
            vp = md / "generated" / f"view_{vn}.png"
            Image.fromarray(_draw_head_view(dx, dy), "RGBA").save(str(vp), format="PNG")
            lm_map[vn] = [[px + dx, py + dy] for (px, py) in base_pts]
            view_args.append(f"{vn}=generated/view_{vn}.png")
        lm_path = md / "multiview" / "landmarks.json"
        lm_path.write_text(json.dumps(lm_map), encoding="utf-8")

        rc_m, out_m, err_m = run_cli(
            LIVE2D_DIR / "build_morph.py",
            [
                "--character-dir", str(md),
                "--bbox", f"0,0,{bw},{bh}",
                "--views", ",".join(view_args),
                "--landmarks", str(lm_path),
                "--grid", "52x56",
                "--tps-smoothing", "0.25",
                "--tps-only",
            ],
        )
        assert rc_m == 0 and "Traceback" not in err_m, err_m
        mrep = json.loads(out_m)
        assert mrep["ok"] is True
        assert mrep["grid"] == [52, 56]
        assert abs(float(mrep["tpsSmoothing"]) - 0.25) < 1e-6
        for vn in ("left", "right", "up", "down"):
            assert mrep["views"][vn]["flowMethod"] == "tps", mrep["views"][vn]
            assert mrep["views"][vn]["minJacobianDet"] > 0, mrep["views"][vn]
        for dk in ("left+up", "left+down", "right+up", "right+down"):
            assert dk in mrep["diagonals"] and mrep["diagonals"][dk]["minJacobianDet"] > 0, mrep["diagonals"]
        assert mrep["earVerifyStrip"] == {
            "directions": ["left", "right", "up", "down"],
            "zoom": 3,
            "includedInVerifySheet": True,
        }
        verify_png = Path(mrep["verifySheet"])
        assert verify_png.is_file()
        with Image.open(verify_png) as v_im:
            assert v_im.width == bw * 3
            assert v_im.height > bh * 4 + 40, f"expected ear 3x verify strip appended below 4 rows, got h={v_im.height}"

    # ================= 3. P1-5: dark-outline 1px dehalo + decoupled postFeather + --only byte-level bbox =================
    # 3a. Direct k2d_imaging.dehalo_white_outer_edge on outermost 1px rgba(118,98,108,255) burr + 2px dark wine-red outline
    direct = np.zeros((16, 18, 4), dtype=np.uint8)
    direct[2:14, 2:16] = [118, 98, 108, 255]   # outermost 1px gray-purple burr (lum=105.1 in 65..140)
    direct[3:13, 3:15] = [40, 12, 20, 255]     # 2px dark wine-red outline
    direct[5:11, 5:13] = [246, 178, 196, 255]  # interior pink fill
    direct[7, 13] = [118, 98, 108, 255]        # 2px-deep pixel (NOT strict 1px!) -> must stay untouched
    prot_mask = np.zeros((16, 18), dtype=bool)
    prot_mask[2, :] = True                     # top rim protected -> must stay untouched
    d_clean, d_cnt = k2d_mod.dehalo_white_outer_edge(direct, protect_mask=prot_mask)
    assert d_cnt > 0
    assert tuple(int(v) for v in d_clean[7, 2, :3]) == (40, 12, 20)
    assert 150 <= int(d_clean[7, 2, 3]) <= 175, int(d_clean[7, 2, 3])
    assert tuple(int(v) for v in d_clean[2, 8]) == (118, 98, 108, 255), "protect_mask rim must be exempt"
    assert tuple(int(v) for v in d_clean[7, 13]) == (118, 98, 108, 255), "2px-deep pixel must stay untouched"
    assert np.array_equal(d_clean[5:11, 5:13], direct[5:11, 5:13]), "inner pink fill must have 0 pixels modified"
    # Second pass is idempotent (0 additional pixels modified)
    d_clean2, d_cnt2 = k2d_mod.dehalo_white_outer_edge(d_clean, protect_mask=prot_mask)
    assert d_cnt2 == 0 and np.array_equal(d_clean2, d_clean)

    # 3b. End-to-end white-bg pink sleeve with 32px elbow postFeather + --only byte-level bbox invariance
    with tempfile.TemporaryDirectory(prefix="mgem_v3_postfeather_") as td:
        pd_dir = Path(td)
        (pd_dir / "generated").mkdir()
        h, w = 140, 100
        pink = np.array([235, 165, 185], dtype=np.uint8)
        ink = np.array([40, 12, 20], dtype=np.uint8)
        burr = np.array([135, 118, 126], dtype=np.uint8)  # lum=124.0 in 65..140; survives white decontam at lum~69.2

        # White-bg pink sleeve with 2px dark wine-red outline + 1px outermost gray-purple burr
        wb = np.full((h, w, 3), 255, dtype=np.uint8)
        wb[19:121, 19:81] = burr   # outermost 1px gray-purple burr
        wb[20:120, 20:80] = ink    # 2px dark wine-red outline
        wb[22:118, 22:78] = pink   # solid pink sleeve fill
        Image.fromarray(wb, "RGB").save(str(pd_dir / "generated" / "sleeve.png"), format="PNG")

        # Confirm baseline bug: pre-decontaminating a 32px feathered pink ramp darkens pink luma by > 20!
        ramp_y = np.mgrid[0:h, 0:w][0].astype(np.float32)
        t_ramp = np.clip((ramp_y - 78.0) / 32.0, 0.0, 1.0)
        fade = 1.0 - (t_ramp * t_ramp * (3.0 - 2.0 * t_ramp))
        pre_alpha = k2d_mod.extract_fg_alpha(wb, 244) * fade
        pre_rgba = k2d_mod.make_rgba(wb, pre_alpha, decontaminate=True)
        pink_luma = 0.299 * 235 + 0.587 * 165 + 0.114 * 185
        pre_mid = pre_rgba[94, 50, :3].astype(np.float32)
        pre_luma = float(0.299 * pre_mid[0] + 0.587 * pre_mid[1] + 0.114 * pre_mid[2])
        assert pink_luma - pre_luma > 20.0, f"expected legacy pre-decontam darkening > 20, got {pink_luma - pre_luma:.2f}"

        plan = {
            "sources": {"sleeve": "generated/sleeve.png"},
            "defaults": {"pad": 2, "decontaminate": True},
            "layers": [
                {
                    "id": "sleeve_upper",
                    "source": "sleeve",
                    "postFeather": {"type": "linear", "edge": "bottom", "cut": 110, "px": 32, "easing": "smooth"},
                },
                {
                    "id": "eyelid_skin_r",
                    "source": "sleeve",
                    "mask": {"type": "rect", "x": 30, "y": 30, "w": 24, "h": 24},
                },
            ],
        }
        (pd_dir / "cut_plan.json").write_text(json.dumps(plan), encoding="utf-8")
        manual_eyelid_bbox = {"x": 31, "y": 29, "width": 27, "height": 33}
        rig_init = {
            "characterId": "pf-test",
            "canvas": {"width": w, "height": h},
            "layers": [
                {"id": "sleeve_upper", "src": "layers/sleeve_upper.png", "zIndex": 1, "bbox": {"x": 0, "y": 0, "width": 1, "height": 1}},
                {"id": "eyelid_skin_r", "src": "layers/eyelid_skin_r.png", "zIndex": 2, "bbox": dict(manual_eyelid_bbox)},
            ],
        }
        (pd_dir / "rig.json").write_text(json.dumps(rig_init, indent=2), encoding="utf-8")

        rc_pf, out_pf, err_pf = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(pd_dir), "--plan", str(pd_dir / "cut_plan.json"), "--only", "sleeve_upper", "--update-rig"],
        )
        assert rc_pf == 0 and "Traceback" not in err_pf, err_pf
        pf_rep = json.loads(out_pf)
        assert pf_rep["ok"] is True
        assert pf_rep["rigUpdated"] == ["sleeve_upper"]
        s_rep = pf_rep["layers"][0]
        assert s_rep.get("postFeatherApplied") is True
        assert s_rep.get("whiteEdgeDehaloPx", 0) > 0, s_rep

        # Load sliced sleeve back onto full canvas coordinates
        with Image.open(pd_dir / "layers" / "sleeve_upper.png") as sl_im:
            sl_img = np.asarray(sl_im.convert("RGBA"), dtype=np.uint8)
        sb = s_rep["bbox"]
        full_sl = np.zeros((h, w, 4), dtype=np.uint8)
        x0, y0 = max(0, sb["x"]), max(0, sb["y"])
        x1, y1 = min(w, sb["x"] + sb["width"]), min(h, sb["y"] + sb["height"])
        full_sl[y0:y1, x0:x1] = sl_img[y0 - sb["y"] : y1 - sb["y"], x0 - sb["x"] : x1 - sb["x"]]

        # (a) 32px elbow feather ramp tapers alpha smoothly while pink RGB luma shift < 3 (zero dark-pink band!)
        assert 100 <= int(full_sl[94, 50, 3]) <= 155, f"expected ~50% feathered alpha at mid-ramp, got {full_sl[94, 50, 3]}"
        assert int(full_sl[60, 50, 3]) == 255 and int(full_sl[112, 50, 3]) == 0
        for fy in range(82, 108, 4):
            px = full_sl[fy, 50, :3].astype(np.float32)
            luma_fy = float(0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2])
            assert abs(luma_fy - pink_luma) < 3.0, f"postFeather darkened pink at y={fy}: luma={luma_fy:.2f} vs {pink_luma:.2f}"

        # (b) Outermost 1px gray-purple burr along side outline (x=19, y=50) cleared to dark wine-red (luma over #141A28 < 65)
        edge_px = full_sl[50, 19]
        assert tuple(int(v) for v in edge_px[:3]) == (40, 12, 20), f"expected dark wine-red outer edge, got {edge_px}"
        ea = float(edge_px[3]) / 255.0
        comp_luma = 0.299 * (edge_px[0] * ea + 20 * (1 - ea)) + 0.587 * (edge_px[1] * ea + 26 * (1 - ea)) + 0.114 * (edge_px[2] * ea + 40 * (1 - ea))
        assert comp_luma < 65.0, f"expected cleaned outer burr luma < 65 over #141A28, got {comp_luma:.2f}"
        # Interior pink sleeve untouched
        assert tuple(int(v) for v in full_sl[50, 50]) == (235, 165, 185, 255)

        # (c) --only sleeve_upper left untouched eyelid_skin_r bbox byte-for-byte intact in rig.json
        rig_after = json.loads((pd_dir / "rig.json").read_text(encoding="utf-8"))
        eye_after = next(l for l in rig_after["layers"] if l["id"] == "eyelid_skin_r")["bbox"]
        assert json.dumps(eye_after, sort_keys=True) == json.dumps(manual_eyelid_bbox, sort_keys=True)

    # ================= 4. Chroma Key (#0000FF/#00FF00/#FF00FF/auto) + Despill & head->hat childPerspectiveSync =================
    with tempfile.TemporaryDirectory(prefix="mgem_v3_chroma_") as td:
        cd = Path(td)
        (cd / "generated").mkdir()
        ch, cw = 120, 120
        # Pure blue #0000FF backdrop with pure-white hat (255,255,255), 1px 50% blue-mixed rim (128,128,255),
        # interior blue gem (0,0,255) that must stay opaque (not connected to border!), and a trapped blue pocket inside cavityRois.
        blue_src = np.zeros((ch, cw, 3), dtype=np.uint8)
        blue_src[:, :] = (0, 0, 255)
        blue_src[19:101, 19:101] = (128, 128, 255)  # 50% anti-aliased white+blue rim
        blue_src[20:100, 20:100] = (255, 255, 255)  # pure white hat
        blue_src[40:56, 40:56] = (0, 0, 255)        # enclosed blue gem (outside cavityRois -> MUST stay opaque!)
        blue_src[72:88, 72:88] = (0, 0, 255)        # trapped blue ribbon hole (inside cavityRois -> MUST punch transparent!)
        Image.fromarray(blue_src, "RGB").save(str(cd / "generated" / "white_hat_blue.png"), format="PNG")

        # Pure green #00FF00 backdrop with pure-white ribbon + 50% green AA rim
        green_src = np.zeros((ch, cw, 3), dtype=np.uint8)
        green_src[:, :] = (0, 255, 0)
        green_src[24:96, 24:96] = (128, 255, 128)
        green_src[25:95, 25:95] = (255, 255, 255)
        Image.fromarray(green_src, "RGB").save(str(cd / "generated" / "white_ribbon_green.png"), format="PNG")

        cplan = {
            "sources": {
                "hat_blue": "generated/white_hat_blue.png",
                "rib_green": "generated/white_ribbon_green.png",
            },
            "defaults": {"pad": 0, "decontaminate": True},
            "layers": [
                {
                    "id": "hat",
                    "source": "hat_blue",
                    "bgMode": "chroma",
                    "bgColor": "#0000FF",
                    "punchCavities": True,
                    "cavityMinArea": 32,
                    "cavityRois": [[68, 68, 92, 92]],
                },
                {
                    "id": "ribbon_white",
                    "source": "rib_green",
                    "bgMode": "chroma",
                    "bgColor": "auto",
                },
            ],
        }
        (cd / "cut_plan.json").write_text(json.dumps(cplan), encoding="utf-8")
        rc_ck, out_ck, err_ck = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(cd), "--plan", str(cd / "cut_plan.json")],
        )
        assert rc_ck == 0 and "Traceback" not in err_ck, err_ck
        ck_rep = json.loads(out_ck)
        assert ck_rep["ok"] is True
        by_ck = {r["id"]: r for r in ck_rep["layers"]}
        assert by_ck["hat"]["bgMode"] == "chroma" and by_ck["hat"]["bgColor"] == "#0000FF"
        assert by_ck["hat"]["cavitiesPunched"] == 1
        assert by_ck["ribbon_white"]["bgMode"] == "chroma" and by_ck["ribbon_white"]["bgColor"] == "#00FF00"

        def _load_full(lid: str) -> np.ndarray:
            b = by_ck[lid]["bbox"]
            with Image.open(cd / "layers" / f"{lid}.png") as im:
                arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            full = np.zeros((ch, cw, 4), dtype=np.uint8)
            full[b["y"] : b["y"] + b["height"], b["x"] : b["x"] + b["width"]] = arr
            return full

        hat_full = _load_full("hat")
        assert int(hat_full[5, 5, 3]) == 0, "blue backdrop must be transparent"
        assert tuple(int(v) for v in hat_full[30, 30]) == (255, 255, 255, 255), "pure white hat interior intact"
        assert tuple(int(v) for v in hat_full[48, 48]) == (0, 0, 255, 255), "interior blue gem must stay opaque & untouched"
        assert int(hat_full[80, 80, 3]) == 0, "trapped blue pocket inside cavityRois must be punched transparent"
        # Anti-aliased 50% white+blue rim at (19, 50): smooth semi-transparent alpha & despilled white RGB (no blue halo!)
        rim_px = hat_full[50, 19]
        assert 90 <= int(rim_px[3]) <= 165, f"expected smooth AA alpha on blue-screen rim, got {rim_px}"
        assert int(rim_px[2]) - max(int(rim_px[0]), int(rim_px[1])) <= 8, f"expected despilled white rim, got {rim_px}"

        rib_full = _load_full("ribbon_white")
        assert int(rib_full[5, 5, 3]) == 0
        assert tuple(int(v) for v in rib_full[50, 50]) == (255, 255, 255, 255)
        g_rim = rib_full[50, 24]
        assert 90 <= int(g_rim[3]) <= 165 and int(g_rim[1]) - max(int(g_rim[0]), int(g_rim[2])) <= 8, g_rim

        # Invalid chroma color raises clean PlanError
        bad_cplan = {"sources": {"hat_blue": "generated/white_hat_blue.png"}, "layers": [
            {"id": "hat", "source": "hat_blue", "bgMode": "chroma", "bgColor": "not-a-color"}
        ]}
        (cd / "bad_chroma.json").write_text(json.dumps(bad_cplan), encoding="utf-8")
        rc_bc, out_bc, err_bc = run_cli(
            LIVE2D_DIR / "slice_layers.py",
            ["--character-dir", str(cd), "--plan", str(cd / "bad_chroma.json")],
            expect_ok=False,
        )
        assert rc_bc == 1 and "Traceback" not in err_bc and json.loads(out_bc)["ok"] is False

    # head -> hat child bone missing inheritPerspective triggers childPerspectiveSync in audit_rig --strict-stability
    with tempfile.TemporaryDirectory(prefix="mgem_v3_hat_sync_") as td:
        hd = Path(td)
        (hd / "layers").mkdir()
        px_img = np.zeros((16, 16, 4), dtype=np.uint8)
        px_img[:, :, :3] = (220, 200, 190)
        px_img[:, :, 3] = 255
        hat_rig = json.loads(json.dumps(tpl))
        for l in hat_rig["layers"]:
            l["bbox"] = {"x": 8, "y": 8, "width": 16, "height": 16}
            l["src"] = f"layers/{l['id']}.png"
        hat_rig["bones"].append({
            "id": "hat", "name": "Hat", "parentId": "head", "pivot": {"x": 768, "y": 240}, "bindings": [],
        })
        hat_rig["layers"].append({
            "id": "hat", "cubismId": "ArtMeshHat", "name": "Hat", "group": "Headwear",
            "src": "layers/hat.png", "zIndex": 145, "depth": 0.75,
            "bbox": {"x": 8, "y": 8, "width": 16, "height": 16}, "pivot": {"x": 768, "y": 240},
            "boneId": "hat", "meshGrid": [4, 4], "defaultVisible": True, "bindings": [],
        })
        for l in hat_rig["layers"]:
            Image.fromarray(px_img, "RGBA").save(str(hd / l["src"]), format="PNG")
        (hd / "rig.json").write_text(json.dumps(hat_rig, indent=2), encoding="utf-8")
        rc_hb, out_hb, err_hb = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(hd), "--strict-stability", "--no-write", "--json"],
            expect_ok=False,
        )
        assert rc_hb == 1 and "Traceback" not in err_hb, err_hb
        sd_hb = json.loads(out_hb)["stabilityDiagnostics"]
        assert any(i["childBone"] == "hat" and i.get("headBone") == "head" for i in sd_hb["childPerspectiveSync"]["issues"]), sd_hb["childPerspectiveSync"]

        # Adding inheritPerspective: True to hat bone restores 0 warnings
        hat_rig["bones"][-1]["inheritPerspective"] = True
        (hd / "rig.json").write_text(json.dumps(hat_rig, indent=2), encoding="utf-8")
        rc_hg, out_hg, _ = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(hd), "--strict-stability", "--no-write", "--json"],
        )
        assert rc_hg == 0 and json.loads(out_hg)["stabilityDiagnostics"]["warningCount"] == 0

    print("  PASS v3 follow-up: neck+hat childPerspectiveSync, chroma-key+despill, build_morph TPS smoothing/ear 3x strip, dark dehalo + postFeather + --only")
    return {
        "neckAndHatPerspectiveGuard": True,
        "chromaKeyDespill": ["#0000FF", "#00FF00"],
        "tpsSmoothing52x56MinDetPositive": True,
        "earVerifyStripDirs": ["left", "right", "up", "down"],
        "postFeatherLumaDelta": "<3",
        "darkOutlineDehaloCleared": True,
    }


def test_psd_direct_import_and_guards() -> dict:
    """[13/13] Direct artist layered-PSD import -> straight RGBA + starter rig -> 100/100 strict audit + security guards."""
    print("[13/13] Testing import_psd_layers.py direct PSD unpacking, clip/blend/rig fidelity & security guards ...")
    from psd_tools import PSDImage
    from psd_tools.api.layers import Group, PixelLayer
    from psd_tools.constants import BlendMode, Compression, Tag
    import import_psd_layers  # noqa: E402

    cw, ch = 512, 640

    def _solid_im(w: int, h: int, rgba: tuple[int, int, int, int]) -> Image.Image:
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[:, :] = rgba
        return Image.fromarray(arr, "RGBA")

    def _add_pl(parent, name: str, left: int, top: int, im: Image.Image, *,
                visible: bool = True, opacity: int = 255, blend=BlendMode.NORMAL, clipping: bool = False):
        ascii_name = name if name.isascii() else "layer"
        pl = PixelLayer.frompil(im, parent, name=ascii_name, top=top, left=left, compression=Compression.RLE)
        if not name.isascii():
            # Match real Photoshop / CSP Unicode layer name block (`luni`)
            pl._record.tagged_blocks.set_data(Tag.UNICODE_LAYER_NAME, name)
        pl.visible = visible
        pl.opacity = opacity
        pl.blend_mode = blend
        if clipping:
            pl.clipping = True
        return pl

    with tempfile.TemporaryDirectory(prefix="mgem_psd_import_") as td:
        tdir = Path(td)
        psd_path = tdir / "artist_sample.psd"
        psd = PSDImage.new(mode="RGBA", size=(cw, ch), color=(0, 0, 0, 0), depth=8)

        # Hidden reference layer (must be auto-skipped by default) & empty layer
        _add_pl(psd, "reference_guide", 0, 0, _solid_im(32, 32, (200, 200, 200, 255)), visible=False)
        _add_pl(psd, "empty_layer", 10, 10, _solid_im(16, 16, (0, 0, 0, 0)), visible=True)

        # Bottom-to-top grouped artist hierarchy mixing Chinese + English names
        g_hair_b = Group.new(psd, name="Hair_Back", open_folder=True)
        _add_pl(g_hair_b, "后发", 116, 56, _solid_im(280, 340, (68, 60, 96, 255)))

        g_body = Group.new(psd, name="Body", open_folder=True)
        _add_pl(g_body, "arm_r_upper", 110, 310, _solid_im(72, 160, (190, 160, 210, 255)))
        _add_pl(g_body, "torso", 160, 300, _solid_im(192, 240, (210, 185, 225, 255)))
        _add_pl(g_body, "脖子", 224, 248, _solid_im(64, 72, (240, 208, 190, 255)))
        _add_pl(g_body, "arm_l_upper", 330, 310, _solid_im(72, 160, (190, 160, 210, 255)))

        g_face = Group.new(psd, name="Face", open_folder=True)
        _add_pl(g_face, "脸", 164, 96, _solid_im(184, 176, (246, 218, 200, 255)))
        _add_pl(g_face, "blush", 184, 196, _solid_im(144, 24, (236, 140, 146, 255)), opacity=180, blend=BlendMode.MULTIPLY)

        # Eyes_L with native PSD clipping mask (iris clipped to sclera) + hidden closed eye
        g_eye_l = Group.new(psd, name="Eyes_L", open_folder=True)
        _add_pl(g_eye_l, "eye_l_white", 272, 164, _solid_im(44, 28, (250, 250, 252, 255)))
        _add_pl(g_eye_l, "eye_l_iris", 282, 166, _solid_im(24, 24, (196, 152, 54, 255)), clipping=True)
        _add_pl(g_eye_l, "eye_l_highlight", 290, 170, _solid_im(8, 8, (255, 255, 255, 255)))
        _add_pl(g_eye_l, "eye_l_lash", 270, 158, _solid_im(48, 10, (56, 40, 44, 255)))
        _add_pl(g_eye_l, "eye_l_closed", 270, 176, _solid_im(48, 8, (56, 40, 44, 255)), visible=False)

        g_eye_r = Group.new(psd, name="Eyes_R", open_folder=True)
        _add_pl(g_eye_r, "eye_r_white", 196, 164, _solid_im(44, 28, (250, 250, 252, 255)))
        _add_pl(g_eye_r, "eye_r_iris", 206, 166, _solid_im(24, 24, (196, 152, 54, 255)), clipping=True)
        _add_pl(g_eye_r, "eye_r_highlight", 214, 170, _solid_im(8, 8, (255, 255, 255, 255)))
        _add_pl(g_eye_r, "eye_r_lash", 194, 158, _solid_im(48, 10, (56, 40, 44, 255)))
        _add_pl(g_eye_r, "eye_r_closed", 194, 176, _solid_im(48, 8, (56, 40, 44, 255)), visible=False)

        g_mouth = Group.new(psd, name="Mouth", open_folder=True)
        _add_pl(g_mouth, "brow_r", 192, 142, _solid_im(50, 8, (74, 56, 62, 255)))
        _add_pl(g_mouth, "brow_l", 270, 142, _solid_im(50, 8, (74, 56, 62, 255)))
        _add_pl(g_mouth, "mouth_closed", 236, 224, _solid_im(40, 8, (150, 84, 88, 255)))
        _add_pl(g_mouth, "mouth_open", 234, 220, _solid_im(44, 22, (168, 72, 84, 255)), visible=False)

        g_hair_f = Group.new(psd, name="Hair_Front", open_folder=True)
        _add_pl(g_hair_f, "前发", 156, 76, _solid_im(200, 96, (92, 82, 126, 255)))

        psd.save(str(psd_path))

        # 1. Default import (--base-image)
        char_dir = tdir / "imported-char"
        rc_imp, out_imp, err_imp = run_cli(
            LIVE2D_DIR / "import_psd_layers.py",
            ["--psd", str(psd_path), "--character-dir", str(char_dir), "--character-id", "imported-char", "--base-image"],
        )
        assert rc_imp == 0 and "Traceback" not in err_imp, err_imp
        rep = json.loads(out_imp)
        assert rep["ok"] is True
        assert "reference_guide" in rep["skippedReference"], rep["skippedReference"]
        assert "empty_layer" in rep["skippedEmpty"], rep["skippedEmpty"]
        assert rep["baseImage"] == "generated/base_neutral.png"
        assert (char_dir / "generated/base_neutral.png").is_file()

        rig = json.loads((char_dir / "rig.json").read_text(encoding="utf-8"))
        by_id = {l["id"]: l for l in rig["layers"]}
        for expected_id in (
            "hair_back", "torso", "neck", "face_base", "blush",
            "eye_l_white", "eye_l_iris", "eye_l_highlight", "eye_l_lash", "eye_l_closed",
            "eye_r_white", "eye_r_iris", "eye_r_highlight", "eye_r_lash", "eye_r_closed",
            "brow_l", "brow_r", "mouth_closed", "mouth_open", "hair_front",
            "arm_l_upper", "arm_r_upper",
        ):
            assert expected_id in by_id, f"missing imported layer {expected_id}: {sorted(by_id)}"
        assert by_id["eye_l_iris"].get("clipTo") == "eye_l_white"
        assert by_id["eye_r_iris"].get("clipTo") == "eye_r_white"
        assert by_id["blush"].get("blendMode") == "multiply"
        assert 0.65 < float(by_id["blush"].get("defaultOpacity", 1.0)) < 0.75
        assert by_id["eye_l_closed"]["defaultVisible"] is True
        assert by_id["mouth_open"]["defaultVisible"] is True
        # Verify transparent bleed padded border has foreground RGB instead of black (0,0,0)
        with Image.open(char_dir / "layers/face_base.png") as im_f:
            arr_f = np.asarray(im_f.convert("RGBA"), dtype=np.uint8)
        assert int(arr_f[0, 0, 3]) == 0 and int(arr_f[0, 0, 0]) > 200, f"expected transparent RGB bleed on pad pixel, got {arr_f[0, 0]}"

        # 2. Pack Cubism PSD + run audit_rig --strict --strict-stability -> MUST score 100/100 with 0 stability warnings!
        rc_pk, out_pk, err_pk = run_cli(
            LIVE2D_DIR / "pack_cubism_psd.py",
            ["--character-dir", str(char_dir), "--no-composite"],
        )
        assert rc_pk == 0 and "Traceback" not in err_pk, err_pk
        assert json.loads(out_pk)["ok"] is True

        rc_au, out_au, err_au = run_cli(
            LIVE2D_DIR / "audit_rig.py",
            ["--character-dir", str(char_dir), "--strict", "--strict-stability", "--json"],
        )
        assert rc_au == 0 and "Traceback" not in err_au, f"audit failed rc={rc_au} out={out_au} err={err_au}"
        man = json.loads(out_au)
        assert man["cubismAudit"]["score"] == 100, man["cubismAudit"]
        assert man["stabilityDiagnostics"]["warningCount"] == 0, man["stabilityDiagnostics"]

        # 3. Overwrite protection (without --overwrite must fail cleanly and leave rig.json untouched)
        rc_ov1, out_ov1, err_ov1 = run_cli(
            LIVE2D_DIR / "import_psd_layers.py",
            ["--psd", str(psd_path), "--character-dir", str(char_dir)],
            expect_ok=False,
        )
        assert rc_ov1 == 1 and "Traceback" not in err_ov1 and json.loads(out_ov1)["ok"] is False

        # 4. --skip-hidden skips all hidden layers (including eye_*_closed, mouth_open, reference_guide)
        skip_dir = tdir / "skip-hidden-char"
        rc_sk, out_sk, err_sk = run_cli(
            LIVE2D_DIR / "import_psd_layers.py",
            ["--psd", str(psd_path), "--character-dir", str(skip_dir), "--skip-hidden"],
        )
        assert rc_sk == 0 and "Traceback" not in err_sk, err_sk
        rep_sk = json.loads(out_sk)
        sk_ids = {r["id"] for r in rep_sk["layers"]}
        assert "eye_l_closed" not in sk_ids and "mouth_open" not in sk_ids
        assert "reference_guide" in rep_sk["skippedHidden"] and "eye_l_closed" in rep_sk["skippedHidden"]

        # 5. Security guards: bad characterId, oversized canvas/layers, path traversal
        for bad_cid in ("../escape", "bad/name", "a:b", "CON", ""):
            rc_bad, out_bad, err_bad = run_cli(
                LIVE2D_DIR / "import_psd_layers.py",
                ["--psd", str(psd_path), "--character-dir", str(tdir / "bad-cid"), "--character-id", bad_cid],
                expect_ok=False,
            )
            assert rc_bad == 1 and "Traceback" not in err_bad and json.loads(out_bad)["ok"] is False, (bad_cid, out_bad)

        for bad_w, bad_h in ((30001, 64), (8192, 8192), (0, 100)):
            try:
                import_psd_layers._check_size(bad_w, bad_h, "test")
                raise AssertionError(f"Expected ValueError for {bad_w}x{bad_h}")
            except ValueError:
                pass
        try:
            import_psd_layers._safe_child_path(char_dir, "../escape.json")
            raise AssertionError("Expected ValueError for path traversal")
        except ValueError:
            pass

        # Corrupt / non-PSD input returns clean JSON error without traceback
        bad_psd = tdir / "corrupt.psd"
        bad_psd.write_bytes(b"NOT_A_VALID_PSD_HEADER_12345")
        rc_corrupt, out_corrupt, err_corrupt = run_cli(
            LIVE2D_DIR / "import_psd_layers.py",
            ["--psd", str(bad_psd), "--character-dir", str(tdir / "corrupt-out")],
            expect_ok=False,
        )
        assert rc_corrupt == 1 and "Traceback" not in err_corrupt and json.loads(out_corrupt)["ok"] is False, out_corrupt

        print(
            f"  PASS import_psd_layers: layers={rep['layerCount']}, groups={rep['groupCount']}, "
            f"clips={rep['clipMaskCount']}, audit=100/100, stabilityWarnings=0, securityGuards=OK"
        )
        return {
            "importedLayers": rep["layerCount"],
            "clipMaskCount": rep["clipMaskCount"],
            "auditScore": man["cubismAudit"]["score"],
            "stabilityWarnings": man["stabilityDiagnostics"]["warningCount"],
            "skipHiddenCount": len(rep_sk["skippedHidden"]),
            "securityGuardsPassed": True,
        }


if __name__ == "__main__":
    sys.exit(main())

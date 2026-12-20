# Third-Party Notices

MorphoGem bundles or depends on the following open-source libraries under permissive licenses:

## 1. three.js (`public/vendor/three.module.js` and loaders/controls)
- **License**: MIT License (`public/vendor/THREE-LICENSE.txt`)
- **Copyright**: Copyright © 2010-2024 three.js authors
- **Homepage**: https://threejs.org/

## 2. fflate (`public/vendor/fflate.module.js`)
- **License**: MIT License (`public/vendor/FFLATE-LICENSE.txt`)
- **Copyright**: Copyright (c) 2023 Arjun Barrett
- **Homepage**: https://github.com/101arrowz/fflate

## 3. Electron & electron-updater (Desktop runtime dependencies via npm)
- **License**: MIT License
- **Homepage**: https://www.electronjs.org/

## 4. @modelcontextprotocol/sdk & playwright-core (`tripo_mcp` dependencies via npm)
- **License**: MIT License / Apache License 2.0
- **Homepage**: https://modelcontextprotocol.io/ | https://playwright.dev/

## 5. MediaPipe Tasks Vision & Face Landmarker (`public/vendor/mediapipe/`)
- **License**: Apache License 2.0 (`public/vendor/mediapipe/LICENSE-APACHE-2.0.txt`)
- **Copyright**: Copyright © Google LLC
- **Homepage**: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- **Offline Bundle Reference**: Packaged offline assets matching `rotejin/Keshin2D` (`vendor/mediapipe/`, verified via `SHASUMS256.txt`).

## 6. 2.5D Live2D Rig Contract & Workflow Inspirations
- **Kinetic2D (`leozanee/kinetic2d-skill`, `leozanee/kinetic2d-studio`)** — MIT License: Rig Contract v1.0 schema, pixel-locked multi-pass layer slicing, multi-view optical-flow morphing, dynamic 2.5D lighting, and Cubism-grouped PSD workflow inspiration.
- **Keshin2D (`rotejin/Keshin2D`)** — MIT License: Zero-build native WebGL2 2D avatar rendering patterns, offline MediaPipe face tracking, formant lipsync, dynamic cast shadows, and OBS transparent streaming UX inspiration.
- **Whitebox Live2D (`whiteboxlab/whitebox-live2d`)** — MIT License: Dual-mode native-RGBA / pure-white layer protocol, fake checkerboard background interception, sclera purification, 17-to-36 symmetric left/right connected-component splitting, `eyelid_skin` curtain layering, exterior-locked ECC expression diff extraction, PSD2Live canonical flat naming & VTS workflow, zero-dependency headless CDP 9-grid QA methodology, and Live2D 16-term troubleshooting lexicon.
- **img2live2d-skill (`youngstudent2/img2live2d-skill`)** — MIT License: Clean-room conceptual inspiration for pixel-contribution layer reverse lookup, 4-value exclusive ownership masks (`0` ignore / `1` owner-only / `2` clean / `3` no-double-cover) and bad-frame regression replay methodology. No source code or character assets were copied.
- **live2d-from-image (`shino369/live2d-from-image`)** — MIT License: Clean-room conceptual inspiration for multi-layer overlap heatmaps (`overlap.png` stack-depth coloring) and dynamic mesh triangle inversion diagnostics. No source code or character assets were copied.
- **lobe-live2d-editor (`lobehub/lobe-live2d-editor`)** — MIT License: Clean-room conceptual inspiration for brow/eyelash see-through-bangs secondary rendering, layer Solo / opacity preview, and slider double-click reset interaction. No source code or character assets were copied.
- **image2live2d (`Wzhang3912/image2live2d`)** — Apache License 2.0: Clean-room conceptual inspiration for the character capability self-check report (`capabilityReport`: real capabilities vs. graceful fallbacks). No source code or character assets were copied.
- **Live2D Forge (`pengx17/live2d-forge`)** — MIT License (Copyright (c) 2026 Peng Xiao): Clean-room conceptual inspiration for EDT visible-pixel restoration (`restore_visible_from_orig`), isotropic EDT underlap seam extension (`extend_underlap_edt`), foreground-imprint correlation, unoccluded brushwork/dark-inflation and jawline/back-hair fidelity audits (`fidelityDiagnostics`), zero-AI procedural EDT surface-normal & hair-flow baking (`--bake-surface`), decoupled spherical eye parallax with damped catchlight lag, dual light/dark backdrop solo QA inspection (`qa_solo_inspection.png`), and the zero-history blind visual review protocol. No source code or character assets were copied.

## 7. Optional External CLI Integrations (Not Bundled)
- **PSD2Live (`tsunehimatoi/psd2live`)**
  - **License**: **GPL-3.0** (external third-party tool; separate from MorphoGem's MIT License)
  - **Official Download URL**: https://github.com/tsunehimatoi/psd2live/releases
  - **Zero GPL Code/Binaries in Repository & Installers**: MorphoGem's Git repository and distributed installers (`MorphoGem-Setup-*.exe`, etc.) contain **zero GPL-3.0 source code or binaries** and do **not** bundle or redistribute `psd2live`.
  - **On-demand installation** — Studio lets users download a release from GitHub or import a local official archive with its original filename (`.zip`, `.tar.gz`, or `.tgz`, up to 512 MiB). Both paths require network access to the official release and its `SHA256SUMS.txt`. A missing entry, unreachable checksum file, or digest mismatch stops installation before extraction. Studio checks the staged plugin layout before replacing a managed installation.
  - **Default packages** — Windows uses the portable ZIP without FFmpeg (~115 MB), Linux the architecture-specific full tarball (~121 MB), and macOS the headless tarball. The default managed location is `%LOCALAPPDATA%\MorphoGem\tools\psd2live\` on Windows and `~/.local/share/MorphoGem/tools/psd2live/` on Linux/macOS.
  - **Process isolation** — MorphoGem invokes PSD2Live as a separate process. By default it uses an explicitly configured executable or a verified managed installation. The `export --target vtube-studio` workflow targets `.moc3`, `.model3.json`, and `.vtube.json`. Legacy CLI output may require manual tracking setup. The Python exporter omits editable projects by default. Use `--include-cmo3` to request a separate `--target cmo3` export. If runtime compilation fails, MorphoGem provides the formatted PSD and instructions.
  - **Host-side processing** — To reduce creasing when the eyes half-close, separate the upper lashes (`eye_*_lash`), lower lashes (`eye_*_lower_lash`), and eyelid crease (`eye_*_crease`). MorphoGem enforces `ClampInput` and `ClampOutput` in existing `.vtube.json` files for head angles (±30/20/25), body angles (±10), gaze (±0.85), eye opening and jaw opening (0–1).

---

## Brand Illustration Attribution
- The Gemini-inspired anime character fan-art featured in `docs/images/morphogem-banner.jpg` and adapted into the MorphoGem chibi application icon is originally illustrated by **ZipZipPipe**, used with credit.

# Inverse Media Studio

**Closed-loop iterative inverse recreation across 3D World Scenes, Articulated Performers, and Differentiable Music Synthesis (PyTorch DDSP + MIDI + WebAudio), backed by a zero-CDN Three.js WebGL2 interactive studio and multi-engine export (Three.js, Blender Cycles, Godot 4).**

[![Interactive WebGL2 + WebAudio Studio](https://img.shields.io/badge/Interactive%20Studio-GitHub%20Pages-5ec2ff)](https://amarel-taylor-scott.github.io/inverse-media-studio/)
[![License: MIT](https://img.shields.io/badge/License-MIT-39d98a.svg)](LICENSE)
[![Grid-Governed AST Gate](https://img.shields.io/badge/Zero%20Magic%20Literals-AST%20Verified-39d98a)](#architecture--conformance)

## What This Harness Does

Instead of one-shot guessing, **Inverse Media Studio** runs **closed-loop analysis-by-synthesis**: every candidate 3D scene, articulated performer rig, or synthesized audio mix is rendered, quantitatively compared against the real reference media, mutated along bounded refinement axes, and promoted through a deterministic `GridLedger` only when residual error drops.

| Track | Input | Closed-Loop Critic & Optimizer | Outputs |
|---|---|---|---|
| **1. World & Sci-Fi Scene Loop** (`src/scene_inverse_loop.py`) | Real `.mp4`/`.webm` environment, architecture, or orbiting scan | Headless Playwright Three.js WebGL2 renderer + L1, PSNR (dB), SSIM, chroma, Sobel edge IoU, and horizon-zone residual loop | Editable Three.js ES module, Blender Cycles `bpy` script, Godot 4 `.tscn`, `scene_blueprint.json`, convergence + heatmap PNG |
| **2. Articulated Performer & Dance Loop** (`src/performer_inverse_loop.py`) | Real handheld `.mp4`/`.webm` dance, sports, action, or locomotion clip | 2D FFT camera stabilization + silhouette segmentation + headless Three.js articulated rig optimization (Silhouette IoU, centroid error, chroma, motion) | Animated Three.js performer blueprint, convergence + residual heatmap PNG, look-transfer & stage variations |
| **3. Iterative Music Inverse Synth** (`src/music_inverse_loop.py`) | Real `.wav`/`.mp3`/`.mp4` audio track | HPSS harmonic/percussive split + BPM & onset extraction + polyphonic pitch contours + **PyTorch Differentiable DSP (`DDSP`)** autograd over Multi-Resolution STFT (`256/512/1024/2048`), log-magnitude, envelope, and spectral flux loss | Reconstructed stereo/mono `.wav` + stems, genuine binary **SMF Type-1 `.mid`**, zero-dependency browser WebAudio synth (Recreated + Original-Variation Remix modes), 4-panel spectrogram residual PNG |
| **4. Beat-Synced Audio-Visual Studio** (`index.html`) | Combined verified blueprints | Interactive zero-CDN Three.js WebGL2 + WebAudio studio with live iteration scrubbing (`Iter 0 -> Final`), look-transfer (`Photoreal PBR`, `Metallic Megastructure`, `Clay Sculpt`, `Wireframe`), and live beat-synced audio playback | Single-page static web app ready for local double-click or GitHub Pages |

## Quickstart (Runs Locally on CPU, Zero Paid APIs)

## Measured Local CPU Convergence Proof (v2.0)

Every number below comes directly from real local execution in `outputs/` (visual sheets embedded in [index.html](index.html)); see [REVERSE_ENGINEERING_TOOLKIT_INSPIRATION.md](docs/REVERSE_ENGINEERING_TOOLKIT_INSPIRATION.md) for the 16 open-source video and music reverse-engineering systems that inspired v2.0:

| Pipeline | Real Reference Media | Iter 0 / Step 0 | Final Iter / Step | Measured Improvement |
|---|---|---|---|---|
| **1. Scene Inverse Loop v2** (`Intrinsic PBR + Horizon Lock`) | `grand_canyon_summer_clouds.webm` (CC-BY/PD) | Loss `0.4307`, PSNR `9.06 dB`, SSIM `0.1337`, Chroma `0.2724` | Loss `0.2859`, PSNR `12.96 dB`, SSIM `0.6563`, Chroma `0.0087` | **-33.62% loss**, **4.91x SSIM**, **31.3x chroma match** |
| **2. Performer Inverse Loop v2** (`Dual-Pass G-Buffer Mask`) | `wild_fox_field_belarus.webm` (CC-BY-4.0) | Loss `0.5917`, G-Buffer IoU `0.0050`, Centroid Err `0.1839`, Chroma `0.2887` | Loss `0.4556`, G-Buffer IoU `0.1016`, Centroid Err `0.0530`, Chroma `0.0232` | **-23.00% loss**, **20.3x G-Buffer IoU**, **3.47x tighter centroid**, **12.4x chroma** |
| **3. PyTorch DDSP + GRAFX EQ Music Loop v2** | `fullband_120bpm_am_f_c_g.wav` (120 BPM drums + bass + Am-F-C-G chords + lead) | MR-STFT `2.9602`, Spec Conv `3.2823`, Env L1 `0.3668`, Cos `-0.0588` | MR-STFT `1.0892`, Spec Conv `0.7384`, Env L1 `0.0394`, Cos `0.7621` | **-63.20% MR-STFT loss**, **9.3x envelope match**, **120.97 BPM + A minor key recovered**, **46 MIDI notes + 15 drum hits**, learned 4-band GRAFX EQ |

```bash
# 1. Run mechanical AST conformance gates + PyTorch DDSP & multi-engine unit tests
python3 -m unittest discover -s tests -v

# 2. Run all three closed-loop inverse recreation pipelines on real video + audio
python3 src/run_studio_pipeline.py \
  --scene-video /path/to/world_scene.mp4 \
  --performer-video /path/to/performer_motion.mp4 \
  --music-audio /path/to/reference_track.wav \
  --scale-anchor-mm 125000.0 \
  --out-dir outputs

# 3. Rebuild the interactive zero-CDN browser studio
python3 src/build_interactive_studio.py
python3 -m http.server 8088
# Open http://127.0.0.1:8088/
```

## Millimeter-Grade Cloud GPU Escalation (`gpu/`)

Local CPU execution proves the complete closed-loop visual + acoustic refinement architecture and produces editable procedural Three.js/Blender/Godot/MIDI/WebAudio assets immediately. When you need **sub-millimeter to millimeter photometric reconstruction**, **world-space SMPL-X 4D dance avatars**, or **6-stem mastered studio mix separation**, run the included Colab / AWS EC2 GPU notebooks using the exact same blueprint contract:

1. `gpu/01_vggt_2dgs_millimeter_scene_loop.ipynb`: Sharp frame selection -> **VGGT** feed-forward camera & dense point map -> metric millimeter calibration (`--scale-anchor-mm`) -> **2DGS / `gsplat`** differentiable refinement -> Three.js `.splat` + `.glb`.
2. `gpu/02_gvhmr_smplx_4dgs_performer_loop.ipynb`: **GVHMR** world-space SMPL-X pose + **CoTracker3** + **SAM 2** masks -> relightable 4D Gaussian / rigged Three.js humanoid avatar with zero foot sliding.
3. `gpu/03_bsroformer_basicpitch_ddsp_music_loop.ipynb`: **BS-RoFormer / Demucs (`htdemucs_6s`)** 6-stem separation + **Basic Pitch** polyphonic MIDI + per-stem **PyTorch DDSP** synth/EQ/reverb fitting.

## Variations & Look-Transfer Built In

- **Metric Scale Calibration:** Pass `--scale-anchor-mm <span_mm>` to anchor coordinates to physical millimeters; omit it to explicitly mark outputs `uncalibrated_relative` (never faking absolute metric scale from uncalibrated monocular video).
- **Look-Transfer Modes:** Keep reconstructed geometry and choreography locked while switching materials live between `photoreal_pbr`, `monolith_metallic`, `clay_sculpt`, and `wireframe_telemetry`.
- **Multi-Engine Compilation:** One verified blueprint emits **Three.js ES modules**, **Blender Cycles Python (`bpy`)**, **Godot 4 `.tscn`**, **SMF Type-1 MIDI**, and **WebAudio JS**.
- **Original-Variation Music Remix Mode:** Flip the reconstructed score into a copyright-safe original variation (transposed scale, adjusted tempo, redesigned oscillator/filter timbre) directly inside the browser WebAudio engine.

## Honest Engineering Boundaries

- **Physical scale & occlusion:** Monocular video cannot recover absolute millimeters without at least one physical scale reference, nor can it measure unseen backsides without orbiting camera coverage.
- **Dense studio mixes & copyright:** Overlapping harmonics and mastering bus compression limit bit-exact dry-stem inversion on dense commercial mixes. Use exact audio recreation for your own recordings, CC0/public-domain/licensed material, or extracting reusable groove/timbre blueprints via Original-Variation mode.

## Architecture & Conformance

- **Grid-First Configuration (`config/inverse_media_grid.json` + `src/grid_ledger.py`):** Every tunable parameter lives inside a multi-dimensional `NodeGrid` with `ParameterBounds` clamping, boundary auto-expansion, and monotonic `GridLedger` lifecycle promotion (`represented -> applicable -> proposed -> dispatched -> evaluated -> verified -> promoted`).
- **Mechanical AST Conformance Gates (`tests/test_conformance_and_loops.py`):** Enforces zero magic numeric literals in operational modules under `src/`, domain-agnostic naming across all schemas and symbols, and zero private-path leaks.

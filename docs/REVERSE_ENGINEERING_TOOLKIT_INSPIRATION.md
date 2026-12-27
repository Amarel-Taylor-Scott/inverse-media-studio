# Open-Source Reverse-Engineering Music & Video Toolkit Guide

A curated architecture map of the leading open-source **video/3D reverse-engineering** and **music/audio reverse-engineering** systems, showing exactly what each solves, which ideas are already integrated natively into **Inverse Media Studio v2.0** (local CPU), and which plug into our **Cloud GPU escalation notebooks** (`gpu/`).

---

## Part 1: Reverse-Engineering Video, 3D Geometry, Motion & Lighting

| Tool / Project | Core Capability | How It Inspires Inverse Media Studio | Where Used |
|---|---|---|---|
| **Depth Anything 3 (DA3)** | Single feed-forward depth-ray transformer predicting camera poses, dense point clouds, and 3D Gaussians from arbitrary video frames (superseding VGGT on speed/consistency) | Replaces slow COLMAP SfM as our primary GPU geometry initializer | `gpu/01_vggt_2dgs_millimeter_scene_loop.ipynb` |
| **VGGT** (Meta) | Multi-view visual geometry transformer predicting extrinsics, intrinsics, depth, and tracks jointly | Feed-forward camera + 3D point initialization fallback | `gpu/01_vggt_2dgs_millimeter_scene_loop.ipynb` |
| **Video Depth Anything** | Temporally consistent monocular video depth without per-frame flickering | Inspires temporally smoothed relief depth extraction | Local CPU + `gpu/01` |
| **2D Gaussian Splatting (2DGS) & `gsplat`** | Oriented 2D surface discs with crisp geometric normals and direct mesh extraction | Differentiable inverse-rendering backend for millimeter-scale surfaces | `gpu/01_vggt_2dgs_millimeter_scene_loop.ipynb` |
| **IntrinsicAnything / RGB-X** | Decomposes RGB frames into de-lit albedo, surface normals, roughness, and shading | **Integrated in v2.0:** tangent-space RGB normal map + local-variance roughness map synthesis wired into Three.js PBR + `intrinsic_normals` look-transfer audit view | `src/scene_inverse_loop.py` + `index.html` |
| **SAM 2** (Meta) | Real-time temporally consistent video object segmentation | Clean foreground/background separation for moving performers & props | `gpu/02_gvhmr_smplx_4dgs_performer_loop.ipynb` |
| **CoTracker 3** | Dense long-range point tracking through occlusions | Tracks clothing/hair/surface motion for secondary dynamics and camera-vs-subject separation | `gpu/02_gvhmr_smplx_4dgs_performer_loop.ipynb` |
| **GVHMR + SMPL-X** | Gravity-aligned world-space human body + hand + expression recovery from handheld video | Zero-foot-sliding dance/action skeletal retargeting | `gpu/02_gvhmr_smplx_4dgs_performer_loop.ipynb` |
| **RenderDoc & Spector.js** | Live GPU / WebGL multi-pass G-buffer (`beauty`, `depth`, `normal`, `alpha-mask`, shader uniforms) capture | **Integrated in v2.0:** dual-pass headless renderer (`__renderPerformer` beauty pass + dedicated `__renderPerformerMask` pure G-buffer silhouette pass) eliminating background bleed in Silhouette IoU | `src/headless_webgl_renderer.py` + `src/performer_inverse_loop.py` |
| **PySceneDetect / TransNetV2** | Automatic shot boundary, fade/cut detection, and pacing rhythm analysis | **Integrated in v2.0:** frame-histogram shot-cut rhythm detector outputting cut timestamps and average shot length | `src/scene_inverse_loop.py` |

---

## Part 2: Reverse-Engineering Music, Stems, Chords, Patches & Mastering

| Tool / Project | Core Capability | How It Inspires Inverse Media Studio | Where Used |
|---|---|---|---|
| **GRAFX (`sh-lee97/grafx`)** | PyTorch differentiable audio-processing graphs (EQ, compressor, limiter, delay, reverb) that mathematically invert a mixing chain via gradient descent | **Integrated in v2.0:** differentiable 4-band FFT parametric EQ + soft-knee bus saturation/limiter inside `DifferentiableMusicSynth` trained end-to-end with Multi-Resolution STFT loss | `src/music_inverse_loop.py` + `gpu/03` |
| **Matchering 2.0** | Automated reference mastering reverse-engineering (matches RMS loudness, frequency response EQ curve, crest/peak dynamics, and stereo width) | **Integrated in v2.0:** measures integrated dBFS loudness, crest factor, and 4-band spectral balance (`Sub / Low-Mid / High-Mid / Air`) for both reference and converged reconstruction | `src/music_inverse_loop.py` + `index.html` |
| **YourMT3 / YourMT3+** | Sequence-to-sequence multi-track, multi-instrument polyphonic MIDI transcription directly from mixed audio | Gold-standard GPU upgrade for dense multi-instrument symbolic score recovery | `gpu/03_bsroformer_basicpitch_ddsp_music_loop.ipynb` |
| **Demucs (`htdemucs_6s`) & UVR5 / BS-RoFormer** | 4-stem and 6-stem (`drums`, `bass`, `guitar`, `piano`, `other`, `vocals`) neural source separation | Unmixes dense studio songs prior to per-stem DDSP patch fitting | `gpu/03_bsroformer_basicpitch_ddsp_music_loop.ipynb` |
| **All-In-One (`allin1`)** | Beat/downbeat tracking + musical structure segmentation (`intro`, `verse`, `chorus`, `drop`, `bridge`) | **Integrated in v2.0:** 12-bin chroma Krumhansl-Schmuckler key/scale detector, bar-by-bar chord progression analyzer, and spectral novelty section boundaries | `src/music_inverse_loop.py` + `index.html` |
| **DiffMoog / Inverse Drum Machine (IDM) / SynthJSON** | Differentiable synth patch optimization, joint drum transcription + one-shot synthesis, and transparent JSON synth schemas | Drives our polyphonic additive/subtractive + 3-band parametric drum synth (`low_drum`, `mid_snare`, `high_hat`) and editable `music_blueprint.json` + WebAudio synth | `src/music_inverse_loop.py` |
| **Sonic Visualiser** | Multi-layer visual spectrogram, pitch, onset, and chord inspection workbench | Inspired our 4-panel spectrogram residual diff sheet + interactive live browser piano-roll/chord/EQ inspector | `src/music_inverse_loop.py` + `index.html` |

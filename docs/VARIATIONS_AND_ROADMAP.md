# Variations, Extensions & Millimeter-Detail Engineering Playbook

This document catalogs eight concrete variations and upgrade paths built on top of the universal closed-loop architecture in `src/` and `config/inverse_media_grid.json`.

## 1. Monumental Sci-Fi & Open-World Environment Recreation
- **Use case:** Recreating wide atmospheric vistas, canyon plateaus, architectural megastructures, volumetric skies, and moving game cameras in interactive Three.js, Blender Cycles, or Godot 4.
- **Iterative pass sequence:**
  1. `camera_horizon_and_sky_gradient`: lock camera FOV, pitch, roll, and multi-stop sky/haze gradient to the detected horizon line.
  2. `terrain_relief_and_structures`: displace a high-resolution relief mesh from depth/luminance cues and place silhouette-matched architectural volumes and overhead ring/arch structures.
  3. `sky_dome_and_albedo_projection`: project reference sky and de-lit ground albedo plus Sobel-derived micro-normal/roughness cues onto 3D geometry so free-orbit parallax stays intact.
  4. `photometric_coordinate_polish`: optimize directional sun azimuth/elevation, hemisphere bounce, exponential fog, and ACES exposure until PSNR, SSIM, and Sobel Edge IoU plateau.
- **Millimeter GPU upgrade (`gpu/01_vggt_2dgs_millimeter_scene_loop.ipynb`):** swap coarse relief init for **VGGT** + explicit `--scale-anchor-mm` metric calibration + **2DGS / `gsplat`** differentiable optimization (targeting PSNR > 32 dB and < 0.5 px reprojection error).

## 2. Hyper-Realistic Vertical Dance & Articulated Action Performer Recreation
- **Use case:** Reconstructing fast handheld dance, sports, martial arts, or expressive full-body clips as free-orbit 3D rigs with matched rim lighting, stage floor, secondary cloth/ribbon motion, and camera micro-shake.
- **Iterative pass sequence:**
  1. `stabilize_and_segment`: 2D FFT phase correlation cancels camera jitter (recording shake separately to replay on the 3D camera) while median-background subtraction / `SAM 2` isolates the performer silhouette.
  2. `camera_framing_and_scale`: lock subject height, world-space root position, and ground contact plane.
  3. `backdrop_and_subject_shading`: match backdrop texture, stage floor reflectance, and primary/secondary wardrobe tones.
  4. `limb_ik_amplitude_and_rim`: tune arm/leg swing arcs, torso lean, secondary trail lag, and directional key/rim lights against Silhouette IoU and centroid alignment.
- **Hyper-realistic GPU upgrade (`gpu/02_gvhmr_smplx_4dgs_performer_loop.ipynb`):** replace 2D silhouette kinematics with **GVHMR** gravity-aligned world-space **SMPL-X** (body + articulated hands + facial expressions), **CoTracker3** surface trajectories for loose clothing/hair, and relightable 4D Gaussian / skinned GLB export.

## 3. Iterative Music & Sound-Design Inverse Synthesis (`PyTorch DDSP`)
- **Use case:** Turning a reference audio recording into editable MIDI, isolated harmonic/percussive stems, and differentiable DSP synthesis patches (oscillator harmonic rolloffs, sub-bass, kick/snare/hat transient synths, soft saturation, and multi-tap reverb) verified by Multi-Resolution STFT loss.
- **Dense-mix GPU upgrade (`gpu/03_bsroformer_basicpitch_ddsp_music_loop.ipynb`):** run 6-stem neural separation (`BS-RoFormer` / `htdemucs_6s`) + polyphonic `Basic Pitch` MIDI with pitch-bend curves before fitting an independent DDSP synth per stem.
- **Copyright-safe Original-Variation Mode:** keep the learned groove/mix architecture while transposing scale, shifting tempo, and swapping oscillator/filter timbres to produce 100% original music directly inside the browser WebAudio engine.

## 4. Beat-Locked Audio-Visual World Coupling
- Lock 3D camera cuts, directional rim-light intensity, megastructure emissive rings, and performer choreography phase directly to the reconstructed BPM and drum onset timestamps from `music_blueprint.json`.

## 5. Scale-Calibrated Object & Product Turntable Scanning
- Supply `--scale-anchor-mm <span_mm>` (from a ruler, ArUco marker, or known part length) to bind 3D coordinates to physical millimeters. Pair with 6-pass multi-angle rendering (`beauty`, `alpha-silhouette`, `semantic-id`, `depth`, `normal`, `roughness`) to audit hidden-side consistency before shipping `.glb` or `.splat`.

## 6. Look-Transfer & Re-Instrumentation
- Hold verified 3D geometry, choreography, and note/groove structure fixed while switching rendering or sound style live:
  - **Visual looks:** `photoreal_pbr`, `monolith_metallic`, `clay_sculpt` (pure geometry audit), `wireframe_telemetry` (topology audit).
  - **Acoustic looks:** exact DDSP patch match vs transposed/re-timbred WebAudio variation.

## 7. Multi-Engine Parity Compilation
- Every verified blueprint compiles deterministically from one schema into:
  - **Three.js WebGL2 / WebGPU** (`recreated_scene_threejs.js`)
  - **Blender Cycles Python (`bpy`)** (`recreated_scene_blender_cycles.py`)
  - **Godot 4** (`recreated_scene_godot4.tscn`)
  - **Standard MIDI Type-1** (`reconstructed_score.mid`) + **WebAudio JS** (`recreated_webaudio_synth.js`)

## 8. Self-Expanding `NodeGrid` & Regression-Proof `GridLedger`
- Every candidate optimization cell advances strictly through `represented -> applicable -> proposed -> dispatched -> evaluated -> verified -> promoted`. Regressions are rejected automatically, and when an empirical best saturates a grid bound, `NodeGrid.maybe_expand_boundary()` emits a new grid generation automatically.

"""Builds the zero-CDN interactive Three.js + WebAudio GitHub Pages studio from live verified outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_studio_html(root_dir: Path, outputs_dir: Path, out_html: Path) -> Path:
    """Generates standalone index.html embedding verified blueprints and live convergence telemetry."""
    scene_report = json.loads((outputs_dir / "scene" / "scene_convergence_report.json").read_text(encoding="utf-8"))
    perf_report = json.loads((outputs_dir / "performer" / "performer_convergence_report.json").read_text(encoding="utf-8"))
    music_report = json.loads((outputs_dir / "music" / "music_convergence_report.json").read_text(encoding="utf-8"))
    ledger = json.loads((outputs_dir / "grid_ledger.json").read_text(encoding="utf-8"))

    embedded = {
        "scene": {
            "source_video": scene_report["source_video"],
            "initial_metrics": scene_report["initial_metrics"],
            "final_metrics": scene_report["final_metrics"],
            "loss_reduction_pct": scene_report["loss_reduction_pct"],
            "iterations": scene_report["iterations"],
            "blueprint": scene_report["blueprint"],
        },
        "performer": {
            "source_video": perf_report["source_video"],
            "initial_metrics": perf_report["initial_metrics"],
            "final_metrics": perf_report["final_metrics"],
            "loss_reduction_pct": perf_report["loss_reduction_pct"],
            "iterations": perf_report["iterations"],
            "blueprint": perf_report["blueprint"],
        },
        "music": {
            "source_audio": music_report["source_audio"],
            "bpm": music_report["bpm"],
            "duration_sec": music_report["duration_sec"],
            "note_count": music_report["note_count"],
            "drum_hit_count": music_report["drum_hit_count"],
            "harmony": music_report.get("harmony", {}),
            "reference_mastering": music_report.get("reference_mastering", {}),
            "reconstructed_mastering": music_report.get("reconstructed_mastering", {}),
            "learned_eq_db": music_report.get("learned_eq_db", {}),
            "initial_metrics": music_report["initial_metrics"],
            "final_metrics": music_report["final_metrics"],
            "loss_reduction_pct": music_report["loss_reduction_pct"],
            "history": music_report["history"],
            "blueprint": music_report["blueprint"],
        },
        "ledger": ledger,
    }

    data_json = json.dumps(embedded)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Inverse Media Studio | Iterative Video-to-3D &amp; Differentiable Music Recreation</title>
<script type="importmap">
{{
  "imports": {{
    "three": "./vendor/three.module.js"
  }}
}}
</script>
<style>
  :root {{
    --bg: #0c1017;
    --panel: #141a24;
    --panel-2: #1a2230;
    --border: #273247;
    --text: #e9eef7;
    --muted: #98a6be;
    --accent: #5ec2ff;
    --good: #39d98a;
    --warn: #f5b841;
    --hot: #ff5c70;
    --radius: 12px;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1280px; margin: 0 auto; padding: 24px 20px 64px; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 18px;
    margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: clamp(1.5rem, 2.8vw, 2.15rem); letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); margin: 6px 0 0; max-width: 780px; font-size: 0.96rem; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .pill {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--accent);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
  }}
  .pill.good {{ color: var(--good); }}
  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 18px;
  }}
  .tab-btn {{
    min-height: 44px;
    padding: 10px 16px;
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    font-weight: 600;
    cursor: pointer;
    font-size: 0.92rem;
  }}
  .tab-btn.active {{
    background: #1a2d44;
    border-color: var(--accent);
    color: var(--accent);
  }}
  .studio-grid {{
    display: grid;
    grid-template-columns: minmax(0, 1.65fr) minmax(300px, 1fr);
    gap: 18px;
    align-items: start;
  }}
  @media (max-width: 960px) {{
    .studio-grid {{ grid-template-columns: 1fr; }}
  }}
  .viewport-card, .control-card, .proof-card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }}
  .viewport-wrap {{
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #06080d;
  }}
  #threeCanvas, #audioCanvas {{
    display: block;
    width: 100%;
    height: 100%;
  }}
  .hud-badge {{
    position: absolute;
    top: 12px;
    left: 12px;
    background: rgba(12, 16, 23, 0.82);
    border: 1px solid var(--border);
    padding: 6px 10px;
    border-radius: 8px;
    font-size: 0.8rem;
    color: var(--text);
    pointer-events: none;
  }}
  .control-card {{ padding: 16px; display: flex; flex-direction: column; gap: 14px; }}
  .control-group {{ display: flex; flex-direction: column; gap: 6px; }}
  .control-group label {{ font-size: 0.84rem; color: var(--muted); font-weight: 600; display: flex; justify-content: space-between; }}
  select, input[type="range"] {{ width: 100%; }}
  select {{
    min-height: 44px;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 0.9rem;
  }}
  .btn-row {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .action-btn {{
    min-height: 44px;
    padding: 8px 14px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    font-weight: 600;
    cursor: pointer;
    flex: 1 1 120px;
  }}
  .action-btn.primary {{ background: #193856; border-color: var(--accent); color: var(--accent); }}
  .action-btn.good {{ background: #133829; border-color: var(--good); color: var(--good); }}
  .metrics-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }}
  .metric-box {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .metric-k {{ font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .metric-v {{ font-size: 1.12rem; font-weight: 700; margin-top: 2px; }}
  .metric-v.good {{ color: var(--good); }}
  .metric-v.accent {{ color: var(--accent); }}
  .section-title {{ margin: 34px 0 12px; font-size: 1.25rem; }}
  .proof-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr));
    gap: 16px;
  }}
  .honest-box code {{ overflow-wrap: anywhere; word-break: break-word; }}
  .control-card, .viewport-card, .proof-card {{ min-width: 0; }}
  .proof-card {{ padding: 14px; }}
  .proof-card h3 {{ margin: 0 0 8px; font-size: 1rem; }}
  .proof-card p {{ margin: 0 0 10px; color: var(--muted); font-size: 0.88rem; }}
  .proof-card img {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); display: block; }}
  .code-links {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }}
  .code-links a {{
    color: var(--accent);
    text-decoration: none;
    font-size: 0.85rem;
    font-weight: 600;
    background: var(--panel-2);
    border: 1px solid var(--border);
    padding: 6px 10px;
    border-radius: 8px;
  }}
  .chart-canvas {{
    width: 100%;
    height: 140px;
    background: #0c1017;
    border: 1px solid var(--border);
    border-radius: 8px;
    display: block;
  }}
  .honest-box {{
    margin-top: 24px;
    padding: 16px;
    border-radius: var(--radius);
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--muted);
    font-size: 0.9rem;
  }}
  .honest-box strong {{ color: var(--text); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Inverse Media Studio</h1>
      <p class="subtitle">
        Closed-loop iterative inverse recreation across <strong>3D World Scenes</strong>, <strong>Articulated Performers</strong>, and <strong>Differentiable Music Synthesis (PyTorch DDSP + MIDI + WebAudio)</strong>. Zero-CDN WebGL2 + WebAudio studio backed by real measured convergence runs.
      </p>
    </div>
    <div class="pill-row">
      <span class="pill good" id="pillScene">Scene Loop Verified</span>
      <span class="pill good" id="pillPerf">Performer Loop Verified</span>
      <span class="pill good" id="pillMusic">PyTorch DDSP Verified</span>
      <span class="pill">Zero-CDN Three.js + WebAudio</span>
    </div>
  </header>

  <div class="tabs" role="tablist">
    <button class="tab-btn active" data-mode="scene">1. World &amp; Sci-Fi Scene Loop</button>
    <button class="tab-btn" data-mode="performer">2. Articulated Performer &amp; Dance Loop</button>
    <button class="tab-btn" data-mode="music">3. PyTorch DDSP Music Inverse Synth</button>
    <button class="tab-btn" data-mode="avsync">4. Beat-Synced Audio-Visual World</button>
  </div>

  <div class="studio-grid">
    <div class="viewport-card">
      <div class="viewport-wrap">
        <canvas id="threeCanvas"></canvas>
        <canvas id="audioCanvas" style="display:none;"></canvas>
        <div class="hud-badge" id="hudBadge">Loading verified blueprint...</div>
      </div>
    </div>

    <div class="control-card">
      <div class="control-group">
        <label for="iterSlider"><span>Iterative Convergence Step</span><span id="iterLabel">Final</span></label>
        <input id="iterSlider" type="range" min="0" max="5" step="1" value="5" />
      </div>

      <div class="control-group">
        <label for="presetSelect"><span>Scene / Performer Archetype Variation</span></label>
        <select id="presetSelect">
          <option value="verified_video">Measured Real-Video Recreation (Default)</option>
          <option value="orbital_ring_world">Sci-Fi Orbital Ring &amp; Canyon Megastructure</option>
          <option value="dance_stage">Vertical Choreography &amp; Rim-Lit Stage Rig</option>
        </select>
      </div>

      <div class="control-group">
        <label for="lookSelect"><span>Look-Transfer &amp; 3D Splat / G-Buffer Mode</span></label>
        <select id="lookSelect">
          <option value="photoreal_pbr">Photoreal PBR + Normal Map (Default)</option>
          <option value="gaussian_splats">3D Gaussian Splat Cloud (GLSL Soft Surfels)</option>
          <option value="intrinsic_normals">Intrinsic Normals (RGB-X / G-Buffer Audit)</option>
          <option value="monolith_metallic">Metallic Armor / Sci-Fi Megastructure</option>
          <option value="clay_sculpt">Clay Sculpt (Geometry Audit)</option>
          <option value="wireframe_telemetry">Wireframe Telemetry</option>
        </select>
      </div>

      <div class="control-group">
        <label for="mediaDropInput"><span>Live Browser Drop-Zone (Video / Image / Audio, 100% Local)</span></label>
        <input id="mediaDropInput" type="file" accept="video/*,image/*,audio/*" style="min-height:44px;padding:8px;background:var(--panel-2);border:1px dashed var(--accent);border-radius:8px;color:var(--text);font-size:0.84rem;" />
        <div id="dropStatus" style="font-size:0.78rem;color:var(--muted);">Drop any .mp4/.png/.wav/.mp3 to reconstruct live in WebGL2 / WebAudio.</div>
      </div>

      <div class="btn-row">
        <button class="action-btn primary" id="btnPlayPause">Pause Motion</button>
        <button class="action-btn" id="btnResetCam">Reset Orbit</button>
      </div>

      <div class="btn-row">
        <button class="action-btn good" id="btnPlayMusic">Play DDSP Music</button>
        <button class="action-btn" id="btnPlayRemix">Play Original Remix</button>
        <button class="action-btn" id="btnStopMusic">Stop Audio</button>
      </div>

      <div class="metrics-grid" id="metricsGrid"></div>

      <div>
        <div class="metric-k" style="margin-bottom:6px;">Measured Iterative Loss Curve (Lower = Closer Match)</div>
        <canvas id="lossChart" class="chart-canvas" width="420" height="140"></canvas>
      </div>
    </div>
  </div>

  <h2 class="section-title">Real Measured Convergence Proof Sheets (Local CPU Benchmarks)</h2>
  <div class="proof-grid">
    <div class="proof-card">
      <h3>1. Video -> Three.js Scene Convergence</h3>
      <p id="sceneProofDesc"></p>
      <img src="./outputs/scene/scene_iterative_convergence_sheet.png" alt="Scene iterative convergence sheet" />
      <div class="code-links">
        <a href="./outputs/scene/exports/recreated_scene_splats.ply">3D Splat Cloud (.ply)</a>
        <a href="./outputs/scene/exports/recreated_scene_threejs.js">Three.js Module</a>
        <a href="./outputs/scene/exports/recreated_scene_blender_cycles.py">Blender Cycles</a>
        <a href="./outputs/scene/exports/recreated_scene_godot4.tscn">Godot 4 .tscn</a>
        <a href="./outputs/scene/scene_blueprint.json">Scene Blueprint JSON</a>
      </div>
    </div>

    <div class="proof-card">
      <h3>2. Video -> Articulated 3D Performer Convergence</h3>
      <p id="perfProofDesc"></p>
      <img src="./outputs/performer/performer_iterative_convergence_sheet.png" alt="Performer iterative convergence sheet" />
      <div class="code-links">
        <a href="./outputs/performer/performer_blueprint.json">Performer Blueprint JSON</a>
        <a href="./outputs/performer/performer_convergence_report.json">Convergence Report</a>
      </div>
    </div>

    <div class="proof-card">
      <h3>3. Audio -> PyTorch DDSP Music &amp; MIDI Convergence</h3>
      <p id="musicProofDesc"></p>
      <img src="./outputs/music/music_iterative_convergence_sheet.png" alt="Music DDSP convergence sheet" />
      <div class="code-links">
        <a href="./outputs/music/reconstructed_score.mid">Download MIDI (.mid)</a>
        <a href="./outputs/music/reconstructed_mix.wav">Reconstructed WAV</a>
        <a href="./outputs/music/recreated_webaudio_synth.js">WebAudio Synth JS</a>
        <a href="./outputs/music/music_blueprint.json">Score Blueprint JSON</a>
      </div>
    </div>
  </div>

  <div class="honest-box">
    <strong>Honest Engineering Boundaries &amp; Cloud GPU Millimeter Upgrade Path:</strong>
    Local CPU runs above prove closed-loop iterative photometric convergence (headless Chromium WebGL2) and genuine PyTorch Differentiable DSP (Multi-Resolution STFT autograd) directly on this machine with zero paid APIs. For <strong>sub-millimeter to millimeter photometric scans</strong> of complex worlds, <strong>full SMPL-X 4D Gaussian dance avatars</strong>, and <strong>6-stem mastered studio mixes</strong>, escalate the exact same blueprint contract to GPU using the included Colab/EC2 notebooks in <code>gpu/01_vggt_2dgs_millimeter_scene_loop.ipynb</code>, <code>gpu/02_gvhmr_smplx_4dgs_performer_loop.ipynb</code>, and <code>gpu/03_bsroformer_basicpitch_ddsp_music_loop.ipynb</code>. Always supply a physical scale anchor (<code>--scale-anchor-mm</code>) when metric millimeter dimensions are required, and use Original Remix mode whenever shipping derivative compositions.
  </div>
</div>

<script type="module">
import * as THREE from 'three';

const STUDIO = {data_json};

const threeCanvas = document.getElementById('threeCanvas');
const audioCanvas = document.getElementById('audioCanvas');
const hudBadge = document.getElementById('hudBadge');
const iterSlider = document.getElementById('iterSlider');
const iterLabel = document.getElementById('iterLabel');
const presetSelect = document.getElementById('presetSelect');
const lookSelect = document.getElementById('lookSelect');
const metricsGrid = document.getElementById('metricsGrid');
const lossChart = document.getElementById('lossChart');

document.getElementById('pillScene').textContent = `Scene Loss -${{STUDIO.scene.loss_reduction_pct.toFixed(1)}}%`;
document.getElementById('pillPerf').textContent = `Performer Loss -${{STUDIO.performer.loss_reduction_pct.toFixed(1)}}%`;
document.getElementById('pillMusic').textContent = `DDSP Music Loss -${{STUDIO.music.loss_reduction_pct.toFixed(1)}}%`;

document.getElementById('sceneProofDesc').textContent =
  `Source: ${{STUDIO.scene.source_video}} | Loss ${{STUDIO.scene.initial_metrics.composite_loss}} -> ${{STUDIO.scene.final_metrics.composite_loss}} (-${{STUDIO.scene.loss_reduction_pct}}%), PSNR ${{STUDIO.scene.initial_metrics.psnr_db}} -> ${{STUDIO.scene.final_metrics.psnr_db}} dB, SSIM ${{STUDIO.scene.final_metrics.ssim}}.`;
document.getElementById('perfProofDesc').textContent =
  `Source: ${{STUDIO.performer.source_video}} | Loss ${{STUDIO.performer.initial_metrics.composite_loss}} -> ${{STUDIO.performer.final_metrics.composite_loss}} (-${{STUDIO.performer.loss_reduction_pct}}%), Silhouette IoU ${{STUDIO.performer.initial_metrics.silhouette_iou}} -> ${{STUDIO.performer.final_metrics.silhouette_iou}}.`;
const musicHarm = STUDIO.music.harmony || {{}};
const chordSeq = (musicHarm.chord_progression || []).map(c => c.chord).join(' -> ') || 'N/A';
const refMast = STUDIO.music.reference_mastering || {{}};
document.getElementById('musicProofDesc').textContent =
  `Source: ${{STUDIO.music.source_audio}} (${{STUDIO.music.bpm}} BPM, ${{musicHarm.detected_key || ''}}, Chords: ${{chordSeq}}, ${{STUDIO.music.note_count}} notes, ${{STUDIO.music.drum_hit_count}} drum hits, Ref RMS ${{refMast.rms_dbfs ?? 'N/A'}} dBFS) | MR-STFT Loss ${{STUDIO.music.initial_metrics.total_loss}} -> ${{STUDIO.music.final_metrics.total_loss}} (-${{STUDIO.music.loss_reduction_pct}}%), Log-Spec Cosine ${{STUDIO.music.final_metrics.log_spec_cosine_sim}}.`;

const renderer = new THREE.WebGLRenderer({{ canvas: threeCanvas, antialias: true }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;

let activeMode = 'scene';
let playing = true;
let orbitYaw = 0.0;
let orbitPitch = 0.08;
let orbitZoom = 1.0;
let dragging = false;
let lastX = 0, lastY = 0;

threeCanvas.addEventListener('pointerdown', (e) => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('pointerup', () => {{ dragging = false; }});
window.addEventListener('pointermove', (e) => {{
  if (!dragging) return;
  orbitYaw += (e.clientX - lastX) * 0.008;
  orbitPitch = Math.max(-0.45, Math.min(0.65, orbitPitch + (e.clientY - lastY) * 0.005));
  lastX = e.clientX; lastY = e.clientY;
}});
threeCanvas.addEventListener('wheel', (e) => {{
  e.preventDefault();
  orbitZoom = Math.max(0.55, Math.min(1.85, orbitZoom + e.deltaY * 0.0008));
}}, {{ passive: false }});

let audioCtx = null;
let analyser = null;
let audioPlaying = false;
let audioStartTime = 0;
let activeNodes = [];

function stopAudio() {{
  for (const n of activeNodes) {{
    try {{ n.stop(); }} catch {{}}
    try {{ n.disconnect(); }} catch {{}}
  }}
  activeNodes = [];
  audioPlaying = false;
}}

function playMusic(variationMode) {{
  stopAudio();
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === 'suspended') audioCtx.resume();
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 256;
  const master = audioCtx.createGain();
  master.gain.value = 0.28;
  master.connect(analyser);
  analyser.connect(audioCtx.destination);
  activeNodes.push(master);

  const bp = STUDIO.music.blueprint;
  const transpose = variationMode ? 3 : 0;
  const tempoScale = variationMode ? 1.12 : 1.0;
  const now = audioCtx.currentTime + 0.04;
  audioStartTime = now;
  audioPlaying = true;
  const midiToHz = (m) => 440 * Math.pow(2, (m + transpose - 69) / 12);

  for (const n of bp.notes || []) {{
    const osc = audioCtx.createOscillator();
    const filt = audioCtx.createBiquadFilter();
    const env = audioCtx.createGain();
    osc.type = variationMode ? 'sawtooth' : 'triangle';
    const t0 = now + n.start_sec / tempoScale;
    const t1 = Math.max(t0 + 0.06, now + n.end_sec / tempoScale);
    osc.frequency.setValueAtTime(midiToHz(n.midi_note), t0);
    filt.type = 'lowpass';
    filt.frequency.setValueAtTime(variationMode ? 2400 : 1650, t0);
    const amp = Math.min(0.20, (n.velocity / 127) * 0.20);
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.linearRampToValueAtTime(amp, t0 + 0.02);
    env.gain.exponentialRampToValueAtTime(0.0001, t1);
    osc.connect(filt).connect(env).connect(master);
    osc.start(t0);
    osc.stop(t1 + 0.04);
    activeNodes.push(osc);
  }}

  for (const h of bp.drum_hits || []) {{
    const t0 = now + h.time_sec / tempoScale;
    const osc = audioCtx.createOscillator();
    const env = audioCtx.createGain();
    osc.type = h.band === 'low_drum' ? 'sine' : 'square';
    osc.frequency.setValueAtTime(h.band === 'low_drum' ? 145 : (h.band === 'mid_snare' ? 240 : 1200), t0);
    if (h.band === 'low_drum') osc.frequency.exponentialRampToValueAtTime(48, t0 + 0.14);
    const amp = Math.min(0.24, (h.velocity / 127) * 0.24);
    env.gain.setValueAtTime(amp, t0);
    env.gain.exponentialRampToValueAtTime(0.0001, t0 + (h.band === 'high_hat' ? 0.04 : 0.16));
    osc.connect(env).connect(master);
    osc.start(t0);
    osc.stop(t0 + 0.18);
    activeNodes.push(osc);
  }}
}}

function rgbCol(a) {{
  const c = new THREE.Color();
  c.setRGB(a[0] / 255, a[1] / 255, a[2] / 255, THREE.SRGBColorSpace);
  return c;
}}
function lerp(a, b, t) {{ return a + (b - a) * t; }}
function lerpRgb(a, b, t) {{ return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]; }}

const studioTexCache = new Map();
function getStudioTex(dataUri) {{
  if (!dataUri) return null;
  if (studioTexCache.has(dataUri)) return studioTexCache.get(dataUri);
  const img = new Image();
  const tex = new THREE.Texture(img);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  img.onload = () => {{ tex.needsUpdate = true; }};
  img.src = dataUri;
  studioTexCache.set(dataUri, tex);
  return tex;
}}

function makeMat(rgb, rough, metal, mode, emissive = null) {{
  const c = rgbCol(rgb);
  if (mode === 'wireframe_telemetry') return new THREE.MeshBasicMaterial({{ color: c, wireframe: true }});
  if (mode === 'intrinsic_normals') return new THREE.MeshNormalMaterial();
  if (mode === 'clay_sculpt') return new THREE.MeshStandardMaterial({{ color: 0xd9d2c7, roughness: 0.88, metalness: 0.04 }});
  if (mode === 'monolith_metallic') return new THREE.MeshStandardMaterial({{ color: c, roughness: 0.22, metalness: 0.84 }});
  const o = {{ color: c, roughness: rough, metalness: metal }};
  if (emissive) {{ o.emissive = rgbCol(emissive); o.emissiveIntensity = 0.35; }}
  return new THREE.MeshStandardMaterial(o);
}}

let curScene = new THREE.Scene();
let curCam = new THREE.PerspectiveCamera(52, 16 / 9, 0.1, 600);
let actorRoot = null;
let ringMesh = null;
let rimLightRef = null;

function rebuildThreeScene() {{
  const tConv = Number(iterSlider.value) / Number(iterSlider.max || 1);
  const mode = lookSelect.value;
  const preset = presetSelect.value;
  curScene = new THREE.Scene();
  actorRoot = null;
  ringMesh = null;
  rimLightRef = null;

  const bp = STUDIO.scene.blueprint;
  const neu = [128, 128, 128];

  if (activeMode === 'scene' || activeMode === 'avsync') {{
    const isOrbital = preset === 'orbital_ring_world' || activeMode === 'avsync';
    const skyTop = isOrbital ? [22, 46, 92] : lerpRgb(neu, bp.sky_top_rgb, tConv);
    const skyMid = isOrbital ? [54, 108, 162] : lerpRgb(neu, bp.sky_mid_rgb, tConv);
    const skyHor = isOrbital ? [168, 206, 224] : lerpRgb(neu, bp.sky_horizon_rgb, tConv);
    curScene.background = rgbCol(skyMid);
    curScene.fog = new THREE.FogExp2(rgbCol(skyHor).getHex(), lerp(0.0025, bp.fog_density || 0.01, tConv));

    const useProj = !isOrbital && tConv >= 0.55 && mode === 'photoreal_pbr';
    const skyTex = useProj ? getStudioTex(bp.sky_projection_data_uri) : null;
    const gndTex = useProj ? getStudioTex(bp.ground_projection_data_uri) : null;
    const nrmTex = !isOrbital && tConv >= 0.55 ? getStudioTex(bp.normal_map_data_uri) : null;
    if (nrmTex) nrmTex.colorSpace = THREE.NoColorSpace;
    const rghTex = useProj ? getStudioTex(bp.roughness_map_data_uri) : null;
    if (rghTex) rghTex.colorSpace = THREE.NoColorSpace;

    if (skyTex) {{
      const skyPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(360, 145),
        new THREE.MeshBasicMaterial({{ map: skyTex, fog: false }})
      );
      skyPlane.position.set(0, (bp.horizon_target_y || 10.0) + 32.0, -118);
      curScene.add(skyPlane);
    }} else {{
      const skyMat = new THREE.ShaderMaterial({{
        side: THREE.BackSide,
        depthWrite: false,
        fog: false,
        uniforms: {{ cT: {{ value: rgbCol(skyTop) }}, cM: {{ value: rgbCol(skyMid) }}, cH: {{ value: rgbCol(skyHor) }} }},
        vertexShader: `varying vec3 vP; void main(){{ vP = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }}`,
        fragmentShader: `uniform vec3 cT,cM,cH; varying vec3 vP; void main(){{ float h=clamp(vP.y*1.4+0.15,0.0,1.0); vec3 c=mix(cH,cM,smoothstep(0.0,0.42,h)); c=mix(c,cT,smoothstep(0.38,1.0,h)); gl_FragColor=vec4(c,1.0); }}`
      }});
      curScene.add(new THREE.Mesh(new THREE.SphereGeometry(260, 32, 20), skyMat));
    }}

    curScene.add(new THREE.HemisphereLight(rgbCol(skyTop).getHex(), rgbCol(bp.ground_rgb).getHex(), 1.15));
    const sun = new THREE.DirectionalLight(rgbCol(bp.sun_rgb).getHex(), lerp(0.8, bp.sun_intensity || 1.75, tConv));
    sun.position.set(36, 48, 28);
    curScene.add(sun);

    const cols = bp.relief_cols, rows = bp.relief_rows;
    const geo = new THREE.PlaneGeometry(280, 168, cols - 1, rows - 1);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    const colors = [];
    const amp = lerp(2.0, bp.relief_amplitude || 10.0, tConv);
    const skirt = lerp(0.0, bp.horizon_skirt_lift || 4.0, tConv);
    for (let i = 0; i < pos.count; i++) {{
      const r = Math.floor(i / cols);
      const backW = Math.pow(Math.max(0.0, 1.0 - r / Math.max(1, rows - 1)), 2.2);
      const hv = i < bp.relief_heights.length ? bp.relief_heights[i] : 0;
      pos.setY(i, (bp.terrain_base_y || -2.0) + hv * amp + backW * skirt);
      const rc = i < bp.relief_colors.length ? bp.relief_colors[i] : bp.ground_rgb;
      const cc = isOrbital ? [rc[0] * 0.55 + 32, rc[1] * 0.78 + 38, rc[2] * 0.65 + 28] : rc;
      const col3 = rgbCol(cc);
      colors.push(col3.r, col3.g, col3.b);
    }}
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geo.computeVertexNormals();
    if (mode === 'gaussian_splats') {{
      const splatMat = new THREE.ShaderMaterial({{
        transparent: true,
        depthWrite: false,
        vertexColors: true,
        uniforms: {{ uPointScale: {{ value: 360.0 }} }},
        vertexShader: `
          varying vec3 vCol;
          uniform float uPointScale;
          void main() {{
            vCol = color;
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            gl_PointSize = clamp(uPointScale / max(1.0, -mv.z), 3.0, 26.0);
            gl_Position = projectionMatrix * mv;
          }}
        `,
        fragmentShader: `
          varying vec3 vCol;
          void main() {{
            vec2 d = gl_PointCoord * 2.0 - 1.0;
            float r2 = dot(d, d);
            if (r2 > 1.0) discard;
            float alpha = exp(-r2 * 2.4) * 0.92;
            gl_FragColor = vec4(vCol, alpha);
          }}
        `,
      }});
      const splatCloud = new THREE.Points(geo, splatMat);
      splatCloud.position.set(0, 0, -48);
      curScene.add(splatCloud);
    }} else {{
      const tMat = mode === 'wireframe_telemetry'
        ? new THREE.MeshBasicMaterial({{ vertexColors: true, wireframe: true }})
        : mode === 'intrinsic_normals'
          ? new THREE.MeshNormalMaterial({{ normalMap: nrmTex || null, normalScale: new THREE.Vector2(1.4, 1.4) }})
          : mode === 'clay_sculpt'
            ? new THREE.MeshStandardMaterial({{ color: 0xd6cfc5, roughness: 0.9, normalMap: nrmTex || null }})
            : gndTex
              ? new THREE.MeshStandardMaterial({{ map: gndTex, normalMap: nrmTex || null, normalScale: new THREE.Vector2(1.15, 1.15), roughnessMap: rghTex || null, roughness: 0.84, metalness: 0.04 }})
              : new THREE.MeshStandardMaterial({{ vertexColors: true, roughness: 0.82, metalness: isOrbital ? 0.14 : 0.06 }});
      const terr = new THREE.Mesh(geo, tMat);
      terr.position.set(0, 0, -48);
      curScene.add(terr);
    }}

    for (const st of bp.structures || []) {{
      const h = Math.max(0.5, st.height * lerp(0.5, bp.structure_scale || 1.0, tConv));
      const m = makeMat(isOrbital ? [92, 112, 134] : st.rgb, 0.38, isOrbital ? 0.72 : 0.12, mode, isOrbital ? [72, 198, 255] : null);
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(st.width, h, st.depth), m);
      mesh.position.set(st.x, (bp.terrain_base_y || -1.0) + h * 0.5, st.z);
      mesh.rotation.y = st.rot_y || 0;
      curScene.add(mesh);
    }}

    if (isOrbital) {{
      const rMat = makeMat([140, 178, 212], 0.24, 0.85, mode, [85, 200, 255]);
      ringMesh = new THREE.Mesh(new THREE.TorusGeometry(62, 2.2, 18, 96, Math.PI * 1.35), rMat);
      ringMesh.position.set(4, 16, -68);
      ringMesh.rotation.set(0.28, -0.22, -0.38);
      curScene.add(ringMesh);
    }}
  }}

  if (activeMode === 'performer' || activeMode === 'avsync') {{
    const pbp = STUDIO.performer.blueprint;
    if (activeMode === 'performer') {{
      const bg = preset === 'dance_stage' ? [18, 22, 34] : lerpRgb(neu, pbp.backdrop_rgb, tConv);
      curScene.background = rgbCol(bg);
      curScene.fog = new THREE.FogExp2(rgbCol(bg).getHex(), 0.045);
      curScene.add(new THREE.HemisphereLight(0xf5efe6, 0x262e3a, 0.9));
      const key = new THREE.DirectionalLight(0xfff1dc, 1.5);
      key.position.set(3.2, 4.8, 3.8);
      curScene.add(key);
      const fl = new THREE.Mesh(new THREE.PlaneGeometry(24, 24), makeMat(preset === 'dance_stage' ? [26, 32, 48] : lerpRgb(neu, pbp.floor_rgb, tConv), 0.35, 0.32, mode));
      fl.rotation.x = -Math.PI / 2;
      curScene.add(fl);
    }}
    rimLightRef = new THREE.DirectionalLight(0x5ec2ff, 1.8);
    rimLightRef.position.set(-3.0, 3.2, -3.5);
    curScene.add(rimLightRef);

    actorRoot = new THREE.Group();
    const scaleM = activeMode === 'avsync' ? 2.8 : lerp(0.55, pbp.actor_scale || 1.0, tConv);
    actorRoot.scale.setScalar(scaleM);
    actorRoot.position.set(0, activeMode === 'avsync' ? 3.8 : 0.95, activeMode === 'avsync' ? 4.0 : 0.0);

    const bodyM = makeMat(preset === 'dance_stage' ? [235, 95, 138] : lerpRgb(neu, pbp.subject_primary_rgb, tConv), 0.45, 0.2, mode);
    const accM = makeMat([96, 210, 255], 0.25, 0.6, mode, [96, 210, 255]);
    const jointM = makeMat([46, 54, 70], 0.32, 0.55, mode);

    const pelvis = new THREE.Mesh(new THREE.CapsuleGeometry(0.14, 0.12, 8, 14), jointM);
    actorRoot.add(pelvis);
    const spine = new THREE.Group();
    spine.name = 'spine';
    const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.18, 0.38, 10, 16), bodyM);
    torso.position.y = 0.34;
    spine.add(torso);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.135, 18, 14), accM);
    head.position.set(0, 0.74, 0.02);
    spine.add(head);

    const mkLimb = (name, sx, sy, ul, ll, isArm) => {{
      const r = new THREE.Group();
      r.name = name;
      r.position.set(sx, sy, 0);
      const u = new THREE.Mesh(new THREE.CapsuleGeometry(isArm ? 0.055 : 0.078, ul, 8, 12), isArm ? bodyM : jointM);
      u.position.y = -ul * 0.5;
      r.add(u);
      const elb = new THREE.Group();
      elb.name = name + '_lower';
      elb.position.y = -ul;
      const l = new THREE.Mesh(new THREE.CapsuleGeometry(isArm ? 0.045 : 0.062, ll, 8, 12), accM);
      l.position.y = -ll * 0.5;
      elb.add(l);
      r.add(elb);
      return r;
    }};
    spine.add(mkLimb('armL', -0.24, 0.54, 0.28, 0.26, true));
    spine.add(mkLimb('armR', 0.24, 0.54, 0.28, 0.26, true));
    actorRoot.add(spine);
    actorRoot.add(mkLimb('legL', -0.13, -0.05, 0.38, 0.36, false));
    actorRoot.add(mkLimb('legR', 0.13, -0.05, 0.38, 0.36, false));
    curScene.add(actorRoot);
  }}

  updateMetricsAndChart();
}}

function updateMetricsAndChart() {{
  const idx = Number(iterSlider.value);
  let series = [];
  let cards = [];

  if (activeMode === 'scene' || activeMode === 'avsync') {{
    const its = STUDIO.scene.iterations;
    const it = its[Math.min(idx, its.length - 1)];
    iterLabel.textContent = `Iter ${{it.iteration}} (${{it.group}})`;
    series = its.map(x => ({{ x: x.iteration, y: x.metrics.composite_loss }}));
    cards = [
      ['Composite Loss', it.metrics.composite_loss, 'accent'],
      ['PSNR', `${{it.metrics.psnr_db}} dB`, 'good'],
      ['SSIM', it.metrics.ssim, 'good'],
      ['Loss Drop', `-${{STUDIO.scene.loss_reduction_pct}}%`, 'good'],
    ];
  }} else if (activeMode === 'performer') {{
    const its = STUDIO.performer.iterations;
    const it = its[Math.min(idx, its.length - 1)];
    iterLabel.textContent = `Iter ${{it.iteration}} (${{it.group}})`;
    series = its.map(x => ({{ x: x.iteration, y: x.metrics.composite_loss }}));
    cards = [
      ['Composite Loss', it.metrics.composite_loss, 'accent'],
      ['Silhouette IoU', it.metrics.silhouette_iou, 'good'],
      ['Centroid Err', it.metrics.centroid_err_norm, 'accent'],
      ['Loss Drop', `-${{STUDIO.performer.loss_reduction_pct}}%`, 'good'],
    ];
  }} else {{
    const hist = STUDIO.music.history;
    const it = hist[Math.min(idx, hist.length - 1)];
    const harm = STUDIO.music.harmony || {{}};
    const chords = (harm.chord_progression || []).map(c => c.chord).join(' -> ') || 'N/A';
    const eq = STUDIO.music.learned_eq_db || {{}};
    iterLabel.textContent = `Step ${{it.step}} (DDSP + GRAFX EQ)`;
    series = hist.map(x => ({{ x: x.step, y: x.metrics.total_loss }}));
    cards = [
      ['MR-STFT Loss', it.metrics.total_loss, 'accent'],
      ['Log-Spec Cos', it.metrics.log_spec_cosine_sim, 'good'],
      ['Key & Chords', `${{harm.detected_key || 'N/A'}} (${{chords}})`, 'accent'],
      ['GRAFX EQ (dB)', `S:${{eq.sub_db ?? 0}} LM:${{eq.low_mid_db ?? 0}} HM:${{eq.high_mid_db ?? 0}} A:${{eq.air_db ?? 0}}`, 'good'],
    ];
  }}

  metricsGrid.innerHTML = cards.map(([k, v, cls]) =>
    `<div class="metric-box"><div class="metric-k">${{k}}</div><div class="metric-v ${{cls}}">${{v}}</div></div>`
  ).join('');

  const ctx = lossChart.getContext('2d');
  const W = lossChart.width, H = lossChart.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#0c1017';
  ctx.fillRect(0, 0, W, H);
  if (series.length < 2) return;
  const ys = series.map(p => p.y);
  const yMin = Math.min(...ys) * 0.92;
  const yMax = Math.max(...ys) * 1.06 + 1e-6;
  const pad = 18;

  ctx.strokeStyle = '#253147';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g++) {{
    const gy = pad + ((H - pad * 2) * g) / 3;
    ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(W - pad, gy); ctx.stroke();
  }}

  ctx.strokeStyle = '#5ec2ff';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  series.forEach((p, i) => {{
    const px = pad + ((W - pad * 2) * i) / (series.length - 1);
    const py = H - pad - ((p.y - yMin) / (yMax - yMin)) * (H - pad * 2);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }});
  ctx.stroke();

  series.forEach((p, i) => {{
    const px = pad + ((W - pad * 2) * i) / (series.length - 1);
    const py = H - pad - ((p.y - yMin) / (yMax - yMin)) * (H - pad * 2);
    ctx.fillStyle = i === Math.min(idx, series.length - 1) ? '#39d98a' : '#5ec2ff';
    ctx.beginPath(); ctx.arc(px, py, i === Math.min(idx, series.length - 1) ? 5 : 3, 0, Math.PI * 2); ctx.fill();
  }});
}}

function setMode(mode) {{
  activeMode = mode;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
  const isMusicOnly = mode === 'music';
  threeCanvas.style.display = isMusicOnly ? 'none' : 'block';
  audioCanvas.style.display = isMusicOnly ? 'block' : 'none';
  if (mode === 'scene' || mode === 'avsync') {{
    iterSlider.max = String(STUDIO.scene.iterations.length - 1);
  }} else if (mode === 'performer') {{
    iterSlider.max = String(STUDIO.performer.iterations.length - 1);
  }} else {{
    iterSlider.max = String(STUDIO.music.history.length - 1);
  }}
  iterSlider.value = iterSlider.max;
  rebuildThreeScene();
}}

document.querySelectorAll('.tab-btn').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));
iterSlider.addEventListener('input', rebuildThreeScene);
presetSelect.addEventListener('change', rebuildThreeScene);
lookSelect.addEventListener('change', rebuildThreeScene);
document.getElementById('btnPlayPause').addEventListener('click', (e) => {{
  playing = !playing;
  e.target.textContent = playing ? 'Pause Motion' : 'Resume Motion';
}});
document.getElementById('btnResetCam').addEventListener('click', () => {{ orbitYaw = 0; orbitPitch = 0.08; orbitZoom = 1.0; }});
document.getElementById('btnPlayMusic').addEventListener('click', () => playMusic(false));
document.getElementById('btnPlayRemix').addEventListener('click', () => playMusic(true));
document.getElementById('btnStopMusic').addEventListener('click', stopAudio);

const dropInput = document.getElementById('mediaDropInput');
const dropStatus = document.getElementById('dropStatus');
dropInput.addEventListener('change', async (ev) => {{
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  dropStatus.textContent = `Analyzing ${{file.name}} locally in browser...`;
  if (file.type.startsWith('image/') || file.type.startsWith('video/')) {{
    const url = URL.createObjectURL(file);
    const canvas = document.createElement('canvas');
    canvas.width = 256; canvas.height = 144;
    const c2d = canvas.getContext('2d');
    const applyFrame = () => {{
      const imgData = c2d.getImageData(0, 0, 256, 144).data;
      const bp = STUDIO.scene.blueprint;
      const cols = bp.relief_cols, rows = bp.relief_rows;
      const newH = [], newC = [];
      for (let r = 0; r < rows; r++) {{
        const py = Math.min(143, Math.floor(54 + (r / Math.max(1, rows - 1)) * 89));
        const depthBias = 1.0 - r / Math.max(1, rows - 1);
        for (let c = 0; c < cols; c++) {{
          const px = Math.min(255, Math.floor((c / Math.max(1, cols - 1)) * 255));
          const off = (py * 256 + px) * 4;
          const R = imgData[off], G = imgData[off + 1], B = imgData[off + 2];
          const luma = (R + G + B) / (3 * 255);
          newH.push(Number((depthBias * (1.0 - luma * 0.5)).toFixed(4)));
          newC.push([R, G, B]);
        }}
      }}
      const skyC = document.createElement('canvas'); skyC.width = 256; skyC.height = 64;
      skyC.getContext('2d').drawImage(canvas, 0, 0, 256, 56, 0, 0, 256, 64);
      const gndC = document.createElement('canvas'); gndC.width = 256; gndC.height = 144;
      gndC.getContext('2d').drawImage(canvas, 0, 56, 256, 88, 0, 0, 256, 144);
      bp.relief_heights = newH;
      bp.relief_colors = newC;
      bp.sky_projection_data_uri = skyC.toDataURL('image/png');
      bp.ground_projection_data_uri = gndC.toDataURL('image/png');
      studioTexCache.clear();
      setMode('scene');
      dropStatus.textContent = `Reconstructed 3D relief + splat cloud from ${{file.name}} locally! Try switching to "3D Gaussian Splat Cloud".`;
      URL.revokeObjectURL(url);
    }};
    if (file.type.startsWith('image/')) {{
      const img = new Image();
      img.onload = () => {{ c2d.drawImage(img, 0, 0, 256, 144); applyFrame(); }};
      img.src = url;
    }} else {{
      const vid = document.createElement('video');
      vid.muted = true; vid.playsInline = true; vid.src = url;
      vid.onloadeddata = () => {{ vid.currentTime = Math.min(1.0, (vid.duration || 1.0) * 0.25); }};
      vid.onseeked = () => {{ c2d.drawImage(vid, 0, 0, 256, 144); applyFrame(); }};
    }}
  }} else if (file.type.startsWith('audio/')) {{
    try {{
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const arrBuf = await file.arrayBuffer();
      const decoded = await audioCtx.decodeAudioData(arrBuf);
      const ch = decoded.getChannelData(0);
      const sr = decoded.sampleRate;
      const dur = Math.min(6.0, decoded.duration);
      const winCount = Math.max(8, Math.floor(dur / 0.125));
      const notes = [], hits = [];
      let prevE = 0;
      for (let i = 0; i < winCount; i++) {{
        const s0 = Math.floor((i * 0.125) * sr);
        const s1 = Math.min(ch.length, s0 + Math.floor(0.125 * sr));
        let e = 0, zc = 0;
        for (let k = s0 + 1; k < s1; k++) {{
          e += ch[k] * ch[k];
          if ((ch[k] >= 0) !== (ch[k - 1] >= 0)) zc++;
        }}
        const rms = Math.sqrt(e / Math.max(1, s1 - s0));
        const estHz = Math.max(80, Math.min(1200, (zc / 2) / 0.125));
        const midi = Math.max(36, Math.min(84, Math.round(69 + 12 * Math.log2(estHz / 440))));
        if (rms > 0.025) {{
          notes.push({{ voice: 0, midi_note: midi, start_sec: i * 0.125, end_sec: (i + 1) * 0.125, velocity: Math.min(120, Math.round(40 + rms * 220)) }});
        }}
        if (rms > prevE * 1.45 && rms > 0.05) {{
          hits.push({{ time_sec: i * 0.125, band: estHz < 220 ? 'low_drum' : (estHz > 650 ? 'high_hat' : 'mid_snare'), velocity: 105 }});
        }}
        prevE = rms;
      }}
      STUDIO.music.blueprint.notes = notes;
      STUDIO.music.blueprint.drum_hits = hits;
      STUDIO.music.blueprint.duration_sec = dur;
      STUDIO.music.blueprint.note_count = notes.length;
      STUDIO.music.blueprint.drum_hit_count = hits.length;
      setMode('music');
      dropStatus.textContent = `Extracted ${{notes.length}} notes & ${{hits.length}} drum hits from ${{file.name}} locally! Press "Play DDSP Music".`;
    }} catch (err) {{
      dropStatus.textContent = `Audio decode error: ${{err.message}}`;
    }}
  }}
}});

let simTime = 0;
let lastTs = performance.now();

function animate(now) {{
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastTs) / 1000);
  lastTs = now;
  if (playing) simTime += dt;

  const rect = threeCanvas.parentElement.getBoundingClientRect();
  const W = Math.max(320, Math.floor(rect.width));
  const H = Math.max(180, Math.floor(rect.height));

  if (activeMode === 'music') {{
    if (audioCanvas.width !== W || audioCanvas.height !== H) {{ audioCanvas.width = W; audioCanvas.height = H; }}
    const ctx = audioCanvas.getContext('2d');
    ctx.fillStyle = '#090d14';
    ctx.fillRect(0, 0, W, H);
    const bp = STUDIO.music.blueprint;
    const dur = Math.max(0.5, bp.duration_sec || 6.0);
    const playhead = audioPlaying && audioCtx ? ((audioCtx.currentTime - audioStartTime) % dur) : (simTime % dur);

    for (const n of bp.notes || []) {{
      const x0 = (n.start_sec / dur) * W;
      const x1 = Math.max(x0 + 4, (n.end_sec / dur) * W);
      const y = H - ((n.midi_note - 28) / 72) * (H * 0.78) - 24;
      const active = playhead >= n.start_sec && playhead <= n.end_sec;
      ctx.fillStyle = active ? '#39d98a' : 'rgba(94, 194, 255, 0.55)';
      ctx.fillRect(x0, y, x1 - x0, 8);
    }}
    for (const h of bp.drum_hits || []) {{
      const x = (h.time_sec / dur) * W;
      ctx.fillStyle = h.band === 'low_drum' ? '#ff5c70' : '#f5b841';
      ctx.fillRect(x, H - 22, 3, 18);
    }}
    if (analyser && audioPlaying) {{
      const bins = new Uint8Array(analyser.frequencyBinCount);
      analyser.getByteFrequencyData(bins);
      const bw = W / bins.length;
      for (let i = 0; i < bins.length; i++) {{
        const bh = (bins[i] / 255) * (H * 0.35);
        ctx.fillStyle = 'rgba(57, 217, 138, 0.35)';
        ctx.fillRect(i * bw, H - bh, Math.max(1, bw - 1), bh);
      }}
    }}
    const px = (playhead / dur) * W;
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, H); ctx.stroke();
    hudBadge.textContent = `PyTorch DDSP Score | ${{bp.bpm}} BPM | ${{bp.note_count}} Notes | ${{bp.drum_hit_count}} Drum Hits | Press "Play DDSP Music"`;
    return;
  }}

  renderer.setSize(W, H, false);
  curCam.aspect = W / H;
  curCam.updateProjectionMatrix();

  const beatHz = (STUDIO.music.bpm || 120) / 60.0;
  const beatPulse = Math.pow(0.5 + 0.5 * Math.sin(simTime * Math.PI * 2 * beatHz), 4);

  if (activeMode === 'performer') {{
    const pbp = STUDIO.performer.blueprint;
    const dist = (pbp.camera_dist || 4.0) * orbitZoom;
    curCam.position.set(Math.sin(orbitYaw) * dist, 1.25 + orbitPitch * 2.0, Math.cos(orbitYaw) * dist);
    curCam.lookAt(0, 0.95, 0);
  }} else {{
    const bp = STUDIO.scene.blueprint;
    const dist = (bp.camera_dist || 22.0) * orbitZoom;
    curCam.position.set(Math.sin(orbitYaw) * dist, (bp.camera_height || 8.0) + orbitPitch * 10.0, Math.cos(orbitYaw) * dist);
    curCam.lookAt(0, (bp.horizon_target_y || 4.0), -18);
  }}

  if (ringMesh) {{
    ringMesh.rotation.z = -0.38 + simTime * 0.04;
    if (ringMesh.material && ringMesh.material.emissiveIntensity !== undefined) {{
      ringMesh.material.emissiveIntensity = 0.25 + beatPulse * 0.65;
    }}
  }}

  if (actorRoot) {{
    const pbp = STUDIO.performer.blueprint;
    const frames = pbp.frames || [];
    const fi = frames.length ? Math.floor((simTime * 10) % frames.length) : 0;
    const f = frames[fi] || {{ cx: 0.5, cy: 0.5, phase: simTime * 4, arm_swing: 0.6, leg_swing: 0.5, spine_lean: 0 }};
    const isDance = presetSelect.value === 'dance_stage' || activeMode === 'avsync';
    const ph = isDance ? simTime * Math.PI * 2 * beatHz : (f.phase || simTime * 4);
    const amp = isDance ? 0.95 : (pbp.motion_amplitude || 1.0);
    if (activeMode === 'performer') {{
      actorRoot.position.x = ((f.cx - 0.5) * 2.2);
      actorRoot.position.y = 0.92 + Math.abs(Math.sin(ph)) * (isDance ? 0.14 : 0.06);
    }}
    actorRoot.rotation.y = Math.sin(ph * 0.5) * (isDance ? 0.65 : 0.25);
    const sp = actorRoot.getObjectByName('spine');
    if (sp) sp.rotation.z = Math.sin(ph) * 0.18 + (f.spine_lean || 0) * 0.22;
    const aL = actorRoot.getObjectByName('armL');
    const aR = actorRoot.getObjectByName('armR');
    const lL = actorRoot.getObjectByName('legL');
    const lR = actorRoot.getObjectByName('legR');
    if (aL) {{ aL.rotation.x = Math.sin(ph) * amp; aL.rotation.z = 0.35 + Math.abs(Math.cos(ph)) * (isDance ? 0.85 : 0.2); }}
    if (aR) {{ aR.rotation.x = -Math.sin(ph) * amp; aR.rotation.z = -0.35 - Math.abs(Math.sin(ph)) * (isDance ? 0.85 : 0.2); }}
    if (lL) lL.rotation.x = -Math.sin(ph) * amp * 0.72;
    if (lR) lR.rotation.x = Math.sin(ph) * amp * 0.72;
    if (rimLightRef) rimLightRef.intensity = 1.2 + beatPulse * 1.4;
  }}

  renderer.render(curScene, curCam);
  hudBadge.textContent = `${{activeMode.toUpperCase()}} | ${{lookSelect.value}} | Drag to orbit, scroll to zoom | ${{iterLabel.textContent}}`;
}}

setMode('scene');
requestAnimationFrame(animate);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = build_studio_html(root, root / "outputs", root / "index.html")
    print(f"Built interactive studio: {out}")

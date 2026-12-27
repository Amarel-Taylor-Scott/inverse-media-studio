"""Persistent headless Playwright + Three.js WebGL2 renderer with Intrinsic PBR and G-Buffer mask passes."""

from __future__ import annotations

import functools
import http.server
import io
import socketserver
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

RENDER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; overflow: hidden; background: #000; }
  canvas { display: block; width: 100vw; height: 100vh; }
</style>
<script type="importmap">
{
  "imports": {
    "three": "/vendor/three.module.js"
  }
}
</script>
</head>
<body>
<script type="module">
import * as THREE from 'three';

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);

function colorFromRgb(arr) {
  const c = new THREE.Color();
  c.setRGB(arr[0] / 255, arr[1] / 255, arr[2] / 255, THREE.SRGBColorSpace);
  return c;
}

const textureCache = new Map();
function loadTextureSync(dataUri, isLinear = false) {
  if (!dataUri) return Promise.resolve(null);
  const key = (isLinear ? 'L:' : 'S:') + dataUri;
  if (textureCache.has(key)) return Promise.resolve(textureCache.get(key));
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const tex = new THREE.Texture(img);
      tex.colorSpace = isLinear ? THREE.NoColorSpace : THREE.SRGBColorSpace;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.needsUpdate = true;
      textureCache.set(key, tex);
      resolve(tex);
    };
    img.onerror = () => resolve(null);
    img.src = dataUri;
  });
}

function makeSkyBackdrop(bp) {
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      cTop: { value: colorFromRgb(bp.sky_top_rgb) },
      cMid: { value: colorFromRgb(bp.sky_mid_rgb) },
      cHor: { value: colorFromRgb(bp.sky_horizon_rgb) },
    },
    vertexShader: `
      varying vec3 vPos;
      void main() {
        vPos = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 cTop;
      uniform vec3 cMid;
      uniform vec3 cHor;
      varying vec3 vPos;
      void main() {
        float h = clamp(vPos.y * 2.2 + 0.08, 0.0, 1.0);
        vec3 col = mix(cHor, cMid, smoothstep(0.0, 0.38, h));
        col = mix(col, cTop, smoothstep(0.35, 1.0, h));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  return new THREE.Mesh(new THREE.SphereGeometry(280, 32, 20), mat);
}

function makeLookMaterial(baseRgb, roughness, metalness, mode, emissiveRgb = null) {
  const c = colorFromRgb(baseRgb);
  if (mode === 'wireframe_telemetry') return new THREE.MeshBasicMaterial({ color: c, wireframe: true });
  if (mode === 'intrinsic_normals') return new THREE.MeshNormalMaterial();
  if (mode === 'clay_sculpt') return new THREE.MeshStandardMaterial({ color: 0xd9d3c9, roughness: 0.88, metalness: 0.04 });
  if (mode === 'monolith_metallic') return new THREE.MeshStandardMaterial({ color: c, roughness: 0.24, metalness: 0.82 });
  const opts = { color: c, roughness, metalness };
  if (emissiveRgb) {
    opts.emissive = colorFromRgb(emissiveRgb);
    opts.emissiveIntensity = 0.28;
  }
  return new THREE.MeshStandardMaterial(opts);
}

window.__renderScene = async (bp, frameIdx = 0) => {
  const w = bp.render_width || window.innerWidth;
  const h = bp.render_height || window.innerHeight;
  renderer.setSize(w, h, false);
  renderer.toneMappingExposure = bp.exposure ?? 1.0;

  const scene = new THREE.Scene();
  const mode = bp.look_transfer_mode || 'photoreal_pbr';
  scene.background = colorFromRgb(bp.sky_mid_rgb);
  scene.fog = new THREE.FogExp2(colorFromRgb(bp.fog_rgb).getHex(), bp.fog_density ?? 0.0028);

  const fovDeg = bp.camera_fov_deg || 50;
  const camera = new THREE.PerspectiveCamera(fovDeg, w / h, 0.1, 700);
  const traj = (bp.camera_trajectory && bp.camera_trajectory[frameIdx]) || { dx: 0, dy: 0, zoom: 0 };
  const camY = bp.camera_height ?? 12.0;
  const camZ = (bp.camera_dist ?? 24.0) - (traj.zoom || 0) * 3.0;
  const targetY = (bp.horizon_target_y ?? 10.0) + (bp.camera_pitch_offset ?? 0.0);
  camera.position.set((traj.dx || 0) * 0.15, camY + (traj.dy || 0) * 0.08, camZ);
  camera.lookAt((traj.dx || 0) * 0.08, targetY, -40.0);
  camera.updateMatrixWorld();

  const skyTex = bp.use_sky_dome_map ? await loadTextureSync(bp.sky_projection_data_uri, false) : null;
  const gndTex = bp.use_projected_albedo ? await loadTextureSync(bp.ground_projection_data_uri, false) : null;
  const nrmTex = bp.use_intrinsic_pbr ? await loadTextureSync(bp.normal_map_data_uri, true) : null;
  const rghTex = bp.use_intrinsic_pbr ? await loadTextureSync(bp.roughness_map_data_uri, true) : null;

  if (bp.use_sky_dome_map && skyTex && mode !== 'clay_sculpt' && mode !== 'wireframe_telemetry' && mode !== 'intrinsic_normals') {
    const distSky = 155.0;
    const frustumH = 2.0 * distSky * Math.tan((fovDeg * Math.PI / 180) * 0.5);
    const frustumW = frustumH * (w / h);
    const horFrac = bp.horizon_frac ?? 0.42;
    const skyH = frustumH * Math.max(0.28, horFrac + 0.08);
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    const center = camera.position.clone().addScaledVector(dir, distSky);
    const up = new THREE.Vector3(0, 1, 0);
    const skyCenterY = center.y + frustumH * (0.5 - horFrac * 0.5) + (bp.sky_vertical_offset ?? 0.0);
    const skyPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(frustumW * 1.18, skyH),
      new THREE.MeshBasicMaterial({ map: skyTex, fog: false })
    );
    skyPlane.position.set(center.x, skyCenterY, center.z);
    skyPlane.lookAt(camera.position.x, skyCenterY, camera.position.z);
    scene.add(skyPlane);
  } else {
    scene.add(makeSkyBackdrop(bp));
  }

  const hemi = new THREE.HemisphereLight(
    colorFromRgb(bp.sky_top_rgb).getHex(),
    colorFromRgb(bp.ground_rgb).getHex(),
    bp.hemi_intensity ?? 1.1
  );
  scene.add(hemi);

  const sun = new THREE.DirectionalLight(colorFromRgb(bp.sun_rgb).getHex(), bp.sun_intensity ?? 1.65);
  const az = (bp.sun_azimuth_deg ?? 35) * Math.PI / 180;
  const el = (bp.sun_elevation_deg ?? 36) * Math.PI / 180;
  sun.position.set(Math.cos(el) * Math.sin(az) * 80, Math.sin(el) * 80, Math.cos(el) * Math.cos(az) * 80);
  scene.add(sun);

  const cols = bp.relief_cols || 64;
  const rows = bp.relief_rows || 44;
  const geo = new THREE.PlaneGeometry(280, 168, cols - 1, rows - 1);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  const colors = [];
  const relief = bp.relief_heights || [];
  const reliefCols = bp.relief_colors || [];
  const amp = bp.relief_amplitude ?? 10.0;
  const baseY = bp.terrain_base_y ?? -2.5;
  const skirtLift = bp.horizon_skirt_lift ?? 0.0;

  for (let i = 0; i < pos.count; i++) {
    const r = Math.floor(i / cols);
    const backWeight = Math.pow(Math.max(0.0, 1.0 - r / Math.max(1, rows - 1)), 2.2);
    const hv = i < relief.length ? relief[i] : 0;
    pos.setY(i, baseY + hv * amp + backWeight * skirtLift);
    const rgb = i < reliefCols.length ? reliefCols[i] : bp.ground_rgb;
    const c = colorFromRgb(rgb);
    colors.push(c.r, c.g, c.b);
  }
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.computeVertexNormals();

  let terrainMat;
  if (mode === 'wireframe_telemetry') {
    terrainMat = new THREE.MeshBasicMaterial({ vertexColors: true, wireframe: true });
  } else if (mode === 'intrinsic_normals') {
    terrainMat = new THREE.MeshNormalMaterial({
      normalMap: nrmTex || null,
      normalScale: new THREE.Vector2(1.4, 1.4),
    });
  } else if (mode === 'clay_sculpt') {
    terrainMat = new THREE.MeshStandardMaterial({
      color: 0xd6cfc5,
      roughness: 0.9,
      metalness: 0.03,
      normalMap: nrmTex || null,
      normalScale: new THREE.Vector2(1.2, 1.2),
    });
  } else if (bp.use_projected_albedo && gndTex) {
    terrainMat = new THREE.MeshStandardMaterial({
      map: gndTex,
      normalMap: nrmTex || null,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughnessMap: rghTex || null,
      roughness: bp.surface_roughness ?? 0.85,
      metalness: bp.surface_metalness ?? 0.04,
    });
  } else {
    terrainMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: bp.surface_roughness ?? 0.85,
      metalness: bp.surface_metalness ?? 0.05,
    });
  }
  const terrain = new THREE.Mesh(geo, terrainMat);
  terrain.position.set(0, 0, -48);
  scene.add(terrain);

  const peaks = bp.structures || [];
  for (const st of peaks) {
    const m = makeLookMaterial(
      st.rgb || bp.midground_rgb,
      bp.surface_roughness ?? 0.78,
      bp.surface_metalness ?? 0.12,
      mode
    );
    const hVal = Math.max(0.4, (st.height || 4.0) * (bp.structure_scale ?? 1.0));
    const wVal = Math.max(0.5, st.width || 4.0);
    const dVal = Math.max(0.5, st.depth || 4.0);
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(wVal, hVal, dVal), m);
    mesh.position.set(st.x || 0, baseY + hVal * 0.45 + (st.y_offset || 0), st.z || -28);
    if (st.rot_y) mesh.rotation.y = st.rot_y;
    scene.add(mesh);
  }

  renderer.render(scene, camera);
  return { ok: true, vertices: pos.count, structures: peaks.length };
};

async function renderPerformerInternal(bp, frameIdx, maskOnly) {
  const w = bp.render_width || window.innerWidth;
  const h = bp.render_height || window.innerHeight;
  renderer.setSize(w, h, false);
  renderer.toneMappingExposure = maskOnly ? 1.0 : (bp.exposure ?? 1.05);

  const scene = new THREE.Scene();
  const mode = bp.look_transfer_mode || 'photoreal_pbr';
  scene.background = maskOnly ? new THREE.Color(0x000000) : colorFromRgb(bp.backdrop_rgb || [42, 50, 56]);
  if (!maskOnly) {
    scene.fog = new THREE.FogExp2(colorFromRgb(bp.backdrop_rgb || [42, 50, 56]).getHex(), bp.fog_density ?? 0.02);
  }

  const camera = new THREE.PerspectiveCamera(bp.camera_fov_deg || 46, w / h, 0.05, 100);
  const f = (bp.frames && bp.frames[frameIdx]) || {
    cx: 0.5, cy: 0.5, scale: 1.0, phase: 0, arm_swing: 0.4, leg_swing: 0.4, spine_lean: 0.0, cam_dx: 0, cam_dy: 0
  };
  const camDist = bp.camera_dist ?? 4.2;
  const camY = bp.camera_height ?? 1.15;
  camera.position.set((f.cam_dx || 0) * 0.03, camY + (f.cam_dy || 0) * 0.02, camDist);
  camera.lookAt(0, bp.camera_target_y ?? 0.95, 0);

  if (!maskOnly) {
    const hemi = new THREE.HemisphereLight(colorFromRgb(bp.key_rgb || [245, 240, 232]).getHex(), colorFromRgb(bp.floor_rgb || [50, 56, 62]).getHex(), bp.hemi_intensity ?? 0.95);
    scene.add(hemi);
    const key = new THREE.DirectionalLight(colorFromRgb(bp.key_rgb || [255, 245, 230]).getHex(), bp.key_intensity ?? 1.5);
    key.position.set(3.2, 4.8, 3.8);
    scene.add(key);
    const rim = new THREE.DirectionalLight(colorFromRgb(bp.rim_rgb || [110, 200, 255]).getHex(), bp.rim_intensity ?? 1.3);
    rim.position.set(-3.0, 2.6, -3.5);
    scene.add(rim);

    const floorMat = makeLookMaterial(bp.floor_rgb || [48, 56, 52], 0.78, 0.12, mode);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(32, 32), floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = bp.floor_y ?? 0.0;
    scene.add(floor);

    const bgTex = bp.use_backdrop_map ? await loadTextureSync(bp.backdrop_data_uri, false) : null;
    const backMat = (bp.use_backdrop_map && bgTex && mode !== 'clay_sculpt' && mode !== 'wireframe_telemetry' && mode !== 'intrinsic_normals')
      ? new THREE.MeshBasicMaterial({ map: bgTex, fog: false })
      : new THREE.MeshStandardMaterial({ color: colorFromRgb(bp.backdrop_rgb || [42, 50, 56]), roughness: 0.92 });
    const backWall = new THREE.Mesh(new THREE.PlaneGeometry(24, 14), backMat);
    backWall.position.set(0, 4.2, -5.0);
    scene.add(backWall);
  }

  const actor = new THREE.Group();
  const scaleMul = (bp.actor_scale ?? 1.0) * (f.scale || 1.0);
  const worldX = ((f.cx ?? 0.5) - 0.5) * (bp.screen_to_world_x ?? 3.6);
  const worldY = (bp.floor_y ?? 0.0) + (bp.root_y_offset ?? 0.88) * scaleMul + (0.5 - (f.cy ?? 0.5)) * (bp.screen_to_world_y ?? 1.2);
  actor.position.set(worldX, worldY, bp.actor_z ?? 0.0);
  actor.scale.setScalar(scaleMul);
  actor.rotation.y = (bp.yaw_rad ?? 0.25) + Math.sin(f.phase || 0) * (bp.yaw_osc ?? 0.18);

  const maskMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const bodyMat = maskOnly ? maskMat : makeLookMaterial(bp.subject_primary_rgb || [185, 118, 72], bp.subject_roughness ?? 0.56, bp.subject_metalness ?? 0.12, mode);
  const accentMat = maskOnly ? maskMat : makeLookMaterial(bp.subject_accent_rgb || [235, 224, 210], 0.45, 0.18, mode, bp.rim_rgb);
  const jointMat = maskOnly ? maskMat : makeLookMaterial(bp.subject_secondary_rgb || [48, 52, 62], 0.35, 0.42, mode);

  const ampMul = bp.motion_amplitude ?? 1.0;
  const ph = (f.phase || 0) + (bp.phase_offset ?? 0.0);
  const lean = (f.spine_lean || 0) * ampMul;
  const armS = (f.arm_swing || 0.45) * ampMul;
  const legS = (f.leg_swing || 0.48) * ampMul;

  const pelvis = new THREE.Mesh(new THREE.CapsuleGeometry(0.14, 0.12, 8, 14), jointMat);
  actor.add(pelvis);

  const spineGrp = new THREE.Group();
  spineGrp.rotation.z = lean * 0.35;
  spineGrp.rotation.x = Math.abs(lean) * 0.18;
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.18, 0.38, 10, 16), bodyMat);
  torso.position.y = 0.34;
  spineGrp.add(torso);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.135, 18, 14), accentMat);
  head.position.set(0, 0.74, 0.02);
  spineGrp.add(head);

  const buildLimb = (sx, topY, upperL, lowerL, swingA, isArm) => {
    const root = new THREE.Group();
    root.position.set(sx, topY, 0);
    root.rotation.x = swingA;
    root.rotation.z = isArm ? (sx > 0 ? -0.22 - Math.abs(swingA) * 0.35 : 0.22 + Math.abs(swingA) * 0.35) : 0;
    const upper = new THREE.Mesh(new THREE.CapsuleGeometry(isArm ? 0.055 : 0.078, upperL, 8, 12), isArm ? bodyMat : jointMat);
    upper.position.y = -upperL * 0.5;
    root.add(upper);

    const elbow = new THREE.Group();
    elbow.position.y = -upperL;
    elbow.rotation.x = isArm ? -Math.max(0.15, Math.abs(swingA) * 0.85) : Math.max(0.08, -swingA * 0.72);
    const lower = new THREE.Mesh(new THREE.CapsuleGeometry(isArm ? 0.045 : 0.062, lowerL, 8, 12), accentMat);
    lower.position.y = -lowerL * 0.5;
    elbow.add(lower);
    root.add(elbow);
    return root;
  };

  spineGrp.add(buildLimb(-0.24, 0.54, 0.28, 0.26, Math.sin(ph) * armS, true));
  spineGrp.add(buildLimb(0.24, 0.54, 0.28, 0.26, -Math.sin(ph) * armS, true));
  actor.add(spineGrp);

  actor.add(buildLimb(-0.13, -0.05, 0.38, 0.36, -Math.sin(ph) * legS, false));
  actor.add(buildLimb(0.13, -0.05, 0.38, 0.36, Math.sin(ph) * legS, false));

  scene.add(actor);
  renderer.render(scene, camera);
  return { ok: true, frameIdx, maskOnly };
}

window.__renderPerformer = (bp, frameIdx = 0) => renderPerformerInternal(bp, frameIdx, false);
window.__renderPerformerMask = (bp, frameIdx = 0) => renderPerformerInternal(bp, frameIdx, true);
</script>
</body>
</html>
"""


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


class HeadlessThreeJsRenderer:
    """Keeps a single Playwright WebGL2 page warm for beauty and G-buffer mask passes."""

    def __init__(self, root_dir: Path, width: int, height: int, settle_ms: int) -> None:
        self.root_dir = root_dir
        self.width = int(width)
        self.height = int(height)
        self.settle_ms = int(settle_ms)
        self._html_path = root_dir / ".headless_render_harness.html"
        self._httpd: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self._pw: Any = None
        self._browser: Any = None
        self._page: Any = None

    def __enter__(self) -> "HeadlessThreeJsRenderer":
        self._html_path.write_text(RENDER_HTML, encoding="utf-8")
        handler = functools.partial(_QuietHandler, directory=str(self.root_dir))
        socketserver.TCPServer.allow_reuse_address = True
        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        self._page = self._browser.new_page(viewport={"width": self.width, "height": self.height})
        self._page.goto(f"http://127.0.0.1:{port}/{self._html_path.name}", wait_until="networkidle")
        self._page.wait_for_function("typeof window.__renderScene === 'function'")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._browser is not None:
            self._browser.close()
        if self._pw is not None:
            self._pw.stop()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._html_path.exists():
            self._html_path.unlink()

    def render_scene(self, blueprint: dict[str, Any], frame_idx: int) -> np.ndarray:
        payload = dict(blueprint)
        payload["render_width"] = self.width
        payload["render_height"] = self.height
        self._page.evaluate("async ([bp, idx]) => await window.__renderScene(bp, idx)", [payload, int(frame_idx)])
        self._page.wait_for_timeout(self.settle_ms)
        png_bytes = self._page.screenshot(type="png")
        return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)

    def render_performer(self, blueprint: dict[str, Any], frame_idx: int) -> np.ndarray:
        payload = dict(blueprint)
        payload["render_width"] = self.width
        payload["render_height"] = self.height
        self._page.evaluate("async ([bp, idx]) => await window.__renderPerformer(bp, idx)", [payload, int(frame_idx)])
        self._page.wait_for_timeout(self.settle_ms)
        png_bytes = self._page.screenshot(type="png")
        return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)

    def render_performer_mask(self, blueprint: dict[str, Any], frame_idx: int) -> np.ndarray:
        payload = dict(blueprint)
        payload["render_width"] = self.width
        payload["render_height"] = self.height
        self._page.evaluate("async ([bp, idx]) => await window.__renderPerformerMask(bp, idx)", [payload, int(frame_idx)])
        self._page.wait_for_timeout(self.settle_ms)
        png_bytes = self._page.screenshot(type="png")
        return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("L"), dtype=np.uint8)

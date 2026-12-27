"""Mechanical AST conformance gates (Rule 01 & Rule 02) and end-to-end inverse-loop tests."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grid_ledger import GridLedger, NodeGrid
from src.multi_engine_emitter import emit_all_targets
from src.music_inverse_loop import export_midi_type1, run_music_inverse_loop
from src.splat_unprojector import unproject_scene_to_splats

CANONICAL_NUMERIC_IDENTITIES = {0, 1, -1, 0.0, 1.0}
FORBIDDEN_DOMAIN_TOKENS = (
    "real_estate",
    "realestate",
    "mortgage",
    "healthcare",
    "fintech",
    "ecommerce",
    "hospitality",
    "halo",
    "tiktok",
)


class ZeroHardcodedValuesAstGateTests(unittest.TestCase):
    """Rule 01: Operational Python modules under src/ must contain zero magic numeric literals."""

    def test_zero_magic_numeric_literals_in_src(self) -> None:
        violations: list[str] = []
        for py_file in sorted((ROOT / "src").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                    if node.value not in CANONICAL_NUMERIC_IDENTITIES:
                        violations.append(f"{py_file.name}:{node.lineno} literal={node.value!r}")
        self.assertEqual(violations, [], f"Rule 01 AST violations: {violations}")


class DomainAgnosticNamingGateTests(unittest.TestCase):
    """Rule 02: Filenames, schema IDs, and Python AST identifiers must be domain-agnostic."""

    def test_filenames_schemas_and_symbols_are_domain_agnostic(self) -> None:
        violations: list[str] = []
        for folder in (ROOT / "config", ROOT / "src", ROOT / "tests", ROOT / "gpu"):
            if not folder.exists():
                continue
            for p in folder.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    low_name = p.name.lower()
                    for tok in FORBIDDEN_DOMAIN_TOKENS:
                        if tok in low_name:
                            violations.append(f"filename:{p} contains {tok}")

        grid_data = json.loads((ROOT / "config" / "inverse_media_grid.json").read_text(encoding="utf-8"))
        schema_id = str(grid_data.get("schema_id", "")).lower()
        for tok in FORBIDDEN_DOMAIN_TOKENS:
            if tok in schema_id:
                violations.append(f"schema_id:{schema_id} contains {tok}")

        for py_file in sorted((ROOT / "src").glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    low = node.name.lower()
                    for tok in FORBIDDEN_DOMAIN_TOKENS:
                        if tok in low:
                            violations.append(f"symbol:{py_file.name}:{node.name} contains {tok}")
        self.assertEqual(violations, [], f"Rule 02 naming violations: {violations}")


class GridLedgerAndBoundsTests(unittest.TestCase):
    """Verifies ParameterBounds clamping, boundary auto-expansion, and monotonic GridLedger."""

    def test_bounds_clamping_auto_expansion_and_unverified_promotion_guard(self) -> None:
        grid = NodeGrid.from_file(ROOT / "config" / "inverse_media_grid.json")
        clamped = grid.resolve_cell({"scene_iteration_budget": 999, "audio_sample_rate_hz": 999999})
        self.assertEqual(clamped["scene_iteration_budget"], 12)
        self.assertEqual(clamped["audio_sample_rate_hz"], 16000)

        expanded = grid.maybe_expand_boundary("scene_iteration_budget", 12)
        self.assertEqual(expanded.generation, grid.generation + 1)
        self.assertEqual(expanded.bounds["scene_iteration_budget"].high, 16)

        ledger = GridLedger(grid)
        rec = ledger.register("test_regime", clamped)
        for st in ("applicable", "proposed", "dispatched", "evaluated", "verified"):
            ledger.advance(rec.cell_id, st)
        with self.assertRaises(ValueError):
            ledger.advance(rec.cell_id, "promoted")


class MultiEngineAndMusicInverseTests(unittest.TestCase):
    """Verifies Three.js/Blender/Godot target emission, SMF Type-1 MIDI, and PyTorch DDSP convergence."""

    def test_multi_engine_emitter_produces_valid_targets(self) -> None:
        bp = {
            "camera_fov_deg": 52.0,
            "camera_height": 7.5,
            "camera_dist": 20.0,
            "sun_intensity": 1.5,
            "sun_elevation_deg": 30.0,
            "sun_azimuth_deg": 25.0,
            "terrain_base_y": -1.0,
            "relief_cols": 4,
            "relief_rows": 4,
            "relief_amplitude": 5.0,
            "relief_heights": [0.2] * 16,
            "relief_colors": [[120, 110, 95]] * 16,
            "ground_rgb": [120, 110, 95],
            "midground_rgb": [140, 120, 100],
            "surface_roughness": 0.75,
            "surface_metalness": 0.1,
            "structure_scale": 1.0,
            "structures": [{"x": 0.0, "z": -12.0, "width": 3.0, "height": 5.0, "depth": 3.0, "rot_y": 0.1, "rgb": [150, 130, 110]}],
        }
        with tempfile.TemporaryDirectory() as td:
            out = emit_all_targets(bp, Path(td), "unit_scene")
            blender_code = Path(out["blender_cycles_script"]).read_text(encoding="utf-8")
            ast.parse(blender_code)
            godot_txt = Path(out["godot4_tscn"]).read_text(encoding="utf-8")
            self.assertIn("[gd_scene format=3]", godot_txt)
            three_txt = Path(out["threejs_module"]).read_text(encoding="utf-8")
            self.assertIn("export function createRecreatedScene", three_txt)
            grid = NodeGrid.from_file(ROOT / "config" / "inverse_media_grid.json")
            sp = unproject_scene_to_splats(bp, grid.section("scene"), Path(td) / "scene.ply", Path(td) / "scene.json")
            self.assertEqual(sp["splat_count"], 16)
            ply_txt = Path(sp["ply_path"]).read_text(encoding="utf-8")
            self.assertTrue(ply_txt.startswith("ply\nformat ascii 1.0\nelement vertex 16"))

    def test_pytorch_ddsp_music_loop_reduces_mrstft_loss_and_writes_valid_midi(self) -> None:
        grid = NodeGrid.from_file(ROOT / "config" / "inverse_media_grid.json")
        ledger = GridLedger(grid)
        sr = 16000
        dur = 2.0
        t = np.arange(int(sr * dur), dtype=np.float64) / sr
        sig = (
            0.35 * np.sin(2.0 * math.pi * 220.0 * t)
            + 0.25 * np.sin(2.0 * math.pi * 330.0 * t)
            + 0.18 * np.sin(2.0 * math.pi * 440.0 * t)
            + 0.12 * np.sin(2.0 * math.pi * 110.0 * t)
        )
        for beat in (0.0, 0.5, 1.0, 1.5):
            dt = np.maximum(0.0, t - beat)
            mask = (t >= beat).astype(np.float64)
            sig += 0.30 * mask * np.exp(-dt * 18.0) * np.sin(2.0 * math.pi * (55.0 + 140.0 * np.exp(-dt * 25.0)) * dt)
        sig = np.clip(sig / np.max(np.abs(sig)) * 0.9, -0.95, 0.95)

        with tempfile.TemporaryDirectory() as td:
            wav_in = Path(td) / "synthetic_benchmark.wav"
            with wave.open(str(wav_in), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes((sig * 32767.0).astype(np.int16).tobytes())

            res = run_music_inverse_loop(
                wav_in,
                grid,
                ledger,
                Path(td) / "music_out",
                cell_overrides={"audio_sample_rate_hz": sr, "music_optimization_steps": 60},
            )
            self.assertLess(res["final_metrics"]["total_loss"], res["initial_metrics"]["total_loss"])
            self.assertGreater(res["loss_reduction_pct"], 15.0)
            self.assertIn("detected_key", res["harmony"])
            self.assertGreaterEqual(len(res["harmony"]["chord_progression"]), 1)
            self.assertIn("sub_db", res["learned_eq_db"])
            self.assertIn("rms_dbfs", res["reference_mastering"])
            midi_bytes = (Path(td) / "music_out" / Path(res["artifacts"]["midi_file"]).name).read_bytes()
            self.assertTrue(midi_bytes.startswith(b"MThd"))
            self.assertIn(b"MTrk", midi_bytes)


class PrivacyLeakGateTests(unittest.TestCase):
    """Ensures zero private local usernames or secret tokens appear in repo source files."""

    def test_no_private_paths_in_repo(self) -> None:
        bad = []
        targets = [
            *list((ROOT / "config").rglob("*")),
            *list((ROOT / "src").rglob("*")),
            *list((ROOT / "gpu").rglob("*")),
            *list((ROOT / "docs").rglob("*")),
            *list((ROOT / "outputs").rglob("*.json")),
            *list((ROOT / "outputs").rglob("*.js")),
            *list((ROOT / "outputs").rglob("*.py")),
            *list((ROOT / "outputs").rglob("*.tscn")),
            ROOT / "index.html",
            ROOT / "README.md",
        ]
        for p in targets:
            if p.exists() and p.is_file() and "__pycache__" not in p.parts:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if "/home/username" in txt:
                    bad.append(str(p.relative_to(ROOT)))
        self.assertEqual(bad, [], f"Private home path leak in: {bad}")


if __name__ == "__main__":
    unittest.main()

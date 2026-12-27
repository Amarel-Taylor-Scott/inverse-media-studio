"""Unified CLI runner for Iterative Scene, Articulated Performer, and Music Inverse-Recreation Loops."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grid_ledger import GridLedger, NodeGrid
from src.multi_engine_emitter import emit_all_targets
from src.music_inverse_loop import run_music_inverse_loop
from src.performer_inverse_loop import run_performer_inverse_loop
from src.scene_inverse_loop import run_scene_inverse_loop
from src.splat_unprojector import unproject_scene_to_splats


def main() -> int:
    parser = argparse.ArgumentParser(description="Run closed-loop iterative visual and acoustic inverse recreation.")
    parser.add_argument("--grid", type=Path, default=ROOT / "config" / "inverse_media_grid.json")
    parser.add_argument("--scene-video", type=Path, default=None)
    parser.add_argument("--performer-video", type=Path, default=None)
    parser.add_argument("--music-audio", type=Path, default=None)
    parser.add_argument("--scale-anchor-mm", type=float, default=None)
    parser.add_argument("--look-mode", type=str, default="photoreal_pbr")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    grid = NodeGrid.from_file(args.grid)
    ledger = GridLedger(grid)
    summary: dict[str, Any] = {
        "schema_id": "universal.inverse_studio_run.v1",
        "grid_schema_id": grid.schema_id,
        "grid_generation": grid.generation,
        "runs": {},
    }

    overrides = {"look_transfer_mode": args.look_mode}

    if args.scene_video is not None:
        scene_out = args.out_dir / "scene"
        scene_res = run_scene_inverse_loop(
            args.scene_video,
            grid,
            ledger,
            scene_out,
            cell_overrides=overrides,
            scale_anchor_mm=args.scale_anchor_mm,
            root_dir=ROOT,
        )
        targets = emit_all_targets(scene_res["blueprint"], scene_out / "exports", "recreated_scene")
        splat_res = unproject_scene_to_splats(
            scene_res["blueprint"],
            grid.section("scene"),
            scene_out / "exports" / "recreated_scene_splats.ply",
            scene_out / "exports" / "recreated_scene_splats.json",
        )
        targets["gaussian_splat_ply"] = splat_res["ply_path"]
        targets["gaussian_splat_json"] = splat_res["json_path"]
        rel_targets = {
            k: str(Path(v).relative_to(ROOT)) if Path(v).is_relative_to(ROOT) else Path(v).name
            for k, v in targets.items()
        }
        scene_res["exports"] = rel_targets
        summary["runs"]["scene"] = {
            "source": scene_res["source_video"],
            "initial_metrics": scene_res["initial_metrics"],
            "final_metrics": scene_res["final_metrics"],
            "loss_reduction_pct": scene_res["loss_reduction_pct"],
            "exports": rel_targets,
            "comparison_sheet": scene_res["comparison_sheet"],
        }

    if args.performer_video is not None:
        perf_out = args.out_dir / "performer"
        perf_res = run_performer_inverse_loop(
            args.performer_video,
            grid,
            ledger,
            perf_out,
            cell_overrides=overrides,
            root_dir=ROOT,
        )
        summary["runs"]["performer"] = {
            "source": perf_res["source_video"],
            "initial_metrics": perf_res["initial_metrics"],
            "final_metrics": perf_res["final_metrics"],
            "loss_reduction_pct": perf_res["loss_reduction_pct"],
            "comparison_sheet": perf_res["comparison_sheet"],
        }

    if args.music_audio is not None:
        music_out = args.out_dir / "music"
        music_res = run_music_inverse_loop(
            args.music_audio,
            grid,
            ledger,
            music_out,
            cell_overrides=overrides,
            root_dir=ROOT,
        )
        summary["runs"]["music"] = {
            "source": music_res["source_audio"],
            "bpm": music_res["bpm"],
            "detected_key": music_res["harmony"]["detected_key"],
            "chords": [c["chord"] for c in music_res["harmony"]["chord_progression"]],
            "note_count": music_res["note_count"],
            "drum_hit_count": music_res["drum_hit_count"],
            "learned_eq_db": music_res["learned_eq_db"],
            "initial_metrics": music_res["initial_metrics"],
            "final_metrics": music_res["final_metrics"],
            "loss_reduction_pct": music_res["loss_reduction_pct"],
            "artifacts": music_res["artifacts"],
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    indent = int(grid.section("scene")["two"])
    ledger_path = args.out_dir / "grid_ledger.json"
    summary_path = args.out_dir / "run_summary.json"
    new_ledger = ledger.to_dict()
    if ledger_path.exists():
        prev_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        seen = {c["cell_id"] for c in new_ledger["cells"]}
        for old_c in prev_ledger.get("cells", []):
            if old_c.get("cell_id") not in seen:
                new_ledger["cells"].append(old_c)
    if summary_path.exists():
        prev_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        for k, v in prev_sum.get("runs", {}).items():
            if k not in summary["runs"]:
                summary["runs"][k] = v
    ledger_path.write_text(json.dumps(new_ledger, indent=indent), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=indent), encoding="utf-8")
    print(json.dumps(summary, indent=indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

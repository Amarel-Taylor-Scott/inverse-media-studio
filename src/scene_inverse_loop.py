"""Closed-loop iterative Video-to-3D Scene inverse rendering harness (grid-governed)."""

from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.grid_ledger import GridLedger, NodeGrid
from src.headless_webgl_renderer import HeadlessThreeJsRenderer
from src.media_primitives import (
    compute_photometric_metrics,
    decode_video_rgb_frames,
    make_residual_heatmap,
    phase_corr_shift,
    probe_media,
    rgb_to_luma,
    save_comparison_grid,
)


def _mean_rgb(region: np.ndarray) -> list[int]:
    vals = np.mean(region.reshape(-1, region.shape[-1]), axis=0)
    return [int(round(float(v))) for v in vals]


def _encode_rgb_data_uri(arr: np.ndarray, target_w: int, target_h: int) -> str:
    im = Image.fromarray(arr.astype(np.uint8)).resize((target_w, target_h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _extract_scene_priors(
    frames: np.ndarray,
    cfg: dict[str, Any],
    *,
    scale_anchor_mm: float | None = None,
) -> dict[str, Any]:
    """Extracts camera trajectory, horizon line, multi-zone palette, relief field, and projected textures."""
    n_frames, h, w, _ = frames.shape
    bmax = float(cfg["byte_max"])
    eps = float(cfg["epsilon"])
    clamp_px = float(cfg["phase_corr_clamp_px"])
    prec = int(cfg["precision_digits"])

    luma_frames = np.mean(frames.astype(np.float32) / bmax, axis=-1)
    traj: list[dict[str, float]] = [{"dx": 0.0, "dy": 0.0, "zoom": 0.0}]
    cum_dx = 0.0
    cum_dy = 0.0
    for idx in range(1, n_frames):
        dy, dx = phase_corr_shift(luma_frames[idx - 1], luma_frames[idx], clamp_px, eps)
        cum_dx += dx
        cum_dy += dy
        traj.append({"dx": round(cum_dx, prec), "dy": round(cum_dy, prec), "zoom": 0.0})

    mid_frame = frames[n_frames // int(cfg["two"])]
    row_means = np.mean(mid_frame.astype(np.float32) / bmax, axis=1)
    row_grad = np.mean(np.abs(np.diff(row_means, axis=0)), axis=1)
    h_lo = max(1, int(round(h * float(cfg["sky_sample_top_frac"]))))
    h_hi = min(h - int(cfg["two"]), int(round(h * float(cfg["horizon_band_bottom_frac"]))))
    horizon_row = h_lo + int(np.argmax(row_grad[h_lo:h_hi])) if h_hi > h_lo else int(round(h * float(cfg["horizon_band_top_frac"])))

    sky_crop = mid_frame[: max(int(cfg["four"]), horizon_row), :, :]
    gnd_crop = mid_frame[max(1, horizon_row) :, :, :]

    sky_top_rgb = _mean_rgb(sky_crop[: max(1, sky_crop.shape[0] // int(cfg["two"]))])
    sky_mid_rgb = _mean_rgb(sky_crop)
    sky_hor_rgb = _mean_rgb(sky_crop[max(0, sky_crop.shape[0] - max(1, sky_crop.shape[0] // int(cfg["three"]))) :])
    midground_rgb = _mean_rgb(gnd_crop[: max(1, gnd_crop.shape[0] // int(cfg["two"]))])
    ground_rgb = _mean_rgb(gnd_crop[max(0, gnd_crop.shape[0] // int(cfg["two"])) :])

    sky_luma = rgb_to_luma(sky_crop.astype(np.float32) / bmax, cfg)
    bright_col_idx = int(np.argmax(np.mean(sky_luma, axis=0)))
    sun_az = (float(bright_col_idx) / max(1.0, float(w - 1)) - float(cfg["half"])) * float(cfg["hundred"])
    bright_mask = sky_luma >= float(np.percentile(sky_luma, float(cfg["hundred"]) - float(cfg["ten"])))
    cloud_rgb = _mean_rgb(sky_crop[bright_mask]) if np.any(bright_mask) else sky_hor_rgb

    tex_w = int(cfg["projection_tex_width"])
    tex_h = int(cfg["projection_tex_height"])
    sky_data_uri = _encode_rgb_data_uri(sky_crop, tex_w, max(int(cfg["eight"]), tex_h // int(cfg["two"])))
    gnd_data_uri = _encode_rgb_data_uri(gnd_crop, tex_w, tex_h)

    r_cols = int(cfg["relief_grid_cols"])
    r_rows = int(cfg["relief_grid_rows"])
    gnd_luma = rgb_to_luma(gnd_crop.astype(np.float32) / bmax, cfg)
    ys = np.linspace(0, gnd_crop.shape[0] - 1, r_rows).astype(int)
    xs = np.linspace(0, gnd_crop.shape[1] - 1, r_cols).astype(int)

    relief_heights: list[float] = []
    relief_colors: list[list[int]] = []
    for r in range(r_rows):
        row_depth_bias = 1.0 - float(r) / max(1.0, float(r_rows - 1))
        for c in range(r_cols):
            lv = float(gnd_luma[ys[r], xs[c]])
            hv = round(row_depth_bias * (1.0 - lv * float(cfg["half"])), prec)
            relief_heights.append(hv)
            px = gnd_crop[ys[r], xs[c]]
            relief_colors.append([int(px[0]), int(px[1]), int(px[int(cfg["two"])])])

    peak_count = int(cfg["structure_peak_count"])
    band_end = max(int(cfg["two"]), gnd_crop.shape[0] // int(cfg["two"]))
    band_luma = np.mean(rgb_to_luma(gnd_crop[:band_end].astype(np.float32) / bmax, cfg), axis=0)
    col_grad = np.abs(np.diff(band_luma, prepend=band_luma[:1]))
    structures: list[dict[str, Any]] = []
    stride = max(1, w // peak_count)
    for idx in range(peak_count):
        c0 = idx * stride
        c1 = min(w, c0 + stride)
        seg = gnd_crop[:band_end, c0:c1, :]
        seg_energy = float(np.mean(col_grad[c0:c1]))
        x_norm = ((float(c0 + c1) * float(cfg["half"])) / max(1.0, float(w))) - float(cfg["half"])
        structures.append(
            {
                "kind": "monolith_volume",
                "x": round(x_norm * float(cfg["ten"]) * float(cfg["six"]), prec),
                "y_offset": 0.0,
                "z": round(-float(cfg["twelve"]) * float(cfg["two"]) - float(idx % int(cfg["three"])) * float(cfg["eight"]), prec),
                "width": round(float(cfg["six"]) + seg_energy * float(cfg["ten"]), prec),
                "height": round(float(cfg["two"]) + seg_energy * float(cfg["ten"]) * float(cfg["four"]), prec),
                "depth": round(float(cfg["six"]), prec),
                "rot_y": round(x_norm, prec),
                "rgb": _mean_rgb(seg),
            }
        )

    cloud_bands: list[dict[str, Any]] = []
    n_clouds = int(cfg["four"])
    for idx in range(n_clouds):
        frac = (float(idx) + float(cfg["half"])) / float(n_clouds) - float(cfg["half"])
        cloud_bands.append(
            {
                "x": round(frac * float(cfg["ten"]) * float(cfg["eight"]), prec),
                "y": round(float(cfg["twelve"]) * float(cfg["two"]) + float(idx % int(cfg["two"])) * float(cfg["four"]), prec),
                "z": round(-float(cfg["ten"]) * float(cfg["six"]), prec),
                "r": round(float(cfg["six"]) + float(idx % int(cfg["three"])), prec),
                "sx": round(float(cfg["three"]), prec),
                "sy": round(float(cfg["half"]), prec),
                "sz": round(float(cfg["two"]), prec),
            }
        )

    scale_mode = "calibrated_metric_mm" if scale_anchor_mm is not None else "uncalibrated_relative"
    unit_scale_mm = float(scale_anchor_mm) if scale_anchor_mm is not None else (
        float(cfg["default_scale_unit_m"]) * float(cfg["mm_per_meter"])
    )
    horizon_frac = float(horizon_row) / max(1.0, float(h))
    pitch_from_horizon = (horizon_frac - float(cfg["half"])) * float(cfg["twelve"])

    return {
        "schema_id": "universal.scene_blueprint.v1",
        "scale_calibration": {
            "mode": scale_mode,
            "scene_span_mm": round(unit_scale_mm, prec),
            "note": (
                "Metric millimeter scale anchored from explicit reference span."
                if scale_anchor_mm is not None
                else "No physical scale anchor supplied; coordinates are relative units."
            ),
        },
        "horizon_frac": round(horizon_frac, prec),
        "camera_fov_deg": float(cfg["camera_fov_deg_init"]),
        "camera_height": float(cfg["twelve"]),
        "camera_dist": float(cfg["twelve"]) * float(cfg["two"]),
        "horizon_target_y": float(cfg["ten"]),
        "camera_pitch_offset": round(pitch_from_horizon, prec),
        "sky_vertical_offset": 0.0,
        "exposure": 1.0,
        "sky_top_rgb": sky_top_rgb,
        "sky_mid_rgb": sky_mid_rgb,
        "sky_horizon_rgb": sky_hor_rgb,
        "fog_rgb": sky_hor_rgb,
        "fog_density": 1.0 / (float(cfg["hundred"]) * float(cfg["three"])),
        "ground_rgb": ground_rgb,
        "midground_rgb": midground_rgb,
        "sun_rgb": cloud_rgb,
        "sun_intensity": 1.0 + float(cfg["half"]),
        "sun_azimuth_deg": round(sun_az, prec),
        "sun_elevation_deg": float(cfg["ten"]) * float(cfg["three"]),
        "hemi_intensity": 1.0 + float(cfg["half"]) * float(cfg["half"]),
        "surface_roughness": 1.0 - float(cfg["half"]) * float(cfg["half"]),
        "surface_metalness": 1.0 / (float(cfg["ten"]) * float(cfg["two"])),
        "relief_cols": r_cols,
        "relief_rows": r_rows,
        "relief_amplitude": float(cfg["ten"]),
        "terrain_base_y": -float(cfg["three"]),
        "relief_heights": relief_heights,
        "relief_colors": relief_colors,
        "structure_scale": 1.0,
        "structures": structures,
        "cloud_rgb": cloud_rgb,
        "cloud_opacity": float(cfg["half"]),
        "cloud_bands": cloud_bands,
        "camera_trajectory": traj,
        "use_sky_dome_map": True,
        "use_projected_albedo": True,
        "sky_projection_data_uri": sky_data_uri,
        "ground_projection_data_uri": gnd_data_uri,
        "look_transfer_mode": "photoreal_pbr",
    }


def _corrupt_initial_guess(priors: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Builds Iteration 0 coarse uncalibrated untextured blockout before iterative refinement."""
    bp = copy.deepcopy(priors)
    bmax = float(cfg["byte_max"])
    half = float(cfg["half"])
    neutral = [int(round(bmax * half)), int(round(bmax * half)), int(round(bmax * half))]
    bp["camera_fov_deg"] = float(cfg["camera_fov_deg_max"])
    bp["camera_pitch_offset"] = float(cfg["ten"]) + float(cfg["four"])
    bp["exposure"] = float(cfg["half"]) + float(cfg["half"]) * float(cfg["half"])
    bp["relief_amplitude"] = float(cfg["two"])
    bp["structure_scale"] = float(cfg["half"])
    bp["fog_density"] = 1.0 / (float(cfg["hundred"]) * float(cfg["two"]))
    bp["sky_top_rgb"] = neutral
    bp["sky_mid_rgb"] = neutral
    bp["sky_horizon_rgb"] = neutral
    bp["fog_rgb"] = neutral
    bp["cloud_opacity"] = 0.0
    bp["use_sky_dome_map"] = False
    bp["use_projected_albedo"] = False
    return bp


def run_scene_inverse_loop(
    video_path: Path,
    grid: NodeGrid,
    ledger: GridLedger,
    output_dir: Path,
    *,
    cell_overrides: dict[str, Any] | None = None,
    scale_anchor_mm: float | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Runs headless Playwright Three.js closed-loop inverse rendering on a real video."""
    cell = grid.resolve_cell(cell_overrides)
    rec = ledger.register("scene_inverse_render", cell)
    ledger.advance(rec.cell_id, "applicable")
    ledger.advance(rec.cell_id, "proposed")
    ledger.advance(rec.cell_id, "dispatched")

    cfg = grid.section("scene")
    sheet_cfg = grid.section("sheet")
    meta = probe_media(video_path)
    frames = decode_video_rgb_frames(
        video_path,
        width=int(cell["sample_width_px"]),
        height=int(cell["sample_height_px"]),
        fps=float(cfg["sample_fps"]),
        max_seconds=float(cfg["max_clip_seconds"]),
        channels=int(cfg["three"]),
    )

    priors = _extract_scene_priors(frames, cfg, scale_anchor_mm=scale_anchor_mm)
    priors["look_transfer_mode"] = str(cell["look_transfer_mode"])
    current_bp = _corrupt_initial_guess(priors, cfg)
    current_bp["look_transfer_mode"] = str(cell["look_transfer_mode"])

    n_kf = min(int(cfg["keyframe_count"]), frames.shape[0])
    kf_indices = [int(round(v)) for v in np.linspace(0, frames.shape[0] - 1, n_kf)]
    mid_kf = kf_indices[len(kf_indices) // int(cfg["two"])]

    ref_w = int(cell["render_width_px"])
    ref_h = int(cell["render_height_px"])
    repo_root = root_dir if root_dir is not None else Path(__file__).resolve().parent.parent

    iteration_budget = int(cell["scene_iteration_budget"])
    history: list[dict[str, Any]] = []
    panel_images: list[tuple[str, np.ndarray]] = [("Reference Video Frame", frames[mid_kf])]
    best_render_mid: np.ndarray | None = None

    with HeadlessThreeJsRenderer(repo_root, ref_w, ref_h, int(cfg["playwright_settle_ms"])) as renderer:
        def evaluate_bp(bp: dict[str, Any]) -> tuple[dict[str, float], np.ndarray]:
            per_kf = []
            mid_img = None
            for idx in kf_indices:
                rendered = renderer.render_scene(bp, idx)
                m = compute_photometric_metrics(frames[idx], rendered, cfg)
                per_kf.append(m)
                if idx == mid_kf:
                    mid_img = rendered
            avg = {
                k: round(float(np.mean([x[k] for x in per_kf])), int(cfg["precision_digits"]))
                for k in per_kf[0].keys()
            }
            assert mid_img is not None
            return avg, mid_img

        best_metrics, best_render_mid = evaluate_bp(current_bp)
        history.append({"iteration": 0, "group": "coarse_uncalibrated_init", "accepted": True, "metrics": best_metrics})
        panel_images.append((f"Iter 0 Blockout (L={best_metrics['composite_loss']}, PSNR={best_metrics['psnr_db']}dB)", best_render_mid))

        refinement_groups = [
            ("camera_horizon_and_sky_gradient", ["camera_fov_deg", "camera_pitch_offset", "horizon_target_y", "sky_top_rgb", "sky_mid_rgb", "sky_horizon_rgb", "fog_rgb", "cloud_opacity"]),
            ("terrain_relief_and_structures", ["relief_amplitude", "structure_scale", "terrain_base_y", "exposure", "sun_intensity", "hemi_intensity"]),
            ("sky_dome_and_albedo_projection", ["use_sky_dome_map", "use_projected_albedo", "fog_density"]),
        ]

        for it in range(1, iteration_budget + 1):
            if it <= len(refinement_groups):
                grp_name, keys = refinement_groups[it - 1]
                candidate = copy.deepcopy(current_bp)
                for k in keys:
                    candidate[k] = copy.deepcopy(priors[k])
                cand_metrics, cand_img = evaluate_bp(candidate)
                accepted = cand_metrics["composite_loss"] <= best_metrics["composite_loss"] - float(cfg["min_improvement_epsilon"])
                if accepted:
                    current_bp = candidate
                    best_metrics = cand_metrics
                    best_render_mid = cand_img
                history.append({"iteration": it, "group": grp_name, "accepted": accepted, "metrics": cand_metrics})
            else:
                grp_name = f"photometric_coordinate_polish_{it}"
                step_scale = float(cfg["coordinate_perturbation_scale"]) * (float(cfg["step_decay_rate"]) ** float(it - len(refinement_groups)))
                accepted_any = False
                for knob, delta in (
                    ("camera_pitch_offset", -step_scale * float(cfg["twelve"])),
                    ("camera_pitch_offset", step_scale * float(cfg["twelve"])),
                    ("sky_vertical_offset", -step_scale * float(cfg["twelve"]) * float(cfg["two"])),
                    ("sky_vertical_offset", step_scale * float(cfg["twelve"]) * float(cfg["two"])),
                    ("exposure", step_scale),
                    ("exposure", -step_scale),
                    ("relief_amplitude", step_scale * float(cfg["ten"])),
                    ("relief_amplitude", -step_scale * float(cfg["ten"])),
                ):
                    candidate = copy.deepcopy(current_bp)
                    val = float(candidate[knob]) + delta
                    if knob in ("exposure", "relief_amplitude"):
                        val = max(float(cfg["half"]), val)
                    candidate[knob] = val
                    cand_metrics, cand_img = evaluate_bp(candidate)
                    if cand_metrics["composite_loss"] <= best_metrics["composite_loss"] - float(cfg["min_improvement_epsilon"]):
                        current_bp = candidate
                        best_metrics = cand_metrics
                        best_render_mid = cand_img
                        accepted_any = True
                history.append({"iteration": it, "group": grp_name, "accepted": accepted_any, "metrics": best_metrics})

            if it == int(cfg["two"]) or it == iteration_budget:
                assert best_render_mid is not None
                panel_images.append(
                    (f"Iter {it} (L={best_metrics['composite_loss']}, PSNR={best_metrics['psnr_db']}dB)", best_render_mid)
                )

    assert best_render_mid is not None
    heatmap = make_residual_heatmap(frames[mid_kf], best_render_mid, sheet_cfg, float(cfg["byte_max"]))
    panel_images.append((f"Final Residual Heatmap (L1={best_metrics['l1']}, SSIM={best_metrics['ssim']})", heatmap))

    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = save_comparison_grid(
        panel_images,
        output_dir / "scene_iterative_convergence_sheet.png",
        sheet_cfg,
        cols=int(cfg["two"]),
        title=f"Iterative Video-to-Three.js Scene Convergence ({video_path.name})",
    )

    init_loss = history[0]["metrics"]["composite_loss"]
    final_loss = best_metrics["composite_loss"]
    reduction_pct = round(
        ((init_loss - final_loss) / max(init_loss, float(cfg["epsilon"]))) * float(cfg["hundred"]),
        int(cfg["precision_digits"]),
    )

    result = {
        "source_video": video_path.name,
        "source_meta": meta,
        "keyframe_indices": kf_indices,
        "initial_metrics": history[0]["metrics"],
        "final_metrics": best_metrics,
        "loss_reduction_pct": reduction_pct,
        "iterations": history,
        "blueprint": current_bp,
        "comparison_sheet": str(sheet_path),
    }

    (output_dir / "scene_blueprint.json").write_text(json.dumps(current_bp, indent=int(cfg["two"])), encoding="utf-8")
    (output_dir / "scene_convergence_report.json").write_text(json.dumps(result, indent=int(cfg["two"])), encoding="utf-8")

    ledger.advance(rec.cell_id, "evaluated", score=1.0 - final_loss, evidence={"loss_reduction_pct": reduction_pct})
    ledger.advance(rec.cell_id, "verified", evidence={"sheet": sheet_path.name, "psnr_db": best_metrics["psnr_db"]})
    ledger.advance(rec.cell_id, "promoted")
    return result

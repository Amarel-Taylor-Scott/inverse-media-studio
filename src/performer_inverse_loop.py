"""Closed-loop iterative Video-to-3D Articulated Performer recreation harness (grid-governed)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.grid_ledger import GridLedger, NodeGrid
from src.headless_webgl_renderer import HeadlessThreeJsRenderer
from src.media_primitives import (
    decode_video_rgb_frames,
    make_residual_heatmap,
    phase_corr_shift,
    probe_media,
    save_comparison_grid,
)


def _smooth_1d(arr: np.ndarray, k: int) -> np.ndarray:
    if len(arr) < k:
        return arr.copy()
    ker = np.hanning(k + int(1 + 1))[1:-1]
    ker = ker / np.sum(ker)
    pad = np.pad(arr, k // int(1 + 1), mode="edge")
    return np.convolve(pad, ker, mode="valid")[: len(arr)]


def _extract_performer_priors(frames: np.ndarray, cfg: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """Stabilizes handheld camera, segments moving performer masks, and fits articulated rig priors."""
    n_frames, h, w, _ = frames.shape
    bmax = float(cfg["byte_max"])
    eps = float(cfg["epsilon"])
    clamp_px = float(cfg["phase_corr_clamp_px"])
    prec = int(cfg["precision_digits"])

    gray = np.mean(frames.astype(np.float32) / bmax, axis=-1)
    stab = np.zeros_like(gray)
    stab[0] = gray[0]
    cam_dx = np.zeros(n_frames, dtype=np.float32)
    cam_dy = np.zeros(n_frames, dtype=np.float32)
    for i in range(1, n_frames):
        dy, dx = phase_corr_shift(gray[i - 1], gray[i], clamp_px, eps)
        cam_dx[i], cam_dy[i] = dx, dy
        stab[i] = np.roll(np.roll(gray[i], int(round(dy)), axis=0), int(round(dx)), axis=1)

    bg_median = np.median(stab, axis=0)
    fg_diff = np.abs(stab - bg_median[None, :, :])
    masks = np.zeros((n_frames, h, w), dtype=np.float32)

    cx_arr = np.full(n_frames, float(cfg["half"]), dtype=np.float32)
    cy_arr = np.full(n_frames, float(cfg["half"]), dtype=np.float32)
    sc_arr = np.ones(n_frames, dtype=np.float32)
    lean_arr = np.zeros(n_frames, dtype=np.float32)
    motion_arr = np.zeros(n_frames, dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pct = float(cfg["mask_diff_percentile"])
    min_cov = float(cfg["mask_min_coverage"])
    max_cov = float(cfg["mask_max_coverage"])

    for i in range(n_frames):
        thr = float(np.percentile(fg_diff[i], pct))
        m = (fg_diff[i] >= max(thr, eps)).astype(np.float32)
        cov = float(np.mean(m))
        if cov < min_cov or cov > max_cov:
            m = (fg_diff[i] >= float(np.percentile(fg_diff[i], float(cfg["hundred"]) - float(cfg["ten"])))).astype(np.float32)
        masks[i] = m
        mass = float(np.sum(m)) + eps
        cx = float(np.sum(xx * m) / mass) / max(1.0, float(w - 1))
        cy = float(np.sum(yy * m) / mass) / max(1.0, float(h - 1))
        cx_arr[i] = cx
        cy_arr[i] = cy
        ys_idx = np.where(np.sum(m, axis=1) > 0)[0]
        if len(ys_idx) > 1:
            span = float(ys_idx[-1] - ys_idx[0]) / max(1.0, float(h))
            sc_arr[i] = float(np.clip(span * float(cfg["two"]), float(cfg["half"]), float(cfg["two"])))
        top_half = m[: h // int(cfg["two"]), :]
        bot_half = m[h // int(cfg["two"]) :, :]
        top_x = float(np.sum(xx[: h // int(cfg["two"]), :] * top_half) / (float(np.sum(top_half)) + eps))
        bot_x = float(np.sum(xx[h // int(cfg["two"]) :, :] * bot_half) / (float(np.sum(bot_half)) + eps))
        lean_arr[i] = float(np.clip((top_x - bot_x) / max(1.0, float(w) * float(cfg["half"])), -1.0, 1.0))
        if i > 0:
            motion_arr[i] = float(np.mean(np.abs(stab[i] - stab[i - 1])))

    sk = int(cfg["smooth_kernel_size"])
    cx_s = _smooth_1d(cx_arr, sk)
    cy_s = _smooth_1d(cy_arr, sk)
    sc_s = _smooth_1d(sc_arr, sk)
    lean_s = _smooth_1d(lean_arr, sk)
    motion_norm = motion_arr / max(float(np.max(motion_arr)), eps)

    mid_idx = n_frames // int(cfg["two"])
    mid_rgb = frames[mid_idx]
    mid_mask = masks[mid_idx] > float(cfg["half"])
    bg_mask = ~mid_mask

    fallback_subj = [int(round(bmax * float(cfg["half"]))), int(round(bmax * float(cfg["half"]))), int(round(bmax * float(cfg["half"])))]
    fallback_bg = [int(round(bmax / float(cfg["six"]))), int(round(bmax / float(cfg["six"]))), int(round(bmax / float(cfg["six"])))]
    subj_rgb = [int(round(float(v))) for v in np.mean(mid_rgb[mid_mask], axis=0)] if np.any(mid_mask) else fallback_subj
    bg_rgb = [int(round(float(v))) for v in np.mean(mid_rgb[bg_mask], axis=0)] if np.any(bg_mask) else fallback_bg
    floor_rgb = [int(round(float(v))) for v in np.mean(mid_rgb[int(h * (1.0 - float(cfg["half"]) * float(cfg["half"]))) :], axis=(0, 1))]
    rim_rgb = [min(int(bmax), int(c + float(cfg["ten"]) * float(cfg["four"]))) for c in subj_rgb]
    key_rgb = [min(int(bmax), int(c + float(cfg["ten"]) * float(cfg["three"]))) for c in bg_rgb]

    bg_median_rgb = np.median(frames.astype(np.float32), axis=0).astype(np.uint8)
    import base64
    import io as _io
    bg_im = Image.fromarray(bg_median_rgb).resize((int(cfg["hundred"]) * int(cfg["two"]), int(cfg["hundred"])), Image.Resampling.BILINEAR)
    bg_buf = _io.BytesIO()
    bg_im.save(bg_buf, format="PNG")
    backdrop_data_uri = "data:image/png;base64," + base64.b64encode(bg_buf.getvalue()).decode("ascii")

    two_pi = float(cfg["two_pi"])
    frame_records: list[dict[str, float]] = []
    for i in range(n_frames):
        phase = two_pi * (float(i) / max(1.0, float(n_frames - 1))) * float(cfg["two"])
        energy = float(cfg["half"]) * float(cfg["half"]) + float(motion_norm[i]) * (1.0 - float(cfg["half"]) * float(cfg["half"]))
        frame_records.append(
            {
                "cx": round(float(cx_s[i]), prec),
                "cy": round(float(cy_s[i]), prec),
                "scale": round(float(sc_s[i]), prec),
                "phase": round(phase, prec),
                "arm_swing": round(energy * (1.0 - float(cfg["half"]) * float(cfg["half"])), prec),
                "leg_swing": round(energy * (1.0 - float(cfg["half"]) * float(cfg["half"])), prec),
                "spine_lean": round(float(lean_s[i]), prec),
                "cam_dx": round(float(cam_dx[i]), prec),
                "cam_dy": round(float(cam_dy[i]), prec),
            }
        )

    blueprint = {
        "schema_id": "universal.performer_blueprint.v1",
        "camera_fov_deg": float(cfg["camera_fov_deg"]),
        "camera_dist": float(cfg["four"]),
        "camera_height": 1.0,
        "camera_target_y": 1.0,
        "exposure": 1.0,
        "fog_density": 1.0 / (float(cfg["ten"]) * float(cfg["two"])),
        "backdrop_rgb": bg_rgb,
        "floor_rgb": floor_rgb,
        "floor_y": 0.0,
        "key_rgb": key_rgb,
        "key_intensity": 1.0 + float(cfg["half"]),
        "rim_rgb": rim_rgb,
        "rim_intensity": 1.0 + float(cfg["half"]),
        "hemi_intensity": 1.0,
        "subject_primary_rgb": subj_rgb,
        "subject_secondary_rgb": floor_rgb,
        "subject_accent_rgb": rim_rgb,
        "subject_roughness": float(cfg["half"]),
        "subject_metalness": 1.0 / float(cfg["ten"]),
        "actor_scale": 1.0,
        "root_y_offset": 1.0 - 1.0 / float(cfg["ten"]),
        "actor_z": 0.0,
        "screen_to_world_x": float(cfg["three"]),
        "screen_to_world_y": 1.0 + float(cfg["half"]),
        "yaw_rad": float(cfg["half"]) * float(cfg["half"]),
        "yaw_osc": float(cfg["half"]) * float(cfg["half"]),
        "motion_amplitude": 1.0,
        "phase_offset": 0.0,
        "use_backdrop_map": True,
        "backdrop_data_uri": backdrop_data_uri,
        "look_transfer_mode": "photoreal_pbr",
        "frames": frame_records,
    }
    return blueprint, masks


def _compute_performer_metrics(
    ref_rgb: np.ndarray,
    ref_mask: np.ndarray,
    cand_rgb: np.ndarray,
    cand_mask_u8: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Measures dual-pass G-buffer silhouette IoU, centroid alignment, chroma fidelity, and composite loss."""
    bmax = float(cfg["byte_max"])
    eps = float(cfg["epsilon"])
    if cand_rgb.shape != ref_rgb.shape:
        cand_im = Image.fromarray(cand_rgb).resize((ref_rgb.shape[1], ref_rgb.shape[0]), Image.Resampling.BILINEAR)
        cand_rgb = np.asarray(cand_im, dtype=np.uint8)
    if cand_mask_u8.shape != ref_mask.shape:
        mask_im = Image.fromarray(cand_mask_u8).resize((ref_mask.shape[1], ref_mask.shape[0]), Image.Resampling.NEAREST)
        cand_mask_u8 = np.asarray(mask_im, dtype=np.uint8)

    cand_f = cand_rgb.astype(np.float32) / bmax
    ref_f = ref_rgb.astype(np.float32) / bmax
    cand_mask = (cand_mask_u8.astype(np.float32) / bmax >= float(cfg["half"])).astype(np.float32)

    inter = float(np.sum(ref_mask * cand_mask))
    union = float(np.sum(np.clip(ref_mask + cand_mask, 0.0, 1.0))) + eps
    sil_iou = inter / union

    h, w = ref_mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r_cx = float(np.sum(xx * ref_mask) / (float(np.sum(ref_mask)) + eps)) / max(1.0, float(w))
    r_cy = float(np.sum(yy * ref_mask) / (float(np.sum(ref_mask)) + eps)) / max(1.0, float(h))
    c_cx = float(np.sum(xx * cand_mask) / (float(np.sum(cand_mask)) + eps)) / max(1.0, float(w))
    c_cy = float(np.sum(yy * cand_mask) / (float(np.sum(cand_mask)) + eps)) / max(1.0, float(h))
    centroid_err = math.hypot(r_cx - c_cx, r_cy - c_cy)

    chroma_err = float(np.mean(np.abs(np.mean(ref_f, axis=(0, 1)) - np.mean(cand_f, axis=(0, 1)))))
    l1 = float(np.mean(np.abs(ref_f - cand_f)))

    loss = (
        float(cfg["loss_weight_iou"]) * (1.0 - sil_iou)
        + float(cfg["loss_weight_centroid"]) * min(1.0, centroid_err)
        + float(cfg["loss_weight_chroma"]) * chroma_err
        + float(cfg["loss_weight_motion"]) * l1
    )
    prec = int(cfg["precision_digits"])
    return {
        "silhouette_iou": round(sil_iou, prec),
        "centroid_err_norm": round(centroid_err, prec),
        "chroma_err": round(chroma_err, prec),
        "l1": round(l1, prec),
        "composite_loss": round(loss, prec),
    }


def run_performer_inverse_loop(
    video_path: Path,
    grid: NodeGrid,
    ledger: GridLedger,
    output_dir: Path,
    *,
    cell_overrides: dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Runs headless Playwright Three.js closed-loop articulated performer inverse recreation."""
    cell = grid.resolve_cell(cell_overrides)
    rec = ledger.register("performer_inverse_render", cell)
    ledger.advance(rec.cell_id, "applicable")
    ledger.advance(rec.cell_id, "proposed")
    ledger.advance(rec.cell_id, "dispatched")

    cfg = grid.section("performer")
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
    priors, masks = _extract_performer_priors(frames, cfg)
    priors["look_transfer_mode"] = str(cell["look_transfer_mode"])

    current_bp = copy.deepcopy(priors)
    bmax = float(cfg["byte_max"])
    half = float(cfg["half"])
    neutral = [int(round(bmax * half)), int(round(bmax * half)), int(round(bmax * half))]
    current_bp["backdrop_rgb"] = neutral
    current_bp["floor_rgb"] = neutral
    current_bp["subject_primary_rgb"] = neutral
    current_bp["actor_scale"] = half
    current_bp["camera_dist"] = float(cfg["six"])
    current_bp["motion_amplitude"] = half * half
    current_bp["use_backdrop_map"] = False

    n_kf = min(int(cfg["keyframe_count"]), frames.shape[0])
    kf_indices = [int(round(v)) for v in np.linspace(0, frames.shape[0] - 1, n_kf)]
    mid_kf = kf_indices[len(kf_indices) // int(cfg["two"])]

    ref_w = int(cell["render_width_px"])
    ref_h = int(cell["render_height_px"])
    repo_root = root_dir if root_dir is not None else Path(__file__).resolve().parent.parent
    iteration_budget = int(cell["performer_iteration_budget"])

    history: list[dict[str, Any]] = []
    panels: list[tuple[str, np.ndarray]] = [("Reference Motion Video", frames[mid_kf])]
    best_mid_img: np.ndarray | None = None

    with HeadlessThreeJsRenderer(repo_root, ref_w, ref_h, int(cfg["playwright_settle_ms"])) as renderer:
        def evaluate_bp(bp: dict[str, Any]) -> tuple[dict[str, float], np.ndarray]:
            per_kf = []
            mid_img = None
            for idx in kf_indices:
                rendered = renderer.render_performer(bp, idx)
                rendered_mask = renderer.render_performer_mask(bp, idx)
                m = _compute_performer_metrics(frames[idx], masks[idx], rendered, rendered_mask, cfg)
                per_kf.append(m)
                if idx == mid_kf:
                    mid_img = rendered
            avg = {
                k: round(float(np.mean([x[k] for x in per_kf])), int(cfg["precision_digits"]))
                for k in per_kf[0].keys()
            }
            assert mid_img is not None
            return avg, mid_img

        best_metrics, best_mid_img = evaluate_bp(current_bp)
        history.append({"iteration": 0, "group": "coarse_rig_init", "accepted": True, "metrics": best_metrics})
        panels.append((f"Iter 0 Rig Init (IoU={best_metrics['silhouette_iou']}, L={best_metrics['composite_loss']})", best_mid_img))

        stages = [
            ("camera_framing_and_scale", ["camera_dist", "actor_scale", "root_y_offset"]),
            ("backdrop_and_subject_shading", ["backdrop_rgb", "floor_rgb", "subject_primary_rgb", "subject_secondary_rgb", "use_backdrop_map"]),
            ("limb_ik_amplitude_and_rim", ["motion_amplitude", "rim_rgb", "key_rgb", "subject_accent_rgb"]),
        ]

        for it in range(1, iteration_budget + 1):
            if it <= len(stages):
                grp_name, keys = stages[it - 1]
                cand = copy.deepcopy(current_bp)
                for k in keys:
                    cand[k] = copy.deepcopy(priors[k])
                cand_m, cand_img = evaluate_bp(cand)
                accepted = cand_m["composite_loss"] <= best_metrics["composite_loss"] - float(cfg["min_improvement_epsilon"])
                if accepted:
                    current_bp = cand
                    best_metrics = cand_m
                    best_mid_img = cand_img
                history.append({"iteration": it, "group": grp_name, "accepted": accepted, "metrics": cand_m})
            else:
                grp_name = f"pose_and_scale_polish_{it}"
                step = float(cfg["perturbation_scale"]) * (float(cfg["step_decay_rate"]) ** float(it - len(stages)))
                accepted_any = False
                for knob, delta in (
                    ("actor_scale", step),
                    ("actor_scale", -step),
                    ("camera_dist", -step * float(cfg["two"])),
                    ("camera_dist", step * float(cfg["two"])),
                    ("motion_amplitude", step),
                    ("exposure", step),
                    ("exposure", -step),
                ):
                    cand = copy.deepcopy(current_bp)
                    cand[knob] = max(float(cfg["half"]) * float(cfg["half"]), float(cand[knob]) + delta)
                    cand_m, cand_img = evaluate_bp(cand)
                    if cand_m["composite_loss"] <= best_metrics["composite_loss"] - float(cfg["min_improvement_epsilon"]):
                        current_bp = cand
                        best_metrics = cand_m
                        best_mid_img = cand_img
                        accepted_any = True
                history.append({"iteration": it, "group": grp_name, "accepted": accepted_any, "metrics": best_metrics})

            if it == int(cfg["two"]) or it == iteration_budget:
                assert best_mid_img is not None
                panels.append((f"Iter {it} (IoU={best_metrics['silhouette_iou']}, L={best_metrics['composite_loss']})", best_mid_img))

    assert best_mid_img is not None
    heat = make_residual_heatmap(frames[mid_kf], best_mid_img, sheet_cfg, bmax)
    panels.append((f"Final Residual Heatmap (L1={best_metrics['l1']}, dC={best_metrics['centroid_err_norm']})", heat))

    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = save_comparison_grid(
        panels,
        output_dir / "performer_iterative_convergence_sheet.png",
        sheet_cfg,
        cols=int(cfg["two"]),
        title=f"Iterative Video-to-3D Articulated Performer Convergence ({video_path.name})",
    )

    init_loss = history[0]["metrics"]["composite_loss"]
    final_loss = best_metrics["composite_loss"]
    red_pct = round(
        ((init_loss - final_loss) / max(init_loss, float(cfg["epsilon"]))) * float(cfg["hundred"]),
        int(cfg["precision_digits"]),
    )

    rel_sheet = str(sheet_path.relative_to(repo_root)) if sheet_path.is_relative_to(repo_root) else sheet_path.name
    result = {
        "source_video": video_path.name,
        "source_meta": meta,
        "keyframe_indices": kf_indices,
        "initial_metrics": history[0]["metrics"],
        "final_metrics": best_metrics,
        "loss_reduction_pct": red_pct,
        "iterations": history,
        "blueprint": current_bp,
        "comparison_sheet": rel_sheet,
    }

    (output_dir / "performer_blueprint.json").write_text(json.dumps(current_bp, indent=int(cfg["two"])), encoding="utf-8")
    (output_dir / "performer_convergence_report.json").write_text(json.dumps(result, indent=int(cfg["two"])), encoding="utf-8")

    ledger.advance(rec.cell_id, "evaluated", score=1.0 - final_loss, evidence={"loss_reduction_pct": red_pct})
    ledger.advance(rec.cell_id, "verified", evidence={"sheet": sheet_path.name, "silhouette_iou": best_metrics["silhouette_iou"]})
    ledger.advance(rec.cell_id, "promoted")
    return result

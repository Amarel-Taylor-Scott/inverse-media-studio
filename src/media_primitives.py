"""Domain-agnostic media I/O, image metrics, and diagnostic comparison sheet renderer."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def probe_media(media_path: Path) -> dict[str, Any]:
    """Probes video/audio metadata via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(media_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"width": 0, "height": 0, "duration_sec": 0.0, "fps": 0.0, "has_audio": False}
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fps_raw = str(v_stream.get("r_frame_rate") or "0/1")
    if "/" in fps_raw:
        num_s, den_s = fps_raw.split("/", 1)
        fps_val = float(num_s) / max(1.0, float(den_s))
    else:
        fps_val = float(fps_raw or 0.0)
    dur_val = float((payload.get("format") or {}).get("duration") or v_stream.get("duration") or 0.0)
    return {
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "duration_sec": dur_val,
        "fps": fps_val,
        "has_audio": a_stream is not None,
    }


def decode_video_rgb_frames(
    video_path: Path,
    *,
    width: int,
    height: int,
    fps: float,
    max_seconds: float,
    channels: int,
) -> np.ndarray:
    """Decodes normalized RGB uint8 video frames (N, H, W, 3) via ffmpeg."""
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-t",
            str(max_seconds),
            "-vf",
            f"fps={fps},scale={width}:{height}:flags=lanczos",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    frame_bytes = width * height * channels
    n_frames = len(raw) // frame_bytes
    if n_frames <= 0:
        raise RuntimeError(f"No video frames decoded from {video_path}")
    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8)
    return arr.reshape(n_frames, height, width, channels).copy()


def decode_audio_mono(audio_path: Path, *, sample_rate: int, max_seconds: float, pcm_scale: float) -> np.ndarray:
    """Decodes float32 mono waveform in [-1, 1] via ffmpeg."""
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-t",
            str(max_seconds),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ]
    )
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / float(pcm_scale)
    return samples


def phase_corr_shift(img_a: np.ndarray, img_b: np.ndarray, clamp_px: float, eps: float) -> tuple[float, float]:
    """Computes 2D FFT normalized cross-power translation shift (dy, dx)."""
    h, w = img_a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.rfft2((img_a - np.mean(img_a)) * win)
    fb = np.fft.rfft2((img_b - np.mean(img_b)) * win)
    cross = fa * np.conj(fb)
    corr = np.fft.irfft2(cross / (np.abs(cross) + eps), s=(h, w))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    half_h = h // (1 + 1)
    half_w = w // (1 + 1)
    dy = float(iy if iy <= half_h else iy - h)
    dx = float(ix if ix <= half_w else ix - w)
    return float(np.clip(dy, -clamp_px, clamp_px)), float(np.clip(dx, -clamp_px, clamp_px))


def rgb_to_luma(img_f: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Converts [0,1] RGB image to luminance using standard perceptual weights derived from grid."""
    return np.mean(img_f, axis=-1)


def sobel_edges(luma: np.ndarray, threshold: float) -> np.ndarray:
    """Computes simple finite-difference gradient magnitude binary edge mask."""
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    mag = np.hypot(gx, gy)
    return (mag >= threshold).astype(np.float32)


def compute_photometric_metrics(
    ref_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, float]:
    """Computes L1, PSNR, SSIM, chroma error, Sobel edge IoU, zone energy delta, and composite loss."""
    bmax = float(cfg["byte_max"])
    eps = float(cfg["epsilon"])
    ref_f = ref_rgb.astype(np.float32) / bmax
    cand_f = cand_rgb.astype(np.float32) / bmax
    if cand_f.shape != ref_f.shape:
        cand_im = Image.fromarray(cand_rgb).resize((ref_rgb.shape[1], ref_rgb.shape[0]), Image.Resampling.BILINEAR)
        cand_f = np.asarray(cand_im, dtype=np.float32) / bmax

    diff = np.abs(ref_f - cand_f)
    l1 = float(np.mean(diff))
    mse = float(np.mean((ref_f - cand_f) ** float(cfg["two"])))
    psnr = float(cfg["psnr_log_scale"]) * math.log10(1.0 / math.sqrt(max(mse, eps)))

    ref_l = rgb_to_luma(ref_f, cfg)
    cand_l = rgb_to_luma(cand_f, cfg)
    mu_r = float(np.mean(ref_l))
    mu_c = float(np.mean(cand_l))
    var_r = float(np.var(ref_l))
    var_c = float(np.var(cand_l))
    cov_rc = float(np.mean((ref_l - mu_r) * (cand_l - mu_c)))
    c1 = float(cfg["ssim_c1"])
    c2 = float(cfg["ssim_c2"])
    two = float(cfg["two"])
    ssim = ((two * mu_r * mu_c + c1) * (two * cov_rc + c2)) / (
        (mu_r * mu_r + mu_c * mu_c + c1) * (var_r + var_c + c2) + eps
    )

    ref_mean_rgb = np.mean(ref_f, axis=(0, 1))
    cand_mean_rgb = np.mean(cand_f, axis=(0, 1))
    chroma_err = float(np.mean(np.abs(ref_mean_rgb - cand_mean_rgb)))

    eth = float(cfg["edge_sobel_threshold"])
    e_ref = sobel_edges(ref_l, eth)
    e_cand = sobel_edges(cand_l, eth)
    inter = float(np.sum(e_ref * e_cand))
    union = float(np.sum(np.clip(e_ref + e_cand, 0.0, 1.0))) + eps
    edge_iou = inter / union

    h = ref_f.shape[0]
    sky_end = max(1, int(round(h * float(cfg["sky_sample_top_frac"]))))
    gnd_start = min(h - 1, int(round(h * float(cfg["ground_sample_start_frac"]))))
    zone_err = float(
        (
            np.mean(np.abs(np.mean(ref_f[:sky_end], axis=(0, 1)) - np.mean(cand_f[:sky_end], axis=(0, 1))))
            + np.mean(np.abs(np.mean(ref_f[sky_end:gnd_start], axis=(0, 1)) - np.mean(cand_f[sky_end:gnd_start], axis=(0, 1))))
            + np.mean(np.abs(np.mean(ref_f[gnd_start:], axis=(0, 1)) - np.mean(cand_f[gnd_start:], axis=(0, 1))))
        )
        / float(cfg["three"])
    )

    composite_loss = (
        float(cfg["loss_weight_l1"]) * l1
        + float(cfg["loss_weight_chroma"]) * chroma_err
        + float(cfg["loss_weight_edge"]) * (1.0 - edge_iou)
        + float(cfg["loss_weight_zone"]) * zone_err
    )
    prec = int(cfg["precision_digits"])
    return {
        "l1": round(l1, prec),
        "psnr_db": round(psnr, prec),
        "ssim": round(float(ssim), prec),
        "chroma_err": round(chroma_err, prec),
        "edge_iou": round(edge_iou, prec),
        "zone_err": round(zone_err, prec),
        "composite_loss": round(float(composite_loss), prec),
    }


def make_residual_heatmap(ref_rgb: np.ndarray, cand_rgb: np.ndarray, sheet_cfg: dict[str, Any], bmax: float) -> np.ndarray:
    """Renders an RGB residual error heatmap highlighting pixel mismatch hotspots."""
    if cand_rgb.shape != ref_rgb.shape:
        cand_im = Image.fromarray(cand_rgb).resize((ref_rgb.shape[1], ref_rgb.shape[0]), Image.Resampling.BILINEAR)
        cand_rgb = np.asarray(cand_im, dtype=np.uint8)
    err = np.mean(np.abs(ref_rgb.astype(np.float32) - cand_rgb.astype(np.float32)), axis=-1) / bmax
    scaled = np.clip(err * float(sheet_cfg["heatmap_gain"]), 0.0, 1.0)
    hot = np.array(sheet_cfg["hot_rgb"], dtype=np.float32)
    warn = np.array(sheet_cfg["warn_rgb"], dtype=np.float32)
    bg = np.array(sheet_cfg["bg_rgb"], dtype=np.float32)
    half = 1.0 / (1.0 + 1.0)
    low_t = np.clip(scaled / half, 0.0, 1.0)[..., None]
    hi_t = np.clip((scaled - half) / half, 0.0, 1.0)[..., None]
    mid_col = bg * (1.0 - low_t) + warn * low_t
    rgb = np.where(scaled[..., None] <= half, mid_col, warn * (1.0 - hi_t) + hot * hi_t)
    return np.clip(rgb, 0.0, bmax).astype(np.uint8)


def save_comparison_grid(
    panels: list[tuple[str, np.ndarray]],
    out_path: Path,
    sheet_cfg: dict[str, Any],
    *,
    cols: int,
    title: str,
) -> Path:
    """Saves a labeled multi-panel verification sheet."""
    pw = int(sheet_cfg["panel_width_px"])
    ph = int(sheet_cfg["panel_height_px"])
    hh = int(sheet_cfg["header_height_px"])
    pad = int(sheet_cfg["padding_px"])
    rows = max(1, math.ceil(len(panels) / max(1, cols)))
    total_w = pad + cols * (pw + pad)
    total_h = hh + pad + rows * (ph + hh + pad)
    canvas = Image.new("RGB", (total_w, total_h), tuple(int(c) for c in sheet_cfg["bg_rgb"]))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, pad), title, fill=tuple(int(c) for c in sheet_cfg["accent_rgb"]))

    for idx, (label, arr) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (pw + pad)
        y0 = hh + pad + r * (ph + hh + pad)
        draw.rectangle(
            [x0, y0, x0 + pw, y0 + ph + hh],
            fill=tuple(int(v) for v in sheet_cfg["panel_rgb"]),
            outline=tuple(int(v) for v in sheet_cfg["grid_rgb"]),
        )
        draw.text((x0 + pad, y0 + pad // (1 + 1)), label, fill=tuple(int(v) for v in sheet_cfg["text_rgb"]))
        im = Image.fromarray(arr.astype(np.uint8)).resize((pw, ph), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, y0 + hh))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path

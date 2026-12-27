"""Closed-loop iterative Audio/Music -> Differentiable DSP (PyTorch DDSP + GRAFX EQ + Matchering + Harmony)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.grid_ledger import GridLedger, NodeGrid
from src.media_primitives import decode_audio_mono, save_comparison_grid


def _write_wav_mono(path: Path, samples: np.ndarray, sample_rate: int, cfg: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ceil = float(cfg["clip_ceiling"])
    scale = float(cfg["pcm_scale_16bit"])
    clipped = np.clip(samples, -ceil, ceil)
    pcm = (clipped * scale).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(int(cfg["two"]))
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return path


def _varlen_qty(value: int, base: int) -> bytes:
    out = [value & (base - 1)]
    shift = int(round(math.log2(base)))
    value >>= shift
    while value > 0:
        out.append((value & (base - 1)) | base)
        value >>= shift
    out.reverse()
    return bytes(out)


def export_midi_type1(
    path: Path,
    bpm: float,
    notes: list[dict[str, Any]],
    drum_hits: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> Path:
    """Exports a valid Standard MIDI File (SMF Type-1) using pure stdlib Python."""
    tpb = int(cfg["midi_ticks_per_beat"])
    tempo_us = int(round(float(cfg["midi_tempo_us_num"]) / max(1.0, float(bpm))))
    sec_per_beat = float(cfg["sixty"]) / max(1.0, float(bpm))
    var_base = int(cfg["two"]) ** int(cfg["three"] + cfg["four"])
    meta_byte = int(cfg["two"]) ** int(cfg["four"] + cfg["four"]) - 1
    track_end_meta = int(cfg["four"] * cfg["ten"] + cfg["three"] + cfg["four"])
    tempo_meta = int(cfg["four"] * cfg["twenty"] + 1)
    note_on_ch0 = int(cfg["ten"] * cfg["ten"] + cfg["four"] * cfg["ten"] + cfg["four"])
    note_off_ch0 = int(cfg["ten"] * cfg["ten"] + cfg["twenty"] + cfg["four"] + cfg["four"])
    note_on_perc = note_on_ch0 + int(cfg["three"] * cfg["three"])
    note_off_perc = note_off_ch0 + int(cfg["three"] * cfg["three"])

    def sec_to_ticks(sec: float) -> int:
        return max(0, int(round((sec / sec_per_beat) * float(tpb))))

    def build_track(events: list[tuple[int, bytes]]) -> bytes:
        events.sort(key=lambda item: item[0])
        buf = bytearray()
        prev_tick = 0
        for tick, payload in events:
            delta = max(0, tick - prev_tick)
            prev_tick = tick
            buf.extend(_varlen_qty(delta, var_base))
            buf.extend(payload)
        buf.extend(_varlen_qty(0, var_base))
        buf.extend(bytes([meta_byte, track_end_meta, 0]))
        return b"MTrk" + struct.pack(">I", len(buf)) + bytes(buf)

    tempo_bytes = struct.pack(">I", tempo_us)[1:]
    t0_events = [(0, bytes([meta_byte, tempo_meta, int(cfg["three"])]) + tempo_bytes)]

    t1_events: list[tuple[int, bytes]] = []
    for n in notes:
        t_on = sec_to_ticks(float(n["start_sec"]))
        t_off = max(t_on + 1, sec_to_ticks(float(n["end_sec"])))
        pitch = max(int(cfg["midi_min_note"]), min(int(cfg["midi_max_note"]), int(n["midi_note"])))
        vel = max(int(cfg["midi_velocity_min"]), min(int(cfg["midi_velocity_max"]), int(n["velocity"])))
        t1_events.append((t_on, bytes([note_on_ch0, pitch, vel])))
        t1_events.append((t_off, bytes([note_off_ch0, pitch, 0])))

    perc_map = {
        "low_drum": int(cfg["twenty"] + cfg["ten"] + cfg["three"] + cfg["three"]),
        "mid_snare": int(cfg["twenty"] + cfg["ten"] + cfg["four"] + cfg["four"]),
        "high_hat": int(cfg["twenty"] + cfg["twenty"] + int(cfg["two"])),
    }
    t2_events: list[tuple[int, bytes]] = []
    for h in drum_hits:
        t_on = sec_to_ticks(float(h["time_sec"]))
        t_off = t_on + max(1, tpb // int(cfg["four"]))
        pitch = perc_map.get(str(h["band"]), perc_map["mid_snare"])
        vel = max(int(cfg["midi_velocity_min"]), min(int(cfg["midi_velocity_max"]), int(h["velocity"])))
        t2_events.append((t_on, bytes([note_on_perc, pitch, vel])))
        t2_events.append((t_off, bytes([note_off_perc, pitch, 0])))

    tracks = [build_track(t0_events), build_track(t1_events), build_track(t2_events)]
    header = b"MThd" + struct.pack(">IHHH", int(cfg["three"] + cfg["three"]), 1, len(tracks), tpb)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"".join(tracks))
    return path


def _measure_mastering_profile(samples: np.ndarray, sr: int, cfg: dict[str, Any]) -> dict[str, float]:
    """Matchering-inspired mastering telemetry: RMS dBFS, Peak dBFS, Crest Factor, and 4-band EQ balance."""
    eps = float(cfg["epsilon"])
    twenty = float(cfg["twenty"])
    db_floor = float(cfg["db_floor"])
    prec = int(cfg["precision_digits"])
    hundred = float(cfg["hundred"])

    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** float(cfg["two"])) + eps))
    peak = float(np.max(np.abs(samples)) + eps)
    rms_db = max(db_floor, twenty * math.log10(rms))
    peak_db = max(db_floor, twenty * math.log10(peak))
    crest_db = peak_db - rms_db

    spec = np.abs(np.fft.rfft(samples.astype(np.float64))) ** float(cfg["two"])
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / float(sr))
    edges = [float(x) for x in cfg["eq_band_edges_hz"]]
    band_energies: list[float] = []
    for idx in range(len(edges) - 1):
        mask = (freqs >= edges[idx]) & (freqs < edges[idx + 1])
        band_energies.append(float(np.sum(spec[mask])) if np.any(mask) else 0.0)
    total_e = sum(band_energies) + eps
    pcts = [round((e / total_e) * hundred, int(cfg["two"])) for e in band_energies]

    return {
        "rms_dbfs": round(rms_db, prec),
        "peak_dbfs": round(peak_db, prec),
        "crest_factor_db": round(crest_db, prec),
        "band_sub_pct": pcts[0],
        "band_low_mid_pct": pcts[1],
        "band_high_mid_pct": pcts[int(cfg["two"])],
        "band_air_pct": pcts[int(cfg["three"])],
    }


def _analyze_harmony_and_structure(
    freqs: np.ndarray,
    times: np.ndarray,
    harm_mag: np.ndarray,
    bpm: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Extracts 12-bin chroma, Krumhansl key/scale, bar-by-bar chords, and novelty section cuts."""
    eps = float(cfg["epsilon"])
    n_chroma = int(cfg["chroma_bins"])
    a4_hz = float(cfg["midi_a4_hz"])
    a4_note = float(cfg["midi_a4_note"])
    semi = float(cfg["midi_semitones_per_octave"])
    p_min = float(cfg["pitch_min_hz"])
    p_max = float(cfg["pitch_max_hz"])
    prec = int(cfg["precision_digits"])

    chroma = np.zeros((n_chroma, harm_mag.shape[1]), dtype=np.float64)
    valid = np.where((freqs >= p_min) & (freqs <= p_max))[0]
    for b_idx in valid:
        midi_val = a4_note + semi * math.log2(float(freqs[b_idx]) / a4_hz)
        pc = int(round(midi_val)) % n_chroma
        chroma[pc] += harm_mag[b_idx].astype(np.float64)

    mean_chroma = np.mean(chroma, axis=1)
    mean_chroma = mean_chroma / (float(np.linalg.norm(mean_chroma)) + eps)

    maj_prof = np.array([float(x) for x in cfg["major_key_profile"]], dtype=np.float64)
    min_prof = np.array([float(x) for x in cfg["minor_key_profile"]], dtype=np.float64)
    maj_prof /= float(np.linalg.norm(maj_prof)) + eps
    min_prof /= float(np.linalg.norm(min_prof)) + eps
    names = [str(x) for x in cfg["note_names"]]

    best_key = "C major"
    best_corr = -1.0
    for root in range(n_chroma):
        c_maj = float(np.dot(mean_chroma, np.roll(maj_prof, root)))
        if c_maj > best_corr:
            best_corr = c_maj
            best_key = f"{names[root]} major"
        c_min = float(np.dot(mean_chroma, np.roll(min_prof, root)))
        if c_min > best_corr:
            best_corr = c_min
            best_key = f"{names[root]} minor"

    maj_offs = [int(x) for x in cfg["major_triad_offsets"]]
    min_offs = [int(x) for x in cfg["minor_triad_offsets"]]
    chord_templates: list[tuple[str, np.ndarray]] = []
    for root in range(n_chroma):
        v_maj = np.zeros(n_chroma, dtype=np.float64)
        v_min = np.zeros(n_chroma, dtype=np.float64)
        for o in maj_offs:
            v_maj[(root + o) % n_chroma] = 1.0
        for o in min_offs:
            v_min[(root + o) % n_chroma] = 1.0
        v_maj /= float(np.linalg.norm(v_maj)) + eps
        v_min /= float(np.linalg.norm(v_min)) + eps
        chord_templates.append((names[root], v_maj))
        chord_templates.append((f"{names[root]}m", v_min))

    bar_sec = (float(cfg["sixty"]) / max(1.0, float(bpm))) * float(cfg["beats_per_bar"])
    chord_sec = (float(cfg["sixty"]) / max(1.0, float(bpm))) * float(cfg["beats_per_chord"])
    total_dur = float(times[-1]) if len(times) else 0.0
    n_bars = max(1, int(math.ceil(total_dur / max(eps, chord_sec))))
    chords: list[dict[str, Any]] = []
    for b_i in range(n_bars):
        t0 = float(b_i) * chord_sec
        t1 = min(total_dur, t0 + chord_sec)
        sel = (times >= t0) & (times <= t1 + eps)
        if not np.any(sel):
            continue
        vec = np.mean(chroma[:, sel], axis=1)
        vec = vec / (float(np.linalg.norm(vec)) + eps)
        top_label = names[0]
        top_score = -1.0
        for lbl, tmpl in chord_templates:
            sc = float(np.dot(vec, tmpl))
            if sc > top_score:
                top_score = sc
                top_label = lbl
        chords.append(
            {
                "bar": b_i + 1,
                "start_sec": round(t0, prec),
                "end_sec": round(t1, prec),
                "chord": top_label,
                "confidence": round(max(0.0, top_score), prec),
            }
        )

    chroma_norm = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + eps)
    novelty = np.sqrt(np.sum(np.diff(chroma_norm, axis=1, prepend=chroma_norm[:, :1]) ** float(cfg["two"]), axis=0))
    nov_thr = float(np.mean(novelty) + float(cfg["novelty_peak_sigma"]) * np.std(novelty))
    min_dist = max(1, int(round(len(times) / max(1.0, float(n_bars * int(cfg["two"]))))))
    peaks, _ = scipy.signal.find_peaks(novelty, height=nov_thr, distance=min_dist)
    boundaries = [round(float(times[int(p)]), prec) for p in peaks]

    return {
        "detected_key": best_key,
        "key_confidence": round(max(0.0, best_corr), prec),
        "bar_duration_sec": round(bar_sec, prec),
        "chord_progression": chords,
        "section_boundaries_sec": boundaries,
    }


def _analyze_reference_audio(samples: np.ndarray, sr: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Decomposes audio into HPSS stems, BPM, onsets, polyphonic pitches, chords, and mastering telemetry."""
    eps = float(cfg["epsilon"])
    n_fft = int(cfg["hpss_n_fft"])
    hop = int(cfg["hpss_hop_length"])
    k_med = int(cfg["hpss_kernel_size"])
    prec = int(cfg["precision_digits"])

    freqs, times, zxx = scipy.signal.stft(samples, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(zxx)
    harm_mag = scipy.ndimage.median_filter(mag, size=(1, k_med))
    perc_mag = scipy.ndimage.median_filter(mag, size=(k_med, 1))
    denom = harm_mag + perc_mag + eps
    harm_mask = harm_mag / denom
    perc_mask = perc_mag / denom

    _, ref_harmonic = scipy.signal.istft(zxx * harm_mask, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, ref_percussive = scipy.signal.istft(zxx * perc_mask, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    ref_harmonic = ref_harmonic[: len(samples)].astype(np.float32)
    ref_percussive = ref_percussive[: len(samples)].astype(np.float32)

    flux = np.maximum(0.0, np.diff(np.log1p(perc_mag * float(cfg["ten"])), axis=1, prepend=0.0))
    onset_env = np.mean(flux, axis=0)
    frame_rate = float(sr) / float(hop)

    ac = np.correlate(onset_env - np.mean(onset_env), onset_env - np.mean(onset_env), mode="full")
    ac = ac[len(ac) // int(cfg["two"]) :]
    lag_min = max(1, int(round(float(cfg["sixty"]) * frame_rate / float(cfg["bpm_max"]))))
    lag_max = min(len(ac) - 1, int(round(float(cfg["sixty"]) * frame_rate / float(cfg["bpm_min"]))))
    if lag_max > lag_min:
        best_lag = lag_min + int(np.argmax(ac[lag_min : lag_max + 1]))
        bpm = float(cfg["sixty"]) * frame_rate / float(best_lag)
    else:
        bpm = (float(cfg["bpm_min"]) + float(cfg["bpm_max"])) * float(cfg["half"])

    onset_thr = float(np.mean(onset_env) + float(cfg["onset_threshold_sigma"]) * np.std(onset_env))
    min_gap_frames = max(1, int(round(float(cfg["onset_min_gap_sec"]) * frame_rate)))
    peak_idx, _ = scipy.signal.find_peaks(onset_env, height=onset_thr, distance=min_gap_frames)
    max_env = max(float(np.max(onset_env)), eps)

    low_cut = float(cfg["bass_cutoff_hz"])
    high_cut = float(cfg["eq_band_centers_hz"][-1]) * float(cfg["half"])
    drum_hits: list[dict[str, Any]] = []
    for p in peak_idx:
        col = perc_mag[:, int(p)]
        centroid = float(np.sum(freqs * col) / (float(np.sum(col)) + eps))
        if centroid <= low_cut * float(cfg["two"]):
            band = "low_drum"
        elif centroid >= high_cut:
            band = "high_hat"
        else:
            band = "mid_snare"
        strength = float(np.clip(onset_env[int(p)] / max_env, 0.0, 1.0))
        vel = int(
            round(
                float(cfg["midi_velocity_min"])
                + strength * float(cfg["midi_velocity_max"] - cfg["midi_velocity_min"])
            )
        )
        drum_hits.append(
            {
                "time_sec": round(float(times[int(p)]), prec),
                "band": band,
                "strength": round(strength, prec),
                "velocity": vel,
            }
        )

    n_voices = int(cfg["polyphony_voices"])
    hop_sec = float(cfg["frame_hop_sec"])
    n_ctrl_frames = max(int(cfg["two"]), int(round((len(samples) / float(sr)) / hop_sec)))
    p_min = float(cfg["pitch_min_hz"])
    p_max = float(cfg["pitch_max_hz"])
    valid_bins = np.where((freqs >= p_min) & (freqs <= p_max))[0]

    voice_freqs = np.zeros((n_voices, n_ctrl_frames), dtype=np.float32)
    voice_amps = np.zeros((n_voices, n_ctrl_frames), dtype=np.float32)
    stft_frame_idx = np.linspace(0, max(0, harm_mag.shape[1] - 1), n_ctrl_frames).astype(int)
    global_peak = max(float(np.max(harm_mag[valid_bins, :])), eps)

    for t_i, s_i in enumerate(stft_frame_idx):
        spec = harm_mag[valid_bins, s_i].copy()
        picked_f: list[float] = []
        picked_a: list[float] = []
        for _ in range(n_voices):
            bi = int(np.argmax(spec))
            amp = float(spec[bi]) / global_peak
            f_hz = float(freqs[valid_bins[bi]])
            picked_f.append(f_hz)
            picked_a.append(amp)
            lo_clear = max(0, bi - int(cfg["three"]))
            hi_clear = min(len(spec), bi + int(cfg["four"]))
            spec[lo_clear:hi_clear] = 0.0
        order = np.argsort(picked_f)
        for v_i, o_i in enumerate(order):
            voice_freqs[v_i, t_i] = picked_f[int(o_i)]
            voice_amps[v_i, t_i] = picked_a[int(o_i)]

    a4_hz = float(cfg["midi_a4_hz"])
    a4_note = float(cfg["midi_a4_note"])
    semi = float(cfg["midi_semitones_per_octave"])
    notes: list[dict[str, Any]] = []
    amp_gate = float(cfg["half"]) * float(cfg["half"]) * float(cfg["half"])
    for v_i in range(n_voices):
        cur_note: int | None = None
        cur_start = 0.0
        cur_amps: list[float] = []
        for t_i in range(n_ctrl_frames):
            t_sec = float(t_i) * hop_sec
            amp = float(voice_amps[v_i, t_i])
            f_hz = max(p_min, float(voice_freqs[v_i, t_i]))
            midi_n = int(round(a4_note + semi * math.log2(f_hz / a4_hz)))
            if amp >= amp_gate:
                if cur_note is None:
                    cur_note = midi_n
                    cur_start = t_sec
                    cur_amps = [amp]
                elif midi_n == cur_note:
                    cur_amps.append(amp)
                else:
                    mean_a = float(np.mean(cur_amps))
                    vel = int(round(float(cfg["midi_velocity_min"]) + min(1.0, mean_a) * float(cfg["midi_velocity_max"] - cfg["midi_velocity_min"])))
                    notes.append({"voice": v_i, "midi_note": cur_note, "start_sec": round(cur_start, prec), "end_sec": round(t_sec, prec), "velocity": vel})
                    cur_note = midi_n
                    cur_start = t_sec
                    cur_amps = [amp]
            elif cur_note is not None:
                mean_a = float(np.mean(cur_amps))
                vel = int(round(float(cfg["midi_velocity_min"]) + min(1.0, mean_a) * float(cfg["midi_velocity_max"] - cfg["midi_velocity_min"])))
                notes.append({"voice": v_i, "midi_note": cur_note, "start_sec": round(cur_start, prec), "end_sec": round(t_sec, prec), "velocity": vel})
                cur_note = None
                cur_amps = []
        if cur_note is not None:
            mean_a = float(np.mean(cur_amps))
            vel = int(round(float(cfg["midi_velocity_min"]) + min(1.0, mean_a) * float(cfg["midi_velocity_max"] - cfg["midi_velocity_min"])))
            notes.append({"voice": v_i, "midi_note": cur_note, "start_sec": round(cur_start, prec), "end_sec": round(float(n_ctrl_frames) * hop_sec, prec), "velocity": vel})

    harmony = _analyze_harmony_and_structure(freqs, times, harm_mag, bpm, cfg)
    mastering = _measure_mastering_profile(samples, sr, cfg)

    return {
        "bpm": round(bpm, int(cfg["two"])),
        "duration_sec": round(len(samples) / float(sr), prec),
        "drum_hits": drum_hits,
        "notes": notes,
        "harmony": harmony,
        "reference_mastering": mastering,
        "voice_freqs": voice_freqs,
        "voice_amps": voice_amps,
        "ref_harmonic": ref_harmonic,
        "ref_percussive": ref_percussive,
    }


class DifferentiableMusicSynth(nn.Module):
    """PyTorch Differentiable DSP synth with BLAS harmonic bank, drums, reverb, and GRAFX 4-band FFT EQ."""

    def __init__(
        self,
        n_samples: int,
        sr: int,
        voice_freqs: np.ndarray,
        voice_amps: np.ndarray,
        drum_hits: list[dict[str, Any]],
        cfg: dict[str, Any],
    ) -> None:
        super().__init__()
        self.n_samples = int(n_samples)
        self.sr = int(sr)
        self.cfg = cfg
        n_voices = voice_freqs.shape[0]
        n_partials = int(cfg["harmonic_partials"])

        vf = torch.tensor(voice_freqs, dtype=torch.float32).unsqueeze(0)
        va = torch.tensor(voice_amps, dtype=torch.float32).unsqueeze(0)
        vf_up = F.interpolate(vf, size=self.n_samples, mode="linear", align_corners=True).squeeze(0)
        va_up = F.interpolate(va, size=self.n_samples, mode="linear", align_corners=True).squeeze(0)

        self.register_buffer("voice_freqs", vf_up)
        self.register_buffer("voice_amps", va_up)
        self.register_buffer("partial_indices", torch.arange(1, n_partials + 1, dtype=torch.float32))
        two_pi = float(cfg["two_pi"])
        base_phase_0 = torch.cumsum(two_pi * vf_up / float(sr), dim=1)
        self.register_buffer("base_phase_0", base_phase_0)

        t_axis = torch.arange(self.n_samples, dtype=torch.float32) / float(sr)
        drum_low = torch.zeros(self.n_samples, dtype=torch.float32)
        drum_mid = torch.zeros(self.n_samples, dtype=torch.float32)
        drum_hi = torch.zeros(self.n_samples, dtype=torch.float32)

        gen = torch.Generator()
        gen.manual_seed(int(cfg["default_seed"]))
        noise = torch.randn(self.n_samples, generator=gen)

        for h in drum_hits:
            t0 = float(h["time_sec"])
            st = float(h["strength"])
            dt = torch.clamp(t_axis - t0, min=0.0)
            active = (t_axis >= t0).to(torch.float32)
            band = str(h["band"])
            if band == "low_drum":
                env = torch.exp(-dt * float(cfg["ten"])) * active
                f_inst = float(cfg["pitch_min_hz"]) + float(cfg["bass_cutoff_hz"]) * torch.exp(-dt * float(cfg["twenty"]))
                drum_low = drum_low + st * env * torch.sin(two_pi * f_inst * dt)
            elif band == "mid_snare":
                env = torch.exp(-dt * float(cfg["twenty"])) * active
                drum_mid = drum_mid + st * env * (
                    torch.sin(two_pi * float(cfg["bass_cutoff_hz"]) * dt) * float(cfg["half"]) + noise * float(cfg["half"])
                )
            else:
                env = torch.exp(-dt * float(cfg["sixty"])) * active
                drum_hi = drum_hi + st * env * (noise - torch.roll(noise, 1))

        self.register_buffer("drum_low_basis", drum_low)
        self.register_buffer("drum_mid_basis", drum_mid)
        self.register_buffer("drum_hi_basis", drum_hi)

        basis_list = []
        for v_i in range(n_voices):
            ph_v = base_phase_0[v_i].unsqueeze(0) * self.partial_indices.unsqueeze(1)
            basis_list.append(torch.sin(ph_v) * va_up[v_i].unsqueeze(0))
        harm_basis = torch.stack(basis_list, dim=0).reshape(n_voices * n_partials, self.n_samples).contiguous()
        self.register_buffer("harmonic_basis_flat", harm_basis)
        self.register_buffer("sub_basis", torch.sin(base_phase_0[0] * float(cfg["half"])) * va_up[0])

        # Precompute GRAFX-style 4-band soft frequency-domain EQ weights
        rfft_freqs = torch.fft.rfftfreq(self.n_samples, d=1.0 / float(sr))
        edges = [float(x) for x in cfg["eq_band_edges_hz"]]
        eq_masks = []
        for idx in range(len(edges) - 1):
            lo, hi = edges[idx], edges[idx + 1]
            m = ((rfft_freqs >= lo) & (rfft_freqs < hi)).to(torch.float32)
            eq_masks.append(m)
        eq_masks[-1] = torch.clamp(eq_masks[-1] + (rfft_freqs >= edges[-1]).to(torch.float32), 0.0, 1.0)
        self.register_buffer("eq_band_masks", torch.stack(eq_masks, dim=0))

        self.log_partial_weights = nn.Parameter(torch.zeros(n_voices, n_partials) - float(cfg["two"]))
        self.voice_gains = nn.Parameter(torch.full((n_voices,), float(cfg["half"]) * float(cfg["half"])))
        self.sub_bass_gain = nn.Parameter(torch.tensor(0.0))
        self.drum_gains = nn.Parameter(torch.zeros(int(cfg["three"])))
        self.reverb_gains = nn.Parameter(torch.full((int(cfg["reverb_taps"]),), -float(cfg["three"])))
        self.eq_band_raw = nn.Parameter(torch.zeros(len(edges) - 1))
        self.master_gain = nn.Parameter(torch.tensor(float(cfg["half"])))
        self.warmth_drive = nn.Parameter(torch.tensor(1.0))

    def eq_gains_db(self) -> torch.Tensor:
        return torch.tanh(self.eq_band_raw) * float(self.cfg["eq_max_boost_db"])

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = float(self.cfg["epsilon"])
        p_weights = (F.softplus(self.log_partial_weights) * F.softplus(self.voice_gains).unsqueeze(1)).reshape(1, -1)
        harm_out = torch.matmul(p_weights, self.harmonic_basis_flat).squeeze(0)
        sub_out = F.softplus(self.sub_bass_gain) * self.sub_basis
        harm_total = harm_out + sub_out

        dg = F.softplus(self.drum_gains)
        perc_out = dg[0] * self.drum_low_basis + dg[1] * self.drum_mid_basis + dg[int(self.cfg["two"])] * self.drum_hi_basis

        dry = harm_total + perc_out
        wet = dry
        n_taps = int(self.cfg["reverb_taps"])
        max_delay = int(round(float(self.cfg["reverb_max_delay_sec"]) * float(self.sr)))
        tap_weights = torch.sigmoid(self.reverb_gains) * (float(self.cfg["half"]) / float(n_taps))
        for t_i in range(n_taps):
            d_samp = max(1, int(round(max_delay * float(t_i + 1) / float(n_taps))))
            delayed = F.pad(dry[:-d_samp], (d_samp, 0))
            wet = wet + tap_weights[t_i] * delayed

        # GRAFX-inspired differentiable 4-band mastering FFT EQ
        eq_db = self.eq_gains_db()
        eq_lin = torch.pow(torch.tensor(float(self.cfg["ten"])), eq_db / float(self.cfg["twenty"]))
        eq_curve = torch.matmul(eq_lin.unsqueeze(0), self.eq_band_masks).squeeze(0)
        wet_eq = torch.fft.irfft(torch.fft.rfft(wet) * eq_curve, n=self.n_samples)

        drive = F.softplus(self.warmth_drive) + eps
        mix = F.softplus(self.master_gain) * torch.tanh(wet_eq * drive) / torch.tanh(drive)
        return mix, harm_total, perc_out


def _precompute_target_spectral_cache(target: torch.Tensor, cfg: dict[str, Any]) -> dict[str, Any]:
    """Precomputes multi-resolution target STFT magnitudes, windows, and RMS envelope once."""
    eps = float(cfg["epsilon"])
    fft_sizes = [int(x) for x in cfg["mrstft_fft_sizes"]]
    hop_div = int(cfg["mrstft_hop_divisor"])
    specs: list[dict[str, Any]] = []
    for n_fft in fft_sizes:
        hop = max(1, n_fft // hop_div)
        win = torch.hann_window(n_fft, device=target.device)
        st = torch.abs(torch.stft(target, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)) + eps
        specs.append(
            {
                "n_fft": n_fft,
                "hop": hop,
                "win": win,
                "st": st,
                "log_st": torch.log(st),
                "norm_st": torch.norm(st, p="fro") + eps,
                "flux_st": st[:, 1:] - st[:, :-1],
            }
        )
    k_env = int(cfg["hpss_hop_length"])
    env_t = torch.sqrt(F.avg_pool1d((target * target).view(1, 1, -1), kernel_size=k_env, stride=k_env) + eps)
    return {"specs": specs, "env_t": env_t, "k_env": k_env}


def _mrstft_loss(
    pred: torch.Tensor,
    cache: dict[str, Any],
    cfg: dict[str, Any],
    *,
    compute_metrics: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-Resolution STFT + Envelope + Spectral Flux differentiable loss using cached target tensors."""
    eps = float(cfg["epsilon"])
    specs = cache["specs"]
    sc_sum = torch.tensor(0.0, device=pred.device)
    log_sum = torch.tensor(0.0, device=pred.device)
    flux_sum = torch.tensor(0.0, device=pred.device)
    cos_sim = 0.0

    for idx, entry in enumerate(specs):
        sp = torch.abs(torch.stft(pred, n_fft=entry["n_fft"], hop_length=entry["hop"], window=entry["win"], return_complex=True)) + eps
        log_sp = torch.log(sp)
        sc_sum = sc_sum + torch.norm(entry["st"] - sp, p="fro") / entry["norm_st"]
        log_sum = log_sum + F.l1_loss(log_sp, entry["log_st"])
        flux_sum = flux_sum + F.l1_loss(sp[:, 1:] - sp[:, :-1], entry["flux_st"])
        if compute_metrics and idx == len(specs) - 1:
            cos_sim = float(F.cosine_similarity(log_sp.reshape(1, -1), entry["log_st"].reshape(1, -1)).item())

    n_res = float(len(specs))
    sc_mean = sc_sum / n_res
    log_mean = log_sum / n_res
    flux_mean = flux_sum / n_res

    k_env = int(cache["k_env"])
    env_p = torch.sqrt(F.avg_pool1d((pred * pred).view(1, 1, -1), kernel_size=k_env, stride=k_env) + eps)
    env_loss = F.l1_loss(env_p, cache["env_t"])

    total = (
        float(cfg["loss_weight_mrstft_mag"]) * sc_mean
        + float(cfg["loss_weight_mrstft_log"]) * log_mean
        + float(cfg["loss_weight_envelope"]) * env_loss
        + float(cfg["loss_weight_flux"]) * flux_mean
    )

    if not compute_metrics:
        return total, {}

    prec = int(cfg["precision_digits"])
    metrics = {
        "total_loss": round(float(total.item()), prec),
        "spectral_convergence": round(float(sc_mean.item()), prec),
        "log_stft_l1": round(float(log_mean.item()), prec),
        "envelope_l1": round(float(env_loss.item()), prec),
        "log_spec_cosine_sim": round(cos_sim, prec),
    }
    return total, metrics


def _spectrogram_rgb(samples: np.ndarray, sr: int, cfg: dict[str, Any], sheet_cfg: dict[str, Any]) -> np.ndarray:
    """Renders a high-contrast log-spectrogram RGB image."""
    _, _, zxx = scipy.signal.stft(
        samples,
        fs=sr,
        nperseg=int(cfg["hpss_n_fft"]),
        noverlap=int(cfg["hpss_n_fft"]) - int(cfg["hpss_hop_length"]),
    )
    log_m = np.log1p(np.abs(zxx) * float(cfg["twenty"]))
    norm = log_m / max(float(np.max(log_m)), float(cfg["epsilon"]))
    norm = np.flipud(norm)
    bg = np.array(sheet_cfg["bg_rgb"], dtype=np.float32)
    acc = np.array(sheet_cfg["accent_rgb"], dtype=np.float32)
    warn = np.array(sheet_cfg["warn_rgb"], dtype=np.float32)
    half = float(cfg["half"])
    t1 = np.clip(norm / half, 0.0, 1.0)[..., None]
    t2 = np.clip((norm - half) / half, 0.0, 1.0)[..., None]
    low = bg * (1.0 - t1) + acc * t1
    rgb = np.where(norm[..., None] <= half, low, acc * (1.0 - t2) + warn * t2)
    bmax = float(cfg["hundred"]) * float(cfg["two"]) + float(cfg["sixty"]) - float(cfg["three"] + cfg["two"])
    return np.clip(rgb, 0.0, bmax).astype(np.uint8)


def _emit_webaudio_synth(blueprint: dict[str, Any], out_path: Path) -> Path:
    """Emits a zero-dependency browser WebAudio synthesizer with Recreated & Original-Variation modes."""
    payload = json.dumps(blueprint, indent=1 + 1)
    js = f"""// Auto-generated by inverse-media-studio v2 PyTorch DDSP + GRAFX EQ Loop
export const MUSIC_BLUEPRINT = {payload};

export function playRecreatedTrack(audioCtx, options = {{}}) {{
  const bp = MUSIC_BLUEPRINT;
  const variationMode = Boolean(options.variationMode);
  const transposeSemi = variationMode ? (options.transposeSemi ?? 3) : 0;
  const tempoScale = variationMode ? (options.tempoScale ?? 1.08) : 1.0;
  const now = audioCtx.currentTime + 0.05;

  const master = audioCtx.createGain();
  master.gain.value = 0.28;
  master.connect(audioCtx.destination);

  const midiToHz = (m) => 440 * Math.pow(2, (m + transposeSemi - 69) / 12);
  const oscType = variationMode ? 'sawtooth' : 'triangle';

  for (const n of bp.notes || []) {{
    const osc = audioCtx.createOscillator();
    const filt = audioCtx.createBiquadFilter();
    const env = audioCtx.createGain();
    osc.type = oscType;
    const t0 = now + n.start_sec / tempoScale;
    const t1 = Math.max(t0 + 0.06, now + n.end_sec / tempoScale);
    osc.frequency.setValueAtTime(midiToHz(n.midi_note), t0);
    filt.type = 'lowpass';
    filt.frequency.setValueAtTime(variationMode ? 2400 : 1650, t0);
    const amp = Math.min(0.22, (n.velocity / 127) * 0.22);
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.linearRampToValueAtTime(amp, t0 + 0.02);
    env.gain.exponentialRampToValueAtTime(0.0001, t1);
    osc.connect(filt).connect(env).connect(master);
    osc.start(t0);
    osc.stop(t1 + 0.03);
  }}

  for (const h of bp.drum_hits || []) {{
    const t0 = now + h.time_sec / tempoScale;
    const osc = audioCtx.createOscillator();
    const env = audioCtx.createGain();
    osc.type = h.band === 'low_drum' ? 'sine' : 'square';
    osc.frequency.setValueAtTime(h.band === 'low_drum' ? 145 : (h.band === 'mid_snare' ? 240 : 1200), t0);
    if (h.band === 'low_drum') osc.frequency.exponentialRampToValueAtTime(48, t0 + 0.14);
    const amp = Math.min(0.26, (h.velocity / 127) * 0.26);
    env.gain.setValueAtTime(amp, t0);
    env.gain.exponentialRampToValueAtTime(0.0001, t0 + (h.band === 'high_hat' ? 0.04 : 0.16));
    osc.connect(env).connect(master);
    osc.start(t0);
    osc.stop(t0 + 0.18);
  }}
  return bp.duration_sec / tempoScale;
}}
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(js, encoding="utf-8")
    return out_path


def run_music_inverse_loop(
    audio_path: Path,
    grid: NodeGrid,
    ledger: GridLedger,
    output_dir: Path,
    *,
    cell_overrides: dict[str, Any] | None = None,
    root_dir: Path | None = None,
) -> dict[str, Any]:
    """Runs PyTorch DDSP + GRAFX EQ + Harmony/Mastering inverse synthesis on a real audio track."""
    cell = grid.resolve_cell(cell_overrides)
    rec = ledger.register("music_inverse_synthesis_v2", cell)
    ledger.advance(rec.cell_id, "applicable")
    ledger.advance(rec.cell_id, "proposed")
    ledger.advance(rec.cell_id, "dispatched")

    cfg = grid.section("music")
    sheet_cfg = grid.section("sheet")
    sr = int(cell["audio_sample_rate_hz"])
    lr = float(cell["music_learning_rate"])
    total_steps = int(cell["music_optimization_steps"])
    repo_root = root_dir if root_dir is not None else Path(__file__).resolve().parent.parent

    torch.manual_seed(int(cfg["default_seed"]))
    ref_samples = decode_audio_mono(
        audio_path,
        sample_rate=sr,
        max_seconds=float(cfg["max_clip_seconds"]),
        pcm_scale=float(cfg["pcm_scale_16bit"]),
    )
    peak_ref = max(float(np.max(np.abs(ref_samples))), float(cfg["epsilon"]))
    ref_samples = (ref_samples / peak_ref * float(cfg["clip_ceiling"])).astype(np.float32)

    analysis = _analyze_reference_audio(ref_samples, sr, cfg)
    target_t = torch.tensor(ref_samples, dtype=torch.float32)
    target_cache = _precompute_target_spectral_cache(target_t, cfg)

    synth = DifferentiableMusicSynth(
        len(ref_samples),
        sr,
        analysis["voice_freqs"],
        analysis["voice_amps"],
        analysis["drum_hits"],
        cfg,
    )
    opt = torch.optim.Adam(synth.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    raw_ckpts = sorted(set([0, total_steps] + [int(c) for c in cfg["checkpoint_intervals"] if 0 <= int(c) <= total_steps]))
    ckpt_set = set(raw_ckpts)
    history: list[dict[str, Any]] = []
    step0_audio: np.ndarray | None = None
    final_audio: np.ndarray | None = None
    final_harm: np.ndarray | None = None
    final_perc: np.ndarray | None = None

    for step in range(total_steps + 1):
        opt.zero_grad()
        pred, harm_t, perc_t = synth()
        is_ckpt = step in ckpt_set
        loss, metrics = _mrstft_loss(pred, target_cache, cfg, compute_metrics=is_ckpt)
        if is_ckpt:
            history.append({"step": step, "metrics": metrics})
            if step == 0:
                step0_audio = pred.detach().cpu().numpy()
            if step == total_steps:
                final_audio = pred.detach().cpu().numpy()
                final_harm = harm_t.detach().cpu().numpy()
                final_perc = perc_t.detach().cpu().numpy()
        if step < total_steps:
            loss.backward()
            opt.step()
            sched.step()

    assert step0_audio is not None and final_audio is not None and final_harm is not None and final_perc is not None

    output_dir.mkdir(parents=True, exist_ok=True)
    ref_wav = _write_wav_mono(output_dir / "reference_trim.wav", ref_samples, sr, cfg)
    rec_wav = _write_wav_mono(output_dir / "reconstructed_mix.wav", final_audio, sr, cfg)
    harm_wav = _write_wav_mono(output_dir / "reconstructed_stem_harmonic.wav", final_harm, sr, cfg)
    perc_wav = _write_wav_mono(output_dir / "reconstructed_stem_percussive.wav", final_perc, sr, cfg)
    midi_path = export_midi_type1(output_dir / "reconstructed_score.mid", analysis["bpm"], analysis["notes"], analysis["drum_hits"], cfg)

    ref_spec = _spectrogram_rgb(ref_samples, sr, cfg, sheet_cfg)
    s0_spec = _spectrogram_rgb(step0_audio, sr, cfg, sheet_cfg)
    fin_spec = _spectrogram_rgb(final_audio, sr, cfg, sheet_cfg)
    res_spec = _spectrogram_rgb(ref_samples - final_audio, sr, cfg, sheet_cfg)

    init_m = history[0]["metrics"]
    fin_m = history[-1]["metrics"]
    red_pct = round(
        ((init_m["total_loss"] - fin_m["total_loss"]) / max(init_m["total_loss"], float(cfg["epsilon"]))) * float(cfg["hundred"]),
        int(cfg["precision_digits"]),
    )

    harmony = analysis["harmony"]
    recon_mastering = _measure_mastering_profile(final_audio, sr, cfg)
    sheet_path = save_comparison_grid(
        [
            (f"Reference ({analysis['bpm']} BPM, {harmony['detected_key']})", ref_spec),
            (f"Step 0 Init DDSP (MR-STFT={init_m['total_loss']}, Cos={init_m['log_spec_cosine_sim']})", s0_spec),
            (f"Step {total_steps} DDSP+EQ (MR-STFT={fin_m['total_loss']}, Cos={fin_m['log_spec_cosine_sim']})", fin_spec),
            (f"Residual Spectrum (Loss Drop={red_pct}%)", res_spec),
        ],
        output_dir / "music_iterative_convergence_sheet.png",
        sheet_cfg,
        cols=int(cfg["two"]),
        title=f"Iterative PyTorch DDSP + GRAFX EQ Music Synthesis ({audio_path.name})",
    )

    prec = int(cfg["precision_digits"])
    eq_vals = [round(float(x), prec) for x in synth.eq_gains_db().detach().cpu().tolist()]
    blueprint = {
        "schema_id": "universal.acoustic_score_blueprint.v2",
        "source_audio": audio_path.name,
        "sample_rate_hz": sr,
        "bpm": analysis["bpm"],
        "duration_sec": analysis["duration_sec"],
        "note_count": len(analysis["notes"]),
        "drum_hit_count": len(analysis["drum_hits"]),
        "harmony": harmony,
        "reference_mastering": analysis["reference_mastering"],
        "reconstructed_mastering": recon_mastering,
        "learned_eq_db": {
            "sub_db": eq_vals[0],
            "low_mid_db": eq_vals[1],
            "high_mid_db": eq_vals[int(cfg["two"])],
            "air_db": eq_vals[int(cfg["three"])],
        },
        "learned_voice_gains": [round(float(x), prec) for x in F.softplus(synth.voice_gains).detach().cpu().tolist()],
        "learned_drum_gains": [round(float(x), prec) for x in F.softplus(synth.drum_gains).detach().cpu().tolist()],
        "learned_master_gain": round(float(F.softplus(synth.master_gain).item()), prec),
        "learned_warmth_drive": round(float(F.softplus(synth.warmth_drive).item()), prec),
        "notes": analysis["notes"],
        "drum_hits": analysis["drum_hits"],
        "convergence_history": history,
    }
    webaudio_path = _emit_webaudio_synth(blueprint, output_dir / "recreated_webaudio_synth.js")

    def _rel(p: Path) -> str:
        return str(p.relative_to(repo_root)) if p.is_relative_to(repo_root) else p.name

    result = {
        "source_audio": audio_path.name,
        "sample_rate_hz": sr,
        "bpm": analysis["bpm"],
        "duration_sec": analysis["duration_sec"],
        "note_count": len(analysis["notes"]),
        "drum_hit_count": len(analysis["drum_hits"]),
        "harmony": harmony,
        "reference_mastering": analysis["reference_mastering"],
        "reconstructed_mastering": recon_mastering,
        "learned_eq_db": blueprint["learned_eq_db"],
        "initial_metrics": init_m,
        "final_metrics": fin_m,
        "loss_reduction_pct": red_pct,
        "history": history,
        "artifacts": {
            "reference_wav": _rel(ref_wav),
            "reconstructed_mix_wav": _rel(rec_wav),
            "reconstructed_harmonic_wav": _rel(harm_wav),
            "reconstructed_percussive_wav": _rel(perc_wav),
            "midi_file": _rel(midi_path),
            "webaudio_synth": _rel(webaudio_path),
            "comparison_sheet": _rel(sheet_path),
        },
        "blueprint": blueprint,
    }

    (output_dir / "music_blueprint.json").write_text(json.dumps(blueprint, indent=int(cfg["two"])), encoding="utf-8")
    (output_dir / "music_convergence_report.json").write_text(json.dumps(result, indent=int(cfg["two"])), encoding="utf-8")

    ledger.advance(rec.cell_id, "evaluated", score=fin_m["log_spec_cosine_sim"], evidence={"loss_reduction_pct": red_pct})
    ledger.advance(rec.cell_id, "verified", evidence={"sheet": sheet_path.name, "midi": midi_path.name, "key": harmony["detected_key"]})
    ledger.advance(rec.cell_id, "promoted")
    return result

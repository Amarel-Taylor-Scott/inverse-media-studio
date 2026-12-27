"""Generates a deterministic 120 BPM full-band (Am -> F -> C -> G + bass + lead + kick/snare/hat) WAV for benchmarking."""

from __future__ import annotations

import math
import wave
from pathlib import Path
import numpy as np


def generate_fullband_wav(out_path: Path, sr: int = 16000, duration_sec: float = 4.0) -> Path:
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.zeros(n, dtype=np.float64)

    # 120 BPM -> 0.5s/beat, 2.0s/bar (2 bars in 4s; 1 chord per second: Am -> F -> C -> G)
    chords = [
        (0.0, 1.0, 110.0, [220.0, 261.63, 329.63, 440.0]),  # Am
        (1.0, 2.0, 87.31, [174.61, 220.0, 261.63, 349.23]),  # F
        (2.0, 3.0, 130.81, [261.63, 329.63, 392.0, 523.25]),  # C
        (3.0, 4.0, 98.00, [196.0, 246.94, 293.66, 392.0]),  # G
    ]
    for t0, t1, bass_hz, freqs in chords:
        m = ((t >= t0) & (t < t1)).astype(np.float64)
        dt = np.maximum(0.0, t - t0)
        env = np.minimum(1.0, dt / 0.03) * np.exp(-dt * 1.1) * m
        # Warm sub-bass + fundamental
        sig += 0.30 * env * (np.sin(2.0 * math.pi * bass_hz * t) + 0.35 * np.sin(2.0 * math.pi * bass_hz * 2.0 * t))
        # Rich chord pad + bright arpeggio
        for idx, fh in enumerate(freqs):
            sig += 0.14 * env * (np.sin(2.0 * math.pi * fh * t) + 0.25 * np.sin(2.0 * math.pi * fh * 2.0 * t))
            arp_t0 = t0 + idx * 0.25
            arp_dt = np.maximum(0.0, t - arp_t0)
            arp_m = ((t >= arp_t0) & (t < arp_t0 + 0.24)).astype(np.float64)
            sig += 0.16 * arp_m * np.exp(-arp_dt * 8.0) * np.sin(2.0 * math.pi * (fh * 2.0) * t)

    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n)
    # 120 BPM drums: kick on every beat (0.0, 0.5, ...), snare on off-beats (0.5, 1.5, ...), hats every 0.25s
    for step in range(16):
        ts = step * 0.25
        dt = np.maximum(0.0, t - ts)
        act = (t >= ts).astype(np.float64)
        if step % 2 == 0:
            # Kick
            f_k = 50.0 + 130.0 * np.exp(-dt * 28.0)
            sig += 0.42 * act * np.exp(-dt * 14.0) * np.sin(2.0 * math.pi * f_k * dt)
        if step % 4 == 2:
            # Snare
            sig += 0.34 * act * np.exp(-dt * 22.0) * (0.45 * np.sin(2.0 * math.pi * 195.0 * dt) + 0.55 * noise)
        # Hi-hat
        hp_noise = noise - np.roll(noise, 1)
        sig += 0.15 * act * np.exp(-dt * 55.0) * hp_noise

    sig = np.clip(sig / max(1e-8, float(np.max(np.abs(sig)))) * 0.92, -0.95, 0.95)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((sig * 32767.0).astype(np.int16).tobytes())
    return out_path


if __name__ == "__main__":
    p = generate_fullband_wav(Path("/tmp/fullband_120bpm_am_f_c_g.wav"))
    print("Generated:", p)

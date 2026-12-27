"""3D Surfel / Gaussian Splat unprojector exporting standard ASCII .ply and WebGL2 JSON buffers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def unproject_scene_to_splats(
    blueprint: dict[str, Any],
    cfg: dict[str, Any],
    ply_path: Path,
    json_path: Path,
) -> dict[str, Any]:
    """Unprojects relief heightfield and surface colors into 3D Gaussian surfels (.ply + JSON)."""
    cols = int(blueprint["relief_cols"])
    rows = int(blueprint["relief_rows"])
    heights = blueprint["relief_heights"]
    colors = blueprint["relief_colors"]
    amp = float(blueprint["relief_amplitude"])
    base_y = float(blueprint["terrain_base_y"])
    skirt_lift = float(blueprint.get("horizon_skirt_lift", 0.0))
    span_x = float(cfg["splat_span_x"])
    span_z = float(cfg["splat_span_z"])
    off_z = float(cfg["splat_offset_z"])
    radius = float(cfg["splat_base_radius"])
    skirt_pow = float(cfg["splat_skirt_power"])
    half = float(cfg["half"])
    eps = float(cfg["epsilon"])
    prec = int(cfg["precision_digits"])
    two = int(cfg["two"])

    grid_y = [[0.0 for _ in range(cols)] for _ in range(rows)]
    for r in range(rows):
        back_w = max(0.0, 1.0 - float(r) / max(1.0, float(rows - 1))) ** skirt_pow
        for c in range(cols):
            idx = r * cols + c
            hv = float(heights[idx]) if idx < len(heights) else 0.0
            grid_y[r][c] = base_y + hv * amp + back_w * skirt_lift

    dx_step = span_x / max(1.0, float(cols - 1))
    dz_step = span_z / max(1.0, float(rows - 1))
    splats: list[list[float]] = []
    ply_lines: list[str] = []

    for r in range(rows):
        z_val = off_z + (float(r) / max(1.0, float(rows - 1)) - half) * span_z
        for c in range(cols):
            x_val = (float(c) / max(1.0, float(cols - 1)) - half) * span_x
            y_val = grid_y[r][c]
            y_l = grid_y[r][max(0, c - 1)]
            y_r = grid_y[r][min(cols - 1, c + 1)]
            y_u = grid_y[max(0, r - 1)][c]
            y_d = grid_y[min(rows - 1, r + 1)][c]
            nx = -(y_r - y_l) / max(eps, dx_step * float(two))
            nz = -(y_d - y_u) / max(eps, dz_step * float(two))
            ny = 1.0
            inv_n = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz + eps)
            nx *= inv_n
            ny *= inv_n
            nz *= inv_n

            idx = r * cols + c
            rgb = colors[idx] if idx < len(colors) else blueprint["ground_rgb"]
            r_c, g_c, b_c = int(rgb[0]), int(rgb[1]), int(rgb[two])
            splats.append(
                [
                    round(x_val, prec),
                    round(y_val, prec),
                    round(z_val, prec),
                    r_c,
                    g_c,
                    b_c,
                    round(radius, prec),
                ]
            )
            ply_lines.append(
                f"{round(x_val, prec)} {round(y_val, prec)} {round(z_val, prec)} "
                f"{round(nx, prec)} {round(ny, prec)} {round(nz, prec)} {r_c} {g_c} {b_c} {round(radius, prec)}"
            )

    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(ply_lines)}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property float scale_0",
        "end_header",
    ]
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    ply_path.write_text("\n".join(header + ply_lines) + "\n", encoding="utf-8")

    payload = {
        "schema_id": "universal.gaussian_splat_cloud.v1",
        "splat_count": len(splats),
        "scale_calibration": blueprint.get("scale_calibration", {}),
        "fields": ["x", "y", "z", "r", "g", "b", "radius"],
        "splats": splats,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    return {"splat_count": len(splats), "ply_path": str(ply_path), "json_path": str(json_path)}

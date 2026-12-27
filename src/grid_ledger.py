"""Grid-first configuration loader, ParameterBounds clamping, and GridLedger lifecycle tracker."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LIFECYCLE_STAGES: tuple[str, ...] = (
    "represented",
    "applicable",
    "proposed",
    "dispatched",
    "evaluated",
    "verified",
    "promoted",
)


@dataclass(frozen=True)
class ParameterBounds:
    """Clamps integer_range and choice parameter axes from a declarative NodeGrid."""

    name: str
    kind: str
    default: Any
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] = ()
    auto_expand_step: float | None = None

    def clamp(self, value: Any) -> Any:
        if self.kind == "integer_range":
            num = int(round(float(value)))
            lo = int(self.low) if self.low is not None else num
            hi = int(self.high) if self.high is not None else num
            return max(lo, min(hi, num))
        if self.kind == "choice":
            if value in self.choices:
                return value
            return self.default
        return value

    def at_boundary(self, value: Any) -> str | None:
        if self.kind == "integer_range":
            if self.low is not None and int(value) <= int(self.low):
                return "low"
            if self.high is not None and int(value) >= int(self.high):
                return "high"
        return None


@dataclass
class GridCellRecord:
    """Lifecycle record for one evaluated grid cell inside GridLedger."""

    cell_id: str
    regime: str
    values: dict[str, Any]
    stage: str = "represented"
    score: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)


class NodeGrid:
    """Declarative multi-dimensional settings grid with boundary auto-expansion."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = copy.deepcopy(spec)
        self.schema_id = str(spec["schema_id"])
        self.generation = int(spec["generation"])
        self.parameters: dict[str, Any] = copy.deepcopy(spec["parameters"])
        self.bounds: dict[str, ParameterBounds] = {}
        for name, cfg in spec["axes"].items():
            self.bounds[name] = ParameterBounds(
                name=name,
                kind=str(cfg["kind"]),
                default=cfg["default"],
                low=cfg.get("low"),
                high=cfg.get("high"),
                choices=tuple(cfg.get("choices", ())),
                auto_expand_step=cfg.get("auto_expand_step"),
            )

    @classmethod
    def from_file(cls, path: Path) -> "NodeGrid":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def resolve_cell(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        merged = {k: b.default for k, b in self.bounds.items()}
        if overrides:
            for k, v in overrides.items():
                if k in self.bounds:
                    merged[k] = self.bounds[k].clamp(v)
        return merged

    def maybe_expand_boundary(self, axis_name: str, empirical_best: Any) -> "NodeGrid":
        """Auto-expands a saturated integer_range axis into a new NodeGrid generation."""
        bound = self.bounds.get(axis_name)
        if bound is None or bound.auto_expand_step is None:
            return self
        side = bound.at_boundary(empirical_best)
        if side is None:
            return self
        next_spec = copy.deepcopy(self.spec)
        axis_cfg = next_spec["axes"][axis_name]
        step = int(bound.auto_expand_step)
        if side == "high":
            axis_cfg["high"] = int(axis_cfg["high"]) + step
        elif side == "low":
            axis_cfg["low"] = max(1, int(axis_cfg["low"]) - step)
        next_spec["generation"] = self.generation + 1
        return NodeGrid(next_spec)

    def section(self, name: str) -> dict[str, Any]:
        return self.parameters[name]

    def cell_id(self, regime: str, values: dict[str, Any]) -> str:
        payload = json.dumps({"gen": self.generation, "regime": regime, "values": values}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[: int(self.parameters["scene"]["twelve"])]


class GridLedger:
    """Enforces monotonic cell lifecycle transitions and blocks unverified promotions."""

    def __init__(self, grid: NodeGrid) -> None:
        self.grid = grid
        self.records: dict[str, GridCellRecord] = {}

    def register(self, regime: str, values: dict[str, Any]) -> GridCellRecord:
        clamped = self.grid.resolve_cell(values)
        cid = self.grid.cell_id(regime, clamped)
        if cid not in self.records:
            rec = GridCellRecord(cell_id=cid, regime=regime, values=clamped, stage="represented")
            rec.history.append({"stage": "represented", "ts": self._now_iso()})
            self.records[cid] = rec
        return self.records[cid]

    def advance(
        self,
        cell_id: str,
        target_stage: str,
        *,
        score: float | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> GridCellRecord:
        rec = self.records[cell_id]
        cur_idx = LIFECYCLE_STAGES.index(rec.stage)
        tgt_idx = LIFECYCLE_STAGES.index(target_stage)
        if tgt_idx != cur_idx + 1:
            raise ValueError(f"Invalid lifecycle jump: {rec.stage} -> {target_stage}")
        if target_stage == "promoted" and (rec.score is None or not rec.evidence):
            raise ValueError("Cannot promote an unverified configuration cell")
        rec.stage = target_stage
        if score is not None:
            rec.score = float(score)
        if evidence:
            rec.evidence.update(evidence)
        rec.history.append({"stage": target_stage, "ts": self._now_iso()})
        return rec

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.grid.schema_id,
            "generation": self.grid.generation,
            "cells": [
                {
                    "cell_id": r.cell_id,
                    "regime": r.regime,
                    "stage": r.stage,
                    "score": r.score,
                    "values": r.values,
                    "evidence": r.evidence,
                }
                for r in self.records.values()
            ],
        }

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

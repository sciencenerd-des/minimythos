"""Monitoring and score aggregation for the auto-research loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from packages.learning.autoresearch.schemas import PerformanceSnapshot, ArchitectureProposal
from packages.eval.metrics.computer import EvalMetrics
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MonitorSummary:
    """Rolling summary over observed snapshots."""

    snapshots: list[PerformanceSnapshot] = field(default_factory=list)
    best_snapshot: Optional[PerformanceSnapshot] = None
    best_score: float = float("-inf")
    plateau_count: int = 0
    metric_history: dict[str, list[float]] = field(default_factory=dict)


class PerformanceMonitor:
    """Tracks evaluation outcomes and exposes trend signals."""

    def __init__(self, selection_metric: str = "task_success_rate") -> None:
        self.selection_metric = selection_metric
        self.summary = MonitorSummary()

    def observe(self, snapshot: PerformanceSnapshot) -> None:
        self.summary.snapshots.append(snapshot)
        score = snapshot.metrics.get(self.selection_metric, snapshot.composite_score)
        self.summary.metric_history.setdefault(self.selection_metric, []).append(score)

        if score > self.summary.best_score:
            self.summary.best_score = score
            self.summary.best_snapshot = snapshot
            self.summary.plateau_count = 0
        else:
            self.summary.plateau_count += 1

        logger.info(
            "performance_snapshot_observed",
            snapshot_id=snapshot.snapshot_id,
            iteration=snapshot.iteration,
            stage=snapshot.stage,
            score=score,
            plateau_count=self.summary.plateau_count,
        )

    def has_plateaued(self, patience: int, min_improvement: float = 0.0) -> bool:
        if len(self.summary.snapshots) < max(2, patience):
            return False

        history = self.summary.metric_history.get(self.selection_metric, [])
        if len(history) < patience:
            return False

        window = history[-patience:]
        if max(window) - min(window) <= min_improvement:
            return True

        return self.summary.plateau_count >= patience

    def trend(self, metric_name: str) -> dict[str, float]:
        history = self.summary.metric_history.get(metric_name, [])
        if not history:
            return {"current": 0.0, "best": 0.0, "delta": 0.0}
        current = history[-1]
        best = max(history)
        return {"current": current, "best": best, "delta": current - best}

    def composite_score(self, metrics: dict[str, float]) -> float:
        """Weighted composite score; higher is better.

        This is intentionally simple and transparent: success metrics dominate,
        while regression/no-progress metrics are penalized.
        """
        weights = {
            "task_success_rate": 4.0,
            "solve_rate": 4.0,
            "held_out_generalization": 3.0,
            "action_efficiency": 2.0,
            "no_progress_rate": -3.0,
            "regression_count": -2.0,
            "runtime_mean": -0.01,
        }
        total = 0.0
        for k, w in weights.items():
            total += w * metrics.get(k, 0.0)
        return total

    def load_existing_snapshots(self, directory: str) -> None:
        path = Path(directory)
        if not path.exists():
            return
        for file in sorted(path.glob("snapshot_*.json")):
            try:
                import json

                with open(file) as fh:
                    snapshot = PerformanceSnapshot.model_validate(json.load(fh))
                self.observe(snapshot)
            except Exception as exc:  # pragma: no cover - best-effort loader
                logger.warning("snapshot_load_failed", file=str(file), error=str(exc))

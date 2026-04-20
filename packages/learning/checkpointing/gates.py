"""Checkpoint promotion gates driven by live evaluation reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from packages.eval.reports.report import EvalReport
from packages.learning.checkpointing.registry import CheckpointRegistry
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PromotionDecision:
    checkpoint_id: str
    promoted: bool
    reason: str
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]


class CheckpointPromotionGate:
    """Evaluation-gated checkpoint promotion from live eval reports."""

    def __init__(
        self,
        registry: CheckpointRegistry,
        selection_metric: str = "task_success_rate",
        min_improvement: float = 0.0,
    ) -> None:
        self.registry = registry
        self.selection_metric = selection_metric
        self.min_improvement = min_improvement

    def evaluate_report(
        self,
        checkpoint_id: str,
        report: EvalReport | dict[str, Any],
    ) -> PromotionDecision:
        metrics = self._extract_metrics(report)
        current = self.registry.get_promoted()
        baseline = current.evaluation_scores if current else {}

        promoted = self.registry.promote(
            checkpoint_id,
            metrics,
            min_improvement=self.min_improvement,
        )

        if promoted:
            reason = "promoted"
        else:
            reason = self._infer_rejection_reason(metrics, baseline)
            logger.info(
                "checkpoint_promotion_blocked",
                checkpoint_id=checkpoint_id,
                reason=reason,
                selection_metric=self.selection_metric,
            )

        return PromotionDecision(
            checkpoint_id=checkpoint_id,
            promoted=promoted,
            reason=reason,
            metrics=metrics,
            baseline_metrics=baseline,
        )

    def _extract_metrics(self, report: EvalReport | dict[str, Any]) -> dict[str, float]:
        if isinstance(report, EvalReport):
            if report.metrics is None:
                report.finalize()
            raw = report.metrics.__dict__ if report.metrics else {}
            return {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
        if isinstance(report, dict):
            metrics = report.get("metrics", report)
            return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        return {}

    def _infer_rejection_reason(self, metrics: dict[str, float], baseline: dict[str, float]) -> str:
        if not baseline:
            return "missing_baseline"
        for metric, old in baseline.items():
            new = metrics.get(metric, float("-inf"))
            if new < old:
                return f"regression:{metric}"
        return "no_improvement"

"""Metric computation for Mythos-Agent evaluation.

Computes coding, world model, continual learning, and ARC-style metrics
from task evaluation results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TaskEvalResult:
    """Result from evaluating a single task."""

    task_id: str
    success: bool = False
    score: float = 0.0
    attempts: int = 0
    runtime_seconds: float = 0.0
    patch_size_lines: int = 0
    regression_count: int = 0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalMetrics:
    """Aggregated evaluation metrics across all tasks."""

    # Coding metrics
    task_success_rate: float = 0.0
    test_pass_rate: float = 0.0
    patch_size_mean: float = 0.0
    attempts_to_success_mean: float = 0.0
    no_progress_rate: float = 0.0
    regression_count: int = 0
    runtime_mean: float = 0.0

    # World model metrics
    next_state_prediction_quality: float = 0.0
    calibration_error: float = 0.0
    uncertainty_usefulness: float = 0.0
    mismatch_detection_rate: float = 0.0

    # Continual learning metrics
    improvement_after_adaptation: float = 0.0
    forgetting_rate: float = 0.0
    replay_usefulness: float = 0.0
    checkpoint_promotion_rate: float = 0.0

    # ARC-style metrics
    solve_rate: float = 0.0
    action_efficiency: float = 0.0
    transfer_score: float = 0.0
    obstruction_recovery_rate: float = 0.0
    sample_efficiency: float = 0.0
    held_out_generalization: float = 0.0


class MetricComputer:
    """Computes evaluation metrics from task results.

    Usage:
        computer = MetricComputer()
        metrics = computer.compute(task_results)
        print(metrics.task_success_rate)
    """

    def compute(self, task_results: list[TaskEvalResult]) -> EvalMetrics:
        """Compute all metrics from a list of task evaluation results.

        Args:
            task_results: List of TaskEvalResult from evaluation runs.

        Returns:
            EvalMetrics with all computed metrics.
        """
        if not task_results:
            return EvalMetrics()

        n = len(task_results)
        successes = [r for r in task_results if r.success]
        failures = [r for r in task_results if not r.success]

        # Success rate
        task_success_rate = len(successes) / n if n > 0 else 0.0

        # Attempts to success (only for successful tasks)
        successful_attempts = [r.attempts for r in successes]
        attempts_to_success_mean = (
            sum(successful_attempts) / len(successful_attempts)
            if successful_attempts
            else 0.0
        )

        # No-progress rate (tasks that hit max retries without progress)
        no_progress = [r for r in failures if r.details.get("stopped_reason") == "no_progress"]
        no_progress_rate = len(no_progress) / n if n > 0 else 0.0

        # Patch size
        patches = [r.patch_size_lines for r in task_results if r.patch_size_lines > 0]
        patch_size_mean = sum(patches) / len(patches) if patches else 0.0

        # Runtime
        runtime_mean = sum(r.runtime_seconds for r in task_results) / n if n > 0 else 0.0

        # Regression count
        total_regressions = sum(r.regression_count for r in task_results)

        return EvalMetrics(
            task_success_rate=task_success_rate,
            attempts_to_success_mean=attempts_to_success_mean,
            no_progress_rate=no_progress_rate,
            patch_size_mean=patch_size_mean,
            runtime_mean=runtime_mean,
            regression_count=total_regressions,
        )

    def compute_coding_metrics(
        self,
        task_results: list[TaskEvalResult],
    ) -> dict[str, float]:
        """Compute coding-specific metrics.

        Args:
            task_results: List of task results.

        Returns:
            Dict of metric name → value.
        """
        metrics = self.compute(task_results)
        return {
            "task_success_rate": metrics.task_success_rate,
            "attempts_to_success_mean": metrics.attempts_to_success_mean,
            "no_progress_rate": metrics.no_progress_rate,
            "patch_size_mean": metrics.patch_size_mean,
            "regression_count": float(metrics.regression_count),
            "runtime_mean": metrics.runtime_mean,
        }

    def compare(
        self,
        metrics_a: EvalMetrics,
        metrics_b: EvalMetrics,
    ) -> dict[str, dict[str, float]]:
        """Compare two sets of metrics.

        Args:
            metrics_a: Baseline metrics.
            metrics_b: New metrics.

        Returns:
            Dict with metric name → {baseline, new, delta} mappings.
        """
        all_fields = [
            "task_success_rate",
            "attempts_to_success_mean",
            "no_progress_rate",
            "patch_size_mean",
            "regression_count",
            "runtime_mean",
            "solve_rate",
            "action_efficiency",
            "held_out_generalization",
        ]

        comparison = {}
        for field_name in all_fields:
            val_a = getattr(metrics_a, field_name, 0.0)
            val_b = getattr(metrics_b, field_name, 0.0)
            comparison[field_name] = {
                "baseline": val_a,
                "new": val_b,
                "delta": round(val_b - val_a, 10),
            }

        return comparison

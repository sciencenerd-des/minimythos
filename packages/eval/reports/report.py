"""Evaluation report generation.

Generates structured JSON reports from evaluation results.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from packages.eval.metrics.computer import EvalMetrics, TaskEvalResult, MetricComputer
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class EvalReport:
    """Structured evaluation report.

    Contains metrics, task-level results, and metadata for reproducibility.
    """

    def __init__(
        self,
        name: str,
        config_hash: str = "",
    ) -> None:
        self.name = name
        self.run_id = f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.config_hash = config_hash
        self.task_results: list[TaskEvalResult] = []
        self.metrics: EvalMetrics | None = None

    def add_task_result(self, result: TaskEvalResult) -> None:
        """Add a task evaluation result."""
        self.task_results.append(result)

    def finalize(self) -> EvalMetrics:
        """Compute final metrics from all task results."""
        computer = MetricComputer()
        self.metrics = computer.compute(self.task_results)
        return self.metrics

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a dictionary."""
        return {
            "run_id": self.run_id,
            "name": self.name,
            "timestamp": self.timestamp,
            "config_hash": self.config_hash,
            "metrics": {
                k: v for k, v in self.metrics.__dict__.items()
            } if self.metrics else {},
            "task_results": [
                {
                    "task_id": r.task_id,
                    "success": r.success,
                    "score": r.score,
                    "attempts": r.attempts,
                    "runtime_seconds": r.runtime_seconds,
                    "patch_size_lines": r.patch_size_lines,
                    "details": r.details,
                }
                for r in self.task_results
            ],
            "summary": self._make_summary(),
        }

    def save(self, output_dir: str = "data/artifacts/reports") -> str:
        """Save the report to a JSON file.

        Args:
            output_dir: Directory for the report file.

        Returns:
            Path to the saved report file.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        filepath = out / f"{self.run_id}.json"

        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

        logger.info("eval_report_saved", filepath=str(filepath))
        return str(filepath)

    def _make_summary(self) -> str:
        """Generate a human-readable summary."""
        if not self.metrics:
            return "Report not finalized"

        m = self.metrics
        total = len(self.task_results)
        passed = sum(1 for r in self.task_results if r.success)

        return (
            f"Eval '{self.name}': {passed}/{total} tasks passed "
            f"({m.task_success_rate:.1%} success rate, "
            f"{m.attempts_to_success_mean:.1f} avg attempts, "
            f"{m.patch_size_mean:.0f} avg patch lines)"
        )

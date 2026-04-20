"""Unit tests for evaluation metrics and reports."""

import json
import tempfile

import pytest

from packages.eval.metrics.computer import MetricComputer, TaskEvalResult, EvalMetrics
from packages.eval.reports.report import EvalReport


class TestMetricComputer:
    """Tests for metric computation."""

    def _make_results(self, n_success=5, n_failure=3):
        results = []
        for i in range(n_success):
            results.append(TaskEvalResult(
                task_id=f"task_{i}",
                success=True,
                score=1.0,
                attempts=i + 1,
                runtime_seconds=10.0 + i,
                patch_size_lines=5 + i,
            ))
        for i in range(n_failure):
            results.append(TaskEvalResult(
                task_id=f"task_fail_{i}",
                success=False,
                score=0.0,
                attempts=10,
                runtime_seconds=60.0,
                patch_size_lines=20,
                details={"stopped_reason": "max_retries"},
            ))
        return results

    def test_compute_success_rate(self):
        computer = MetricComputer()
        results = self._make_results(n_success=7, n_failure=3)
        metrics = computer.compute(results)
        assert metrics.task_success_rate == 0.7

    def test_compute_empty_results(self):
        computer = MetricComputer()
        metrics = computer.compute([])
        assert metrics.task_success_rate == 0.0

    def test_compute_all_success(self):
        computer = MetricComputer()
        results = self._make_results(n_success=10, n_failure=0)
        metrics = computer.compute(results)
        assert metrics.task_success_rate == 1.0
        assert metrics.no_progress_rate == 0.0

    def test_compute_attempts_to_success(self):
        computer = MetricComputer()
        results = [
            TaskEvalResult(task_id="t1", success=True, attempts=2),
            TaskEvalResult(task_id="t2", success=True, attempts=4),
        ]
        metrics = computer.compute(results)
        assert metrics.attempts_to_success_mean == 3.0

    def test_compute_coding_metrics(self):
        computer = MetricComputer()
        results = self._make_results(5, 3)
        metrics_dict = computer.compute_coding_metrics(results)
        assert "task_success_rate" in metrics_dict
        assert "patch_size_mean" in metrics_dict
        assert "regression_count" in metrics_dict

    def test_compare_metrics(self):
        computer = MetricComputer()
        a = EvalMetrics(task_success_rate=0.7, patch_size_mean=10.0)
        b = EvalMetrics(task_success_rate=0.8, patch_size_mean=8.0)
        comparison = computer.compare(a, b)
        assert comparison["task_success_rate"]["delta"] == 0.1
        assert comparison["patch_size_mean"]["delta"] == -2.0


class TestEvalReport:
    """Tests for evaluation report generation."""

    def test_create_report(self):
        report = EvalReport(name="test_eval")
        assert report.name == "test_eval"
        assert report.run_id.startswith("eval_")

    def test_add_results_and_finalize(self):
        report = EvalReport(name="test_eval")
        report.add_task_result(TaskEvalResult(task_id="t1", success=True, score=1.0))
        report.add_task_result(TaskEvalResult(task_id="t2", success=False, score=0.0))

        metrics = report.finalize()
        assert metrics.task_success_rate == 0.5

    def test_save_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report = EvalReport(name="test_eval", config_hash="abc123")
            report.add_task_result(TaskEvalResult(task_id="t1", success=True))
            report.finalize()

            filepath = report.save(tmpdir)
            assert filepath.endswith(".json")

            with open(filepath) as f:
                data = json.load(f)
            assert data["name"] == "test_eval"
            assert data["metrics"]["task_success_rate"] == 1.0
            assert len(data["task_results"]) == 1

    def test_summary(self):
        report = EvalReport(name="test")
        report.add_task_result(TaskEvalResult(task_id="t1", success=True))
        report.finalize()
        summary = report._make_summary()
        assert "1/1 tasks passed" in summary
        assert "100.0% success rate" in summary

    def test_to_dict(self):
        report = EvalReport(name="test")
        report.add_task_result(TaskEvalResult(task_id="t1", success=True, attempts=3))
        report.finalize()
        d = report.to_dict()
        assert "run_id" in d
        assert "metrics" in d
        assert "task_results" in d
        assert d["task_results"][0]["task_id"] == "t1"

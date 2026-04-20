"""Auto-research loop orchestration.

Coordinates staged training/post-training, evaluation, performance monitoring,
and architecture mutation. The default mode is dry-run so it can start now
without pretending to have executed training backends that are not yet wired.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import yaml

from packages.core.config.models import load_model_config, load_training_config, load_eval_config, MythosModelConfig
from packages.learning.autoresearch.schemas import (
    ArchitectureProposal,
    PerformanceSnapshot,
    ResearchIteration,
    ResearchLoopConfig,
    ResearchRunReport,
    TrainingStage,
)
from packages.learning.autoresearch.executor import (
    TrainingExecutor,
    EvaluationExecutor,
    DryRunTrainingExecutor,
    DryRunEvaluationExecutor,
    ExecutionResult,
)
from packages.learning.autoresearch.monitor import PerformanceMonitor
from packages.learning.autoresearch.policy import ArchitectureSearchPolicy
from packages.telemetry.artifacts.manager import ArtifactManager
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class AutoResearchLoop:
    """Research controller for pre- and post-training experiment loops."""

    def __init__(
        self,
        config: ResearchLoopConfig,
        training_executor: Optional[TrainingExecutor] = None,
        evaluation_executor: Optional[EvaluationExecutor] = None,
        monitor: Optional[PerformanceMonitor] = None,
        policy: Optional[ArchitectureSearchPolicy] = None,
    ) -> None:
        self.config = config
        self.artifacts = ArtifactManager(config.artifact_dir)
        self.training_executor = training_executor or DryRunTrainingExecutor()
        self.evaluation_executor = evaluation_executor or DryRunEvaluationExecutor()
        self.monitor = monitor or PerformanceMonitor(selection_metric=config.selection_metric)
        self.policy = policy or ArchitectureSearchPolicy(
            selection_metric=config.selection_metric,
            max_candidates=config.max_candidates,
            parameter_budget_b=config.parameter_budget_b,
        )

        self.monitor.load_existing_snapshots(config.artifact_dir)

    def run(self) -> ResearchRunReport:
        base_model = load_model_config(self.config.base_model_config)
        eval_cfg = load_eval_config(self.config.eval_config)
        stage_configs = self._load_stage_configs()
        iterations: list[ResearchIteration] = []
        current_model_config = base_model
        current_model_config_path = self.config.base_model_config
        best_proposal = None

        for iteration in range(1, self.config.max_iterations + 1):
            logger.info("autoresearch_iteration_start", iteration=iteration, model=current_model_config.name)
            stage_results: list[PerformanceSnapshot] = []

            for stage in self.config.stage_sequence:
                training_cfg_path = stage_configs.get(stage, "")
                training_result = self.training_executor.run(
                    stage=stage,
                    model_config_path=current_model_config_path,
                    training_config_path=training_cfg_path,
                    output_dir=str(Path(self.config.artifact_dir) / f"iter_{iteration:03d}" / stage.value),
                )
                eval_result = self.evaluation_executor.run(
                    model_config_path=current_model_config_path,
                    eval_config_path=self.config.eval_config,
                    output_dir=str(Path(self.config.artifact_dir) / f"iter_{iteration:03d}" / stage.value / "eval"),
                )

                snapshot = self._make_snapshot(
                    iteration=iteration,
                    stage=stage.value,
                    model=current_model_config,
                    model_config_path=current_model_config_path,
                    training_cfg_path=training_cfg_path,
                    eval_cfg_path=self.config.eval_config,
                    training_result=training_result,
                    eval_result=eval_result,
                )
                stage_results.append(snapshot)
                self.monitor.observe(snapshot)
                self._save_snapshot(snapshot)

            proposal = self.policy.propose_next(
                current_model=current_model_config,
                history=stage_results,
                monitor=self.monitor,
                source_signal=self._source_signal(stage_results),
            )

            should_stop = self._should_stop(stage_results)
            iterations.append(
                ResearchIteration(
                    iteration=iteration,
                    stage_results=stage_results,
                    proposal=proposal,
                    stopped=should_stop,
                    stop_reason="plateau" if should_stop else "",
                )
            )

            if proposal:
                best_proposal = proposal
                proposed_cfg = self._proposal_to_model_config(current_model_config, proposal)
                current_model_config = proposed_cfg
                current_model_config_path = self._save_model_config(
                    proposed_cfg,
                    iteration=iteration,
                    artifact_name=f"model_iter_{iteration:03d}.yaml",
                )
                self._save_proposal(proposal)

            if should_stop:
                break

        best_snapshot = self.monitor.summary.best_snapshot
        summary = self._make_summary(iterations, best_snapshot, best_proposal)
        report = ResearchRunReport(
            run_name=self.config.run_name,
            config=self.config,
            iterations=iterations,
            best_snapshot=best_snapshot,
            best_proposal=best_proposal,
            summary=summary,
        )
        self._save_report(report)
        return report

    def _load_stage_configs(self) -> dict[TrainingStage, str]:
        mapping = {}
        # Default stage configs can be overridden later; for now, use the two known config paths.
        # The stage-specific files are optional so the loop can start with dry-run/backed executors.
        candidate_paths = {
            TrainingStage.pretrain: "configs/training/pretrain.yaml",
            TrainingStage.sft: "configs/training/sft_default.yaml",
            TrainingStage.preference: "configs/training/preference.yaml",
            TrainingStage.rl_posttrain: "configs/training/rl_posttrain.yaml",
        }
        for stage, path in candidate_paths.items():
            mapping[stage] = path
        return mapping

    def _make_snapshot(
        self,
        iteration: int,
        stage: str,
        model: MythosModelConfig,
        model_config_path: str,
        training_cfg_path: str,
        eval_cfg_path: str,
        training_result: ExecutionResult,
        eval_result: ExecutionResult,
    ) -> PerformanceSnapshot:
        metrics: dict[str, float] = {}
        if eval_result.executed and eval_result.stdout:
            try:
                parsed = json.loads(eval_result.stdout)
                if isinstance(parsed, dict):
                    metrics.update({k: float(v) for k, v in parsed.get("metrics", {}).items() if isinstance(v, (int, float))})
            except Exception:
                pass

        composite = self.monitor.composite_score(metrics) if metrics else 0.0
        snapshot = PerformanceSnapshot(
            iteration=iteration,
            stage=stage,
            model_name=model.name,
            model_config_path=model_config_path,
            training_config_path=training_cfg_path,
            eval_config_path=eval_cfg_path,
            checkpoint_path="",
            report_path="",
            metrics=metrics,
            composite_score=composite,
            notes=training_result.notes or eval_result.notes,
            executed=training_result.executed or eval_result.executed,
        )
        return snapshot

    def _should_stop(self, stage_results: list[PerformanceSnapshot]) -> bool:
        if not self.config.stop_on_no_gain:
            return False
        if len(stage_results) < 1:
            return False
        return self.monitor.has_plateaued(self.config.plateau_patience, self.config.min_improvement)

    def _source_signal(self, stage_results: list[PerformanceSnapshot]) -> str:
        if not stage_results:
            return "no_data"
        last = stage_results[-1]
        if last.metrics.get("no_progress_rate", 0.0) > 0.25:
            return "no_progress"
        if last.metrics.get("regression_count", 0.0) > 0:
            return "regression"
        if last.metrics.get("held_out_generalization", 0.0) < 0.35:
            return "generalization_gap"
        return "plateau"

    def _proposal_to_model_config(self, current: MythosModelConfig, proposal: ArchitectureProposal) -> MythosModelConfig:
        data = current.model_dump()
        for key, value in proposal.mutation_summary.items():
            cursor = data
            parts = key.split(".")
            for part in parts[:-1]:
                cursor = cursor[part]
            cursor[parts[-1]] = value
        data["name"] = proposal.proposed_model_path
        return MythosModelConfig(**data)

    def _save_snapshot(self, snapshot: PerformanceSnapshot) -> None:
        self.artifacts.save("autoresearch_snapshot", snapshot.model_dump(), artifact_id=snapshot.snapshot_id)

    def _save_proposal(self, proposal: ArchitectureProposal) -> None:
        self.artifacts.save("architecture_proposal", proposal.model_dump(), artifact_id=proposal.proposal_id)

    def _save_report(self, report: ResearchRunReport) -> None:
        self.artifacts.save("autoresearch_report", report.model_dump(), artifact_id=report.run_id)

    def _save_model_config(self, config: MythosModelConfig, iteration: int, artifact_name: str) -> str:
        out_dir = Path(self.config.artifact_dir) / f"iter_{iteration:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / artifact_name
        with open(path, "w") as fh:
            yaml.safe_dump(config.model_dump(), fh, sort_keys=False)
        return str(path)

    def _make_summary(
        self,
        iterations: list[ResearchIteration],
        best_snapshot: Optional[PerformanceSnapshot],
        best_proposal: Optional[ArchitectureProposal],
    ) -> str:
        total_iters = len(iterations)
        if best_snapshot is None:
            return f"Auto-research completed {total_iters} iteration(s) with no evaluable metrics yet."
        metric = self.config.selection_metric
        score = best_snapshot.metrics.get(metric, best_snapshot.composite_score)
        proposal_text = best_proposal.proposal_id if best_proposal else "none"
        return (
            f"Auto-research completed {total_iters} iteration(s). "
            f"Best {metric}={score:.4f} at iteration {best_snapshot.iteration} stage={best_snapshot.stage}. "
            f"Best proposal={proposal_text}."
        )

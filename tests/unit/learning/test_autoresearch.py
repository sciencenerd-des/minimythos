"""Unit tests for the auto-research control plane."""

import tempfile
from pathlib import Path

from packages.core.config.models import MythosModelConfig, MythosConfig
from packages.learning.autoresearch.schemas import (
    PerformanceSnapshot,
    ResearchLoopConfig,
    TrainingStage,
)
from packages.learning.autoresearch.monitor import PerformanceMonitor
from packages.learning.autoresearch.policy import ArchitectureSearchPolicy
from packages.learning.autoresearch.loop import AutoResearchLoop
from packages.learning.autoresearch.executor import DryRunTrainingExecutor, DryRunEvaluationExecutor
from packages.learning.checkpointing.registry import CheckpointRegistry
from packages.learning.checkpointing.gates import CheckpointPromotionGate


class TestPerformanceMonitor:
    def test_plateau_detection(self):
        monitor = PerformanceMonitor(selection_metric="task_success_rate")
        monitor.observe(PerformanceSnapshot(iteration=1, stage="sft", metrics={"task_success_rate": 0.2}, executed=True))
        monitor.observe(PerformanceSnapshot(iteration=2, stage="rl_posttrain", metrics={"task_success_rate": 0.21}, executed=True))
        monitor.observe(PerformanceSnapshot(iteration=3, stage="rl_posttrain", metrics={"task_success_rate": 0.21}, executed=True))
        assert monitor.has_plateaued(patience=2, min_improvement=0.005) is True

    def test_trend(self):
        monitor = PerformanceMonitor(selection_metric="task_success_rate")
        monitor.observe(PerformanceSnapshot(iteration=1, stage="sft", metrics={"task_success_rate": 0.1}, executed=True))
        monitor.observe(PerformanceSnapshot(iteration=2, stage="sft", metrics={"task_success_rate": 0.3}, executed=True))
        trend = monitor.trend("task_success_rate")
        assert trend["best"] == 0.3
        assert trend["current"] == 0.3


class TestArchitectureSearchPolicy:
    def test_proposes_depth_when_no_progress_high(self):
        policy = ArchitectureSearchPolicy()
        model = MythosModelConfig(mythos=MythosConfig(max_loop_iters=8))
        snap = PerformanceSnapshot(iteration=1, stage="rl_posttrain", metrics={"no_progress_rate": 0.5, "task_success_rate": 0.2}, executed=True)
        proposal = policy.propose_next(model.mythos, [snap], PerformanceMonitor(), source_signal="no_progress")
        assert proposal is not None
        assert "mythos.max_loop_iters" in proposal.mutation_summary
        assert proposal.mutation_summary["mythos.max_loop_iters"] >= 12

    def test_proposes_world_state_on_generalization_gap(self):
        policy = ArchitectureSearchPolicy()
        model = MythosModelConfig(mythos=MythosConfig())
        snap = PerformanceSnapshot(iteration=1, stage="sft", metrics={"task_success_rate": 0.1, "held_out_generalization": 0.2}, executed=True)
        proposal = policy.propose_next(model.mythos, [snap], PerformanceMonitor(), source_signal="generalization_gap")
        assert proposal is not None
        assert proposal.mutation_summary.get("heads.world_state.enabled") is True

    def test_mcts_mode_returns_mutation_bundle(self):
        policy = ArchitectureSearchPolicy(search_mode="mcts", mcts_iterations=8)
        model = MythosModelConfig(mythos=MythosConfig(max_loop_iters=8))
        snap = PerformanceSnapshot(iteration=1, stage="rl_posttrain", metrics={"no_progress_rate": 0.6, "task_success_rate": 0.1, "held_out_generalization": 0.2}, executed=True)
        proposal = policy.propose_next(model, [snap], PerformanceMonitor(), source_signal="no_progress")
        assert proposal is not None
        assert proposal.mutation_summary
        assert proposal.rationale


class TestAutoResearchLoop:
    def test_dry_run_loop_creates_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = ResearchLoopConfig(
                run_name="test_autoresearch",
                max_iterations=2,
                dry_run=True,
                artifact_dir=str(Path(tmpdir) / "artifacts"),
                base_model_config="configs/model/mythos_tiny.yaml",
                eval_config="configs/eval/default.yaml",
                stage_sequence=[TrainingStage.sft, TrainingStage.rl_posttrain],
            )
            loop = AutoResearchLoop(
                cfg,
                training_executor=DryRunTrainingExecutor(),
                evaluation_executor=DryRunEvaluationExecutor(),
            )
            report = loop.run()
            assert report.run_name == "test_autoresearch"
            assert len(report.iterations) >= 1
            assert report.summary

    def test_checkpoint_promotion_gate_uses_live_eval_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(str(Path(tmpdir) / "checkpoints"))
            checkpoint_id = registry.register("/tmp/fake_checkpoint.pt")
            gate = CheckpointPromotionGate(registry, selection_metric="task_success_rate")
            decision = gate.evaluate_report(checkpoint_id, {"metrics": {"task_success_rate": 0.9, "no_progress_rate": 0.0}})
            assert decision.checkpoint_id == checkpoint_id
            assert decision.promoted is True
            assert decision.metrics["task_success_rate"] == 0.9

"""Schemas for the auto-research control plane."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class TrainingStage(str, Enum):
    """Training / post-training stages that the loop can schedule."""

    pretrain = "pretrain"
    sft = "sft"
    preference = "preference"
    rl_posttrain = "rl_posttrain"


class ResearchLoopConfig(BaseModel):
    """Configuration for the auto-research loop."""

    run_name: str = "autoresearch"
    max_iterations: int = 5
    dry_run: bool = True
    artifact_dir: str = "data/artifacts/autoresearch"
    base_model_config: str = "configs/model/mythos_3b_research.yaml"
    eval_config: str = "configs/eval/interactive_generalization.yaml"
    stage_sequence: list[TrainingStage] = Field(
        default_factory=lambda: [
            TrainingStage.pretrain,
            TrainingStage.sft,
            TrainingStage.rl_posttrain,
        ]
    )
    selection_metric: str = "task_success_rate"
    min_improvement: float = 0.005
    plateau_patience: int = 2
    max_candidates: int = 8
    stop_on_no_gain: bool = True
    parameter_budget_b: float = 4.0


class PerformanceSnapshot(BaseModel):
    """Observed performance from one experiment iteration."""

    snapshot_id: str = Field(default_factory=lambda: f"snap_{uuid4().hex[:12]}")
    iteration: int = 0
    stage: str = ""
    model_name: str = ""
    model_config_path: str = ""
    training_config_path: str = ""
    eval_config_path: str = ""
    checkpoint_path: str = ""
    report_path: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    composite_score: float = 0.0
    notes: str = ""
    executed: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ArchitectureProposal(BaseModel):
    """Candidate architecture mutation generated from monitoring feedback."""

    proposal_id: str = Field(default_factory=lambda: f"arch_{uuid4().hex[:12]}")
    parent_model_path: str = ""
    proposed_model_path: str = ""
    rationale: str = ""
    mutation_summary: dict[str, Any] = Field(default_factory=dict)
    expected_gain: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    source_signal: str = "plateau"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ResearchIteration(BaseModel):
    """One full iteration of the auto-research loop."""

    iteration: int = 0
    stage_results: list[PerformanceSnapshot] = Field(default_factory=list)
    proposal: Optional[ArchitectureProposal] = None
    stopped: bool = False
    stop_reason: str = ""


class ResearchRunReport(BaseModel):
    """Full report from an auto-research run."""

    run_id: str = Field(default_factory=lambda: f"run_{uuid4().hex[:12]}")
    run_name: str = "autoresearch"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    config: ResearchLoopConfig = Field(default_factory=ResearchLoopConfig)
    iterations: list[ResearchIteration] = Field(default_factory=list)
    best_snapshot: Optional[PerformanceSnapshot] = None
    best_proposal: Optional[ArchitectureProposal] = None
    summary: str = ""

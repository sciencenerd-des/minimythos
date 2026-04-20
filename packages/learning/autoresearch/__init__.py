"""Auto-research control plane for Mythos-Agent.

Coordinates pretraining, post-training, evaluation, monitoring,
and architecture mutation in an evidence-driven loop.
"""

from packages.learning.autoresearch.schemas import (
    TrainingStage,
    ResearchIteration,
    ResearchLoopConfig,
    PerformanceSnapshot,
    ArchitectureProposal,
    ResearchRunReport,
)
from packages.learning.autoresearch.loop import AutoResearchLoop
from packages.learning.autoresearch.policy import ArchitectureSearchPolicy
from packages.learning.autoresearch.monitor import PerformanceMonitor
from packages.learning.autoresearch.executor import (
    TrainingExecutor,
    EvaluationExecutor,
    DryRunTrainingExecutor,
    DryRunEvaluationExecutor,
)

__all__ = [
    "TrainingStage",
    "ResearchIteration",
    "ResearchLoopConfig",
    "PerformanceSnapshot",
    "ArchitectureProposal",
    "ResearchRunReport",
    "AutoResearchLoop",
    "ArchitectureSearchPolicy",
    "PerformanceMonitor",
    "TrainingExecutor",
    "EvaluationExecutor",
    "DryRunTrainingExecutor",
    "DryRunEvaluationExecutor",
]

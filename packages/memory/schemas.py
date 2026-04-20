"""Data schemas for the memory system.

Pydantic models for reflections, trajectories, skills, and failure library entries.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class Reflection(BaseModel):
    """Structured reflection record created on every important failure.

    This is the core failure signal that drives future behavior improvement.
    Every meaningful failure must produce one of these.
    """

    reflection_id: str = Field(default_factory=lambda: f"ref_{uuid4().hex[:12]}")
    task_id: str = ""
    attempt_id: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    context_hash: str = ""
    failure_type: str = "unknown"
    expected: str = ""
    observed: str = ""
    root_cause_hypothesis: str = ""
    invalidated_hypotheses: list[str] = Field(default_factory=list)
    supported_hypotheses: list[str] = Field(default_factory=list)
    repair_candidates: list[str] = Field(default_factory=list)
    future_guardrail: str = ""
    confidence: float = 0.0
    evidence: list[str] = Field(default_factory=list)

    def is_high_confidence(self) -> bool:
        """Return True if this reflection has high confidence (>= 0.7)."""
        return self.confidence >= 0.7


class TrajectoryStep(BaseModel):
    """A single step in an agent trajectory."""

    step: int = 0
    type: str = "unknown"  # inspect, plan, patch, test, diagnose, reflect
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0


class Trajectory(BaseModel):
    """Full trajectory of an agent interaction (episodic memory)."""

    trajectory_id: str = Field(default_factory=lambda: f"traj_{uuid4().hex[:12]}")
    task_id: str = ""
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    steps: list[TrajectoryStep] = Field(default_factory=list)
    outcome: str = "unknown"  # success, failure, partial
    final_status: str = ""
    total_duration_ms: float = 0.0
    reflections: list[str] = Field(default_factory=list)  # reflection IDs
    tags: list[str] = Field(default_factory=list)


class Skill(BaseModel):
    """A verified reusable strategy in the skill registry."""

    skill_id: str = Field(default_factory=lambda: f"skill_{uuid4().hex[:12]}")
    name: str = ""
    description: str = ""
    applicability: dict[str, Any] = Field(default_factory=dict)
    steps: list[str] = Field(default_factory=list)
    verification_count: int = 0
    success_rate: float = 0.0
    last_used: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def is_verified(self, min_count: int = 3) -> bool:
        """Return True if this skill has been verified enough times."""
        return self.verification_count >= min_count


class FailureLibraryEntry(BaseModel):
    """Entry in the failure library: a classified failure pattern."""

    entry_id: str = Field(default_factory=lambda: f"fail_{uuid4().hex[:12]}")
    failure_type: str = ""
    pattern: str = ""  # Regex or description of the failure pattern
    description: str = ""
    root_cause: str = ""
    resolution: str = ""
    occurrence_count: int = 0
    last_seen: str = ""
    related_skills: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class MemoryQuery(BaseModel):
    """Query for memory retrieval."""

    failure_type: Optional[str] = None
    context_hash: Optional[str] = None
    task_id: Optional[str] = None
    text_query: Optional[str] = None
    max_results: int = 10
    min_confidence: float = 0.0
    tags: list[str] = Field(default_factory=list)

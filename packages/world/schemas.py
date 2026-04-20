"""World model schemas and interfaces."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Observation(BaseModel):
    """Structured environment observation."""

    state: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = ""


class Action(BaseModel):
    """An action taken by the agent."""

    type: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = ""


class WorldPrediction(BaseModel):
    """Prediction from the world model."""

    predicted_state: dict[str, Any] = Field(default_factory=dict)
    uncertainty: float = 0.5
    novelty: float = 0.0
    reward_estimate: Optional[float] = None


class MismatchResult(BaseModel):
    """Result of comparing predicted vs actual outcomes."""

    is_mismatch: bool = False
    divergence: float = 0.0
    details: str = ""

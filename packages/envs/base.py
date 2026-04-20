"""Base environment interfaces for Mythos-Agent.

All environment adapters implement this contract so the planner, learner,
and evaluator can interact with heterogeneous RL environments uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class EnvStep:
    """Result of a single environment step."""

    observation: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class EnvironmentAdapter(ABC):
    """Abstract adapter over an interactive environment."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> tuple[Any, dict[str, Any]]:
        ...

    @abstractmethod
    def step(self, action: Any) -> EnvStep:
        ...

    @abstractmethod
    def action_space(self) -> Any:
        ...

    @abstractmethod
    def observation_space(self) -> Any:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    def sample_action(self) -> Any:
        """Sample a random action if the environment supports it."""
        space = self.action_space()
        if hasattr(space, "sample"):
            return space.sample()
        raise NotImplementedError(f"{self.name} action space does not support sample()")

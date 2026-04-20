"""Generic environment evaluation runner.

Runs policy/agent rollouts against any registered environment adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from packages.envs.registry import build_default_registry
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EpisodeResult:
    env_name: str
    success: bool
    total_reward: float
    steps: int
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class EnvironmentRunner:
    """Run episodes over registered RL environments."""

    def __init__(self) -> None:
        self.registry = build_default_registry()

    def run_episode(
        self,
        env_name: str,
        policy_fn: Callable[[Any, Any], Any],
        max_steps: int = 200,
        seed: Optional[int] = None,
        **env_kwargs: Any,
    ) -> EpisodeResult:
        env = self.registry.create(env_name, **env_kwargs)
        obs, info = env.reset(seed=seed)
        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        try:
            for _ in range(max_steps):
                action = policy_fn(obs, env.action_space())
                step = env.step(action)
                obs = step.observation
                total_reward += step.reward
                steps += 1
                terminated = step.terminated
                truncated = step.truncated
                info = step.info
                if terminated or truncated:
                    break
        finally:
            env.close()

        success = bool(info.get("success", terminated and total_reward > 0))
        result = EpisodeResult(
            env_name=env_name,
            success=success,
            total_reward=total_reward,
            steps=steps,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        logger.info(
            "env_episode_complete",
            env_name=env_name,
            success=success,
            total_reward=total_reward,
            steps=steps,
        )
        return result

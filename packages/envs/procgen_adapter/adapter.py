"""Procgen adapter.

Supports procedural generalization benchmarks with train/test-level separation.
"""

from __future__ import annotations

from typing import Any, Optional

from packages.envs.base import EnvironmentAdapter, EnvStep


class ProcgenAdapter(EnvironmentAdapter):
    def __init__(self, env_name: str = "coinrun", start_level: int = 0, num_levels: int = 200, **kwargs: Any) -> None:
        import gymnasium as gym
        import procgen  # noqa: F401

        self._env = gym.make(
            f"procgen:procgen-{env_name}-v0",
            start_level=start_level,
            num_levels=num_levels,
            **kwargs,
        )
        self._env_name = env_name

    @property
    def name(self) -> str:
        return f"procgen:{self._env_name}"

    def reset(self, seed: Optional[int] = None):
        return self._env.reset(seed=seed)

    def step(self, action: Any) -> EnvStep:
        obs, reward, terminated, truncated, info = self._env.step(action)
        return EnvStep(obs, float(reward), bool(terminated), bool(truncated), info)

    def action_space(self):
        return self._env.action_space

    def observation_space(self):
        return self._env.observation_space

    def close(self) -> None:
        self._env.close()

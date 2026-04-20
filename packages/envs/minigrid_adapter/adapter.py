"""MiniGrid adapter.

Targets procedural reasoning, navigation, sparse reward, and partial observability.
"""

from __future__ import annotations

from typing import Any, Optional

from packages.envs.base import EnvironmentAdapter, EnvStep


class MiniGridAdapter(EnvironmentAdapter):
    def __init__(self, env_id: str = "MiniGrid-Empty-8x8-v0", **make_kwargs: Any) -> None:
        import gymnasium as gym  # MiniGrid registers into gymnasium
        import minigrid  # noqa: F401  # ensures env registration

        self._env = gym.make(env_id, **make_kwargs)
        self._env_id = env_id

    @property
    def name(self) -> str:
        return f"minigrid:{self._env_id}"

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

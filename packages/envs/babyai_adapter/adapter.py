"""BabyAI adapter.

BabyAI tasks are instruction-following environments built on top of MiniGrid.
"""

from __future__ import annotations

from typing import Any, Optional

from packages.envs.base import EnvironmentAdapter, EnvStep


class BabyAIAdapter(EnvironmentAdapter):
    def __init__(self, env_id: str = "BabyAI-GoToRedBallGrey-v0", **make_kwargs: Any) -> None:
        import gymnasium as gym
        import minigrid  # noqa: F401  # recent BabyAI tasks are shipped through minigrid

        self._env = gym.make(env_id, **make_kwargs)
        self._env_id = env_id

    @property
    def name(self) -> str:
        return f"babyai:{self._env_id}"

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

"""Gymnasium adapter.

Wraps any Gymnasium-compatible environment under the common EnvironmentAdapter API.
"""

from __future__ import annotations

from typing import Any, Optional

from packages.envs.base import EnvironmentAdapter, EnvStep


class GymnasiumAdapter(EnvironmentAdapter):
    def __init__(self, env_id: str = "CartPole-v1", **make_kwargs: Any) -> None:
        import gymnasium as gym

        self._gym = gym
        self._env = gym.make(env_id, **make_kwargs)
        self._env_id = env_id

    @property
    def name(self) -> str:
        return f"gymnasium:{self._env_id}"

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

"""Crafter adapter.

Crafter is useful for long-horizon skill acquisition and world-model evaluation.
"""

from __future__ import annotations

from typing import Any, Optional

from packages.envs.base import EnvironmentAdapter, EnvStep


class CrafterAdapter(EnvironmentAdapter):
    def __init__(self, reward: bool = True, **kwargs: Any) -> None:
        import crafter

        self._env = crafter.Env(reward=reward, **kwargs)

    @property
    def name(self) -> str:
        return "crafter"

    def reset(self, seed: Optional[int] = None):
        if seed is not None and hasattr(self._env, "seed"):
            self._env.seed(seed)
        obs = self._env.reset()
        return obs, {}

    def step(self, action: Any) -> EnvStep:
        obs, reward, done, info = self._env.step(action)
        return EnvStep(obs, float(reward), bool(done), False, dict(info))

    def action_space(self):
        return self._env.action_space

    def observation_space(self):
        return getattr(self._env, "observation_space", None)

    def close(self) -> None:
        if hasattr(self._env, "close"):
            self._env.close()

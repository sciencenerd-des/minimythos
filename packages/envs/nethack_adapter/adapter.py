"""NetHack Learning Environment adapter.

Optional hard benchmark for long-horizon exploration and survival.
Not enabled by default in local-first runs due to complexity.
"""

from __future__ import annotations

from typing import Any, Optional

from packages.envs.base import EnvironmentAdapter, EnvStep


class NetHackAdapter(EnvironmentAdapter):
    def __init__(self, env_id: str = "NetHackScore-v0", **make_kwargs: Any) -> None:
        import gymnasium as gym
        import nle  # noqa: F401

        self._env = gym.make(env_id, **make_kwargs)
        self._env_id = env_id

    @property
    def name(self) -> str:
        return f"nethack:{self._env_id}"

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

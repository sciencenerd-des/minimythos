"""TextWorld adapter.

TextWorld is useful for text-based sequential reasoning, planning, and memory.
"""

from __future__ import annotations

from typing import Any, Optional

from packages.envs.base import EnvironmentAdapter, EnvStep


class TextWorldAdapter(EnvironmentAdapter):
    def __init__(self, game_file: str, **kwargs: Any) -> None:
        import textworld.gym
        import gymnasium as gym

        env_id = textworld.gym.register_game(game_file, request_infos=None, max_episode_steps=kwargs.pop("max_episode_steps", 100))
        self._env = gym.make(env_id)
        self._game_file = game_file

    @property
    def name(self) -> str:
        return f"textworld:{self._game_file}"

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

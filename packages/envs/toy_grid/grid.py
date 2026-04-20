"""Toy grid world environment for testing and development.

A simple 2D grid with obstacles, goals, and discrete actions.
Used for testing world model, planner, and evaluation systems.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class GridState:
    """State of the grid world."""

    agent_pos: tuple[int, int] = (0, 0)
    goal_pos: tuple[int, int] = (9, 9)
    obstacles: set[tuple[int, int]] = field(default_factory=set)
    width: int = 10
    height: int = 10
    steps_taken: int = 0
    max_steps: int = 200
    done: bool = False
    total_reward: float = 0.0


class ToyGridEnv:
    """Simple 2D grid world environment.

    The agent navigates from a start position to a goal while avoiding
    obstacles. Actions are: up, down, left, right.

    Rewards:
    - Goal reached: +1.0
    - Step penalty: -0.01
    - Wall collision: -0.1
    - Timeout: 0.0

    Usage:
        env = ToyGridEnv(width=10, height=10, num_obstacles=5, seed=42)
        state = env.reset()
        while not state.done:
            action = env.action_space()[0]
            state = env.step(action)
        print(state.total_reward)
    """

    ACTIONS = ["up", "down", "left", "right"]
    DELTAS = {
        "up": (-1, 0),
        "down": (1, 0),
        "left": (0, -1),
        "right": (0, 1),
    }

    def __init__(
        self,
        width: int = 10,
        height: int = 10,
        num_obstacles: int = 5,
        num_goals: int = 1,
        seed: int = 42,
        max_steps: int = 200,
        reward_goal: float = 1.0,
        reward_step: float = -0.01,
        reward_wall: float = -0.1,
        reward_timeout: float = 0.0,
    ) -> None:
        self.width = width
        self.height = height
        self.num_obstacles = num_obstacles
        self.num_goals = num_goals
        self.max_steps = max_steps
        self.reward_goal = reward_goal
        self.reward_step = reward_step
        self.reward_wall = reward_wall
        self.reward_timeout = reward_timeout
        self._rng = random.Random(seed)
        self._state: Optional[GridState] = None

    def reset(self) -> GridState:
        """Reset the environment and return initial state.

        Returns:
            Initial GridState.
        """
        # Place agent at random position
        agent_pos = (self._rng.randint(0, self.height - 1), self._rng.randint(0, self.width - 1))

        # Place obstacles (not on agent)
        obstacles: set[tuple[int, int]] = set()
        for _ in range(self.num_obstacles):
            while True:
                pos = (self._rng.randint(0, self.height - 1), self._rng.randint(0, self.width - 1))
                if pos != agent_pos and pos not in obstacles:
                    obstacles.add(pos)
                    break

        # Place goal (not on agent or obstacles)
        goal_pos = agent_pos
        while goal_pos == agent_pos or goal_pos in obstacles:
            goal_pos = (self._rng.randint(0, self.height - 1), self._rng.randint(0, self.width - 1))

        self._state = GridState(
            agent_pos=agent_pos,
            goal_pos=goal_pos,
            obstacles=obstacles,
            width=self.width,
            height=self.height,
            max_steps=self.max_steps,
        )

        return self._state

    def step(self, action: str) -> GridState:
        """Take an action and return the new state.

        Args:
            action: One of 'up', 'down', 'left', 'right'.

        Returns:
            Updated GridState after taking the action.

        Raises:
            ValueError: If action is invalid.
        """
        if self._state is None:
            raise RuntimeError("Must call reset() before step()")

        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}. Must be one of {self.ACTIONS}")

        if self._state.done:
            return self._state

        delta = self.DELTAS[action]
        new_row = self._state.agent_pos[0] + delta[0]
        new_col = self._state.agent_pos[1] + delta[1]

        reward = self.reward_step

        # Check boundaries
        if new_row < 0 or new_row >= self.height or new_col < 0 or new_col >= self.width:
            reward = self.reward_wall
        elif (new_row, new_col) in self._state.obstacles:
            reward = self.reward_wall
        else:
            self._state.agent_pos = (new_row, new_col)

        self._state.steps_taken += 1
        self._state.total_reward += reward

        # Check goal
        if self._state.agent_pos == self._state.goal_pos:
            self._state.total_reward += self.reward_goal
            self._state.done = True
            logger.info(
                "grid_goal_reached",
                steps=self._state.steps_taken,
                reward=self._state.total_reward,
            )

        # Check timeout
        elif self._state.steps_taken >= self._state.max_steps:
            self._state.total_reward += self.reward_timeout
            self._state.done = True
            logger.info(
                "grid_timeout",
                steps=self._state.steps_taken,
                reward=self._state.total_reward,
            )

        return self._state

    def action_space(self) -> list[str]:
        """Return the list of valid actions."""
        return list(self.ACTIONS)

    def get_observation(self) -> dict:
        """Get the current observation as a dictionary."""
        if self._state is None:
            return {}

        return {
            "agent_pos": self._state.agent_pos,
            "goal_pos": self._state.goal_pos,
            "steps_taken": self._state.steps_taken,
            "max_steps": self._state.max_steps,
            "done": self._state.done,
            "total_reward": self._state.total_reward,
        }

    def render(self) -> str:
        """Render the grid as a string for debugging."""
        if self._state is None:
            return "Environment not initialized"

        lines: list[str] = []
        for r in range(self.height):
            row = ""
            for c in range(self.width):
                if (r, c) == self._state.agent_pos:
                    row += "A"
                elif (r, c) == self._state.goal_pos:
                    row += "G"
                elif (r, c) in self._state.obstacles:
                    row += "#"
                else:
                    row += "."
            lines.append(row)

        return "\n".join(lines)

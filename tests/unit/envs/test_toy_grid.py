"""Unit tests for toy grid environment."""

import pytest

from packages.envs.toy_grid.grid import ToyGridEnv


class TestToyGridEnv:
    """Tests for the toy grid world environment."""

    def test_reset_creates_valid_state(self):
        env = ToyGridEnv(width=10, height=10, seed=42)
        state = env.reset()

        assert state.agent_pos != state.goal_pos
        assert state.agent_pos not in state.obstacles
        assert state.goal_pos not in state.obstacles
        assert state.steps_taken == 0
        assert state.done is False

    def test_step_moves_agent(self):
        env = ToyGridEnv(width=10, height=10, seed=42)
        state = env.reset()
        start_pos = state.agent_pos

        state = env.step("right")
        # Agent should have moved right (if not blocked)
        if start_pos[1] < 9 and (start_pos[0], start_pos[1] + 1) not in state.obstacles:
            assert state.agent_pos == (start_pos[0], start_pos[1] + 1)

    def test_wall_collision(self):
        env = ToyGridEnv(width=5, height=5, seed=42, num_obstacles=0)
        state = env.reset()

        # Move agent to top-left corner if not there
        for _ in range(10):
            env.step("up")
            env.step("left")

        initial_reward = state.total_reward
        state = env.step("up")  # Hit top wall
        # Should get wall penalty
        assert state.total_reward < initial_reward

    def test_goal_reached(self):
        env = ToyGridEnv(width=5, height=5, seed=42, num_obstacles=0, reward_goal=1.0)
        state = env.reset()

        # Manually set agent at goal
        state.agent_pos = state.goal_pos
        state = env.step("right")  # This won't matter, we check after manual set

        # Actually, step won't auto-check unless we move onto goal
        # Let's set agent adjacent and move onto goal
        state = env.reset()
        goal = state.goal_pos
        # Move near the goal
        state.agent_pos = (goal[0], max(0, goal[1] - 1))
        state = env.step("right")

        if state.agent_pos == goal:
            assert state.done is True

    def test_max_steps_timeout(self):
        env = ToyGridEnv(width=10, height=10, seed=42, max_steps=5, num_obstacles=20)
        state = env.reset()

        for _ in range(5):
            if state.done:
                break
            state = env.step("up")

        assert state.done is True

    def test_action_space(self):
        env = ToyGridEnv()
        actions = env.action_space()
        assert "up" in actions
        assert "down" in actions
        assert "left" in actions
        assert "right" in actions

    def test_invalid_action_raises(self):
        env = ToyGridEnv()
        env.reset()
        with pytest.raises(ValueError):
            env.step("diagonal")

    def test_step_before_reset_raises(self):
        env = ToyGridEnv()
        with pytest.raises(RuntimeError):
            env.step("up")

    def test_observation(self):
        env = ToyGridEnv(width=10, height=10, seed=42)
        env.reset()
        obs = env.get_observation()
        assert "agent_pos" in obs
        assert "goal_pos" in obs
        assert "steps_taken" in obs
        assert "done" in obs

    def test_render(self):
        env = ToyGridEnv(width=5, height=5, seed=42, num_obstacles=0)
        env.reset()
        rendered = env.render()
        assert "A" in rendered  # Agent
        assert "G" in rendered  # Goal

    def test_deterministic_with_seed(self):
        env1 = ToyGridEnv(seed=42)
        state1 = env1.reset()

        env2 = ToyGridEnv(seed=42)
        state2 = env2.reset()

        assert state1.agent_pos == state2.agent_pos
        assert state1.goal_pos == state2.goal_pos
        assert state1.obstacles == state2.obstacles

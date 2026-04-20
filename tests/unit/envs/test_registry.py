"""Unit tests for environment registry and adapter discovery."""

from packages.envs.registry import build_default_registry


class TestEnvironmentRegistry:
    def test_default_registry_contains_expected_envs(self):
        registry = build_default_registry()
        names = {spec.name for spec in registry.list_all()}
        assert "toy_grid" in names
        assert "gymnasium" in names
        assert "minigrid" in names
        assert "babyai" in names
        assert "crafter" in names
        assert "procgen" in names
        assert "textworld" in names
        assert "nethack" in names

    def test_toy_grid_is_available(self):
        registry = build_default_registry()
        spec = registry.get("toy_grid")
        assert spec.available is True

    def test_create_toy_grid(self):
        registry = build_default_registry()
        env = registry.create("toy_grid", width=5, height=5, seed=42)
        state = env.reset()
        assert state.width == 5
        assert state.height == 5
        env.close = getattr(env, "close", lambda: None)
        env.close()

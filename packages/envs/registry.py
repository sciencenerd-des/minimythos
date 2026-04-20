"""Environment registry and optional dependency detection.

Registers open-source RL environment families suitable for Mythos-Agent.
Adapters degrade gracefully when optional dependencies are unavailable.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Optional

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EnvironmentSpec:
    name: str
    family: str
    import_name: Optional[str]
    factory: Callable[..., object]
    local_first_score: int
    notes: str = ""

    @property
    def available(self) -> bool:
        if self.import_name is None:
            return True
        return importlib.util.find_spec(self.import_name) is not None


class EnvironmentRegistry:
    """Registry of environment adapters usable by training/eval pipelines."""

    def __init__(self) -> None:
        self._specs: dict[str, EnvironmentSpec] = {}

    def register(self, spec: EnvironmentSpec) -> None:
        self._specs[spec.name] = spec
        logger.debug("env_registered", name=spec.name, family=spec.family)

    def get(self, name: str) -> EnvironmentSpec:
        if name not in self._specs:
            raise KeyError(f"Unknown environment spec: {name}")
        return self._specs[name]

    def list_all(self) -> list[EnvironmentSpec]:
        return list(self._specs.values())

    def list_available(self) -> list[EnvironmentSpec]:
        return [spec for spec in self._specs.values() if spec.available]

    def create(self, name: str, **kwargs):
        spec = self.get(name)
        if not spec.available:
            raise ImportError(
                f"Environment '{name}' requires optional dependency '{spec.import_name}'"
            )
        return spec.factory(**kwargs)


def build_default_registry() -> EnvironmentRegistry:
    """Register the default set of suitable open-source environments.

    Included families:
    - toy_grid: deterministic internal smoke-test environment
    - gymnasium: classic-control + general RL API baseline
    - minigrid: procedural grid reasoning and exploration
    - babyai: instruction following over MiniGrid tasks
    - crafter: open-world skill acquisition and long-horizon planning
    - procgen: procedural generalization benchmarks
    - textworld: text-based interactive reasoning and planning
    - nethack: optional hard exploration/planning benchmark
    """
    registry = EnvironmentRegistry()

    from packages.envs.toy_grid.grid import ToyGridEnv
    from packages.envs.gymnasium_adapter.adapter import GymnasiumAdapter
    from packages.envs.minigrid_adapter.adapter import MiniGridAdapter
    from packages.envs.babyai_adapter.adapter import BabyAIAdapter
    from packages.envs.crafter_adapter.adapter import CrafterAdapter
    from packages.envs.procgen_adapter.adapter import ProcgenAdapter
    from packages.envs.textworld_adapter.adapter import TextWorldAdapter
    from packages.envs.nethack_adapter.adapter import NetHackAdapter

    registry.register(EnvironmentSpec(
        name="toy_grid",
        family="internal",
        import_name=None,
        factory=ToyGridEnv,
        local_first_score=10,
        notes="Internal deterministic smoke-test environment.",
    ))
    registry.register(EnvironmentSpec(
        name="gymnasium",
        family="gymnasium",
        import_name="gymnasium",
        factory=GymnasiumAdapter,
        local_first_score=10,
        notes="Classic control, Atari, Mujoco-compatible API depending on installs.",
    ))
    registry.register(EnvironmentSpec(
        name="minigrid",
        family="grid_reasoning",
        import_name="minigrid",
        factory=MiniGridAdapter,
        local_first_score=9,
        notes="Procedural exploration, memory, navigation, sparse reward.",
    ))
    registry.register(EnvironmentSpec(
        name="babyai",
        family="instruction_following",
        import_name="minigrid",
        factory=BabyAIAdapter,
        local_first_score=8,
        notes="Instruction-following tasks built on MiniGrid.",
    ))
    registry.register(EnvironmentSpec(
        name="crafter",
        family="open_world",
        import_name="crafter",
        factory=CrafterAdapter,
        local_first_score=8,
        notes="Long-horizon skill acquisition and world-model utility.",
    ))
    registry.register(EnvironmentSpec(
        name="procgen",
        family="procedural_generalization",
        import_name="procgen",
        factory=ProcgenAdapter,
        local_first_score=7,
        notes="Procedural train/test split; strong OOD generalization signal.",
    ))
    registry.register(EnvironmentSpec(
        name="textworld",
        family="text_interaction",
        import_name="textworld",
        factory=TextWorldAdapter,
        local_first_score=7,
        notes="Text-based planning, tool-use-like sequential reasoning.",
    ))
    registry.register(EnvironmentSpec(
        name="nethack",
        family="hard_exploration",
        import_name="nle",
        factory=NetHackAdapter,
        local_first_score=5,
        notes="Optional; much harder and heavier, not default for local iteration.",
    ))
    return registry

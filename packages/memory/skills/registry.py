"""Skill registry: storage and retrieval of verified reusable strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from packages.memory.schemas import Skill, MemoryQuery
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class SkillRegistry:
    """Registry of verified reusable strategies.

    Skills are stored as individual JSON files keyed by skill_id.
    Each skill has an applicability spec, verification count, and success rate.

    Usage:
        registry = SkillRegistry("data/memory/skills")
        sid = registry.register(skill)
        skills = registry.find_applicable(failure_type="failing_test", language="python")
    """

    def __init__(self, store_dir: str = "data/memory/skills") -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def register(self, skill: Skill) -> str:
        """Register a new skill or update an existing one.

        Args:
            skill: Skill to register.

        Returns:
            The skill ID.
        """
        filepath = self.store_dir / f"{skill.skill_id}.json"
        with open(filepath, "w") as f:
            json.dump(skill.model_dump(), f, indent=2, default=str)

        logger.info(
            "skill_registered",
            skill_id=skill.skill_id,
            name=skill.name,
            verification_count=skill.verification_count,
        )
        return skill.skill_id

    def get(self, skill_id: str) -> Optional[Skill]:
        """Retrieve a skill by ID.

        Args:
            skill_id: The skill identifier.

        Returns:
            Skill if found, None otherwise.
        """
        filepath = self.store_dir / f"{skill_id}.json"
        if not filepath.is_file():
            return None
        try:
            with open(filepath) as f:
                return Skill.model_validate(json.load(f))
        except Exception:
            return None

    def find_applicable(
        self,
        failure_type: Optional[str] = None,
        language: Optional[str] = None,
        pattern: Optional[str] = None,
        min_verification: int = 3,
        max_results: int = 10,
    ) -> list[Skill]:
        """Find skills applicable to a given situation.

        Args:
            failure_type: Filter by applicable failure type.
            language: Filter by applicable language.
            pattern: Filter by pattern match in description.
            min_verification: Minimum verification count.
            max_results: Maximum number of results.

        Returns:
            List of applicable Skills, sorted by success rate (descending).
        """
        results: list[Skill] = []

        for filepath in self.store_dir.glob("*.json"):
            if len(results) >= max_results:
                break
            try:
                with open(filepath) as f:
                    skill = Skill.model_validate(json.load(f))
            except Exception:
                continue

            if skill.verification_count < min_verification:
                continue

            applicability = skill.applicability

            if failure_type:
                applicable_types = applicability.get("failure_types", [])
                if failure_type not in applicable_types:
                    continue

            if language:
                applicable_langs = applicability.get("languages", [])
                if language not in applicable_langs:
                    continue

            if pattern:
                pattern_lower = pattern.lower()
                if (
                    pattern_lower not in skill.description.lower()
                    and pattern_lower not in skill.name.lower()
                ):
                    continue

            results.append(skill)

        # Sort by success rate descending
        results.sort(key=lambda s: s.success_rate, reverse=True)
        return results[:max_results]

    def update_usage(self, skill_id: str, success: bool) -> None:
        """Update skill usage statistics.

        Args:
            skill_id: Skill to update.
            success: Whether the skill application was successful.
        """
        skill = self.get(skill_id)
        if skill is None:
            return

        skill.verification_count += 1
        # Update running success rate
        n = skill.verification_count
        skill.success_rate = skill.success_rate * (n - 1) / n + (1.0 if success else 0.0) / n

        self.register(skill)

    def list_all(self) -> list[Skill]:
        """List all registered skills."""
        skills: list[Skill] = []
        for filepath in self.store_dir.glob("*.json"):
            try:
                with open(filepath) as f:
                    skills.append(Skill.model_validate(json.load(f)))
            except Exception:
                continue
        return skills

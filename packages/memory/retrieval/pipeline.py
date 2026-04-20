"""Unified retrieval pipeline across all memory stores.

Provides a single query interface that searches across reflections,
trajectories, skills, and the failure library.
"""

from __future__ import annotations

from packages.memory.schemas import MemoryQuery, Reflection, Trajectory, Skill
from packages.memory.reflections.store import ReflectionStore
from packages.memory.episodic.store import EpisodicStore
from packages.memory.skills.registry import SkillRegistry
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class RetrievalPipeline:
    """Unified retrieval across all memory stores.

    Searches reflections, trajectories, and skills in parallel
    and returns ranked results.

    Usage:
        pipeline = RetrievalPipeline(
            reflection_store=ReflectionStore(),
            episodic_store=EpisodicStore(),
            skill_registry=SkillRegistry(),
        )
        results = pipeline.retrieve(MemoryQuery(failure_type="failing_test"))
    """

    def __init__(
        self,
        reflection_store: ReflectionStore | None = None,
        episodic_store: EpisodicStore | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self.reflection_store = reflection_store or ReflectionStore()
        self.episodic_store = episodic_store or EpisodicStore()
        self.skill_registry = skill_registry or SkillRegistry()

    def retrieve(
        self,
        query: MemoryQuery,
    ) -> list[Reflection | Trajectory | Skill]:
        """Retrieve memories matching the query across all stores.

        Results are ranked by relevance:
        1. Exact context hash matches (highest priority)
        2. Same failure type with high confidence
        3. Same task ID
        4. Text search matches
        5. Applicable skills

        Args:
            query: Unified query parameters.

        Returns:
            Mixed list of Reflection, Trajectory, and Skill objects.
        """
        results: list[Reflection | Trajectory | Skill] = []

        # 1. Search reflections
        if self.reflection_store:
            reflections = self.reflection_store.query(query)
            results.extend(reflections)

        # 2. Search trajectories
        if query.task_id and self.episodic_store:
            trajectories = self.episodic_store.query(query)
            results.extend(trajectories)

        # 3. Search skills
        if self.skill_registry:
            skills = self.skill_registry.find_applicable(
                failure_type=query.failure_type,
                max_results=query.max_results // 3,
            )
            results.extend(skills)

        # Sort by relevance (reflections with higher confidence first)
        results.sort(key=self._relevance_score, reverse=True)

        return results[:query.max_results]

    def _relevance_score(self, item: Reflection | Trajectory | Skill) -> float:
        """Compute a relevance score for ranking results."""
        if isinstance(item, Reflection):
            return item.confidence
        elif isinstance(item, Skill):
            return item.success_rate
        elif isinstance(item, Trajectory):
            return 1.0 if item.outcome == "success" else 0.5
        return 0.0

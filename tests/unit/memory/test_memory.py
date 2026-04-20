"""Unit tests for memory system."""

import tempfile
import json

import pytest

from packages.memory.schemas import Reflection, Trajectory, TrajectoryStep, Skill, MemoryQuery
from packages.memory.reflections.store import ReflectionStore
from packages.memory.episodic.store import EpisodicStore
from packages.memory.skills.registry import SkillRegistry
from packages.memory.retrieval.pipeline import RetrievalPipeline


class TestReflectionSchema:
    """Tests for reflection data model."""

    def test_create_reflection(self):
        r = Reflection(
            task_id="task_001",
            failure_type="failing_test",
            expected="All tests pass",
            observed="1 test failed",
            confidence=0.8,
        )
        assert r.task_id == "task_001"
        assert r.failure_type == "failing_test"
        assert r.confidence == 0.8
        assert r.reflection_id.startswith("ref_")

    def test_high_confidence_check(self):
        r_high = Reflection(confidence=0.8)
        r_low = Reflection(confidence=0.3)
        assert r_high.is_high_confidence() is True
        assert r_low.is_high_confidence() is False

    def test_serialization(self):
        r = Reflection(
            task_id="task_001",
            failure_type="failing_test",
            evidence=["error on line 10"],
        )
        data = r.model_dump()
        restored = Reflection(**data)
        assert restored.task_id == r.task_id
        assert restored.evidence == r.evidence


class TestReflectionStore:
    """Tests for reflection persistence."""

    def test_store_and_query(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ReflectionStore(tmpdir)

            r = Reflection(
                task_id="task_001",
                failure_type="failing_test",
                confidence=0.7,
            )
            rid = store.store(r)
            assert rid == r.reflection_id

            results = store.query(MemoryQuery(failure_type="failing_test"))
            assert len(results) == 1
            assert results[0].task_id == "task_001"

    def test_query_by_confidence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ReflectionStore(tmpdir)

            store.store(Reflection(confidence=0.9, failure_type="failing_test"))
            store.store(Reflection(confidence=0.2, failure_type="failing_test"))

            results = store.query(MemoryQuery(min_confidence=0.5))
            assert len(results) == 1
            assert results[0].confidence == 0.9

    def test_query_by_text(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ReflectionStore(tmpdir)

            store.store(Reflection(
                observed="NullPointerException on line 42",
                failure_type="failing_test",
            ))
            store.store(Reflection(
                observed="ImportError: missing module",
                failure_type="environment_mismatch",
            ))

            results = store.query(MemoryQuery(text_query="NullPointerException"))
            assert len(results) == 1

    def test_get_by_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ReflectionStore(tmpdir)
            r = Reflection(task_id="task_001")
            store.store(r)

            found = store.get_by_id(r.reflection_id)
            assert found is not None
            assert found.task_id == "task_001"

    def test_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ReflectionStore(tmpdir)
            assert store.count() == 0

            store.store(Reflection())
            store.store(Reflection())
            assert store.count() == 2


class TestEpisodicStore:
    """Tests for trajectory storage."""

    def test_store_and_query(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = EpisodicStore(tmpdir)

            traj = Trajectory(
                task_id="task_001",
                outcome="success",
                steps=[
                    TrajectoryStep(step=1, type="inspect"),
                    TrajectoryStep(step=2, type="patch"),
                ],
            )
            tid = store.store(traj)
            assert tid == traj.trajectory_id

            results = store.query(MemoryQuery(task_id="task_001"))
            assert len(results) == 1
            assert results[0].outcome == "success"


class TestSkillRegistry:
    """Tests for skill registry."""

    def test_register_and_get(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = SkillRegistry(tmpdir)

            skill = Skill(
                name="Null-Check Pattern",
                description="Add null checks before accessing values",
                applicability={
                    "failure_types": ["failing_test"],
                    "languages": ["python"],
                },
                verification_count=5,
                success_rate=0.8,
            )
            sid = registry.register(skill)
            assert sid == skill.skill_id

            retrieved = registry.get(sid)
            assert retrieved is not None
            assert retrieved.name == "Null-Check Pattern"

    def test_find_applicable_skills(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = SkillRegistry(tmpdir)

            registry.register(Skill(
                name="Skill A",
                applicability={"failure_types": ["failing_test"], "languages": ["python"]},
                verification_count=5,
                success_rate=0.9,
            ))
            registry.register(Skill(
                name="Skill B",
                applicability={"failure_types": ["syntax_error"], "languages": ["python"]},
                verification_count=3,
                success_rate=0.7,
            ))

            results = registry.find_applicable(failure_type="failing_test")
            assert len(results) == 1
            assert results[0].name == "Skill A"

    def test_update_usage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = SkillRegistry(tmpdir)
            skill = Skill(verification_count=5, success_rate=0.8)
            registry.register(skill)

            registry.update_usage(skill.skill_id, success=True)
            updated = registry.get(skill.skill_id)
            assert updated.verification_count == 6
            assert updated.success_rate > 0.8

    def test_unverified_skills_excluded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = SkillRegistry(tmpdir)
            registry.register(Skill(
                name="Unverified",
                verification_count=1,
                success_rate=0.5,
            ))
            results = registry.find_applicable(min_verification=3)
            assert len(results) == 0


class TestRetrievalPipeline:
    """Tests for unified retrieval."""

    def test_retrieve_from_multiple_stores(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            reflection_store = ReflectionStore(tmpdir + "/ref")
            episodic_store = EpisodicStore(tmpdir + "/traj")
            skill_registry = SkillRegistry(tmpdir + "/skills")

            reflection_store.store(Reflection(
                task_id="task_001",
                failure_type="failing_test",
                confidence=0.8,
            ))
            skill_registry.register(Skill(
                name="Test Skill",
                applicability={"failure_types": ["failing_test"], "languages": ["python"]},
                verification_count=5,
                success_rate=0.9,
            ))

            pipeline = RetrievalPipeline(reflection_store, episodic_store, skill_registry)
            results = pipeline.retrieve(MemoryQuery(failure_type="failing_test"))
            assert len(results) >= 2  # At least 1 reflection + 1 skill

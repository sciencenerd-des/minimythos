"""Integration tests for the memory pipeline."""

import tempfile

import pytest

from packages.memory.schemas import Reflection, Trajectory, TrajectoryStep, Skill, MemoryQuery
from packages.memory.reflections.store import ReflectionStore
from packages.memory.episodic.store import EpisodicStore
from packages.memory.skills.registry import SkillRegistry
from packages.memory.retrieval.pipeline import RetrievalPipeline
from packages.telemetry.artifacts.manager import ArtifactManager


class TestMemoryPipelineIntegration:
    """Integration tests for the full memory pipeline."""

    def test_reflection_creation_to_retrieval(self):
        """Test: create reflection → store → query → retrieve."""
        with tempfile.TemporaryDirectory() as tmpdir:
            store = ReflectionStore(tmpdir)

            # Create reflections from different failures
            store.store(Reflection(
                task_id="task_001",
                failure_type="failing_test",
                expected="assert add(2,3) == 5",
                observed="assert add(2,3) == -1",
                root_cause_hypothesis="Wrong operator in add()",
                confidence=0.9,
                evidence=["calc.py:2: return a - b"],
            ))

            store.store(Reflection(
                task_id="task_002",
                failure_type="syntax_or_compile_failure",
                expected="Code compiles",
                observed="SyntaxError on line 10",
                confidence=0.6,
            ))

            # Query by failure type
            results = store.query(MemoryQuery(failure_type="failing_test"))
            assert len(results) == 1
            assert results[0].task_id == "task_001"
            assert "Wrong operator" in results[0].root_cause_hypothesis

            # Query all
            all_results = store.query(MemoryQuery(max_results=10))
            assert len(all_results) == 2

    def test_trajectory_to_skill_pipeline(self):
        """Test: store trajectory → extract skill → register skill."""
        with tempfile.TemporaryDirectory() as tmpdir:
            traj_store = EpisodicStore(tmpdir + "/traj")
            skill_reg = SkillRegistry(tmpdir + "/skills")

            # Store a successful trajectory
            traj = Trajectory(
                task_id="task_fix_null",
                outcome="success",
                steps=[
                    TrajectoryStep(step=1, type="inspect", output={"file": "main.py"}),
                    TrajectoryStep(step=2, type="patch", output={"fix": "added null check"}),
                    TrajectoryStep(step=3, type="test", output={"passed": 5}),
                ],
                tags=["null-check", "python"],
            )
            traj_store.store(traj)

            # Register a skill based on the trajectory
            skill = Skill(
                name="Null-Check Before Access",
                description="Add null/None check before accessing object attributes",
                applicability={
                    "failure_types": ["failing_test"],
                    "languages": ["python"],
                    "patterns": ["AttributeError", "NoneType"],
                },
                steps=["Find the failing access", "Add guard clause", "Handle None case"],
                verification_count=5,
                success_rate=0.85,
            )
            skill_reg.register(skill)

            # Retrieve applicable skill
            skills = skill_reg.find_applicable(
                failure_type="failing_test",
                language="python",
            )
            assert len(skills) == 1
            assert skills[0].name == "Null-Check Before Access"

    def test_unified_retrieval_pipeline(self):
        """Test: unified search across reflections, trajectories, skills."""
        with tempfile.TemporaryDirectory() as tmpdir:
            refl_store = ReflectionStore(tmpdir + "/ref")
            traj_store = EpisodicStore(tmpdir + "/traj")
            skill_reg = SkillRegistry(tmpdir + "/skills")

            # Populate all stores
            refl_store.store(Reflection(
                task_id="task_001",
                failure_type="failing_test",
                confidence=0.8,
            ))

            traj_store.store(Trajectory(
                task_id="task_001",
                outcome="success",
            ))

            skill_reg.register(Skill(
                name="Test Skill",
                applicability={"failure_types": ["failing_test"], "languages": []},
                verification_count=5,
                success_rate=0.9,
            ))

            # Unified retrieval
            pipeline = RetrievalPipeline(refl_store, traj_store, skill_reg)
            results = pipeline.retrieve(MemoryQuery(
                task_id="task_001",
                failure_type="failing_test",
                max_results=10,
            ))

            # Should get reflection + trajectory + skill
            assert len(results) >= 2

    def test_artifact_integration(self):
        """Test: save reflection as artifact and retrieve."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ArtifactManager(tmpdir + "/artifacts")

            reflection = Reflection(
                task_id="task_001",
                failure_type="failing_test",
                confidence=0.9,
            )

            # Save as artifact
            artifact_id = manager.save(
                "reflection",
                reflection.model_dump(),
            )

            # Load back
            loaded = manager.load(artifact_id, "reflection")
            assert loaded["task_id"] == "task_001"
            assert loaded["failure_type"] == "failing_test"

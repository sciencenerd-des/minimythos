"""Unit tests for learning system: replay buffer and checkpoint registry."""

import tempfile
import json

import pytest

from packages.learning.replay.buffer import ReplayBuffer, ReplaySample
from packages.learning.checkpointing.registry import CheckpointRegistry, CheckpointEntry


class TestReplayBuffer:
    """Tests for prioritized replay buffer."""

    def test_add_and_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buffer = ReplayBuffer(tmpdir, max_size=100)
            assert buffer.size() == 0

            buffer.add(ReplaySample(id="s1", data={"x": 1}, priority=1.0))
            assert buffer.size() == 1

            buffer.add(ReplaySample(id="s2", data={"x": 2}, priority=2.0))
            assert buffer.size() == 2

    def test_sample_priority(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buffer = ReplayBuffer(tmpdir, max_size=100)

            for i in range(10):
                buffer.add(ReplaySample(id=f"s{i}", data={"i": i}, priority=float(i + 1)))

            samples = buffer.sample(5, strategy="priority")
            assert len(samples) == 5
            # Higher priority samples should be more likely
            # (statistical test, not deterministic)

    def test_sample_uniform(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buffer = ReplayBuffer(tmpdir, max_size=100)

            for i in range(10):
                buffer.add(ReplaySample(id=f"s{i}", data={"i": i}, priority=float(i + 1)))

            samples = buffer.sample(5, strategy="uniform")
            assert len(samples) == 5

    def test_sample_stratified(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buffer = ReplayBuffer(tmpdir, max_size=100)

            for i in range(10):
                buffer.add(ReplaySample(id=f"s{i}", data={"i": i}, priority=float(i + 1)))

            samples = buffer.sample(6, strategy="stratified")
            assert len(samples) == 6

    def test_eviction_on_max_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buffer = ReplayBuffer(tmpdir, max_size=5)

            for i in range(10):
                buffer.add(ReplaySample(id=f"s{i}", data={"i": i}, priority=float(i + 1)))

            assert buffer.size() <= 5

    def test_update_priority(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buffer = ReplayBuffer(tmpdir, max_size=100)
            buffer.add(ReplaySample(id="s1", data={}, priority=1.0))
            buffer.update_priority("s1", 10.0)

            samples = buffer.sample(1, strategy="priority")
            assert samples[0].id == "s1"

    def test_tag_filter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            buffer = ReplayBuffer(tmpdir, max_size=100)
            buffer.add(ReplaySample(id="s1", data={}, priority=1.0, tags=["coding"]))
            buffer.add(ReplaySample(id="s2", data={}, priority=1.0, tags=["world_model"]))

            samples = buffer.sample(10, strategy="uniform", tags=["coding"])
            assert len(samples) == 1
            assert samples[0].id == "s1"

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write
            buffer1 = ReplayBuffer(tmpdir, max_size=100)
            buffer1.add(ReplaySample(id="s1", data={"x": 1}, priority=1.0))

            # Load new instance from same dir
            buffer2 = ReplayBuffer(tmpdir, max_size=100)
            assert buffer2.size() == 1


class TestCheckpointRegistry:
    """Tests for checkpoint lifecycle management."""

    def test_register_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)
            ckpt_id = registry.register("/path/to/ckpt1")
            assert ckpt_id.startswith("ckpt_")

            entry = registry._entries.get(ckpt_id)
            assert entry is not None
            assert entry.status == "candidate"

    def test_promote_first_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)
            ckpt_id = registry.register("/path/to/ckpt1")

            result = registry.promote(ckpt_id, {"accuracy": 0.8})
            assert result is True

            promoted = registry.get_promoted()
            assert promoted is not None
            assert promoted.id == ckpt_id
            assert promoted.status == "promoted"

    def test_promote_with_improvement(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)

            # Register and promote first
            ckpt1 = registry.register("/path/to/ckpt1")
            registry.promote(ckpt1, {"accuracy": 0.8, "f1": 0.7})

            # Register and promote improved
            ckpt2 = registry.register("/path/to/ckpt2")
            result = registry.promote(ckpt2, {"accuracy": 0.85, "f1": 0.72})
            assert result is True

            promoted = registry.get_promoted()
            assert promoted.id == ckpt2

    def test_reject_on_regression(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)

            ckpt1 = registry.register("/path/to/ckpt1")
            registry.promote(ckpt1, {"accuracy": 0.9})

            ckpt2 = registry.register("/path/to/ckpt2")
            result = registry.promote(ckpt2, {"accuracy": 0.7})
            assert result is False

            # Original should still be promoted
            promoted = registry.get_promoted()
            assert promoted.id == ckpt1

    def test_reject_no_improvement(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)

            ckpt1 = registry.register("/path/to/ckpt1")
            registry.promote(ckpt1, {"accuracy": 0.8})

            ckpt2 = registry.register("/path/to/ckpt2")
            result = registry.promote(ckpt2, {"accuracy": 0.8}, min_improvement=0.01)
            assert result is False

    def test_rollback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)

            ckpt1 = registry.register("/path/to/ckpt1")
            registry.promote(ckpt1, {"accuracy": 0.8})

            ckpt2 = registry.register("/path/to/ckpt2")
            registry.promote(ckpt2, {"accuracy": 0.85})

            # Rollback to ckpt1
            result = registry.rollback(to_id=ckpt1)
            assert result is True

            promoted = registry.get_promoted()
            assert promoted.id == ckpt1

    def test_get_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)
            registry.register("/path/to/ckpt1")
            registry.register("/path/to/ckpt2")

            candidates = registry.get_candidates()
            assert len(candidates) == 2

    def test_explicit_reject(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = CheckpointRegistry(tmpdir)
            ckpt_id = registry.register("/path/to/ckpt1")
            registry.reject(ckpt_id, reason="bad quality")

            entry = registry._entries[ckpt_id]
            assert entry.status == "rejected"
            assert entry.rejection_reason == "bad quality"

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write
            registry1 = CheckpointRegistry(tmpdir)
            ckpt_id = registry1.register("/path/to/ckpt1")
            registry1.promote(ckpt_id, {"accuracy": 0.8})

            # Load
            registry2 = CheckpointRegistry(tmpdir)
            promoted = registry2.get_promoted()
            assert promoted is not None
            assert promoted.id == ckpt_id

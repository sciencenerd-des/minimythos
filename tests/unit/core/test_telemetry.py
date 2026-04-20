"""Unit tests for telemetry: logging, tracing, artifacts."""

import json
import tempfile
import os
from pathlib import Path

import pytest

from packages.telemetry.logging.logger import get_logger
from packages.telemetry.tracing.tracer import Tracer, Span
from packages.telemetry.artifacts.manager import ArtifactManager


class TestTracer:
    """Tests for the tracing system."""

    def test_span_creation(self):
        tracer = Tracer()
        span = tracer.start_span("test_op")
        assert span.operation == "test_op"
        assert span.status == "started"
        assert span.span_id is not None

    def test_span_finish(self):
        span = Span(operation="test")
        span.finish("ok")
        assert span.status == "ok"
        assert span.duration_ms is not None
        assert span.duration_ms >= 0

    def test_span_context_manager(self):
        tracer = Tracer()
        with tracer.span("test_op", key="value") as s:
            assert s.operation == "test_op"
            assert s.attributes["key"] == "value"
        assert s.status == "ok"
        assert s.duration_ms is not None

    def test_span_error_handling(self):
        tracer = Tracer()
        with pytest.raises(ValueError):
            with tracer.span("failing_op") as s:
                raise ValueError("test error")
        assert s.status == "error"
        assert s.attributes.get("error.type") == "ValueError"

    def test_nested_spans(self):
        tracer = Tracer()
        with tracer.span("parent") as parent:
            with tracer.span("child") as child:
                assert child.parent_id == parent.span_id
                assert child.trace_id == parent.trace_id

    def test_span_events(self):
        span = Span(operation="test")
        span.add_event("checkpoint", detail="step 1")
        assert len(span.events) == 1
        assert span.events[0]["name"] == "checkpoint"

    def test_span_to_dict(self):
        span = Span(operation="test", attributes={"key": "value"})
        span.finish()
        d = span.to_dict()
        assert d["operation"] == "test"
        assert d["status"] == "ok"
        assert d["attributes"]["key"] == "value"

    def test_flush_to_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tracer = Tracer(output_dir=tmpdir)
            with tracer.span("op1"):
                pass
            tracer.flush()

            # Check file was created
            trace_files = list(Path(tmpdir).glob("trace_*.jsonl"))
            assert len(trace_files) == 1

            # Verify content
            with open(trace_files[0]) as f:
                data = json.loads(f.readline())
                assert data["operation"] == "op1"
                assert data["status"] == "ok"

    def test_get_spans(self):
        tracer = Tracer()
        with tracer.span("op1"):
            pass
        with tracer.span("op2"):
            pass
        spans = tracer.get_spans()
        assert len(spans) == 2


class TestArtifactManager:
    """Tests for artifact storage."""

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ArtifactManager(tmpdir)
            artifact_id = manager.save("reflection", {"key": "value", "count": 42})
            assert artifact_id is not None

            loaded = manager.load(artifact_id, "reflection")
            assert loaded is not None
            assert loaded["key"] == "value"
            assert loaded["count"] == 42

    def test_list_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ArtifactManager(tmpdir)
            manager.save("type_a", {"data": 1})
            manager.save("type_a", {"data": 2})
            manager.save("type_b", {"data": 3})

            all_artifacts = manager.list_artifacts()
            assert len(all_artifacts) >= 3

            type_a = manager.list_artifacts(artifact_type="type_a")
            assert len(type_a) == 2

    def test_delete_artifact(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ArtifactManager(tmpdir)
            artifact_id = manager.save("test", {"data": 1})
            assert manager.load(artifact_id, "test") is not None

            result = manager.delete(artifact_id, "test")
            assert result is True
            assert manager.load(artifact_id, "test") is None

    def test_load_nonexistent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ArtifactManager(tmpdir)
            result = manager.load("nonexistent_id")
            assert result is None

    def test_artifact_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ArtifactManager(tmpdir)
            artifact_id = manager.save("test", {"data": "hello"})
            loaded = manager.load(artifact_id, "test")
            assert "_meta" in loaded
            assert loaded["_meta"]["artifact_type"] == "test"
            assert "created_at" in loaded["_meta"]

    def test_get_artifact_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ArtifactManager(tmpdir)
            path = manager.get_artifact_path("test_id", "reflections")
            assert str(path).endswith("test_id.json")
            assert "reflections" in str(path)

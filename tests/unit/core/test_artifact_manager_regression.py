"""Regression tests for artifact manager edge cases."""

import tempfile

from packages.telemetry.artifacts.manager import ArtifactManager


def test_save_with_explicit_artifact_id_still_computes_metadata_hash():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ArtifactManager(tmpdir)
        artifact_id = manager.save("report", {"score": 1.0}, artifact_id="explicit_report")
        data = manager.load(artifact_id, "report")
        assert data is not None
        assert data["_meta"]["artifact_id"] == "explicit_report"
        assert data["_meta"]["content_hash"]

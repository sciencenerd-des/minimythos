"""Tests for Colab workflow helpers."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from packages.learning.colab.workflow import prepare_colab_workflow, sync_colab_artifacts


class TestColabWorkflow:
    def test_prepare_colab_workflow_creates_bundle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle = prepare_colab_workflow(
                stage="pretrain",
                repo_root="/Users/biswajitmondal/Developer/Workspace/mythos-agent",
                output_dir=tmpdir,
                notebook_path="notebooks/colab_training.ipynb",
            )
            bundle_dir = Path(bundle.output_dir)
            assert bundle_dir.exists()
            assert Path(bundle.training_config_path).exists()
            assert Path(bundle.eval_config_path).exists()
            assert Path(bundle.run_script_path).exists()
            manifest = json.loads(Path(bundle.bundle_manifest_path).read_text())
            assert manifest["stage"] == "pretrain"

    def test_sync_colab_artifacts_registers_checkpoint_and_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            checkpoint = tmp / "checkpoint.pt"
            checkpoint.write_bytes(b"fake checkpoint")
            report = tmp / "report.json"
            report.write_text(json.dumps({"metrics": {"task_success_rate": 0.9, "no_progress_rate": 0.0}}))
            registry_dir = tmp / "registry"
            reports_dir = tmp / "reports"

            result = sync_colab_artifacts(
                checkpoint_path=str(checkpoint),
                report_path=str(report),
                registry_dir=str(registry_dir),
                reports_dir=str(reports_dir),
                selection_metric="task_success_rate",
            )

            assert result.checkpoint_id
            assert Path(result.checkpoint_copy_path).exists()
            assert Path(result.report_copy_path).exists()
            assert result.promoted is True
            assert Path(result.manifest_path).exists()

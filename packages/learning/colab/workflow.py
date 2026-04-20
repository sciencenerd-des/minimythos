"""Colab workflow helpers.

These helpers keep the Colab path explicit:
- prepare a stage-specific bundle with smaller-batch configs
- copy checkpoint and eval artifacts back into the local checkpoint registry
- optionally gate promotion from the synced eval report
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from packages.learning.checkpointing.gates import CheckpointPromotionGate, PromotionDecision
from packages.learning.checkpointing.registry import CheckpointRegistry
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ColabWorkflowBundle:
    stage: str
    notebook_path: str
    repo_root: str
    output_dir: str
    training_config_path: str
    eval_config_path: str
    run_script_path: str
    bundle_manifest_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ColabSyncResult:
    checkpoint_id: str
    checkpoint_path: str
    checkpoint_copy_path: str
    registry_dir: str
    report_path: str = ""
    report_copy_path: str = ""
    promoted: bool = False
    promotion_reason: str = ""
    promotion_decision: dict[str, Any] | None = None
    manifest_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SUPPORTED_STAGES = {"pretrain", "sft"}


def prepare_colab_workflow(
    stage: str,
    repo_root: str = ".",
    output_dir: str = "data/colab",
    notebook_path: str = "notebooks/colab_training.ipynb",
) -> ColabWorkflowBundle:
    stage = stage.strip().lower()
    if stage not in SUPPORTED_STAGES:
        raise ValueError(f"Unsupported Colab stage: {stage}")

    repo_root_path = Path(repo_root).resolve()
    output_root = Path(output_dir).resolve() / stage
    output_root.mkdir(parents=True, exist_ok=True)

    training_src = repo_root_path / f"configs/training/colab_{stage}.yaml"
    eval_src = repo_root_path / "configs/eval/interactive_generalization.yaml"
    if not training_src.exists():
        raise FileNotFoundError(f"Missing stage config: {training_src}")
    if not eval_src.exists():
        raise FileNotFoundError(f"Missing eval config: {eval_src}")

    training_dst = output_root / training_src.name
    eval_dst = output_root / eval_src.name
    shutil.copy2(training_src, training_dst)
    shutil.copy2(eval_src, eval_dst)

    run_script = output_root / f"run_{stage}.sh"
    run_script.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f'python scripts/train_stage.py --stage {stage} --model-config configs/model/mythos_3b_research.yaml --training-config {training_dst} --output-dir {output_root / "train"}',
                f'python scripts/run_eval.py --model-config configs/model/mythos_3b_research.yaml --config {eval_dst} --checkpoint-path {output_root / "train" / f"{stage}_checkpoint.pt"} --output-dir {output_root / "eval"}',
                f'python scripts/sync_colab_artifacts.py --checkpoint-path {output_root / "train" / f"{stage}_checkpoint.pt"} --report-path {output_root / "eval"}',
            ]
        )
        + "\n"
    )
    run_script.chmod(0o755)

    manifest = {
        "stage": stage,
        "repo_root": str(repo_root_path),
        "notebook_path": str(Path(notebook_path).resolve() if Path(notebook_path).exists() else Path(notebook_path)),
        "output_dir": str(output_root),
        "training_config": str(training_dst),
        "eval_config": str(eval_dst),
        "run_script": str(run_script),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "usage": [
            "Open notebooks/colab_training.ipynb in Colab.",
            f"Set COLAB_STAGE={stage}.",
            f"Use the bundled training config at {training_dst}.",
        ],
    }
    manifest_path = output_root / "workflow.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    logger.info(
        "colab_workflow_prepared",
        stage=stage,
        output_dir=str(output_root),
        training_config=str(training_dst),
        eval_config=str(eval_dst),
    )

    return ColabWorkflowBundle(
        stage=stage,
        notebook_path=str(Path(notebook_path)),
        repo_root=str(repo_root_path),
        output_dir=str(output_root),
        training_config_path=str(training_dst),
        eval_config_path=str(eval_dst),
        run_script_path=str(run_script),
        bundle_manifest_path=str(manifest_path),
    )


def sync_colab_artifacts(
    checkpoint_path: str,
    report_path: str = "",
    registry_dir: str = "data/checkpoints",
    reports_dir: str = "data/artifacts/reports",
    checkpoint_id: str = "",
    parent_id: str = "",
    promote: bool = True,
    selection_metric: str = "task_success_rate",
) -> ColabSyncResult:
    checkpoint_src = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_src.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_src}")

    registry_root = Path(registry_dir).expanduser().resolve()
    registry_root.mkdir(parents=True, exist_ok=True)

    if not checkpoint_id:
        checkpoint_id = f"colab_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"

    checkpoint_dest_dir = registry_root / "colab" / checkpoint_id
    checkpoint_dest_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_copy = checkpoint_dest_dir / checkpoint_src.name
    shutil.copy2(checkpoint_src, checkpoint_copy)

    report_copy = ""
    report_data: dict[str, Any] | None = None
    if report_path:
        report_src = Path(report_path).expanduser().resolve()
        if report_src.is_dir():
            candidates = sorted(report_src.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            report_src = candidates[0] if candidates else report_src
        if report_src.exists() and report_src.is_file():
            report_root = Path(reports_dir).expanduser().resolve()
            report_root.mkdir(parents=True, exist_ok=True)
            report_copy_path = report_root / f"{checkpoint_id}_{report_src.name}"
            shutil.copy2(report_src, report_copy_path)
            report_copy = str(report_copy_path)
            try:
                report_data = json.loads(report_src.read_text())
            except Exception as exc:
                logger.warning("colab_report_parse_failed", report_path=str(report_src), error=str(exc))

    registry = CheckpointRegistry(str(registry_root))
    registered_id = registry.register(
        str(checkpoint_copy),
        parent_id=parent_id or None,
        checkpoint_id=checkpoint_id,
    )

    promotion_decision: PromotionDecision | None = None
    promoted = False
    reason = "registered"
    if promote and report_data is not None:
        gate = CheckpointPromotionGate(registry, selection_metric=selection_metric)
        promotion_decision = gate.evaluate_report(registered_id, report_data)
        promoted = promotion_decision.promoted
        reason = promotion_decision.reason

    manifest = {
        "checkpoint_id": registered_id,
        "checkpoint_path": str(checkpoint_src),
        "checkpoint_copy_path": str(checkpoint_copy),
        "report_path": report_path,
        "report_copy_path": report_copy,
        "registry_dir": str(registry_root),
        "promoted": promoted,
        "promotion_reason": reason,
        "promotion_decision": promotion_decision.__dict__ if promotion_decision else None,
        "synced_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = checkpoint_dest_dir / "sync_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))

    logger.info(
        "colab_artifacts_synced",
        checkpoint_id=registered_id,
        checkpoint_copy=str(checkpoint_copy),
        report_copy=report_copy,
        promoted=promoted,
    )

    return ColabSyncResult(
        checkpoint_id=registered_id,
        checkpoint_path=str(checkpoint_src),
        checkpoint_copy_path=str(checkpoint_copy),
        registry_dir=str(registry_root),
        report_path=report_path,
        report_copy_path=report_copy,
        promoted=promoted,
        promotion_reason=reason,
        promotion_decision=promotion_decision.__dict__ if promotion_decision else None,
        manifest_path=str(manifest_path),
    )

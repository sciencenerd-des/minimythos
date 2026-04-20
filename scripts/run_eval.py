#!/usr/bin/env python3
"""Run live evaluation and optionally gate checkpoint promotion."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from packages.core.config.models import load_model_config, load_eval_config
from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper
from packages.eval.runners.runner import LiveEvalRunner
from packages.learning.checkpointing.registry import CheckpointRegistry
from packages.learning.checkpointing.gates import CheckpointPromotionGate
from packages.telemetry.artifacts.manager import ArtifactManager
from packages.telemetry.logging.logger import setup_logging, get_logger

logger = get_logger(__name__)


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval/default.yaml")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--checkpoint-path", default="")
    parser.add_argument("--checkpoint-id", default="")
    parser.add_argument("--registry-dir", default="data/checkpoints")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--output-dir", default="data/artifacts/reports")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(level=args.log_level)
    model_cfg = load_model_config(args.model_config)
    eval_cfg = load_eval_config(args.config)
    wrapper = MythosModelWrapper(model_cfg)
    if args.checkpoint_path:
        wrapper.load_state(args.checkpoint_path)

    runner = LiveEvalRunner(wrapper)
    summary = runner.run(eval_cfg, output_dir=args.output_dir, checkpoint_path=args.checkpoint_path)
    report = summary.report

    registry = CheckpointRegistry(args.registry_dir)
    gate = CheckpointPromotionGate(registry, selection_metric=eval_cfg.metrics[0] if eval_cfg.metrics else "task_success_rate")

    promotion = None
    checkpoint_id = args.checkpoint_id
    if args.promote or checkpoint_id:
        if not checkpoint_id and args.checkpoint_path:
            checkpoint_id = registry.register(args.checkpoint_path, parent_id=None)
        if checkpoint_id:
            promotion = gate.evaluate_report(checkpoint_id, report)

    payload: dict[str, Any] = {
        "executed": True,
        "success": True,
        "run_id": report.run_id,
        "report_path": str(Path(args.output_dir) / f"{report.run_id}.json"),
        "metrics": report.metrics.__dict__ if report.metrics else {},
        "task_count": summary.task_count,
        "env_count": summary.env_count,
        "checkpoint_path": args.checkpoint_path,
        "git_commit": _git_commit_hash(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint_promotion": promotion.__dict__ if promotion else None,
        "notes": summary.notes,
    }

    ArtifactManager(args.output_dir).save("eval_run", payload, artifact_id=report.run_id)
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()

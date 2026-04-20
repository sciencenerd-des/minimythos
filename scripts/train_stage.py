#!/usr/bin/env python3
"""Run a live training / post-training stage.

Stages:
- pretrain: next-token training on sequence manifests
- sft: supervised fine-tuning on sequence manifests
- preference: pairwise preference optimization
- rl_posttrain: real RL rollouts over open-source interactive environments

The script is honest about what it executes: if a manifest or optional env is
missing, it falls back to synthetic sequences or skips unavailable environments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from packages.core.config.models import load_model_config, load_training_config
from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper
from packages.learning.training import SequenceManifestLoader, SequenceTrainer
from packages.learning.adapters.rl_posttrain import RLPostTrainer
from packages.telemetry.artifacts.manager import ArtifactManager
from packages.telemetry.logging.logger import setup_logging, get_logger

logger = get_logger(__name__)


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        return out
    except Exception:
        return ""


def _load_optional_checkpoint(wrapper: MythosModelWrapper, checkpoint_path: str | None) -> None:
    if checkpoint_path and Path(checkpoint_path).exists():
        wrapper.load_state(checkpoint_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["pretrain", "sft", "preference", "rl_posttrain"])
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-in", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(level=args.log_level)
    model_cfg = load_model_config(args.model_config)
    train_cfg = load_training_config(args.training_config)
    model_cfg.name = model_cfg.name or f"{args.stage}_model"
    wrapper = MythosModelWrapper(model_cfg)
    _load_optional_checkpoint(wrapper, args.checkpoint_in)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = ArtifactManager(str(out_dir))

    loader = SequenceManifestLoader(vocab_size=model_cfg.mythos.vocab_size)
    result: dict[str, Any]

    if args.stage in {"pretrain", "sft"}:
        examples = loader.load_sequence_examples(
            train_cfg.data.train_manifest,
            max_samples=train_cfg.data.max_samples,
        )
        trainer = SequenceTrainer(
            wrapper,
            learning_rate=train_cfg.optimization.learning_rate,
            batch_size=train_cfg.optimization.batch_size,
            max_steps=min(train_cfg.optimization.max_epochs * 10, 50),
            n_loops_train=train_cfg.loops.n_loops_train,
            gradient_accumulation_steps=train_cfg.optimization.gradient_accumulation_steps,
        )
        metrics = trainer.train_sequence_examples(examples, args.stage, str(out_dir))
        result = {
            "stage": args.stage,
            "executed": True,
            "success": True,
            "metrics": metrics.to_dict(),
            "checkpoint_path": metrics.notes.split("checkpoint=")[-1] if "checkpoint=" in metrics.notes else "",
            "model_name": model_cfg.name,
            "config_hash": hashlib.sha256(Path(args.model_config).read_bytes()).hexdigest()[:16],
            "git_commit": _git_commit_hash(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    elif args.stage == "preference":
        pref_examples = loader.load_preference_examples(
            train_cfg.data.train_manifest,
            max_samples=train_cfg.data.max_samples,
        )
        trainer = SequenceTrainer(
            wrapper,
            learning_rate=train_cfg.optimization.learning_rate,
            batch_size=train_cfg.optimization.batch_size,
            max_steps=min(train_cfg.optimization.max_epochs * 10, 50),
            n_loops_train=train_cfg.loops.n_loops_train,
            gradient_accumulation_steps=train_cfg.optimization.gradient_accumulation_steps,
        )
        metrics = trainer.train_preference_examples(pref_examples, args.stage, str(out_dir))
        result = {
            "stage": args.stage,
            "executed": True,
            "success": True,
            "metrics": metrics.to_dict(),
            "checkpoint_path": metrics.notes.split("checkpoint=")[-1] if "checkpoint=" in metrics.notes else "",
            "model_name": model_cfg.name,
            "config_hash": hashlib.sha256(Path(args.model_config).read_bytes()).hexdigest()[:16],
            "git_commit": _git_commit_hash(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    else:
        curriculum = train_cfg.rl.environment_curriculum or ["toy_grid"]
        trainer = RLPostTrainer(
            wrapper,
            learning_rate=train_cfg.optimization.learning_rate,
            n_loops=train_cfg.loops.n_loops_train,
            rollout_batch_size=train_cfg.rl.rollout_batch_size,
            max_steps=train_cfg.optimization.max_epochs * 50 if train_cfg.optimization.max_epochs else 100,
        )
        summary = trainer.train_curriculum(
            env_names=curriculum,
            episodes_per_env=max(1, train_cfg.rl.rollout_batch_size // max(len(curriculum), 1)),
            output_dir=str(out_dir),
            stage=args.stage,
            seed=args.seed,
        )
        result = {
            "stage": args.stage,
            "executed": True,
            "success": True,
            "metrics": {
                "mean_return": summary.mean_return,
                "mean_steps": summary.mean_steps,
                "replay_samples": float(summary.replay_samples),
            },
            "checkpoint_path": summary.checkpoint_path,
            "model_name": model_cfg.name,
            "config_hash": hashlib.sha256(Path(args.model_config).read_bytes()).hexdigest()[:16],
            "git_commit": _git_commit_hash(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "curriculum": curriculum,
        }

    report_path = artifacts.save(f"training_{args.stage}", result)
    result["artifact_id"] = report_path
    result["output_dir"] = str(out_dir)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

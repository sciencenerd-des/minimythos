#!/usr/bin/env python3
"""Start the Mythos-Agent auto-research loop.

Default mode is dry-run so the orchestration can start safely without pretending
that training backends are already wired.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from packages.core.config.models import load_model_config
from packages.learning.autoresearch import AutoResearchLoop, ResearchLoopConfig
from packages.learning.autoresearch.executor import CommandTrainingExecutor, CommandEvaluationExecutor, DryRunTrainingExecutor, DryRunEvaluationExecutor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/autoresearch.yaml")
    args = parser.parse_args()

    import yaml

    with open(args.config) as fh:
        raw = yaml.safe_load(fh) or {}
    research = raw.get("research", raw)
    cfg = ResearchLoopConfig(**research)

    if cfg.dry_run:
        training_executor = DryRunTrainingExecutor()
        evaluation_executor = DryRunEvaluationExecutor()
    else:
        training_executor = CommandTrainingExecutor()
        evaluation_executor = CommandEvaluationExecutor()

    loop = AutoResearchLoop(cfg, training_executor=training_executor, evaluation_executor=evaluation_executor)
    report = loop.run()
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

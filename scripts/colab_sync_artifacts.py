#!/usr/bin/env python3
"""Sync Colab artifacts back to the local checkpoint registry."""

from __future__ import annotations

import argparse
import json

from packages.learning.colab.workflow import sync_colab_artifacts
from packages.telemetry.logging.logger import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--report-path", default="")
    parser.add_argument("--registry-dir", default="data/checkpoints")
    parser.add_argument("--reports-dir", default="data/artifacts/reports")
    parser.add_argument("--checkpoint-id", default="")
    parser.add_argument("--parent-id", default="")
    parser.add_argument("--selection-metric", default="task_success_rate")
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(level=args.log_level)
    result = sync_colab_artifacts(
        checkpoint_path=args.checkpoint_path,
        report_path=args.report_path,
        registry_dir=args.registry_dir,
        reports_dir=args.reports_dir,
        checkpoint_id=args.checkpoint_id,
        parent_id=args.parent_id,
        promote=not args.no_promote,
        selection_metric=args.selection_metric,
    )
    print(json.dumps(result.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main()

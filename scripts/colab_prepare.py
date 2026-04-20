#!/usr/bin/env python3
"""Prepare a Colab training bundle for a stage."""

from __future__ import annotations

import argparse
import json

from packages.learning.colab.workflow import prepare_colab_workflow
from packages.telemetry.logging.logger import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["pretrain", "sft"])
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-dir", default="data/colab")
    parser.add_argument("--notebook-path", default="notebooks/colab_training.ipynb")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(level=args.log_level)
    bundle = prepare_colab_workflow(
        stage=args.stage,
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        notebook_path=args.notebook_path,
    )
    print(json.dumps(bundle.to_dict(), indent=2))


if __name__ == "__main__":
    main()

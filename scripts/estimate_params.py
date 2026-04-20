#!/usr/bin/env python3
"""Estimate instantiated parameter count for a model config.

This script exists because target configs such as mythos_3b_research and mythos_4b_target
must be verified empirically rather than assumed.
"""

from __future__ import annotations

import argparse

from packages.core.config.models import load_model_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    args = parser.parse_args()

    from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper

    cfg = load_model_config(args.config)
    wrapper = MythosModelWrapper(cfg)
    total = sum(p.numel() for p in wrapper.parameters())
    trainable = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)

    print(f"config={cfg.name}")
    print(f"total_params={total:,}")
    print(f"trainable_params={trainable:,}")
    print(f"approx_billions={total / 1e9:.3f}B")


if __name__ == "__main__":
    main()

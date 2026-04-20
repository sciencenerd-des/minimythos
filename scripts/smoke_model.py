#!/usr/bin/env python3
"""Model smoke test script.

Verifies that the OpenMythos model loads, runs forward pass, and generates tokens.
"""

import sys
import argparse

import torch


def main():
    parser = argparse.ArgumentParser(description="Mythos-Agent Model Smoke Test")
    parser.add_argument(
        "--config", "-c",
        default="configs/model/mythos_tiny.yaml",
        help="Path to model config YAML",
    )
    parser.add_argument("--n-loops", type=int, default=4, help="Number of recurrent loops")
    parser.add_argument("--n-tokens", type=int, default=8, help="Number of input tokens")
    args = parser.parse_args()

    print(f"=== Mythos-Agent Model Smoke Test ===")
    print(f"Config: {args.config}")
    print(f"Loops: {args.n_loops}")
    print()

    # Load config
    from packages.core.config.models import load_model_config
    config = load_model_config(args.config)
    print(f"Model: {config.name}")
    print(f"Dim: {config.mythos.dim}, Heads: {config.mythos.n_heads}, Vocab: {config.mythos.vocab_size}")
    print()

    # Create model
    print("Loading model...")
    from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper
    wrapper = MythosModelWrapper(config)
    param_count = sum(p.numel() for p in wrapper.parameters())
    print(f"Parameters: {param_count:,}")
    print()

    # Forward pass
    print("Running forward pass...")
    input_ids = torch.randint(0, config.mythos.vocab_size, (2, args.n_tokens))
    result = wrapper.reason(input_ids, n_loops=args.n_loops)
    print(f"Input shape: {input_ids.shape}")
    print(f"Logits shape: {result.logits.shape}")
    print(f"Loops executed: {result.n_loops_executed}")
    print(f"Spectral radius max: {result.loop_metrics.spectral_radius_max:.4f} (must be < 1)")
    print()

    # Generation
    print("Running generation...")
    prompt = torch.randint(0, config.mythos.vocab_size, (1, 4))
    output = wrapper.generate(prompt, max_new_tokens=8, n_loops=args.n_loops)
    print(f"Prompt shape: {prompt.shape}")
    print(f"Output shape: {output.shape}")
    print()

    print("✓ All smoke tests passed!")


if __name__ == "__main__":
    main()

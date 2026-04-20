"""Mythos-Agent CLI.

Provides command-line access to training, evaluation, and model operations.
"""

import click


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Mythos-Agent: Local-first AGI/coding research system."""
    pass


@cli.command()
@click.option("--config", "-c", default="configs/model/mythos_tiny.yaml", help="Model config path")
@click.option("--n-loops", default=4, help="Number of recurrent loops")
def smoke(config: str, n_loops: int):
    """Run a model smoke test."""
    click.echo(f"Running smoke test with config: {config}")
    import torch
    from packages.core.config.models import load_model_config

    try:
        model_config = load_model_config(config)
        click.echo(f"Model: {model_config.name}")
        click.echo(f"Device: {model_config.device}")
        click.echo(f"Loops: {n_loops}")

        from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper
        wrapper = MythosModelWrapper(model_config)

        # Run forward pass
        input_ids = torch.randint(0, model_config.mythos.vocab_size, (1, 8))
        result = wrapper.reason(input_ids, n_loops=n_loops)

        click.echo(f"Logits shape: {result.logits.shape}")
        click.echo(f"Spectral radius: {result.loop_metrics.spectral_radius_max:.4f}")
        click.echo(f"Loops executed: {result.n_loops_executed}")
        click.echo("✓ Smoke test passed")

    except ImportError as e:
        click.echo(f"Import error: {e}", err=True)
        click.echo("Make sure OpenMythos is installed: pip install open-mythos", err=True)
        raise SystemExit(1)


@cli.command()
@click.option("--config", "-c", default="configs/model/mythos_tiny.yaml")
def info(config: str):
    """Display model configuration info."""
    from packages.core.config.models import load_model_config

    model_config = load_model_config(config)
    mc = model_config.mythos

    click.echo(f"Model: {model_config.name}")
    click.echo(f"Architecture: Prelude({mc.prelude_layers}) → Recurrent(×{mc.max_loop_iters}) → Coda({mc.coda_layers})")
    click.echo(f"Dim: {mc.dim}, Heads: {mc.n_heads}, KV Heads: {mc.n_kv_heads}")
    click.echo(f"Attention: {mc.attn_type.upper()}")
    click.echo(f"MoE: {mc.n_experts} experts, {mc.n_shared_experts} shared, top-{mc.n_experts_per_tok}")
    click.echo(f"Vocab: {mc.vocab_size}, Max seq: {mc.max_seq_len}")
    click.echo(f"Device: {model_config.device}, dtype: {model_config.dtype}")


@cli.command()
@click.option("--path", "-p", required=True, help="Path to repository")
@click.option("--max-depth", default=10, help="Max scan depth")
def scan(path: str, max_depth: int):
    """Scan a repository and display structure."""
    from packages.coding.repo_nav.navigator import RepoNavigator

    nav = RepoNavigator()
    ctx = nav.scan(path, max_depth=max_depth)

    click.echo(f"Repository: {ctx.root_path}")
    click.echo(f"Language: {ctx.language}")
    click.echo(f"Files: {len(ctx.file_tree)}")
    click.echo(f"Dependencies: {', '.join(ctx.dependencies[:10])}")
    click.echo("\nFile tree:")
    for fp in ctx.file_tree[:30]:
        click.echo(f"  {fp}")
    if len(ctx.file_tree) > 30:
        click.echo(f"  ... and {len(ctx.file_tree) - 30} more")


@cli.command()
@click.option("--store-dir", default="data/reflections")
@click.option("--failure-type", default=None, help="Filter by failure type")
@click.option("--max-results", default=10, help="Max results")
def reflections(store_dir: str, failure_type: str | None, max_results: int):
    """Query stored reflections."""
    from packages.memory.reflections.store import ReflectionStore
    from packages.memory.schemas import MemoryQuery

    store = ReflectionStore(store_dir)
    query = MemoryQuery(failure_type=failure_type, max_results=max_results)
    results = store.query(query)

    if not results:
        click.echo("No reflections found.")
        return

    click.echo(f"Found {len(results)} reflection(s):\n")
    for r in results:
        click.echo(f"  [{r.failure_type}] {r.task_id}")
        click.echo(f"    Expected: {r.expected[:80]}")
        click.echo(f"    Observed: {r.observed[:80]}")
        click.echo(f"    Confidence: {r.confidence:.2f}")
        click.echo()


@cli.command("list-envs")
def list_envs():
    """List supported RL / interactive environment adapters and availability."""
    from packages.envs.registry import build_default_registry

    registry = build_default_registry()
    click.echo("Supported environment families:\n")
    for spec in registry.list_all():
        status = "available" if spec.available else f"missing ({spec.import_name})"
        click.echo(f"- {spec.name:10s} [{status}] family={spec.family} local_first={spec.local_first_score}/10")
        if spec.notes:
            click.echo(f"    {spec.notes}")


@cli.command()
@click.option("--config", "-c", default="configs/training/autoresearch.yaml", help="Auto-research config path")
def autoresearch(config: str):
    """Start the auto-research loop."""
    from packages.learning.autoresearch import AutoResearchLoop, ResearchLoopConfig
    from packages.learning.autoresearch.executor import (
        CommandTrainingExecutor,
        CommandEvaluationExecutor,
        DryRunTrainingExecutor,
        DryRunEvaluationExecutor,
    )
    import yaml

    with open(config) as fh:
        raw = yaml.safe_load(fh) or {}
    research = raw.get("research", raw)
    cfg = ResearchLoopConfig(**research)
    if cfg.dry_run:
        training_executor = DryRunTrainingExecutor()
        evaluation_executor = DryRunEvaluationExecutor()
    else:
        training_executor = CommandTrainingExecutor()
        evaluation_executor = CommandEvaluationExecutor()
    loop = AutoResearchLoop(
        cfg,
        training_executor=training_executor,
        evaluation_executor=evaluation_executor,
    )
    report = loop.run()
    click.echo(report.model_dump_json(indent=2))


if __name__ == "__main__":
    cli()

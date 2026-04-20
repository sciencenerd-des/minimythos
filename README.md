# MiniMythos

> Local-first AGI/coding research system built around the [OpenMythos](https://github.com/kyegomez/OpenMythos) recurrent reasoning architecture.

## Overview

Mythos-Agent is an experimental platform for building, training, and evaluating coding agents that use **recurrent-depth reasoning** as their core inference mechanism. The system wraps OpenMythos — a Recurrent-Depth Transformer (RDT) with Prelude → Looped Recurrent Block → Coda architecture — as the backbone for latent iterative reasoning.

### Core Capabilities

| Capability | Description |
|---|---|
| **Recurrent Reasoning** | Configurable-depth latent loops via OpenMythos (Prelude → Recurrent Block × T → Coda) |
| **Coding Agent** | Repo inspection → patch generation → test execution → diagnostics → repair loop |
| **World Model** | Next-state prediction, uncertainty estimation, imagined rollouts for planning |
| **Planner / Search** | Beam search / MCTS over candidate action sequences with policy/value integration |
| **Reflection & Memory** | Episodic, semantic, failure libraries, skill registries, structured reflection records |
| **Continual Learning** | Fast (memory) / Medium (adapter) / Slow (checkpoint-gated) adaptation speeds |
| **Evaluation Harness** | Coding benchmarks, multi-environment RL adapters, ARC-AGI-3 adapter abstraction |

### Design Principles

1. **Local-first on Apple Silicon** — MLX/MLX-LM compatibility, quantized inference, LoRA/QLoRA training
2. **Strong scaffolding over brute-force scale** — Better data, loops, memory, evaluation
3. **Recurrent reasoning is the core** — Observable, controllable depth, auxiliary heads
4. **Continual learning is gated** — Checkpoints promoted only after evaluation gates pass
5. **Generalization over memorization** — Held-out validation, no benchmark leakage
6. **Failure is training signal** — Every failure classified and convertible to reflection
7. **Everything is inspectable** — Versioned configs, saved artifacts, structured logs, reproducible experiments

## Research Targets and Constraints

- **Largest target model tier**: ~2B–4B parameters, with current configs centered on ~3B and ~4B target tiers.
- **Local-first realism**: full dense pretraining from scratch at 4B on a single MacBook is not assumed practical; the platform is designed for quantized inference, PEFT/LoRA post-training, replay-driven continual learning, and resumable curriculum training.
- **Frontier-model comparison policy**: Opus/Mythos/GPT-Pro comparison is an evaluation goal, not a current claim. Any such comparison must be backed by persisted benchmark evidence.

## Supported RL / Interactive Environment Families

The platform now includes a registry and adapter layer for suitable open-source environments:

- **Gymnasium** — classic control and general RL API baseline
- **MiniGrid** — procedural navigation, partial observability, sparse reward
- **BabyAI** — instruction following on top of MiniGrid
- **Crafter** — long-horizon skill acquisition and world modeling
- **Procgen** — procedural train/test generalization
- **TextWorld** — text-based interaction and planning
- **NetHack Learning Environment** — optional hard exploration benchmark
- **ToyGrid** — deterministic internal smoke-test environment

These are optional adapters; heavier families are not installed by default.

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Optional: install core RL environment adapters
pip install -e ".[rl-envs-core]"

# Optional: install heavier RL environment adapters
pip install -e ".[rl-envs-core,rl-envs-extended]"

# Run smoke tests
make test

# Run CLI
mythos --help

# Start the auto-research loop (dry-run by default until live trainers/evaluators are wired)
mythos autoresearch --config configs/training/autoresearch.yaml

# Prepare Colab bundles for memory-heavy pretraining / SFT
make colab-pretrain
make colab-sft
```

## Colab Workflow

A Colab-ready notebook lives at `notebooks/colab_training.ipynb` and is designed to be upload-and-run:

1. Prompt for a repo URL/path only if one is not already configured.
2. Mount Google Drive and pull or clone the repo automatically.
3. Run `scripts/train_stage.py` with the smaller Colab configs in `configs/training/colab_pretrain.yaml` and `configs/training/colab_sft.yaml`.
4. Run live evaluation with `scripts/run_eval.py`.
5. Sync the resulting checkpoint and eval report back into `data/checkpoints/` and `data/artifacts/reports/` via `scripts/colab_sync_artifacts.py`.

The `make colab-pretrain` and `make colab-sft` targets prepare stage-specific bundles under `data/colab/<stage>/`.

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Mythos-Agent Platform                  │
├──────────┬──────────┬──────────┬──────────┬──────────────┤
│  Coding   │  World   │ Planner  │ Memory   │  Learning   │
│  Agent    │  Model   │ /Search  │ System   │  Pipeline   │
├──────────┴──────────┴──────────┴──────────┴──────────────┤
│              OpenMythos Recurrent Core                    │
│   Prelude → [Recurrent Block × T] → Coda                │
│   LTI Injection │ ACT Halting │ MoE FFN │ LoRA Adapters  │
├──────────────────────────────────────────────────────────┤
│        Evaluation Harness │ Telemetry │ Artifacts         │
└──────────────────────────────────────────────────────────┘
```

## Repository Structure

```
mythos-agent/
├── configs/          # Model, training, eval, environment configs
├── docs/             # PRD, Architecture, API contracts, etc.
├── apps/             # Trainer, evaluator, dashboard, CLI
├── packages/
│   ├── core/         # OpenMythos wrapper, recurrent interface, heads
│   ├── coding/       # Repo navigation, patcher, tester, repair loop
│   ├── world/        # Encoder, dynamics, uncertainty, rollout
│   ├── planner/      # Beam search, MCTS, policy, value, stop controller
│   ├── memory/       # Episodic, semantic, reflections, retrieval, skills
│   ├── learning/     # Pretrain, SFT, preference, replay, adapters
│   ├── envs/         # Toy grid + Gymnasium/MiniGrid/BabyAI/Crafter/Procgen/TextWorld/NetHack adapters
│   ├── eval/         # Metrics, scorecards, runners, reports
│   └── telemetry/    # Logging, tracing, artifacts
├── scripts/          # Operational scripts
├── tests/            # Unit, integration, E2E, regression
└── data/             # Raw, processed, trajectories, checkpoints
```

## Documentation

| Document | Description |
|---|---|
| [PRD](docs/PRD.md) | Product requirements and mission |
| [Architecture](docs/Architecture.md) | System architecture and component design |
| [Business Logic](docs/Business_Logic.md) | Core business rules and policies |
| [Project Rules](docs/Project_Rules.md) | Development rules and constraints |
| [API Contracts](docs/API_Contracts.md) | Interface contracts between modules |
| [Data Model](docs/Data_Model.md) | Schemas and data structures |
| [Testing & QA](docs/Testing_QA.md) | Testing strategy and requirements |
| [Implementation Plan](docs/Implementation_Plan.md) | Phased implementation roadmap |
| [Ops Runbook](docs/Ops_Runbook.md) | Operational procedures |
| [Experiment Protocol](docs/Experiment_Protocol.md) | Experiment methodology |
| [Research Directions](docs/Research_Directions.md) | Architecture experiments for the 2B–4B capability regime |

## License

MIT

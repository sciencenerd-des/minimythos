# Architecture — Mythos-Agent System Design

## 1. System Overview

Mythos-Agent is a modular monorepo organized around a central recurrent reasoning core (OpenMythos) with six satellite systems: Coding Agent, World Model, Planner, Memory, Learning, and Evaluation.

```
                         ┌─────────────────┐
                         │   CLI / Trainer  │
                         │   Evaluator      │
                         └────────┬─────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              │                   │                    │
        ┌─────┴─────┐     ┌──────┴──────┐     ┌──────┴──────┐
        │  Coding    │     │   World     │     │  Planner    │
        │  Agent     │     │   Model     │     │  / Search   │
        └─────┬─────┘     └──────┬──────┘     └──────┬──────┘
              │                   │                    │
              └───────────────────┼───────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    │    OpenMythos Core        │
                    │  ┌───────┐  ┌──────────┐  │
                    │  │Prelude│  │ Recurrent │  │
                    │  │       │→ │ Block × T │→ │
                    │  └───────┘  └──────────┘  │
                    │                │           │
                    │           ┌────┴────┐      │
                    │           │  Coda   │      │
                    │           └────┬────┘      │
                    │                │           │
                    │         ┌──────┴──────┐    │
                    │         │   Heads     │    │
                    │         │ LM│Act│Val  │    │
                    │         │ Wld│Hyp│Stop│    │
                    │         └─────────────┘    │
                    └───────────────────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              │                   │                    │
        ┌─────┴─────┐     ┌──────┴──────┐     ┌──────┴──────┐
        │  Memory    │     │  Learning   │     │    Eval     │
        │  System    │     │  Pipeline   │     │   Harness   │
        └───────────┘     └─────────────┘     └─────────────┘
```

## 2. Package Architecture

### 2.1 `packages/core` — OpenMythos Wrapper & Recurrent Interface

**Responsibility**: Wrap the raw OpenMythos PyTorch model and expose a clean, configurable reasoning interface.

```
core/
├── openmythos_wrapper/    # Model loading, device placement, inference
├── recurrent_interface/   # ReasoningSession: prelude → loop → coda lifecycle
└── heads/                 # Additional prediction heads beyond LM logits
```

**Key Interfaces**:
- `MythosModelWrapper`: Loads model, handles device placement, exposes `reason()` and `generate()`
- `ReasoningSession`: Manages a single inference lifecycle with configurable `n_loops`
- `HeadBase`: Abstract base for auxiliary heads (action, value, world-state, hypothesis, stop, patch-score)

### 2.2 `packages/coding` — Coding Agent System

**Responsibility**: Execute the full coding loop: inspect → plan → patch → test → diagnose → repair.

```
coding/
├── repo_nav/      # Repo inspection and context gathering
├── patcher/       # Patch proposal and application
├── tester/        # Test/lint/typecheck execution
├── diagnostics/   # Error parsing and classification
└── repair_loop/   # Orchestrated repair loop with retry bounds
```

**Key Interfaces**:
- `RepoNavigator`: Scans repo structure, gathers relevant context
- `Patcher`: Proposes, applies, and reverts minimal diffs
- `TestRunner`: Executes tests/lint/typecheck, returns structured results
- `DiagnosticsParser`: Classifies failures into typed categories
- `RepairLoop`: Orchestrates the full coding loop with stopping conditions

### 2.3 `packages/world` — World Model System

**Responsibility**: Model environment dynamics, predict outcomes, estimate uncertainty.

```
world/
├── encoder/       # Observation and action encoding
├── dynamics/      # Next-state prediction (latent dynamics model)
├── uncertainty/   # Uncertainty and novelty estimation
├── rollout/       # Imagined rollout execution
└── hypothesis/    # Hypothesis management and revision
```

### 2.4 `packages/planner` — Planning and Search

**Responsibility**: Search over action sequences using world model predictions.

```
planner/
├── beam/           # Beam search over actions
├── mcts/           # Monte Carlo Tree Search
├── policy/         # Policy network integration
├── value/          # Value network integration
└── stop_controller/# Stop/continue/replan decisions
```

### 2.5 `packages/memory` — Reflection and Memory

**Responsibility**: Store, retrieve, and query episodic, semantic, and reflection data.

```
memory/
├── episodic/      # Trajectory storage
├── semantic/      # Concept/strategy storage
├── reflections/   # Structured reflection records
├── retrieval/     # Unified retrieval interface
└── skills/        # Skill registry
```

### 2.6 `packages/learning` — Learning Pipelines

**Responsibility**: Manage training pipelines from pretraining through checkpoint promotion.

```
learning/
├── pretrain/       # Continued pretraining
├── sft/            # Supervised fine-tuning
├── preference/     # Preference/post-training
├── replay/         # Prioritized replay buffer
├── adapters/       # LoRA/QLoRA adapter management
├── autoresearch/   # Experiment loop, monitoring, architecture search
└── checkpointing/  # Checkpoint registry and promotion
```

### 2.7 `packages/envs` — Environments

**Responsibility**: Provide interaction environments for training and evaluation.

```
envs/
├── toy_grid/            # Simple internal smoke-test environment
├── gymnasium_adapter/   # Classic control + generic Gymnasium API wrapper
├── minigrid_adapter/    # Procedural grid reasoning
├── babyai_adapter/      # Instruction following on top of MiniGrid
├── crafter_adapter/     # Open-world skill acquisition
├── procgen_adapter/     # Procedural generalization benchmarks
├── textworld_adapter/   # Text-based interactive planning
├── nethack_adapter/     # Optional hard exploration benchmark
├── coding_gym/          # Code execution sandbox
├── arc_adapter/         # ARC-AGI-3 harness abstraction
└── registry.py          # Environment discovery and optional dependency gating
```

### 2.7.1 Environment Portfolio Rationale

The environment layer deliberately spans multiple kinds of generalization pressure:

- **Gymnasium**: sanity-check RL loops and low-cost debugging
- **MiniGrid / BabyAI**: memory, compositional instructions, sparse reward, partial observability
- **Crafter**: long-horizon skill chains and world-model utility
- **Procgen**: explicit procedural train/test generalization
- **TextWorld**: text interaction, action planning, latent hypothesis revision
- **NetHack (optional)**: hard exploration and long-horizon survival

This is broader than a toy grid world while remaining local-first and open-source.

### 2.8 `packages/eval` — Evaluation Harness

**Responsibility**: Run benchmarks, collect metrics, generate reports.

```
eval/
├── metrics/       # Metric computation
├── scorecards/    # Scorecard aggregation
├── runners/       # Benchmark runners
└── reports/       # Report generation
```

### 2.9 `packages/telemetry` — Logging and Tracing

**Responsibility**: Structured logging, distributed tracing, artifact management.

```
telemetry/
├── logging/       # Structured log setup
├── tracing/       # Execution tracing
└── artifacts/     # Artifact storage and retrieval
```

## 3. Data Flow

### 3.1 Inference Flow

```
Input tokens → MythosModelWrapper.reason()
  → Embedding
  → Prelude layers
  → RecurrentBlock (T loops with ACT halting)
    Each loop: loop_index_emb → norm → attention → MoE FFN → LoRA → LTI injection → ACT check
  → Coda layers
  → Heads (LM logits + optional action/value/world/hypothesis/stop/patch-score)
  → ReasoningResult(output_tokens, head_outputs, loop_metrics)
```

### 3.2 Coding Agent Flow

```
Task → RepoNavigator.scan()
  → Planner.propose_plan(context)
  → Patcher.propose_patch(plan, context)
  → TestRunner.run_all(patch)
  → DiagnosticsParser.parse(results)
  → IF failure:
    → Reflection.create(failure)
    → Memory.store(reflection)
    → RepairLoop.retry(diagnostics, reflection)
  → IF success or max_retries or no_progress:
    → Memory.store(outcome)
    → Return RepairResult
```

### 3.3 Learning Flow

```
Experience → Memory System
  → Fast: reflection.write(), hypothesis.revise(), memory.update()
  → Medium (scheduled): ReplayBuffer.sample() → AdapterTrainer.train() → CandidateCheckpoint
  → Slow (gated): CandidateCheckpoint → EvaluationRunner.evaluate() → IF passes → PromoteCheckpoint
```

## 4. Technology Stack

| Component | Technology | Rationale |
|---|---|---|
| Model | PyTorch + OpenMythos | Core architecture |
| Apple Silicon | MLX / MLX-LM (optional) | Hardware-optimized inference/training |
| Config | YAML + Pydantic | Type-safe configuration |
| Logging | structlog | Structured JSON logging |
| CLI | Click | Command-line interface |
| Testing | pytest | Standard Python testing |
| Serialization | JSON + JSONL | Artifact storage |
| Type checking | mypy | Static analysis |

## 5. Model Tier Strategy

- **Default dev loop**: tiny/small configs for contract testing and algorithm iteration.
- **Main research tier**: ~3B configuration for strongest local-first experimentation.
- **Stretch tier**: ~4B target configuration for quantized inference + PEFT/LoRA post-training.
- **Reality constraint**: the platform is engineered to make these tiers operable locally via recurrence, MLA, MoE sparsity, quantization, replay, and adapter tuning. It does not assume naive dense-from-scratch frontier training on a single laptop.

## 6. Key Design Decisions

1. **Wrapper over Fork**: We wrap OpenMythos rather than forking it. This keeps us compatible with upstream changes while allowing clean extension via heads and hooks.

2. **JSON Artifacts**: All artifacts (reflections, trajectories, evaluations) are stored as JSON/JSONL files. Simple, inspectable, version-control friendly.

3. **Pydantic Schemas**: All data structures use Pydantic models for validation, serialization, and documentation.

4. **Device Abstraction**: The core system auto-detects device (MPS for Apple Silicon, CUDA, CPU) and handles placement.

5. **Three-Speed Learning**: Fast (no weight updates, memory only), Medium (adapter fine-tuning from replay / RL post-training), Slow (checkpoint promotion after evaluation gates).

6. **Frontier Comparison Discipline**: Comparison to Opus/Mythos/GPT-Pro-class systems is a target evaluation program, not a built-in claim. The codebase must preserve evidence-first reporting.

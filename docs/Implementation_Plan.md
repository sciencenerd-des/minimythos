# Implementation Plan — Mythos-Agent Phased Roadmap

> Status note: checkmarks below mean "scaffolded / baseline implementation exists". They do **not** imply the component is research-complete, production-hardened, or benchmark-validated. Model-driven patch generation, rich RL post-training, and frontier-level evaluation remain active work.

## Phase 1: Foundation (Week 1)

**Goal**: Runnable monorepo with configs, logging, CLI, and basic tests.

### Deliverables
- [x] Repo scaffold with complete directory structure
- [x] `pyproject.toml` with all dependencies
- [x] `Makefile` with standard targets
- [x] `.env.example` with all configuration variables
- [x] Base YAML configs (model, training, eval, envs, planner, memory)
- [x] Telemetry package (structured logging, tracing, artifact management)
- [x] CLI skeleton
- [x] All documentation skeletons
- [x] Base Pydantic config models
- [x] Unit test for every config model

### Verification
```bash
make install
make test-unit
make lint
```

## Phase 2: OpenMythos Integration (Week 2)

**Goal**: Working wrapper around OpenMythos with configurable loops and heads.

### Deliverables
- [x] `MythosModelWrapper`: load, reason, generate
- [x] `ReasoningSession`: prelude → loops → coda lifecycle
- [x] Configurable `n_loops` at inference
- [x] Auxiliary head interface and implementations:
  - Stop/continue head
  - Action head
  - Value head
- [x] Loop metrics collection (spectral radius, ACT distribution)
- [x] Device auto-detection (MPS/CUDA/CPU)
- [x] Unit tests for all components
- [x] Smoke test: forward pass + generate

### Verification
```bash
python -m pytest tests/unit/core/ -v
python scripts/smoke_model.py
```

## Phase 3: Coding Agent Loop (Week 3)

**Goal**: Functional coding loop that can inspect, patch, test, and repair.

### Deliverables
- [x] `RepoNavigator`: file tree scanning, context gathering
- [x] `Patcher`: diff generation, application, reversion
- [x] `TestRunner`: subprocess-based test/lint execution
- [x] `DiagnosticsParser`: error parsing, failure classification
- [x] `RepairLoop`: full loop with retry bounds and stopping conditions
- [x] Sample Python repo fixture with known bugs
- [x] Integration tests for full coding loop
- [x] Reflection creation on every failure

### Verification
```bash
python -m pytest tests/unit/coding/ tests/integration/test_coding_loop.py -v
```

## Phase 4: Reflection + Memory (Week 4)

**Goal**: Persistent memory system with reflection, retrieval, and skill management.

### Deliverables
- [x] Reflection schema and serialization
- [x] Failure classification taxonomy
- [x] Episodic memory store (JSONL-backed)
- [x] Semantic memory store
- [x] Skill registry
- [x] Retrieval pipeline with query interface
- [x] Memory integration into coding loop
- [x] Unit and integration tests

### Verification
```bash
python -m pytest tests/unit/memory/ tests/integration/test_memory_pipeline.py -v
```

## Phase 5: World Model + Planner (Week 5-6)

**Goal**: Basic world model and planning system for imagined rollouts.

### Deliverables
- [x] Observation and action schemas
- [x] Simple latent dynamics model
- [x] Uncertainty estimator
- [x] Imagined rollout API
- [x] Beam search planner
- [ ] MCTS planner (current status: beam search implemented; MCTS pending)
- [x] Stop/replan controller
- [x] Integration with coding loop for plan generation

### Verification
```bash
python -m pytest tests/unit/world/ tests/unit/planner/ -v
```

## Phase 6: Learning Pipelines (Week 7-8)

**Goal**: Training pipelines with replay, adapters, and checkpoint management.

### Deliverables
- [ ] Continued pretraining data pipeline (schemas/config path only; trainer pending)
- [ ] SFT pipeline (schemas/config path only; trainer pending)
- [x] Replay buffer with prioritized sampling
- [ ] LoRA/QLoRA adapter management (config path present; trainer integration pending)
- [x] Checkpoint registry with evaluation gates
- [~] Training configs scaffolded; full trainer scripts pending
- [x] RL post-training curriculum config over multiple open-source environments
- [x] Auto-research loop control plane (dry-run startable; live executors pending)
- [x] Unit tests for implemented learning components

### Verification
```bash
python scripts/train_sft.py --config configs/training/sft_default.yaml
python -m pytest tests/unit/learning/ -v
```

## Phase 7: Evaluation System (Week 9)

**Goal**: Comprehensive evaluation harness with multiple benchmark adapters.

### Deliverables
- [ ] Coding benchmark runner (metrics/report pieces exist; full runner pending)
- [x] Toy grid environment
- [x] Open-source environment adapter registry (Gymnasium, MiniGrid, BabyAI, Crafter, Procgen, TextWorld, optional NetHack)
- [ ] ARC-AGI-3 adapter abstraction (directory scaffold exists; implementation pending)
- [x] Metric computation (baseline coding metrics implemented; others pending expansion)
- [ ] Scorecard aggregation
- [x] Report generation (JSON)
- [x] Comparison utilities
- [ ] Full evaluation integration tests

### Verification
```bash
python scripts/run_eval.py --config configs/eval/default.yaml
python -m pytest tests/unit/eval/ -v
```

## Phase 8: Hardening (Week 10+)

**Goal**: Production-grade reliability and Apple Silicon optimization.

### Deliverables
- [ ] Regression test suite
- [ ] Reproducibility verification
- [ ] Experiment templates
- [ ] MLX integration (where practical)
- [ ] Performance profiling on Apple Silicon
- [ ] Memory usage optimization
- [ ] Documentation final review

### Verification
```bash
make test
make lint
python scripts/run_benchmark.py --full
```

## Dependency Map

```
Phase 1 (Foundation)
  ↓
Phase 2 (OpenMythos)
  ↓
Phase 3 (Coding Agent) ← depends on Phase 2
  ↓
Phase 4 (Memory) ← depends on Phase 3
  ↓
Phase 5 (World Model + Planner) ← depends on Phase 2, Phase 4
  ↓
Phase 6 (Learning) ← depends on Phase 2, Phase 4, Phase 5
  ↓
Phase 7 (Evaluation) ← depends on Phase 3, Phase 5, Phase 6
  ↓
Phase 8 (Hardening) ← depends on all
```

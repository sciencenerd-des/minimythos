# PRD — Mythos-Agent Product Requirements Document

## 1. Product Mission

Build **Mythos-Agent**: a local-first experimental platform for coding-agent training, recurrent reasoning, world-model-based planning, continual learning, and ARC-AGI-3-compatible evaluation, optimized for MacBook Pro Apple Silicon.

## 2. Target User

Research engineers and scientists working on:
- Coding-agent autonomy and reliability
- Recurrent-depth reasoning (looped transformers)
- World-model learning from interaction traces
- Continual learning without catastrophic forgetting
- Generalization on novel, held-out tasks

## 3. Core Product Requirements

### 3.1 OpenMythos Core Integration (P0)
- Wrap OpenMythos as the recurrent inference engine
- Expose Prelude → Recurrent Loop → Coda as a configurable reasoning interface
- Support configurable `n_loops` at inference time (depth extrapolation)
- Support extra prediction heads: action, value, world-state, hypothesis, stop/continue, patch-scoring
- Observe and log recurrent loop dynamics (ACT halting, spectral radius, loop embeddings)

### 3.2 Coding Agent System (P0)
- Repo inspection and context gathering
- Code patch generation with minimal-diff preference
- Test execution (unit/integration)
- Lint/typecheck execution
- Compiler/runtime error parsing and diagnostics
- Structured repair loop with max-retry bounds
- Regression detection
- Never invent passing results or suppress failures

### 3.3 World Model System (P1)
- Encode observations and action histories
- Predict next state / latent next state
- Estimate uncertainty and novelty
- Support imagined rollouts for planning
- Detect model mismatch (predicted vs actual divergence)

### 3.4 Planner and Search (P1)
- Beam search and/or MCTS over candidate action sequences
- Policy/value integration from model heads
- Hypothesis-aware planning
- Stop/continue reasoning policy
- Obstruction-triggered replanning

### 3.5 Reflection and Memory (P0)
- Episodic memory (trajectory storage)
- Semantic memory (concept/strategy storage)
- Failure library (classified failures)
- Skill registry (reusable strategies)
- Structured reflection records (JSON schema)
- Retrieval pipeline for prior failures, priors, reusable strategies

### 3.6 Learning System (P1)
- Continued pretraining data pipeline
- SFT pipeline (coding trajectories, reflection examples)
- Preference/post-training pipeline
- RL/post-training pipeline over multiple open-source interactive environments
- Replay buffer with prioritized sampling
- Adapter fine-tuning (LoRA/QLoRA)
- Candidate checkpoint registry with evaluation-gated promotion

### 3.6.1 Model Tier Targets
- Development tiers: tiny / small / medium for local iteration
- Research tier: ~3B target config for strongest local-first experimentation
- Stretch tier: ~4B target config for quantized inference + PEFT post-training
- No claim of Opus/Mythos/GPT-Pro parity without persisted benchmark evidence

### 3.7 Evaluation Harness (P0)
- Coding benchmarks (task success, test pass rate, patch size)
- Open-source interactive environments via adapter registry:
  - Gymnasium
  - MiniGrid
  - BabyAI
  - Crafter
  - Procgen
  - TextWorld
  - optional NetHack Learning Environment
- ARC-AGI-3 adapter/harness abstraction
- Solve rate, efficiency, generalization, recovery metrics
- Report generation with persisted evidence
- No benchmark treated as passed without persisted evidence

## 4. Non-Functional Requirements

### 4.1 Apple Silicon Optimization
- MLX / MLX-LM compatibility where practical
- Quantized inference support
- LoRA / QLoRA adapter-style training
- No multi-node distributed training assumption
- Efficient artifact storage on local disk

### 4.2 Reliability
- All experiments reproducible from config + seed
- All artifacts versioned and persisted
- Structured logging throughout
- Resumable training and evaluation

### 4.3 Testability
- Every module testable in isolation
- Unit, integration, E2E, and regression test layers
- Deterministic fixtures where possible
- Contract tests for all interfaces

### 4.4 Extensibility
- Plugin-style adapter for new environments
- Configurable heads without core changes
- Pluggable retrieval and memory backends
- New evaluation benchmarks via adapter pattern

## 5. Success Metrics

| Metric | Target |
|---|---|
| Smoke test pass rate | 100% |
| OpenMythos wrapper integration | Forward + generate working |
| Coding loop smoke test | At least one full repair cycle |
| Reflection schema compliance | All fields populated on failure |
| Memory retrieval recall | >90% for exact context match |
| Eval harness | At least 2 benchmark adapters working |
| Documentation coverage | All modules documented |

## 6. Out of Scope (Initial Release)

- Distributed training across multiple machines
- Production deployment / serving infrastructure
- GUI dashboard (CLI-first)
- Real-time collaborative editing
- Cloud GPU integration (local-only initially)

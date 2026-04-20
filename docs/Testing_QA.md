# Testing & QA — Mythos-Agent Test Strategy

## 1. Testing Philosophy

Every module must be testable in isolation. Every interface must have contract tests. Every bug fix must include a regression test. All tests must be deterministic where possible.

## 2. Test Layers

### 2.1 Unit Tests (`tests/unit/`)
- Test individual functions and classes in isolation
- Mock all external dependencies
- Use deterministic fixtures
- Must pass in <30 seconds total

```
tests/unit/
├── core/           # MythosModelWrapper, ReasoningSession, Heads
├── coding/         # RepoNavigator, Patcher, TestRunner, DiagnosticsParser, RepairLoop
├── world/          # WorldModel, UncertaintyEstimator, RolloutEngine
├── planner/        # BeamSearch, MCTS, Policy, Value, StopController
├── memory/         # MemoryStore, Reflection, Retrieval
├── learning/       # ReplayBuffer, AdapterTrainer, CheckpointRegistry
├── eval/           # MetricComputation, ScorecardAggregation, ReportGeneration
└── envs/           # ToyGrid, CodingGym, ARCAdapter
```

### 2.2 Integration Tests (`tests/integration/`)
- Test interactions between 2+ modules
- Use real file system where practical
- May use small model instances
- Must pass in <5 minutes total

Key integration tests:
- Coding loop: RepoNavigator + Patcher + TestRunner + DiagnosticsParser + RepairLoop
- Memory pipeline: Reflection creation → Memory store → Retrieval
- Learning pipeline: ReplayBuffer sampling → Adapter training → Checkpoint registration
- Eval pipeline: Task loading → Model inference → Metric computation → Report

### 2.3 End-to-End Tests (`tests/end_to_end/`)
- Full workflow smoke tests
- Use minimal but real configurations
- Must pass in <15 minutes total

Key E2E tests:
- Full coding agent loop on a known task
- Training + evaluation cycle
- Memory-augmented reasoning session

### 2.4 Regression Tests (`tests/regression/`)
- Tests for specific bugs that were fixed
- Named after the issue/bug they prevent
- Never delete regression tests

## 3. Test Fixtures

### 3.1 Model Fixtures
- `mythos_tiny`: Minimal config (dim=64, vocab=256, 1 prelude, 1 coda, 2 loop iters, 4 experts)
- `mythos_small`: Small config (dim=256, vocab=1000, 1 prelude, 1 coda, 4 loop iters, 8 experts)

### 3.2 Coding Fixtures
- `sample_python_repo/`: Simple Python repo with known bugs
- `sample_test_results/`: Pre-recorded test/lint/typecheck output
- `sample_patches/`: Known-good and known-bad patches

### 3.3 Memory Fixtures
- `sample_reflections/`: Pre-built reflection objects
- `sample_trajectories/`: Pre-built trajectory records

## 4. Coverage Requirements

| Module | Target Coverage |
|---|---|
| `packages/core` | ≥80% |
| `packages/coding` | ≥80% |
| `packages/memory` | ≥85% |
| `packages/learning` | ≥75% |
| `packages/eval` | ≥80% |
| `packages/world` | ≥70% |
| `packages/planner` | ≥70% |
| `packages/envs` | ≥75% |

## 5. CI Pipeline

```bash
# Fast (every commit)
make test-unit

# Medium (PR merge)
make test-integration

# Full (nightly / release)
make test
make lint
```

## 6. Test Naming Convention

```
test_{module}_{scenario}_{expected_outcome}

Examples:
- test_diagnostics_parser_failing_test_output_classified_correctly
- test_repair_loop_max_retries_stops_on_limit
- test_memory_store_reflection_retrievable_by_failure_type
- test_checkpoint_registry_reject_candidate_on_regression
```

## 7. Assertion Standards

1. Every test must have a clear assertion, not just "runs without error"
2. Use descriptive assertion messages
3. Test both happy path and error cases
4. Test edge cases (empty input, boundary values, None/null)
5. Never use `assertTrue(True)` or equivalent no-ops

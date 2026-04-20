# Data Model — Mythos-Agent Schemas and Data Structures

## 1. Core Data Types

### 1.1 ReasoningResult

```json
{
  "logits_shape": [2, 16, 32000],
  "head_outputs": {
    "action": {"shape": [2, 16, 10]},
    "value": {"shape": [2, 16, 1]},
    "stop": {"shape": [2, 16, 2]}
  },
  "loop_metrics": {
    "spectral_radius_max": 0.8234,
    "act_halt_distribution": [0.1, 0.3, 0.4, 0.2],
    "mean_loops_used": 3.2,
    "token_count": 16,
    "n_loops_executed": 4
  }
}
```

### 1.2 Reflection (Core Failure Signal)

```json
{
  "reflection_id": "ref_20260420_abc123",
  "task_id": "task_fix_null_ptr",
  "attempt_id": "att_001",
  "timestamp": "2026-04-20T14:30:00Z",
  "context_hash": "sha256:a1b2c3...",
  "failure_type": "failing_test",
  "expected": "All tests pass after null-check addition",
  "observed": "test_parse() fails with AssertionError: expected 5, got None",
  "root_cause_hypothesis": "The null-check prevented the parse but didn't handle the empty case",
  "invalidated_hypotheses": ["Adding null-check alone fixes the issue"],
  "supported_hypotheses": ["Need to handle empty input case separately"],
  "repair_candidates": [
    "Add explicit empty-input handler before null-check",
    "Change default return value from None to empty list"
  ],
  "future_guardrail": "When fixing null-pointer issues, always check for empty/missing input cases",
  "confidence": 0.75,
  "evidence": [
    "test_parse failed with None return",
    "Input was empty string not null"
  ]
}
```

### 1.3 Trajectory (Episodic Memory)

```json
{
  "trajectory_id": "traj_20260420_def456",
  "task_id": "task_fix_null_ptr",
  "timestamp": "2026-04-20T14:25:00Z",
  "steps": [
    {
      "step": 1,
      "type": "inspect",
      "input": {"repo_path": "/path/to/repo", "files": ["src/parser.py"]},
      "output": {"context": "File has parse() method with no null check"},
      "duration_ms": 150
    },
    {
      "step": 2,
      "type": "plan",
      "input": {"context": "..."},
      "output": {"plan": "Add null check to parse() method"},
      "duration_ms": 2000
    },
    {
      "step": 3,
      "type": "patch",
      "input": {"plan": "...", "file": "src/parser.py"},
      "output": {"diff": "--- a/src/parser.py\n+++ b/src/parser.py\n...", "confidence": 0.8},
      "duration_ms": 500
    },
    {
      "step": 4,
      "type": "test",
      "input": {"repo_path": "/path/to/repo"},
      "output": {"passed": 3, "failed": 1, "errors": ["test_parse: AssertionError"]},
      "duration_ms": 1200
    }
  ],
  "outcome": "failure",
  "final_status": "repeated_no_progress",
  "total_duration_ms": 3850,
  "reflections": ["ref_20260420_abc123"]
}
```

### 1.4 Skill (Skill Registry)

```json
{
  "skill_id": "skill_null_check_pattern",
  "name": "Null-Check Pattern for Python",
  "description": "Add null/None checks before accessing potentially empty values",
  "applicability": {
    "languages": ["python"],
    "failure_types": ["failing_test", "syntax_or_compile_failure"],
    "patterns": ["AttributeError", "NoneType", "null pointer"]
  },
  "steps": [
    "Identify the variable causing the null reference",
    "Check if the variable can be empty/None before the access point",
    "Add appropriate guard clause",
    "Handle the empty/None case explicitly"
  ],
  "verification_count": 15,
  "success_rate": 0.87,
  "last_used": "2026-04-20T14:30:00Z"
}
```

## 2. Configuration Schemas

### 2.1 ModelConfig

```yaml
model:
  name: mythos_small
  device: auto                    # auto | cpu | mps | cuda
  dtype: float32                  # float32 | float16

  mythos:
    vocab_size: 32000
    dim: 256
    n_heads: 8
    n_kv_heads: 4
    max_seq_len: 512
    max_loop_iters: 4
    prelude_layers: 1
    coda_layers: 1
    attn_type: gqa                # gqa | mla
    n_experts: 8
    n_shared_experts: 1
    n_experts_per_tok: 2
    expert_dim: 64
    lora_rank: 8
    act_threshold: 0.99

  heads:
    action: { enabled: false, num_actions: 10 }
    value: { enabled: false }
    world_state: { enabled: false, latent_dim: 64 }
    hypothesis: { enabled: false, num_hypotheses: 5 }
    stop: { enabled: true }
    patch_score: { enabled: false }
```

### 2.2 TrainingConfig

```yaml
training:
  pipeline: sft                   # pretrain | sft | preference | adapter
  seed: 42

  data:
    train_manifest: data/processed/train_manifest.jsonl
    val_manifest: data/processed/val_manifest.jsonl
    max_samples: null

  optimization:
    learning_rate: 1.0e-4
    weight_decay: 0.01
    batch_size: 4
    gradient_accumulation_steps: 4
    max_grad_norm: 1.0
    scheduler: cosine
    warmup_steps: 100

  loops:
    n_loops_train: 4
    n_loops_eval: 8

  adapter:
    enabled: false
    method: lora                   # lora | qlora
    rank: 8
    alpha: 16.0
    target_modules: ["q_proj", "v_proj"]

  checkpointing:
    save_every_steps: 500
    keep_last_n: 3
    eval_before_save: true

  logging:
    log_every_steps: 10
    eval_every_steps: 200
    artifact_dir: data/artifacts
```

### 2.3 RepairLoopConfig

```yaml
repair_loop:
  max_retries: 10
  no_progress_threshold: 3         # consecutive no-progress attempts before stop
  unsafe_confidence_threshold: 0.3 # stop if confidence drops below this
  prefer_minimal_diff: true
  max_diff_lines: 50
  add_regression_tests: true
```

### 2.4 EvalConfig

```yaml
eval:
  name: coding_benchmark_v1
  seed: 42
  benchmarks:
    - type: coding
      tasks_dir: data/raw/coding_tasks
      timeout_per_task_seconds: 300
    - type: toy_grid
      num_episodes: 100
      max_steps: 200
    - type: arc
      dataset_dir: data/raw/arc_tasks
      max_attempts: 3
  metrics:
    - task_success_rate
    - test_pass_rate
    - patch_size_mean
    - attempts_to_success_mean
    - no_progress_rate
    - regression_count
  report:
    output_dir: data/artifacts/reports
    format: json
```

## 3. Artifact Naming Convention

| Artifact Type | Pattern | Example |
|---|---|---|
| Reflection | `reflection_{timestamp}_{id}.json` | `reflection_20260420_abc123.json` |
| Trajectory | `trajectory_{timestamp}_{id}.jsonl` | `trajectory_20260420_def456.jsonl` |
| Checkpoint | `checkpoint_{timestamp}_{id}/` | `checkpoint_20260420_ckpt001/` |
| Eval Report | `eval_{benchmark}_{timestamp}.json` | `eval_coding_v1_20260420.json` |
| Training Run | `train_{pipeline}_{timestamp}/` | `train_sft_20260420/` |
| Replay Sample | `replay_{priority_bucket}_{hash}.json` | `replay_high_a1b2c3.json` |

# Experiment Protocol — Mythos-Agent Experiment Methodology

## 1. Experiment Lifecycle

Every experiment follows this lifecycle:
1. **Design**: Define hypothesis, metrics, and expected outcomes
2. **Configure**: Create versioned config with all parameters
3. **Execute**: Run with fixed seed, log all artifacts
4. **Analyze**: Compute metrics, compare against baselines
5. **Report**: Persist results with full provenance
6. **Decide**: Promote, iterate, or abandon with documented rationale

## 2. Experiment Configuration

Every experiment must be fully described by a config file. Configs must include:
- Unique experiment ID
- Hypothesis description
- All hyperparameters (no hidden defaults)
- Data paths (train/val/test)
- Evaluation criteria
- Seed for reproducibility
- Expected runtime

## 3. Reproducibility Requirements

### 3.1 Mandatory Elements
- Fixed random seed (recorded in config)
- Config file versioned in git
- Data manifest with file hashes
- Git commit hash recorded at experiment start
- Hardware/driver info recorded

### 3.2 Artifact Checklist
- [ ] Config YAML
- [ ] Input data manifests with hashes
- [ ] Training metrics log (JSONL)
- [ ] Evaluation results
- [ ] Final model checkpoint (if training)
- [ ] Git commit hash
- [ ] Hardware summary
- [ ] Timing information

## 4. Evaluation Protocol

### 4.1 Held-Out Evaluation
- Evaluation data must NEVER appear in training data
- Evaluation data must be fixed before experiment starts
- No manual tuning after seeing evaluation results

### 4.2 Comparison Protocol
When comparing configurations A vs B:
1. Run both on identical evaluation set
2. Record all metrics, not just the best one
3. Statistical significance test if applicable
4. Report both mean and variance

### 4.3 Checkpoint Promotion Criteria
A checkpoint can be promoted only if:
1. It scores ≥ previous promoted checkpoint on ALL held-out metrics
2. It improves on at least one target metric
3. No regression on previously passing tasks
4. Results are persisted and reproducible

## 5. Experiment Types

### 5.1 Model Architecture Experiments
- Vary: model config (dim, heads, experts, loops)
- Control: training data, training config
- Metric: eval scores, parameter count, inference time

### 5.2 Training Pipeline Experiments
- Vary: pipeline type, learning rate, schedule, batch size
- Control: model config, evaluation data
- Metric: training loss curve, eval scores

### 5.3 Coding Agent Experiments
- Vary: repair loop config, memory retrieval, planner
- Control: task set, model checkpoint
- Metric: task success rate, attempts to success, patch quality

### 5.4 Continual Learning Experiments
- Vary: replay strategy, adapter config, promotion criteria
- Control: model, task sequence, evaluation set
- Metric: forward transfer, backward transfer, forgetting rate

## 6. Experiment Naming Convention

```
{category}_{variation}_{date}_{run_id}

Examples:
- arch_mla_vs_gqa_20260420_r001
- train_sft_lr3e4_20260420_r001
- agent_repair_v2_20260420_r001
- continual_lora_rank8_20260420_r001
```

## 7. Anti-Patterns (Forbidden)

1. **Cherry-picking**: Reporting only the best run without disclosing others
2. **Metric shopping**: Trying many metrics and reporting only favorable ones
3. **Contamination**: Using evaluation data in training (even indirectly)
4. **Post-hoc hypothesizing**: Claiming you hypothesized a result you only noticed after seeing it
5. **Silent failure**: Not reporting failed experiments
6. **Overfitting to eval**: Repeatedly tuning against the same evaluation set

# Ops Runbook — Mythos-Agent Operational Procedures

## 1. Initial Setup

```bash
# Clone and setup
cd ~/Developer/Workspace
git clone <repo-url> mythos-agent
cd mythos-agent

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
make dev

# Configure environment
cp .env.example .env
# Edit .env as needed

# Verify installation
make test-unit
```

## 2. Running Experiments

### 2.1 Model Smoke Test
```bash
python scripts/smoke_model.py --config configs/model/mythos_tiny.yaml
```

### 2.2 Training Run
```bash
python scripts/train.py \
  --config configs/training/sft_default.yaml \
  --model-config configs/model/mythos_small.yaml
```

### 2.3 Evaluation Run
```bash
python scripts/run_eval.py \
  --config configs/eval/default.yaml \
  --checkpoint data/checkpoints/latest
```

### 2.4 Full Coding Loop Test
```bash
python scripts/run_coding_task.py \
  --repo-path /path/to/test/repo \
  --task "Fix the null pointer error in parser.py"
```

## 3. Data Management

### 3.1 Artifact Locations
| Data Type | Default Path | Notes |
|---|---|---|
| Raw data | `data/raw/` | Source datasets |
| Processed data | `data/processed/` | Transformed for training |
| Trajectories | `data/trajectories/` | Agent interaction records |
| Reflections | `data/reflections/` | Failure analysis records |
| Replay buffer | `data/replay/` | Prioritized replay samples |
| Checkpoints | `data/checkpoints/` | Model checkpoints |
| Reports | `data/artifacts/reports/` | Evaluation reports |
| Logs | `data/logs/` | Structured logs |

### 3.2 Cleanup
```bash
# Remove stale logs (older than 30 days)
find data/logs -name "*.jsonl" -mtime +30 -delete

# Remove rejected checkpoints
python scripts/cleanup_checkpoints.py --status rejected
```

## 4. Troubleshooting

### 4.1 Model OOM on Apple Silicon
- Reduce `batch_size` in training config
- Enable `gradient_accumulation_steps` to compensate
- Reduce `dim` in model config
- Use `dtype: float16`

### 4.2 Training Divergence
- Check spectral radius: should be < 1.0
- Reduce `learning_rate`
- Increase `warmup_steps`
- Check data quality in training manifest

### 4.3 Coding Loop Not Progressing
- Check diagnostics parsing is correct
- Verify test runner can find test files
- Check reflection classification accuracy
- Review memory retrieval relevance

### 4.4 Checkpoint Promotion Failing
- Verify held-out evaluation is fair (no train/test overlap)
- Check if regression is genuine or flaky test
- Review evaluation config for correct thresholds

## 5. Monitoring

### 5.1 Key Metrics to Watch
- Training loss trajectory
- Evaluation scorecard trends
- Checkpoint promotion rate
- Coding task success rate
- Memory store growth
- Replay buffer utilization

### 5.2 Log Locations
- Training: `data/logs/train_{pipeline}_{timestamp}.jsonl`
- Evaluation: `data/logs/eval_{benchmark}_{timestamp}.jsonl`
- Agent: `data/logs/agent_{timestamp}.jsonl`

## 6. Emergency Procedures

### 6.1 Rollback Checkpoint
```bash
python scripts/rollback_checkpoint.py --to <checkpoint_id>
```

### 6.2 Clear Corrupted Memory
```bash
# Backup first
cp -r data/reflections data/reflections_backup
# Validate all reflection files
python scripts/validate_artifacts.py --type reflections
```

### 6.3 Reset Training State
```bash
# Remove all checkpoints except promoted
python scripts/cleanup_checkpoints.py --keep-status promoted
```

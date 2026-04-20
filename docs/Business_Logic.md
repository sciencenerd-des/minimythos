# Business Logic — Mythos-Agent Core Rules and Policies

## 1. Coding Agent Rules

### 1.1 Repair Loop Policy
- Maximum retry count: configurable, default 10
- Stop conditions: success, max retries, low-confidence unsafe state, repeated no-progress (≥3 consecutive attempts with same error class)
- Every attempt must produce structured diagnostics
- Every attempt must produce a reflection object (success or failure)

### 1.2 Patch Policy
- Prefer minimal diffs (measured by line count)
- Every patch must be grounded in observed diagnostics
- Never rewrite large portions without justification in the plan
- Every patch must include a human-readable explanation
- Failed patches must be reverted before retry

### 1.3 Integrity Rules (Non-Negotiable)
- Never invent passing test results
- Never claim a fix without execution evidence
- Never suppress failure information
- Never fabricate benchmark scores
- All claims must be backed by persisted artifacts

## 2. Failure Classification System

### 2.1 Failure Types
| Type | Description | Signal Source |
|---|---|---|
| `syntax_or_compile_failure` | Code does not parse or compile | Compiler/linter output |
| `failing_test` | One or more tests fail | Test runner output |
| `wrong_world_model` | Predicted outcome does not match actual | World model divergence |
| `wrong_plan` | Planned approach is fundamentally flawed | Repeated failure on same approach |
| `tool_misuse` | Incorrect tool/API usage | Execution errors |
| `retrieval_failure` | Retrieved context is irrelevant or missing | Memory retrieval scores |
| `repeated_no_progress` | Multiple attempts yield no improvement | Attempt history comparison |
| `invalid_assumption` | Assumption about codebase is wrong | Context analysis |
| `unsafe_patch` | Patch introduces regressions | Regression test results |
| `environment_mismatch` | Environment differs from expectations | Runtime errors |

### 2.2 Failure → Reflection Pipeline
Every failure must produce a reflection object with:
- Task and attempt identifiers
- Failure classification
- Expected vs observed behavior
- Root cause hypothesis
- Supported and invalidated hypotheses
- Repair candidates
- Future guardrails
- Confidence score
- Supporting evidence

## 3. Continual Learning Policy

### 3.1 Three-Speed Adaptation

**Fast Adaptation (Every Interaction)**
- Memory write: store trajectory, outcome, context
- Reflection write: create structured reflection object
- Hypothesis revision: update active hypotheses
- Search-policy adjustment: update beam/MCTS parameters
- NO weight updates

**Medium Adaptation (Scheduled, e.g., Nightly)**
- Sample from replay buffer (prioritized by error pattern frequency and recovery success)
- Fine-tune LoRA/QLoRA adapters
- Validate on held-out subset
- Register candidate checkpoint
- Do NOT promote to production

**Slow Adaptation (Evaluation-Gated)**
- Candidate checkpoint must pass evaluation gate:
  1. Held-out task performance ≥ previous checkpoint
  2. No regression on previously passing tasks
  3. Improvement on target metrics
- If passes: promote checkpoint, tag with version, keep rollback path
- If fails: discard or demote, log reasoning

### 3.2 Replay Buffer Policy
- Prioritize: repeated error patterns, successful recoveries, hard negatives
- Never allow benchmark test data into replay buffer
- Partition: training samples must not overlap with evaluation samples
- Maximum buffer size: configurable, FIFO eviction

### 3.3 Checkpoint Promotion Rules
1. Candidate must be evaluated on held-out benchmark suite
2. Score must be ≥ previous promoted checkpoint (no regression)
3. At least one target metric must improve
4. Results must be persisted as artifacts
5. Rollback path must be maintained (previous N checkpoints retained)
6. Promotion must be logged with timestamp, scores, and commit hash

## 4. Memory and Retrieval Policy

### 4.1 Memory Types
- **Episodic**: Full trajectory of coding attempts (input → plan → patch → result → reflection)
- **Semantic**: Extracted concepts, strategies, patterns (e.g., "null-check pattern fixes NPE in Java")
- **Failure Library**: Classified failures with root cause hypotheses and resolutions
- **Skill Registry**: Verified reusable strategies with applicability conditions

### 4.2 Retrieval Priority
1. Exact context match (same repo, same file type, same error class)
2. Similar error class with similar context
3. Same strategy applied to different context
4. General strategy for the failure type

### 4.3 Memory Hygiene
- Episodic memory has configurable TTL and max size
- Semantic memory is periodically consolidated from episodic
- Failure library entries are validated against new evidence
- Skill registry entries require minimum verification count

## 5. World Model Policy

### 5.1 Uncertainty Thresholds
- Low uncertainty (<0.2): Trust prediction, proceed with plan
- Medium uncertainty (0.2-0.5): Proceed with caution, add monitoring
- High uncertainty (>0.5): Flag for replanning, trigger reflection

### 5.2 Mismatch Detection
- If predicted outcome diverges from actual beyond threshold → create reflection
- If high uncertainty on multiple consecutive steps → trigger replanning
- If repeated wrong assumptions → invalidate hypothesis, update failure library

## 6. Evaluation Policy

### 6.1 Evaluation Integrity
- No benchmark-specific shortcuts in evaluation code
- No answer smuggling into training data
- All results persisted with timestamps and config hashes
- Evaluation must be reproducible from config + seed + data

### 6.2 Metrics Requirements
- Coding: task success rate, test pass rate, regression count, patch size, attempts to success, runtime cost, no-progress rate
- World model: next-state prediction quality, calibration, uncertainty usefulness, mismatch detection rate
- Continual learning: improvement after adaptation, forgetting on held-out, replay usefulness, checkpoint promotion validity
- ARC-style: solve rate, action efficiency, transfer, obstruction recovery, sample efficiency, held-out generalization

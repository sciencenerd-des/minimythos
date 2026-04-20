# Research Directions — Packing Capability into the 2B–4B Mythos-Agent Regime

## Scope

This note records concrete research levers for pushing Mythos-Agent toward the strongest possible 2B–4B recurrent model under local-first constraints.

This is **not** a claim of current frontier parity. It is the architecture/search agenda for getting the most intelligence per parameter and per FLOP.

## Primary Objective

Maximize generalization, planning depth, coding repair reliability, and interactive adaptation in a **~3B main tier** and **~4B stretch tier** using:

- recurrent depth rather than only static depth,
- MLA / KV compression for context efficiency,
- sparse MoE capacity where it pays off,
- adapter-based post-training,
- memory/replay/reflection before weight updates,
- strong evaluation gates.

## High-Value Architecture Levers

### 1. Recurrent Depth Scheduling
Use train-time loop curricula and test-time depth extrapolation.

Experiments:
- fixed loops vs sampled loops during training
- curriculum from 4 → 8 → 12 loops
- explicit stop-head supervision vs pure ACT
- per-task loop budgets for coding vs interactive envs

Why it matters:
- depth can buy more compositional reasoning than just widening the model
- local-first setup benefits from reusing parameters rather than scaling dense depth

### 2. Loop Differentiation
Preserve weight sharing but allow distinct functional phases across loops.

Experiments:
- loop-index embedding strength / dimensionality
- per-loop low-rank adapters
- learned phase embeddings shared across tasks
- auxiliary losses on early vs late loop hidden states

Why it matters:
- pure recurrence can under-specialize if every loop behaves too similarly

### 3. Auxiliary Heads as Training Scaffolding
Use extra heads not just for inference but as structured learning signals.

Priority heads:
- action head
- value head
- stop/continue head
- patch score head
- world-state prediction head
- hypothesis head

Why it matters:
- a 3B model gets more usable structure if internal states are trained to support decisions, not only token prediction

### 4. Sparse Capacity in the Recurrent Block
Put MoE capacity where iterative reasoning happens, not everywhere.

Experiments:
- number of experts vs expert width
- shared experts count
- routed top-k = 2 vs 4
- MoE only in recurrent block vs recurrent + coda

Why it matters:
- increases breadth without paying dense compute on every token

### 5. World-Model-Coupled Post-Training
Train on trajectories where the model must predict next latent state, uncertainty, and mismatch.

Experiments:
- latent next-state loss
- uncertainty calibration loss
- mismatch-detection auxiliary classification
- imagined rollout consistency loss

Why it matters:
- coding repair and ARC-style tasks both benefit from “what happens if I do this next?” competence

### 6. Reflection-Conditioned Continual Learning
Most failures should first improve memory, hypotheses, and replay, not weights.

Experiments:
- reflection retrieval before each repair attempt
- failure-cluster-conditioned replay prioritization
- successful recovery trajectories upweighted in adapter training
- guardrail synthesis from repeated failures

Why it matters:
- preserves stability and reduces catastrophic forgetting in the local regime

## Environment Curriculum

Recommended default curriculum order:

1. **Gymnasium / classic control**
   - sanity-check RL loops and trainer correctness
2. **MiniGrid**
   - navigation, sparse reward, partial observability
3. **BabyAI**
   - language-conditioned action selection
4. **Crafter**
   - long-horizon skill dependencies
5. **Procgen**
   - procedural generalization pressure
6. **TextWorld**
   - text planning / hypothesis revision
7. **NetHack** (optional)
   - hard exploration benchmark only after earlier stages are stable

## Model Tier Guidance

### Main Tier: ~3B
Use for:
- strongest local-first research runs
- adapter/post-training
- multi-environment RL post-training
- coding benchmark comparison

### Stretch Tier: ~4B
Use for:
- quantized inference experiments
- best-of-N candidate checkpoint promotion
- expensive benchmark sweeps only after pipeline is stable

## Hard Constraints

- Do not claim Opus/Mythos/GPT-Pro equivalence without held-out evidence.
- Do not optimize directly on a benchmark test set.
- Do not let replay become a hidden answer key.
- Do not assume full dense-from-scratch 4B training on a single MacBook is routine.

## Source Inspirations Already Incorporated

This repo’s architecture direction is primarily informed by the OpenMythos reference materials and the papers cited there, including:

- looped / recurrent-depth transformers,
- Parcae-style stable loop training,
- latent-thought / continuous reasoning ideas,
- adaptive computation time,
- DeepSeek-style MLA and MoE,
- relaxed recursive transformers / per-depth low-rank adaptation.

## Near-Term Experiments to Run

1. Compare `mythos_small` vs `mythos_medium` vs `mythos_3b_research` on coding repair loop quality.
2. Add stop-head training and compare against ACT-only halting.
3. Train patch-score head on successful vs regressive diffs.
4. Run RL post-training curriculum through MiniGrid → BabyAI → Crafter.
5. Measure whether world-state auxiliary loss improves replanning quality.
6. Measure forgetting before and after adapter promotion gates.

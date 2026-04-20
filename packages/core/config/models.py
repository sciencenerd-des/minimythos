"""Pydantic configuration models for Mythos-Agent.

These models define the schema for all configuration files. They provide
validation, serialization, and default values. YAML configs are loaded into
these models at runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field, field_validator


# ─── OpenMythos Architecture Config ────────────────────────────────────

class MythosConfig(BaseModel):
    """OpenMythos model architecture configuration.

    Maps directly to the MythosConfig dataclass from OpenMythos, but uses
    Pydantic for validation and serialization.
    """

    vocab_size: int = 32000
    dim: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    max_seq_len: int = 4096
    max_loop_iters: int = 16
    prelude_layers: int = 2
    coda_layers: int = 2
    attn_type: str = "gqa"
    # MLA-specific (ignored for GQA)
    kv_lora_rank: int = 512
    q_lora_rank: int = 1536
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128
    # MoE
    n_experts: int = 64
    n_shared_experts: int = 2
    n_experts_per_tok: int = 4
    expert_dim: int = 512
    # Stability / adaptation
    act_threshold: float = 0.99
    rope_theta: float = 500000.0
    lora_rank: int = 16
    max_output_tokens: int = 4096

    @field_validator("attn_type")
    @classmethod
    def validate_attn_type(cls, v: str) -> str:
        if v not in ("gqa", "mla"):
            raise ValueError(f"attn_type must be 'gqa' or 'mla', got '{v}'")
        return v

    @field_validator("dim", "n_heads", "n_experts", "max_loop_iters")
    @classmethod
    def validate_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"Must be positive, got {v}")
        return v


class HeadConfig(BaseModel):
    """Configuration for an auxiliary prediction head."""

    enabled: bool = False
    num_actions: Optional[int] = None  # for action head
    latent_dim: Optional[int] = None   # for world_state head
    num_hypotheses: Optional[int] = None  # for hypothesis head


class HeadsConfig(BaseModel):
    """Configuration for all auxiliary heads."""

    action: HeadConfig = Field(default_factory=HeadConfig)
    value: HeadConfig = Field(default_factory=HeadConfig)
    world_state: HeadConfig = Field(default_factory=lambda: HeadConfig(latent_dim=64))
    hypothesis: HeadConfig = Field(default_factory=HeadConfig)
    stop: HeadConfig = Field(default_factory=lambda: HeadConfig(enabled=True))
    patch_score: HeadConfig = Field(default_factory=HeadConfig)


class MythosModelConfig(BaseModel):
    """Full model configuration including device, dtype, and heads."""

    name: str = "mythos_small"
    device: str = "auto"  # auto | cpu | mps | cuda
    dtype: str = "float32"  # float32 | float16 | bfloat16
    mythos: MythosConfig = Field(default_factory=MythosConfig)
    heads: HeadsConfig = Field(default_factory=HeadsConfig)

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"auto", "cpu", "mps", "cuda"}
        if v not in allowed:
            raise ValueError(f"device must be one of {allowed}, got '{v}'")
        return v

    @field_validator("dtype")
    @classmethod
    def validate_dtype(cls, v: str) -> str:
        allowed = {"float32", "float16", "bfloat16"}
        if v not in allowed:
            raise ValueError(f"dtype must be one of {allowed}, got '{v}'")
        return v


# Alias for external use
ModelConfig = MythosModelConfig


# ─── Training Config ───────────────────────────────────────────────────

class DataConfig(BaseModel):
    """Training data configuration."""

    train_manifest: str = "data/processed/train_manifest.jsonl"
    val_manifest: str = "data/processed/val_manifest.jsonl"
    max_samples: Optional[int] = None


class OptimizationConfig(BaseModel):
    """Training optimization hyperparameters."""

    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    scheduler: str = "cosine"
    warmup_steps: int = 100
    max_epochs: int = 3


class LoopsConfig(BaseModel):
    """Recurrent loop configuration for training."""

    n_loops_train: int = 4
    n_loops_eval: int = 8


class AdapterConfig(BaseModel):
    """LoRA/QLoRA adapter configuration."""

    enabled: bool = False
    method: str = "lora"  # lora | qlora
    rank: int = 8
    alpha: float = 16.0
    target_modules: list[str] = Field(default_factory=lambda: ["wq", "wv"])


class CheckpointingConfig(BaseModel):
    """Checkpoint management during training."""

    save_every_steps: int = 500
    keep_last_n: int = 3
    eval_before_save: bool = True


class LoggingConfig(BaseModel):
    """Training logging configuration."""

    log_every_steps: int = 10
    eval_every_steps: int = 200
    artifact_dir: str = "data/artifacts"


class RLConfig(BaseModel):
    """RL / post-training configuration for interactive environments."""

    algorithm: str = "grpo"  # grpo | ppo | reinforce
    advantage_estimator: str = "generalized"
    kl_coeff: float = 0.02
    clip_range: float = 0.2
    entropy_coeff: float = 0.001
    value_loss_coeff: float = 0.5
    rollout_batch_size: int = 8
    replay_mix_ratio: float = 0.3
    environment_curriculum: list[Any] = Field(default_factory=list)


class TrainingConfig(BaseModel):
    """Full training pipeline configuration."""

    pipeline: str = "sft"  # pretrain | sft | preference | adapter | rl_posttrain
    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    loops: LoopsConfig = Field(default_factory=LoopsConfig)
    adapter: AdapterConfig = Field(default_factory=AdapterConfig)
    checkpointing: CheckpointingConfig = Field(default_factory=CheckpointingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    rl: RLConfig = Field(default_factory=RLConfig)


# ─── Eval Config ───────────────────────────────────────────────────────

class BenchmarkConfig(BaseModel):
    """Configuration for a single benchmark."""

    type: str = "coding"  # coding | toy_grid | gymnasium | minigrid | babyai | crafter | procgen | textworld | nethack | arc
    tasks_dir: Optional[str] = None
    timeout_per_task_seconds: int = 300
    max_attempts: int = 5
    num_episodes: int = 100
    max_steps: int = 200
    dataset_dir: Optional[str] = None
    env_id: Optional[str] = None
    env_name: Optional[str] = None
    game_file: Optional[str] = None


class EvalReportConfig(BaseModel):
    """Evaluation report configuration."""

    output_dir: str = "data/artifacts/reports"
    format: str = "json"


class EvalConfig(BaseModel):
    """Full evaluation configuration."""

    name: str = "default_eval"
    seed: int = 42
    benchmarks: list[BenchmarkConfig] = Field(default_factory=list)
    metrics: list[str] = Field(
        default_factory=lambda: [
            "task_success_rate",
            "test_pass_rate",
            "patch_size_mean",
            "attempts_to_success_mean",
            "no_progress_rate",
            "regression_count",
        ]
    )
    report: EvalReportConfig = Field(default_factory=EvalReportConfig)


# ─── Repair Loop Config ────────────────────────────────────────────────

class RepairLoopConfig(BaseModel):
    """Coding agent repair loop configuration."""

    max_retries: int = 10
    no_progress_threshold: int = 3
    unsafe_confidence_threshold: float = 0.3
    prefer_minimal_diff: bool = True
    max_diff_lines: int = 50
    add_regression_tests: bool = True


# ─── Planner Config ────────────────────────────────────────────────────

class BeamSearchConfig(BaseModel):
    """Beam search configuration."""

    beam_width: int = 5
    max_depth: int = 10
    temperature: float = 1.0


class MCTSConfig(BaseModel):
    """Monte Carlo Tree Search configuration."""

    num_simulations: int = 100
    exploration_constant: float = 1.414
    max_depth: int = 15
    rollout_policy: str = "random"  # random | greedy | learned


class StopControllerConfig(BaseModel):
    """Stop/continue/replan decision configuration."""

    min_confidence: float = 0.3
    max_no_progress: int = 3
    replan_threshold: float = 0.5


class PlannerConfig(BaseModel):
    """Full planner configuration."""

    type: str = "beam_search"  # beam_search | mcts
    beam_search: BeamSearchConfig = Field(default_factory=BeamSearchConfig)
    mcts: MCTSConfig = Field(default_factory=MCTSConfig)
    stop_controller: StopControllerConfig = Field(default_factory=StopControllerConfig)


# ─── Memory Config ─────────────────────────────────────────────────────

class EpisodicConfig(BaseModel):
    """Episodic memory configuration."""

    enabled: bool = True
    store_dir: str = "data/trajectories"
    max_entries: int = 10000
    ttl_days: int = 90


class SemanticConfig(BaseModel):
    """Semantic memory configuration."""

    enabled: bool = True
    store_dir: str = "data/memory/semantic"
    consolidation_interval: int = 100


class ReflectionsConfig(BaseModel):
    """Reflection store configuration."""

    enabled: bool = True
    store_dir: str = "data/reflections"
    max_entries: int = 50000


class SkillsConfig(BaseModel):
    """Skill registry configuration."""

    enabled: bool = True
    store_dir: str = "data/memory/skills"
    min_verification_count: int = 3


class RetrievalConfig(BaseModel):
    """Retrieval pipeline configuration."""

    max_results: int = 10
    min_confidence: float = 0.3
    strategy: str = "hybrid"  # exact | semantic | hybrid
    context_window_tokens: int = 2048


class MemoryConfig(BaseModel):
    """Full memory system configuration."""

    episodic: EpisodicConfig = Field(default_factory=EpisodicConfig)
    semantic: SemanticConfig = Field(default_factory=SemanticConfig)
    reflections: ReflectionsConfig = Field(default_factory=ReflectionsConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)


# ─── YAML Loaders ──────────────────────────────────────────────────────

def _load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return raw if isinstance(raw, dict) else {}


def load_model_config(path: str | Path) -> MythosModelConfig:
    """Load model configuration from a YAML file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Validated MythosModelConfig instance.
    """
    raw = _load_yaml(path)
    model_section = raw.get("model", raw)
    return MythosModelConfig(**model_section)


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load training configuration from a YAML file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Validated TrainingConfig instance.
    """
    raw = _load_yaml(path)
    training_section = raw.get("training", raw)
    return TrainingConfig(**training_section)


def load_eval_config(path: str | Path) -> EvalConfig:
    """Load evaluation configuration from a YAML file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Validated EvalConfig instance.
    """
    raw = _load_yaml(path)
    eval_section = raw.get("eval", raw)
    return EvalConfig(**eval_section)

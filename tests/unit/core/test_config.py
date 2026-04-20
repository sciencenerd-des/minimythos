"""Unit tests for configuration models."""

import pytest
import tempfile
import os

from packages.core.config.models import (
    MythosConfig,
    MythosModelConfig,
    HeadConfig,
    HeadsConfig,
    TrainingConfig,
    EvalConfig,
    RepairLoopConfig,
    PlannerConfig,
    MemoryConfig,
    load_model_config,
    load_training_config,
)


class TestMythosConfig:
    """Tests for OpenMythos architecture config."""

    def test_default_config_valid(self):
        cfg = MythosConfig()
        assert cfg.dim > 0
        assert cfg.n_heads > 0
        assert cfg.attn_type in ("gqa", "mla")
        assert cfg.max_loop_iters > 0

    def test_invalid_attn_type_rejected(self):
        with pytest.raises(Exception):
            MythosConfig(attn_type="invalid")

    def test_negative_dim_rejected(self):
        with pytest.raises(Exception):
            MythosConfig(dim=-1)

    def test_custom_config(self):
        cfg = MythosConfig(dim=256, n_heads=8, vocab_size=1000, max_loop_iters=4)
        assert cfg.dim == 256
        assert cfg.n_heads == 8
        assert cfg.vocab_size == 1000
        assert cfg.max_loop_iters == 4

    def test_gqa_config(self):
        cfg = MythosConfig(attn_type="gqa", n_kv_heads=2)
        assert cfg.attn_type == "gqa"
        assert cfg.n_kv_heads == 2

    def test_mla_config(self):
        cfg = MythosConfig(
            attn_type="mla",
            kv_lora_rank=32,
            q_lora_rank=64,
            qk_rope_head_dim=16,
        )
        assert cfg.attn_type == "mla"
        assert cfg.kv_lora_rank == 32


class TestMythosModelConfig:
    """Tests for full model config."""

    def test_default_config(self):
        cfg = MythosModelConfig()
        assert cfg.name == "mythos_small"
        assert cfg.device == "auto"
        assert cfg.dtype == "float32"

    def test_invalid_device_rejected(self):
        with pytest.raises(Exception):
            MythosModelConfig(device="tpu")

    def test_invalid_dtype_rejected(self):
        with pytest.raises(Exception):
            MythosModelConfig(dtype="int8")

    def test_heads_config(self):
        cfg = MythosModelConfig()
        assert isinstance(cfg.heads, HeadsConfig)
        assert cfg.heads.stop.enabled is True

    def test_serialization_roundtrip(self):
        cfg = MythosModelConfig(
            name="test",
            mythos=MythosConfig(dim=128),
        )
        data = cfg.model_dump()
        restored = MythosModelConfig(**data)
        assert restored.name == "test"
        assert restored.mythos.dim == 128


class TestLoadModelConfig:
    """Tests for YAML config loading."""

    def test_load_valid_yaml(self):
        import yaml

        yaml_content = """
model:
  name: test_model
  device: cpu
  dtype: float32
  mythos:
    vocab_size: 1000
    dim: 128
    n_heads: 4
    max_loop_iters: 2
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            f.flush()
            try:
                config = load_model_config(f.name)
                assert config.name == "test_model"
                assert config.mythos.vocab_size == 1000
                assert config.mythos.dim == 128
            finally:
                os.unlink(f.name)

    def test_load_tiny_config(self):
        config = load_model_config("configs/model/mythos_tiny.yaml")
        assert config.name == "mythos_tiny"
        assert config.mythos.vocab_size == 256
        assert config.mythos.dim == 64


class TestTrainingConfig:
    """Tests for training config."""

    def test_default_training_config(self):
        cfg = TrainingConfig()
        assert cfg.pipeline == "sft"
        assert cfg.seed == 42
        assert cfg.optimization.learning_rate == 1e-4
        assert cfg.optimization.batch_size == 4
        assert cfg.adapter.enabled is False

    def test_adapter_config(self):
        cfg = TrainingConfig(
            adapter={"enabled": True, "rank": 16, "alpha": 32.0}
        )
        assert cfg.adapter.enabled is True
        assert cfg.adapter.rank == 16
        assert cfg.adapter.alpha == 32.0

    def test_rl_config_defaults(self):
        cfg = TrainingConfig()
        assert cfg.rl.algorithm == "grpo"
        assert cfg.rl.rollout_batch_size == 8

    def test_load_rl_posttrain_config(self):
        cfg = load_training_config("configs/training/rl_posttrain.yaml")
        assert cfg.pipeline == "rl_posttrain"
        assert cfg.rl.algorithm == "grpo"
        assert "crafter" in cfg.rl.environment_curriculum


class TestEvalConfig:
    """Tests for evaluation config."""

    def test_default_eval_config(self):
        cfg = EvalConfig()
        assert cfg.name == "default_eval"
        assert cfg.seed == 42
        assert len(cfg.metrics) > 0

    def test_benchmark_config(self):
        cfg = EvalConfig(
            benchmarks=[{"type": "coding", "timeout_per_task_seconds": 300}]
        )
        assert len(cfg.benchmarks) == 1
        assert cfg.benchmarks[0].type == "coding"


class TestRepairLoopConfig:
    """Tests for repair loop config."""

    def test_defaults(self):
        cfg = RepairLoopConfig()
        assert cfg.max_retries == 10
        assert cfg.no_progress_threshold == 3
        assert cfg.prefer_minimal_diff is True


class TestPlannerConfig:
    """Tests for planner config."""

    def test_defaults(self):
        cfg = PlannerConfig()
        assert cfg.type == "beam_search"
        assert cfg.beam_search.beam_width == 5
        assert cfg.stop_controller.min_confidence == 0.3


class TestMemoryConfig:
    """Tests for memory config."""

    def test_defaults(self):
        cfg = MemoryConfig()
        assert cfg.episodic.enabled is True
        assert cfg.reflections.enabled is True
        assert cfg.skills.enabled is True
        assert cfg.retrieval.strategy == "hybrid"

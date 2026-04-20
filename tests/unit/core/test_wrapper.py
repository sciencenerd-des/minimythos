"""Unit tests for OpenMythos wrapper (requires open_mythos package)."""

import pytest
import torch

# Skip all tests if OpenMythos is not available
pytest.importorskip("open_mythos", reason="open_mythos not installed")

from packages.core.config.models import MythosConfig, MythosModelConfig, HeadsConfig, HeadConfig
from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper, ReasoningResult, LoopMetrics
from packages.core.heads.action_head import ActionHead
from packages.core.heads.stop_head import StopHead


def _tiny_model_config() -> MythosModelConfig:
    """Create a minimal model config for testing."""
    return MythosModelConfig(
        name="test_tiny",
        device="cpu",
        dtype="float32",
        mythos=MythosConfig(
            vocab_size=256,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            max_seq_len=128,
            max_loop_iters=2,
            prelude_layers=1,
            coda_layers=1,
            attn_type="gqa",
            n_experts=4,
            n_shared_experts=1,
            n_experts_per_tok=2,
            expert_dim=32,
            lora_rank=4,
        ),
        heads=HeadsConfig(),
    )


class TestMythosModelWrapper:
    """Tests for the model wrapper (requires OpenMythos)."""

    def test_model_creation(self):
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)
        assert wrapper.device == torch.device("cpu")

    def test_forward_pass(self):
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)

        input_ids = torch.randint(0, 256, (2, 8))
        result = wrapper.reason(input_ids, n_loops=2)

        assert isinstance(result, ReasoningResult)
        assert result.logits.shape[0] == 2
        assert result.logits.shape[1] == 8
        assert result.logits.shape[2] == 256
        assert result.n_loops_executed == 2

    def test_loop_metrics(self):
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)

        input_ids = torch.randint(0, 256, (1, 4))
        result = wrapper.reason(input_ids, n_loops=2)

        metrics = result.loop_metrics
        assert isinstance(metrics, LoopMetrics)
        assert 0 < metrics.spectral_radius_max < 1.0

    def test_generation(self):
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)

        prompt = torch.randint(0, 256, (1, 4))
        output = wrapper.generate(prompt, max_new_tokens=4, n_loops=2)

        assert output.shape == (1, 8)  # 4 prompt + 4 generated

    def test_add_head(self):
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)

        action_head = ActionHead(dim=64, num_actions=5)
        wrapper.add_head("action", action_head)

        input_ids = torch.randint(0, 256, (1, 4))
        result = wrapper.reason(input_ids, n_loops=2)

        assert "action" in result.head_outputs
        assert result.head_outputs["action"].shape[-1] == 5

    def test_multiple_heads(self):
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)

        wrapper.add_head("action", ActionHead(dim=64, num_actions=5))
        wrapper.add_head("stop", StopHead(dim=64))

        input_ids = torch.randint(0, 256, (1, 4))
        result = wrapper.reason(input_ids, n_loops=2)

        assert "action" in result.head_outputs
        assert "stop" in result.head_outputs

    def test_state_dict_roundtrip(self):
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)

        sd = wrapper.state_dict()
        assert "model" in sd
        assert "config" in sd

    def test_depth_extrapolation(self):
        """Test that increasing loops at inference works (depth extrapolation)."""
        config = _tiny_model_config()
        wrapper = MythosModelWrapper(config)

        input_ids = torch.randint(0, 256, (1, 4))

        # Train with 2 loops
        result_2 = wrapper.reason(input_ids, n_loops=2)
        # Extrapolate to 4 loops
        result_4 = wrapper.reason(input_ids, n_loops=4)

        assert result_2.n_loops_executed == 2
        assert result_4.n_loops_executed == 4
        # Logits should differ with different loop counts
        assert not torch.allclose(result_2.logits, result_4.logits, atol=1e-4)

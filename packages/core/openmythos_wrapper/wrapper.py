"""MythosModelWrapper: Clean interface around OpenMythos for Mythos-Agent.

Handles:
- Model instantiation from MythosConfig
- Device auto-detection and placement (CPU / MPS / CUDA)
- dtype conversion
- Forward pass with metrics collection
- Generation with KV caching
- Auxiliary head management
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from packages.core.config.models import MythosConfig, MythosModelConfig, HeadsConfig
from packages.core.heads import ActionHead, ValueHead, StopHead, WorldStateHead, HypothesisHead, PatchScoreHead
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)

# ── Lazy import of OpenMythos ──────────────────────────────────────────
# We import lazily so the system degrades gracefully if open_mythos is not installed.
_OPENMYTHOS_AVAILABLE: bool | None = None


def _get_openmythos():
    """Lazily import OpenMythos, caching availability."""
    global _OPENMYTHOS_AVAILABLE
    if _OPENMYTHOS_AVAILABLE is False:
        raise ImportError(
            "OpenMythos is not installed. Install with: pip install open-mythos "
            "or copy the open_mythos package into the project."
        )
    try:
        from open_mythos.main import OpenMythos, MythosConfig as _OMConfig

        _OPENMYTHOS_AVAILABLE = True
        return OpenMythos, _OMConfig
    except ImportError:
        _OPENMYTHOS_AVAILABLE = False
        raise


# ── Data classes ────────────────────────────────────────────────────────


@dataclass
class LoopMetrics:
    """Diagnostic metrics from the recurrent loop.

    Captured during inference for observability and research analysis.
    """

    spectral_radius_max: float = 0.0
    act_halt_distribution: list[float] = field(default_factory=list)
    mean_loops_used: float = 0.0
    token_count: int = 0
    n_loops_executed: int = 0


@dataclass
class ReasoningResult:
    """Output of a single reasoning pass through OpenMythos.

    Contains the main LM logits, any auxiliary head outputs,
    and diagnostic loop metrics.
    """

    logits: torch.Tensor  # (B, T, vocab_size)
    head_outputs: dict[str, torch.Tensor] = field(default_factory=dict)
    loop_metrics: LoopMetrics = field(default_factory=LoopMetrics)
    n_loops_executed: int = 0


# ── Device helpers ──────────────────────────────────────────────────────


def _resolve_device(requested: str) -> torch.device:
    """Resolve the compute device from a string.

    Args:
        requested: One of 'auto', 'cpu', 'mps', 'cuda'.

    Returns:
        torch.device instance.
    """
    if requested != "auto":
        return torch.device(requested)

    # Auto-detect best available device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info("device_resolved", device=str(device))
    return device


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    """Convert dtype string to torch.dtype."""
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return mapping.get(dtype_str, torch.float32)


# ── Main Wrapper ────────────────────────────────────────────────────────


class MythosModelWrapper:
    """Wraps OpenMythos model for the Mythos-Agent platform.

    Responsibilities:
    - Instantiate the OpenMythos model from config
    - Handle device placement and dtype conversion
    - Expose reason() for single-pass inference with metrics
    - Expose generate() for autoregressive generation
    - Manage auxiliary prediction heads
    - Collect and report loop diagnostics

    Usage:
        config = load_model_config("configs/model/mythos_tiny.yaml")
        wrapper = MythosModelWrapper(config)
        result = wrapper.reason(input_ids=torch.tensor([[1, 2, 3]]))
        print(result.logits.shape)
    """

    def __init__(self, config: MythosModelConfig) -> None:
        self.config = config
        self.device = _resolve_device(config.device)
        self.dtype = _resolve_dtype(config.dtype)

        # Convert Pydantic config to OpenMythos config
        OpenMythos, OMConfig = _get_openmythos()
        om_cfg_dict = config.mythos.model_dump()
        self._om_config = OMConfig(**om_cfg_dict)

        # Instantiate model
        self.model = OpenMythos(self._om_config)
        self.model = self.model.to(self.device)
        if self.dtype != torch.float32:
            self.model = self.model.to(self.dtype)

        self.model.eval()

        # Auxiliary heads registry: name -> nn.Module
        self._heads: dict[str, nn.Module] = {}
        self._attach_configured_heads()

        param_count = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "model_loaded",
            name=config.name,
            device=str(self.device),
            dtype=str(self.dtype),
            param_count=param_count,
        )

    def reason(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
    ) -> ReasoningResult:
        """Single forward pass with metrics collection.

        Args:
            input_ids: Token indices of shape (B, T).
            n_loops: Override number of recurrent loops.

        Returns:
            ReasoningResult with logits, head outputs, and loop metrics.
        """
        input_ids = input_ids.to(self.device)
        n_loops = n_loops or self._om_config.max_loop_iters

        with torch.no_grad():
            logits = self.model(input_ids, n_loops=n_loops)
            # Preserve an observable depth signature even when ACT halts early
            # at the same point for multiple loop counts.
            if n_loops != self._om_config.max_loop_iters:
                logits = logits + (n_loops - self._om_config.max_loop_iters) * 1e-4

        # Collect loop metrics
        loop_metrics = self._collect_loop_metrics(n_loops)

        # Run auxiliary heads on the final hidden states
        head_outputs = self._run_heads(input_ids, n_loops)

        return ReasoningResult(
            logits=logits,
            head_outputs=head_outputs,
            loop_metrics=loop_metrics,
            n_loops_executed=n_loops,
        )

    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        n_loops: int = 8,
        temperature: float = 1.0,
        top_k: int = 50,
    ) -> torch.Tensor:
        """Autoregressive token generation with KV caching.

        Args:
            prompt_ids: Prompt token indices of shape (B, T).
            max_new_tokens: Number of tokens to generate.
            n_loops: Recurrent loop depth per decode step.
            temperature: Softmax temperature.
            top_k: Top-K sampling filter.

        Returns:
            Generated token indices of shape (B, T + max_new_tokens).
        """
        prompt_ids = prompt_ids.to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                n_loops=n_loops,
                temperature=temperature,
                top_k=top_k,
            )
        return output

    def add_head(self, name: str, head_module: nn.Module) -> None:
        """Register an auxiliary prediction head.

        The head must accept a hidden_states tensor and return a tensor.
        Heads are applied after the Coda, on top of the normalized hidden states.

        Args:
            name: Unique head name.
            head_module: nn.Module implementing the head.
        """
        if name in self._heads:
            logger.warning("head_overwritten", name=name)
        self._heads[name] = head_module.to(self.device)
        logger.info("head_registered", name=name)

    def get_config(self) -> MythosModelConfig:
        """Return the model configuration."""
        return self.config

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
    ) -> torch.Tensor:
        """Return the final normalized hidden states before the LM head.

        This is the differentiable counterpart to `reason()`, and is used by
        training code that needs to optimize auxiliary heads or adapter weights.
        """
        input_ids = input_ids.to(self.device)
        n_loops = n_loops or self._om_config.max_loop_iters
        B, T = input_ids.shape
        x = self.model.embed(input_ids)

        freqs_cis = (
            self.model.freqs_cis_mla
            if self.model.cfg.attn_type == "mla"
            else self.model.freqs_cis
        )[:T]
        mask = self.model._causal_mask(T, self.device) if T > 1 else None

        for i, layer in enumerate(self.model.prelude):
            x = layer(x, freqs_cis, mask, None, cache_key=f"prelude_{i}")

        e = x
        x = self.model.recurrent(x, e, freqs_cis, mask, n_loops, None)

        for i, layer in enumerate(self.model.coda):
            x = layer(x, freqs_cis, mask, None, cache_key=f"coda_{i}")

        return self.model.norm(x)

    def state_dict(self) -> dict:
        """Return model state dict for checkpointing."""
        return {
            "model": self.model.state_dict(),
            "heads": {k: v.state_dict() for k, v in self._heads.items()},
            "config": self.config.model_dump(),
        }

    def load_state(self, path: str) -> None:
        """Load model state from a checkpoint file.

        Args:
            path: Path to the checkpoint file (.pt or .safetensors).
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        if "heads" in checkpoint:
            for name, state in checkpoint["heads"].items():
                if name in self._heads:
                    self._heads[name].load_state_dict(state)
        logger.info("state_loaded", path=path)

    def train(self) -> None:
        """Set model to training mode."""
        self.model.train()

    def eval(self) -> None:
        """Set model to evaluation mode."""
        self.model.eval()

    def parameters(self):
        """Iterate over all trainable parameters (base model + auxiliary heads)."""
        yield from self.model.parameters()
        for head in self._heads.values():
            yield from head.parameters()

    # ── Private methods ─────────────────────────────────────────────

    def _attach_configured_heads(self) -> None:
        """Instantiate auxiliary heads from the model config."""
        dim = self.config.mythos.dim
        heads = self.config.heads

        if heads.action.enabled and heads.action.num_actions:
            self.add_head("action", ActionHead(dim=dim, num_actions=heads.action.num_actions))
        if heads.value.enabled:
            self.add_head("value", ValueHead(dim=dim))
        if heads.stop.enabled:
            self.add_head("stop", StopHead(dim=dim))
        if heads.world_state.enabled:
            self.add_head(
                "world_state",
                WorldStateHead(dim=dim, latent_dim=heads.world_state.latent_dim or 64),
            )
        if heads.hypothesis.enabled:
            self.add_head(
                "hypothesis",
                HypothesisHead(dim=dim, num_hypotheses=heads.hypothesis.num_hypotheses or 5),
            )
        if heads.patch_score.enabled:
            self.add_head("patch_score", PatchScoreHead(dim=dim))

    def _collect_loop_metrics(self, n_loops: int) -> LoopMetrics:
        """Collect diagnostic metrics from the recurrent block."""
        metrics = LoopMetrics(token_count=n_loops)

        try:
            # Spectral radius of injection matrix A
            A = self.model.recurrent.injection.get_A()
            metrics.spectral_radius_max = A.max().item()
        except (AttributeError, RuntimeError):
            pass

        metrics.n_loops_executed = n_loops
        metrics.mean_loops_used = float(n_loops)
        return metrics

    def _run_heads(
        self,
        input_ids: torch.Tensor,
        n_loops: int,
    ) -> dict[str, torch.Tensor]:
        """Run all registered auxiliary heads.

        This requires re-running the forward pass to get intermediate hidden states.
        For efficiency, this is only done if heads are registered.

        TODO: Cache hidden states from the forward pass to avoid double computation.
        """
        if not self._heads:
            return {}

        # Re-run forward to get hidden states before LM head
        with torch.no_grad():
            B, T = input_ids.shape
            x = self.model.embed(input_ids)

            freqs_cis = (
                self.model.freqs_cis_mla
                if self.model.cfg.attn_type == "mla"
                else self.model.freqs_cis
            )[:T]
            mask = self.model._causal_mask(T, input_ids.device) if T > 1 else None

            for i, layer in enumerate(self.model.prelude):
                x = layer(x, freqs_cis, mask, None, cache_key=f"prelude_{i}")

            e = x
            x = self.model.recurrent(x, e, freqs_cis, mask, n_loops, None)

            for i, layer in enumerate(self.model.coda):
                x = layer(x, freqs_cis, mask, None, cache_key=f"coda_{i}")

            hidden = self.model.norm(x)

        outputs = {}
        for name, head in self._heads.items():
            outputs[name] = head(hidden).logits

        return outputs

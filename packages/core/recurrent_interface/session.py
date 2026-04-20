"""ReasoningSession: Manages a single reasoning lifecycle over OpenMythos.

Provides fine-grained control over the Prelude → Recurrent Loop → Coda stages,
allowing inspection of intermediate states and configurable loop depth per session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch

from packages.core.openmythos_wrapper.wrapper import (
    MythosModelWrapper,
    ReasoningResult,
    LoopMetrics,
)
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class SessionState(str, Enum):
    """Lifecycle states for a reasoning session."""

    CREATED = "created"
    PRELUDE_DONE = "prelude_done"
    LOOPS_DONE = "loops_done"
    CODA_DONE = "coda_done"
    ERROR = "error"


@dataclass
class SessionConfig:
    """Configuration for a reasoning session."""

    n_loops: int = 4
    collect_intermediates: bool = False
    max_intermediate_states: int = 64


@dataclass
class SessionResult:
    """Full result from a reasoning session."""

    state: SessionState
    result: Optional[ReasoningResult] = None
    intermediate_states: list[torch.Tensor] = field(default_factory=list)
    prelude_output_shape: Optional[tuple[int, ...]] = None
    error_message: Optional[str] = None


class ReasoningSession:
    """Manages a single reasoning lifecycle over OpenMythos.

    Allows step-by-step execution of:
    1. Prelude: encode input through initial transformer layers
    2. Recurrent Loop: iterate the recurrent block N times
    3. Coda: run final transformer layers and project to logits

    This session-based approach enables:
    - Inspection of intermediate hidden states
    - Dynamic loop count adjustment
    - Partial execution for debugging and research
    - Loop metrics collection at each stage

    Usage:
        model = MythosModelWrapper(config)
        session = ReasoningSession(model, SessionConfig(n_loops=8))
        result = session.run(input_ids)
        print(result.result.logits.shape)
        print(result.result.loop_metrics.spectral_radius_max)
    """

    def __init__(
        self,
        model: MythosModelWrapper,
        config: Optional[SessionConfig] = None,
    ) -> None:
        self.model = model
        self.config = config or SessionConfig()
        self._state = SessionState.CREATED
        self._intermediates: list[torch.Tensor] = []
        self._current_hidden: Optional[torch.Tensor] = None
        self._encoded_input: Optional[torch.Tensor] = None

    @property
    def state(self) -> SessionState:
        """Current session state."""
        return self._state

    def run(
        self,
        input_ids: torch.Tensor,
        n_loops: Optional[int] = None,
    ) -> SessionResult:
        """Execute the full reasoning lifecycle.

        Args:
            input_ids: Input token indices of shape (B, T).
            n_loops: Override loop count for this run.

        Returns:
            SessionResult with final output and optional intermediates.
        """
        try:
            loops = n_loops or self.config.n_loops
            input_ids = input_ids.to(self.model.device)

            # Full forward pass via wrapper
            reasoning_result = self.model.reason(input_ids, n_loops=loops)

            self._state = SessionState.CODA_DONE
            return SessionResult(
                state=self._state,
                result=reasoning_result,
            )

        except Exception as exc:
            self._state = SessionState.ERROR
            logger.error("session_error", error=str(exc))
            return SessionResult(
                state=SessionState.ERROR,
                error_message=str(exc),
            )

    def prelude(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Execute only the Prelude stage.

        Args:
            input_ids: Input token indices of shape (B, T).

        Returns:
            Hidden state after Prelude, shape (B, T, dim).
        """
        input_ids = input_ids.to(self.model.device)
        om_model = self.model.model

        with torch.no_grad():
            B, T = input_ids.shape
            x = om_model.embed(input_ids)

            freqs_cis = (
                om_model.freqs_cis_mla
                if om_model.cfg.attn_type == "mla"
                else om_model.freqs_cis
            )[:T]
            mask = om_model._causal_mask(T, input_ids.device) if T > 1 else None

            for i, layer in enumerate(om_model.prelude):
                x = layer(x, freqs_cis, mask, None, cache_key=f"prelude_{i}")

        self._current_hidden = x
        self._encoded_input = x.clone()
        self._state = SessionState.PRELUDE_DONE

        if self.config.collect_intermediates:
            self._intermediates.append(x.detach().cpu())

        return x

    def run_loops(
        self,
        n_loops: Optional[int] = None,
    ) -> tuple[torch.Tensor, LoopMetrics]:
        """Execute the recurrent loop stage.

        Must be called after prelude(). Uses the stored hidden state.

        Args:
            n_loops: Override loop count.

        Returns:
            Tuple of (updated hidden state, loop metrics).
        """
        if self._state != SessionState.PRELUDE_DONE:
            raise RuntimeError("Must call prelude() before run_loops()")

        loops = n_loops or self.config.n_loops
        om_model = self.model.model

        with torch.no_grad():
            T = self._current_hidden.shape[1]
            freqs_cis = (
                om_model.freqs_cis_mla
                if om_model.cfg.attn_type == "mla"
                else om_model.freqs_cis
            )[:T]
            mask = om_model._causal_mask(T, self.model.device) if T > 1 else None

            x = om_model.recurrent(
                self._current_hidden,
                self._encoded_input,
                freqs_cis,
                mask,
                n_loops=loops,
            )

        self._current_hidden = x
        self._state = SessionState.LOOPS_DONE

        metrics = self.model._collect_loop_metrics(loops)

        if self.config.collect_intermediates:
            self._intermediates.append(x.detach().cpu())

        return x, metrics

    def coda(self) -> ReasoningResult:
        """Execute the Coda stage and produce final output.

        Must be called after run_loops(). Uses the stored hidden state.

        Returns:
            ReasoningResult with logits and head outputs.
        """
        if self._state != SessionState.LOOPS_DONE:
            raise RuntimeError("Must call run_loops() before coda()")

        om_model = self.model.model

        with torch.no_grad():
            T = self._current_hidden.shape[1]
            freqs_cis = (
                om_model.freqs_cis_mla
                if om_model.cfg.attn_type == "mla"
                else om_model.freqs_cis
            )[:T]
            mask = om_model._causal_mask(T, self.model.device) if T > 1 else None

            x = self._current_hidden
            for i, layer in enumerate(om_model.coda):
                x = layer(x, freqs_cis, mask, None, cache_key=f"coda_{i}")

            logits = om_model.head(om_model.norm(x))

        head_outputs = {}
        for name, head_module in self.model._heads.items():
            hidden = om_model.norm(x)
            head_outputs[name] = head_module(hidden).logits

        self._state = SessionState.CODA_DONE

        return ReasoningResult(
            logits=logits,
            head_outputs=head_outputs,
            loop_metrics=LoopMetrics(),
            n_loops_executed=0,
        )

    def get_intermediate_states(self) -> list[torch.Tensor]:
        """Return collected intermediate hidden states.

        Only available if collect_intermediates=True in config.
        """
        return list(self._intermediates)

    def reset(self) -> None:
        """Reset session to initial state."""
        self._state = SessionState.CREATED
        self._intermediates = []
        self._current_hidden = None
        self._encoded_input = None

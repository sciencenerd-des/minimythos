"""Stop/continue decision head.

Binary classification head that determines whether the reasoning
process should stop or continue. Implements the adaptive computation
time (ACT) concept at the agent level.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from packages.core.heads.base import HeadBase, HeadOutput


class StopHead(HeadBase):
    """Binary stop/continue decision head.

    Projects hidden states to a 2-class logit vector (stop, continue).
    The agent queries this head to decide whether to halt reasoning
    and commit to the current output or continue iterating.

    Args:
        dim: Input hidden dimension.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self._name = "stop"
        self.proj = nn.Linear(dim, 2, bias=False)

    @property
    def name(self) -> str:
        return self._name

    def forward(self, hidden_states: torch.Tensor) -> HeadOutput:
        logits = self.proj(hidden_states)  # (B, T, 2)
        probs = F.softmax(logits, dim=-1)
        return HeadOutput(name=self._name, logits=logits, probs=probs)

    def loss(self, output: HeadOutput, targets: torch.Tensor) -> torch.Tensor:
        # targets: (B, T) integer 0=continue, 1=stop
        return F.cross_entropy(
            output.logits.view(-1, 2),
            targets.view(-1),
        )

    def should_stop(self, hidden_states: torch.Tensor, threshold: float = 0.5) -> bool:
        """Convenience method: check if the agent should stop.

        Args:
            hidden_states: Hidden state tensor.
            threshold: Probability threshold for the stop class.

        Returns:
            True if the stop probability exceeds the threshold.
        """
        output = self.forward(hidden_states)
        # Use the last token's stop probability
        stop_prob = output.probs[:, -1, 1].item()
        return stop_prob > threshold

"""Hypothesis prediction head.

Generates a ranked set of hypotheses about the current situation,
used by the reflection and planning systems.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from packages.core.heads.base import HeadBase, HeadOutput


class HypothesisHead(HeadBase):
    """Hypothesis ranking head.

    Projects hidden states to a score vector over `num_hypotheses` candidate
    hypotheses. The planner and reflection system use these scores to rank
    and select hypotheses for further exploration.

    Args:
        dim: Input hidden dimension.
        num_hypotheses: Number of hypothesis slots to score.
    """

    def __init__(self, dim: int, num_hypotheses: int = 5) -> None:
        super().__init__()
        self._name = "hypothesis"
        self._num_hypotheses = num_hypotheses
        self.proj = nn.Linear(dim, num_hypotheses, bias=False)

    @property
    def name(self) -> str:
        return self._name

    def forward(self, hidden_states: torch.Tensor) -> HeadOutput:
        logits = self.proj(hidden_states)  # (B, T, num_hypotheses)
        probs = F.softmax(logits, dim=-1)
        return HeadOutput(name=self._name, logits=logits, probs=probs)

    def loss(self, output: HeadOutput, targets: torch.Tensor) -> torch.Tensor:
        # targets: (B, T) integer index of the correct hypothesis
        return F.cross_entropy(
            output.logits.view(-1, self._num_hypotheses),
            targets.view(-1),
        )

    def top_hypotheses(
        self,
        hidden_states: torch.Tensor,
        k: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get the top-k hypothesis indices and scores.

        Args:
            hidden_states: Hidden state tensor.
            k: Number of top hypotheses to return.

        Returns:
            Tuple of (indices, scores) for the last token position.
        """
        output = self.forward(hidden_states)
        scores, indices = output.logits[:, -1, :].topk(k, dim=-1)
        return indices, F.softmax(scores, dim=-1)

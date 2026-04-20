"""Patch scoring head.

Scores a candidate code patch for quality, correctness, and safety.
Used by the coding agent to rank and filter proposed patches.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from packages.core.heads.base import HeadBase, HeadOutput


class PatchScoreHead(HeadBase):
    """Patch quality scoring head.

    Projects hidden states to a scalar score representing the predicted
    quality of a candidate patch. Higher scores indicate higher predicted
    quality (correctness, minimality, safety).

    Args:
        dim: Input hidden dimension.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self._name = "patch_score"
        self.proj = nn.Sequential(
            nn.Linear(dim, dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(dim // 4, 1, bias=False),
        )

    @property
    def name(self) -> str:
        return self._name

    def forward(self, hidden_states: torch.Tensor) -> HeadOutput:
        logits = self.proj(hidden_states).squeeze(-1)  # (B, T)
        # Sigmoid to bound scores in [0, 1]
        probs = torch.sigmoid(logits)
        return HeadOutput(name=self._name, logits=logits, probs=probs.unsqueeze(-1))

    def loss(self, output: HeadOutput, targets: torch.Tensor) -> torch.Tensor:
        # targets: (B, T) scalar quality scores in [0, 1]
        probs = torch.sigmoid(output.logits)
        return F.binary_cross_entropy(probs, targets)

    def score_patch(self, hidden_states: torch.Tensor) -> float:
        """Convenience method: get patch quality score for the last token.

        Args:
            hidden_states: Hidden state tensor.

        Returns:
            Scalar quality score in [0, 1].
        """
        logits = self.proj(hidden_states).squeeze(-1)  # (B, T)
        return torch.sigmoid(logits[:, -1]).item()

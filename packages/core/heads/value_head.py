"""Value prediction head.

Predicts a scalar value estimate for the current state, used by
the planner and MCTS for action selection.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from packages.core.heads.base import HeadBase, HeadOutput


class ValueHead(HeadBase):
    """Scalar value prediction head.

    Projects hidden states to a single scalar value per token position.
    Used for state evaluation in planning and MCTS.

    Args:
        dim: Input hidden dimension.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self._name = "value"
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
        return HeadOutput(name=self._name, logits=logits)

    def loss(self, output: HeadOutput, targets: torch.Tensor) -> torch.Tensor:
        # targets: (B, T) scalar values
        return F.mse_loss(output.logits, targets)

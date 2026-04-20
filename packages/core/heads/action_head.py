"""Action prediction head.

Predicts a discrete action from a fixed vocabulary of actions.
Used by the planner to select the next action in a coding/interaction loop.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from packages.core.heads.base import HeadBase, HeadOutput


class ActionHead(HeadBase):
    """Discrete action prediction head.

    Projects hidden states to a logits vector over `num_actions` actions.
    Applies softmax for probability distribution.

    Args:
        dim: Input hidden dimension.
        num_actions: Number of possible actions.
    """

    def __init__(self, dim: int, num_actions: int = 10) -> None:
        super().__init__()
        self._name = "action"
        self._num_actions = num_actions
        self.proj = nn.Linear(dim, num_actions, bias=False)

    @property
    def name(self) -> str:
        return self._name

    def forward(self, hidden_states: torch.Tensor) -> HeadOutput:
        logits = self.proj(hidden_states)  # (B, T, num_actions)
        probs = F.softmax(logits, dim=-1)
        return HeadOutput(name=self._name, logits=logits, probs=probs)

    def loss(self, output: HeadOutput, targets: torch.Tensor) -> torch.Tensor:
        # targets: (B, T) integer action indices
        return F.cross_entropy(
            output.logits.view(-1, self._num_actions),
            targets.view(-1),
        )

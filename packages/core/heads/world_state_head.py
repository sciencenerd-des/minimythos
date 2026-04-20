"""World state prediction head.

Predicts a latent representation of the next world state,
used by the world model system for imagined rollouts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from packages.core.heads.base import HeadBase, HeadOutput


class WorldStateHead(HeadBase):
    """Latent world state prediction head.

    Projects hidden states to a latent vector representing the predicted
    next world state. Used by the world model for planning and rollout.

    Args:
        dim: Input hidden dimension.
        latent_dim: Output latent dimension for world state representation.
    """

    def __init__(self, dim: int, latent_dim: int = 64) -> None:
        super().__init__()
        self._name = "world_state"
        self._latent_dim = latent_dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim // 2, bias=False),
            nn.GELU(),
            nn.Linear(dim // 2, latent_dim, bias=False),
        )

    @property
    def name(self) -> str:
        return self._name

    def forward(self, hidden_states: torch.Tensor) -> HeadOutput:
        logits = self.proj(hidden_states)  # (B, T, latent_dim)
        return HeadOutput(name=self._name, logits=logits)

    def loss(self, output: HeadOutput, targets: torch.Tensor) -> torch.Tensor:
        # targets: (B, T, latent_dim) target latent states
        return F.mse_loss(output.logits, targets)

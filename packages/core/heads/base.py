"""Base class and output type for auxiliary prediction heads."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class HeadOutput:
    """Output from an auxiliary prediction head.

    Attributes:
        name: Head identifier.
        logits: Raw output tensor from the head.
        probs: Optional probability distribution (applied softmax).
    """

    name: str
    logits: torch.Tensor
    probs: Optional[torch.Tensor] = None


class HeadBase(nn.Module, abc.ABC):
    """Abstract base class for auxiliary prediction heads.

    All heads receive the normalized hidden states from after the Coda stage
    and produce task-specific outputs. Subclasses must implement forward() and loss().

    The head's name property is used for registration in MythosModelWrapper.
    """

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Unique identifier for this head."""
        ...

    @abc.abstractmethod
    def forward(self, hidden_states: torch.Tensor) -> HeadOutput:
        """Run the head on hidden states.

        Args:
            hidden_states: Tensor of shape (B, T, dim).

        Returns:
            HeadOutput with logits and optional probabilities.
        """
        ...

    @abc.abstractmethod
    def loss(
        self,
        output: HeadOutput,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute loss for this head given output and targets.

        Args:
            output: HeadOutput from forward().
            targets: Target tensor (shape depends on head type).

        Returns:
            Scalar loss tensor.
        """
        ...

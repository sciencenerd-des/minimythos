"""Auxiliary prediction heads for OpenMythos.

Heads are applied after the Coda stage on top of the normalized hidden states.
Each head is a lightweight nn.Module that projects hidden states to task-specific outputs.
"""

from packages.core.heads.base import HeadBase, HeadOutput
from packages.core.heads.action_head import ActionHead
from packages.core.heads.value_head import ValueHead
from packages.core.heads.stop_head import StopHead
from packages.core.heads.world_state_head import WorldStateHead
from packages.core.heads.hypothesis_head import HypothesisHead
from packages.core.heads.patch_score_head import PatchScoreHead

__all__ = [
    "HeadBase",
    "HeadOutput",
    "ActionHead",
    "ValueHead",
    "StopHead",
    "WorldStateHead",
    "HypothesisHead",
    "PatchScoreHead",
]

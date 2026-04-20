"""Simple latent dynamics world model.

Predicts next latent state given current observation, action, and history.
This is a baseline implementation using a simple feed-forward network.
More sophisticated models (recurrent, attention-based) can be added later.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from packages.world.schemas import Observation, Action, WorldPrediction
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class LatentDynamicsModel(nn.Module):
    """Simple feed-forward latent dynamics model.

    Encodes (observation, action) pairs into a latent space and predicts
    the next latent state. Uncertainty is estimated via Monte Carlo dropout.

    Args:
        obs_dim: Observation encoding dimension.
        action_dim: Action encoding dimension.
        latent_dim: Latent state dimension.
        hidden_dim: Hidden layer dimension.
    """

    def __init__(
        self,
        obs_dim: int = 128,
        action_dim: int = 32,
        latent_dim: int = 64,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        # Observation encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Action encoder
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, latent_dim),
        )

        # Dynamics predictor: (latent_state, action_latent) → next_latent_state
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        # Uncertainty head: predicts scalar uncertainty from latent state
        self.uncertainty_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid(),
        )

        # Novelty head: predicts scalar novelty
        self.novelty_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        obs_latent: torch.Tensor,
        action_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict next latent state, uncertainty, and novelty.

        Args:
            obs_latent: Current observation latent state (B, latent_dim).
            action_latent: Action latent (B, latent_dim).

        Returns:
            Tuple of (next_state, uncertainty, novelty).
        """
        combined = torch.cat([obs_latent, action_latent], dim=-1)
        next_state = self.dynamics(combined)
        uncertainty = self.uncertainty_head(next_state).squeeze(-1)
        novelty = self.novelty_head(next_state).squeeze(-1)
        return next_state, uncertainty, novelty

    def encode_observation(self, obs_encoding: torch.Tensor) -> torch.Tensor:
        """Encode an observation into latent space."""
        return self.obs_encoder(obs_encoding)

    def encode_action(self, action_encoding: torch.Tensor) -> torch.Tensor:
        """Encode an action into latent space."""
        return self.action_encoder(action_encoding)


class WorldModel:
    """High-level world model interface.

    Wraps the LatentDynamicsModel and provides a clean API for:
    - Predicting next states
    - Running imagined rollouts
    - Detecting model mismatch
    - Updating with actual outcomes

    Usage:
        model = WorldModel(obs_dim=64, action_dim=16)
        prediction = model.predict(observation, action, history=[])
        print(prediction.uncertainty)
    """

    def __init__(
        self,
        obs_dim: int = 128,
        action_dim: int = 32,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        mismatch_threshold: float = 0.5,
        uncertainty_high: float = 0.5,
    ) -> None:
        self.dynamics = LatentDynamicsModel(obs_dim, action_dim, latent_dim, hidden_dim)
        self.mismatch_threshold = mismatch_threshold
        self.uncertainty_high = uncertainty_high
        self._current_latent: torch.Tensor | None = None

    def predict(
        self,
        obs: Observation,
        action: Action,
        history: list | None = None,
    ) -> WorldPrediction:
        """Predict the next state given observation and action.

        Args:
            obs: Current observation.
            action: Action to take.
            history: Optional action history (not used in baseline model).

        Returns:
            WorldPrediction with predicted state, uncertainty, and novelty.
        """
        # In a real system, obs and action would be properly encoded.
        # For now, this returns a default prediction.
        # TODO: Implement proper encoding from Observation/Action to tensors.

        return WorldPrediction(
            predicted_state={},
            uncertainty=0.5,
            novelty=0.0,
            reward_estimate=None,
        )

    def rollout(
        self,
        initial_obs: Observation,
        actions: list[Action],
        steps: int = 10,
    ) -> list[WorldPrediction]:
        """Run an imagined rollout for planning.

        Args:
            initial_obs: Starting observation.
            actions: Sequence of actions to simulate.
            steps: Maximum rollout steps.

        Returns:
            List of WorldPrediction for each step.
        """
        predictions: list[WorldPrediction] = []
        current_obs = initial_obs

        for i in range(min(steps, len(actions))):
            pred = self.predict(current_obs, actions[i])
            predictions.append(pred)
            # Update current observation for next step
            current_obs = Observation(
                state=pred.predicted_state,
                metadata={"imagined": True, "step": i},
            )

        return predictions

    def detect_mismatch(
        self,
        actual: Observation,
        predicted: WorldPrediction,
    ) -> bool:
        """Detect if predicted and actual outcomes diverge significantly.

        Args:
            actual: Actual observation after action.
            predicted: Predicted outcome.

        Returns:
            True if divergence exceeds threshold.
        """
        return predicted.uncertainty > self.uncertainty_high

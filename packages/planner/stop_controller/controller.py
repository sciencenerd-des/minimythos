"""Stop/continue/replan controller.

Decides whether the agent should stop reasoning, continue with the
current plan, or trigger replanning based on confidence, progress,
and world model mismatch signals.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class Decision(str, Enum):
    """Agent decision: stop, continue, or replan."""

    STOP = "stop"
    CONTINUE = "continue"
    REPLAN = "replan"


@dataclass
class StopControllerConfig:
    """Configuration for the stop controller."""

    min_confidence: float = 0.3
    max_no_progress: int = 3
    replan_on_mismatch: bool = True
    replan_threshold: float = 0.5


class StopController:
    """Controls when the agent should stop, continue, or replan.

    Integrates multiple signals:
    - Confidence: stop if confidence drops below minimum
    - No-progress: stop if too many consecutive no-progress attempts
    - World model mismatch: trigger replanning if predictions diverge
    - Success: stop on success

    Usage:
        controller = StopController()
        decision = controller.evaluate(
            confidence=0.8,
            no_progress_count=0,
            world_model_mismatch=False,
            is_success=False,
        )
        print(decision)  # Decision.CONTINUE
    """

    def __init__(self, config: Optional[StopControllerConfig] = None) -> None:
        self.config = config or StopControllerConfig()

    def evaluate(
        self,
        confidence: float,
        no_progress_count: int,
        world_model_mismatch: bool = False,
        is_success: bool = False,
        attempts_remaining: int = 10,
    ) -> Decision:
        """Evaluate whether to stop, continue, or replan.

        Priority:
        1. Success → STOP
        2. Low confidence → STOP
        3. Max no-progress → STOP
        4. World model mismatch → REPLAN
        5. Default → CONTINUE

        Args:
            confidence: Current confidence score [0, 1].
            no_progress_count: Consecutive no-progress attempts.
            world_model_mismatch: Whether world model predicts divergence.
            is_success: Whether the current attempt succeeded.
            attempts_remaining: Remaining retry budget.

        Returns:
            Decision indicating what to do next.
        """
        # Priority 1: Success
        if is_success:
            logger.info("stop_controller_success")
            return Decision.STOP

        # Priority 2: Low confidence
        if confidence < self.config.min_confidence:
            logger.warning(
                "stop_controller_low_confidence",
                confidence=confidence,
                threshold=self.config.min_confidence,
            )
            return Decision.STOP

        # Priority 3: Max no-progress
        if no_progress_count >= self.config.max_no_progress:
            logger.warning(
                "stop_controller_no_progress",
                count=no_progress_count,
                max=self.config.max_no_progress,
            )
            return Decision.STOP

        # Priority 4: World model mismatch → replan
        if (
            self.config.replan_on_mismatch
            and world_model_mismatch
            and attempts_remaining > 1
        ):
            logger.info("stop_controller_replan_mismatch")
            return Decision.REPLAN

        # Default: continue
        return Decision.CONTINUE

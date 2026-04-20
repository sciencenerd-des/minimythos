"""Checkpoint registry with evaluation-gated promotion.

Manages the lifecycle of model checkpoints: registration as candidates,
evaluation-gated promotion, rollback support, and status tracking.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class CheckpointEntry(BaseModel):
    """Registry entry for a model checkpoint."""

    id: str = ""
    path: str = ""
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    evaluation_scores: dict[str, float] = Field(default_factory=dict)
    status: str = "candidate"  # candidate, promoted, rejected, rollback
    parent_id: Optional[str] = None
    rejection_reason: str = ""


class CheckpointRegistry:
    """Manages checkpoint lifecycle with evaluation gates.

    Checkpoints go through these stages:
    1. candidate: Just created, awaiting evaluation
    2. promoted: Passed evaluation gates, active checkpoint
    3. rejected: Failed evaluation, not in use
    4. rollback: Previous promoted checkpoint kept for rollback

    A checkpoint can only be promoted if:
    - It scores ≥ previous promoted checkpoint on ALL metrics
    - It improves on at least one target metric
    - No regression on previously passing tasks

    Usage:
        registry = CheckpointRegistry("data/checkpoints")
        ckpt_id = registry.register("/path/to/checkpoint", parent_id="prev_id")
        success = registry.promote(ckpt_id, eval_results)
    """

    def __init__(self, registry_dir: str = "data/checkpoints") -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.registry_dir / "registry.json"
        self._entries: dict[str, CheckpointEntry] = {}
        self._load_registry()

    def register(
        self,
        path: str,
        parent_id: Optional[str] = None,
        checkpoint_id: Optional[str] = None,
    ) -> str:
        """Register a new candidate checkpoint.

        Args:
            path: Path to the checkpoint directory/file.
            parent_id: Optional parent checkpoint ID.
            checkpoint_id: Optional explicit ID.

        Returns:
            The checkpoint ID.
        """
        from uuid import uuid4

        entry_id = checkpoint_id or f"ckpt_{uuid4().hex[:8]}"

        entry = CheckpointEntry(
            id=entry_id,
            path=path,
            status="candidate",
            parent_id=parent_id,
        )

        self._entries[entry_id] = entry
        self._save_registry()

        logger.info(
            "checkpoint_registered",
            checkpoint_id=entry_id,
            path=path,
            parent_id=parent_id,
        )
        return entry_id

    def promote(
        self,
        checkpoint_id: str,
        eval_scores: dict[str, float],
        min_improvement: float = 0.0,
    ) -> bool:
        """Promote a candidate checkpoint after evaluation.

        The checkpoint must pass evaluation gates:
        1. Score ≥ previous promoted on ALL metrics
        2. Improve on at least one metric (beyond min_improvement)

        Args:
            checkpoint_id: ID of the candidate checkpoint.
            eval_scores: Evaluation metric scores.
            min_improvement: Minimum improvement required on at least one metric.

        Returns:
            True if promoted, False if rejected.
        """
        entry = self._entries.get(checkpoint_id)
        if entry is None:
            logger.error("checkpoint_not_found", checkpoint_id=checkpoint_id)
            return False

        if entry.status != "candidate":
            logger.warning(
                "checkpoint_not_candidate",
                checkpoint_id=checkpoint_id,
                status=entry.status,
            )
            return False

        # Get current promoted checkpoint
        current_promoted = self.get_promoted()

        # Update evaluation scores
        entry.evaluation_scores = eval_scores

        # If no current promoted checkpoint, auto-promote
        if current_promoted is None:
            entry.status = "promoted"
            self._save_registry()
            logger.info("checkpoint_promoted_first", checkpoint_id=checkpoint_id)
            return True

        # Check for regression: new scores must be >= old on all metrics
        old_scores = current_promoted.evaluation_scores
        for metric, old_score in old_scores.items():
            new_score = eval_scores.get(metric, float("-inf"))
            if new_score < old_score:
                entry.status = "rejected"
                entry.rejection_reason = (
                    f"Regression on {metric}: {new_score:.4f} < {old_score:.4f}"
                )
                self._save_registry()
                logger.warning(
                    "checkpoint_rejected_regression",
                    checkpoint_id=checkpoint_id,
                    metric=metric,
                    new_score=new_score,
                    old_score=old_score,
                )
                return False

        # Check for improvement: at least one metric must improve
        has_improvement = False
        for metric, old_score in old_scores.items():
            new_score = eval_scores.get(metric, old_score)
            if new_score > old_score + min_improvement:
                has_improvement = True
                break

        if not has_improvement and old_scores:
            entry.status = "rejected"
            entry.rejection_reason = "No metric improved beyond minimum threshold"
            self._save_registry()
            logger.info("checkpoint_rejected_no_improvement", checkpoint_id=checkpoint_id)
            return False

        # Demote current promoted to rollback
        current_promoted.status = "rollback"
        entry.status = "promoted"
        self._save_registry()

        logger.info(
            "checkpoint_promoted",
            checkpoint_id=checkpoint_id,
            scores=eval_scores,
        )
        return True

    def reject(self, checkpoint_id: str, reason: str = "") -> None:
        """Explicitly reject a candidate checkpoint.

        Args:
            checkpoint_id: ID of the checkpoint to reject.
            reason: Rejection reason.
        """
        entry = self._entries.get(checkpoint_id)
        if entry:
            entry.status = "rejected"
            entry.rejection_reason = reason
            self._save_registry()
            logger.info("checkpoint_rejected", checkpoint_id=checkpoint_id, reason=reason)

    def get_promoted(self) -> Optional[CheckpointEntry]:
        """Get the currently promoted checkpoint."""
        for entry in self._entries.values():
            if entry.status == "promoted":
                return entry
        return None

    def get_candidates(self) -> list[CheckpointEntry]:
        """Get all candidate checkpoints awaiting evaluation."""
        return [
            entry for entry in self._entries.values()
            if entry.status == "candidate"
        ]

    def rollback(self, to_id: Optional[str] = None) -> bool:
        """Rollback to a previous checkpoint.

        Args:
            to_id: Specific checkpoint to rollback to, or None for latest rollback.

        Returns:
            True if rollback succeeded.
        """
        if to_id:
            target = self._entries.get(to_id)
            if target is None or target.status != "rollback":
                return False
        else:
            # Find latest rollback
            rollbacks = [
                e for e in self._entries.values() if e.status == "rollback"
            ]
            if not rollbacks:
                return False
            rollbacks.sort(key=lambda e: e.created_at, reverse=True)
            target = rollbacks[0]

        # Demote current promoted
        current = self.get_promoted()
        if current:
            current.status = "rollback"

        target.status = "promoted"
        self._save_registry()

        logger.info("checkpoint_rollback", to_id=target.id)
        return True

    def _save_registry(self) -> None:
        """Save the registry to disk."""
        data = {k: v.model_dump() for k, v in self._entries.items()}
        with open(self.registry_file, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def _load_registry(self) -> None:
        """Load the registry from disk."""
        if not self.registry_file.exists():
            return

        try:
            with open(self.registry_file) as f:
                data = json.load(f)
            for k, v in data.items():
                self._entries[k] = CheckpointEntry.model_validate(v)
        except Exception as exc:
            logger.warning("registry_load_error", error=str(exc))

        logger.info(
            "registry_loaded",
            num_entries=len(self._entries),
        )

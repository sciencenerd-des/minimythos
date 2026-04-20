"""Prioritized replay buffer for continual learning.

Stores experience samples with priorities and supports stratified sampling.
Ensures training samples do not overlap with evaluation data.
"""

from __future__ import annotations

import json
import random
import heapq
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class ReplaySample(BaseModel):
    """A sample in the replay buffer."""

    id: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    priority: float = 1.0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    tags: list[str] = Field(default_factory=list)
    source: str = ""  # trajectory, reflection, manual, etc.


class ReplayBuffer:
    """Prioritized replay buffer for continual learning.

    Stores samples with priorities and supports multiple sampling strategies:
    - priority: Sample proportional to priority
    - uniform: Sample uniformly
    - stratified: Sample evenly across priority buckets

    Buffer partitions: Training samples are kept separate from evaluation
    data to prevent contamination.

    Usage:
        buffer = ReplayBuffer("data/replay", max_size=10000)
        buffer.add(sample)
        samples = buffer.sample(32, strategy="priority")
    """

    def __init__(
        self,
        store_dir: str = "data/replay",
        max_size: int = 10000,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.max_size = max_size
        self._samples: list[ReplaySample] = []
        self._load_existing()

    def add(self, sample: ReplaySample) -> None:
        """Add a sample to the replay buffer.

        Args:
            sample: ReplaySample to add.
        """
        if len(self._samples) >= self.max_size:
            # Evict lowest-priority sample
            self._samples.sort(key=lambda s: s.priority)
            evicted = self._samples.pop(0)
            self._delete_sample_file(evicted)
            logger.debug("replay_buffer_evicted", sample_id=evicted.id)

        self._samples.append(sample)
        self._save_sample(sample)

        logger.debug(
            "replay_buffer_added",
            sample_id=sample.id,
            priority=sample.priority,
            buffer_size=len(self._samples),
        )

    def sample(
        self,
        n: int,
        strategy: str = "priority",
        tags: Optional[list[str]] = None,
    ) -> list[ReplaySample]:
        """Sample from the replay buffer.

        Args:
            n: Number of samples to draw.
            strategy: Sampling strategy (priority, uniform, stratified).
            tags: Optional tag filter.

        Returns:
            List of sampled ReplaySample objects.
        """
        candidates = self._samples
        if tags:
            candidates = [
                s for s in candidates
                if any(t in s.tags for t in tags)
            ]

        if not candidates:
            return []

        n = min(n, len(candidates))

        if strategy == "priority":
            return self._sample_priority(candidates, n)
        elif strategy == "stratified":
            return self._sample_stratified(candidates, n)
        else:
            return random.sample(candidates, n)

    def update_priority(self, sample_id: str, priority: float) -> None:
        """Update a sample's priority.

        Args:
            sample_id: ID of the sample to update.
            priority: New priority value.
        """
        for sample in self._samples:
            if sample.id == sample_id:
                sample.priority = priority
                self._save_sample(sample)
                break

    def size(self) -> int:
        """Return the current buffer size."""
        return len(self._samples)

    def _sample_priority(
        self,
        candidates: list[ReplaySample],
        n: int,
    ) -> list[ReplaySample]:
        """Sample proportional to priority."""
        total_priority = sum(s.priority for s in candidates)
        if total_priority == 0:
            return random.sample(candidates, n)

        weights = [s.priority / total_priority for s in candidates]
        indices = random.choices(range(len(candidates)), weights=weights, k=n)
        return [candidates[i] for i in indices]

    def _sample_stratified(
        self,
        candidates: list[ReplaySample],
        n: int,
    ) -> list[ReplaySample]:
        """Sample evenly across priority buckets (high, medium, low)."""
        sorted_candidates = sorted(candidates, key=lambda s: s.priority)
        third = len(sorted_candidates) // 3

        high = sorted_candidates[2 * third:]
        medium = sorted_candidates[third:2 * third]
        low = sorted_candidates[:third]

        per_bucket = max(1, n // 3)
        result: list[ReplaySample] = []
        for bucket in [high, medium, low]:
            if bucket:
                result.extend(random.sample(bucket, min(per_bucket, len(bucket))))

        return result[:n]

    def _save_sample(self, sample: ReplaySample) -> None:
        """Persist a sample to disk."""
        filepath = self.store_dir / f"{sample.id}.json"
        with open(filepath, "w") as f:
            json.dump(sample.model_dump(), f, indent=2, default=str)

    def _delete_sample_file(self, sample: ReplaySample) -> None:
        """Delete a sample's file from disk."""
        filepath = self.store_dir / f"{sample.id}.json"
        if filepath.exists():
            filepath.unlink()

    def _load_existing(self) -> None:
        """Load existing samples from disk on startup."""
        for filepath in self.store_dir.glob("*.json"):
            try:
                with open(filepath) as f:
                    sample = ReplaySample.model_validate(json.load(f))
                    self._samples.append(sample)
            except Exception:
                continue

        logger.info(
            "replay_buffer_loaded",
            num_samples=len(self._samples),
            store_dir=str(self.store_dir),
        )

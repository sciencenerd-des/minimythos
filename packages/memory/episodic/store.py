"""Episodic store: persistent storage for agent trajectories.

Stores full trajectories of coding agent interactions as JSONL files.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from packages.memory.schemas import Trajectory, MemoryQuery
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class EpisodicStore:
    """Persistent JSONL-backed store for agent trajectories.

    Trajectories are appended to date-partitioned JSONL files.
    Supports querying by task ID, outcome, and tags.

    Usage:
        store = EpisodicStore("data/trajectories")
        tid = store.store(trajectory)
        results = store.query(MemoryQuery(task_id="task_001"))
    """

    def __init__(self, store_dir: str = "data/trajectories") -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def store(self, trajectory: Trajectory) -> str:
        """Store a trajectory record.

        Args:
            trajectory: Trajectory to store.

        Returns:
            The trajectory ID.
        """
        date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
        filepath = self.store_dir / f"trajectories_{date_str}.jsonl"

        with open(filepath, "a") as f:
            f.write(trajectory.model_dump_json() + "\n")

        logger.info(
            "trajectory_stored",
            trajectory_id=trajectory.trajectory_id,
            outcome=trajectory.outcome,
            steps=len(trajectory.steps),
        )
        return trajectory.trajectory_id

    def query(self, query: MemoryQuery) -> list[Trajectory]:
        """Query trajectories matching the criteria.

        Args:
            query: Query parameters.

        Returns:
            List of matching Trajectory objects.
        """
        results: list[Trajectory] = []

        for filepath in sorted(self.store_dir.glob("trajectories_*.jsonl")):
            if len(results) >= query.max_results:
                break

            try:
                with open(filepath) as f:
                    for line in f:
                        if len(results) >= query.max_results:
                            break
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            traj = Trajectory.model_validate_json(line)
                        except Exception:
                            continue

                        if self._matches(traj, query):
                            results.append(traj)
            except OSError:
                continue

        return results

    def get_by_id(self, trajectory_id: str) -> Optional[Trajectory]:
        """Retrieve a specific trajectory by ID."""
        for filepath in sorted(self.store_dir.glob("trajectories_*.jsonl"), reverse=True):
            try:
                with open(filepath) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            traj = Trajectory.model_validate_json(line)
                            if traj.trajectory_id == trajectory_id:
                                return traj
                        except Exception:
                            continue
            except OSError:
                continue
        return None

    def _matches(self, traj: Trajectory, query: MemoryQuery) -> bool:
        """Check if a trajectory matches the query."""
        if query.task_id and traj.task_id != query.task_id:
            return False
        if query.tags and not any(t in traj.tags for t in query.tags):
            return False
        if query.text_query:
            text = " ".join(
                step.output.get("description", "")
                for step in traj.steps
            ).lower()
            if query.text_query.lower() not in text:
                return False
        return True

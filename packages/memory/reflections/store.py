"""Reflection store: persistent storage for reflection records.

Stores reflections as JSONL files, supporting append-only writes
and query-based retrieval.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from packages.memory.schemas import Reflection, MemoryQuery
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class ReflectionStore:
    """Persistent JSONL-backed store for reflection records.

    Reflections are appended to date-partitioned JSONL files.
    Supports querying by failure type, task ID, context hash,
    and text search.

    Usage:
        store = ReflectionStore("data/reflections")
        rid = store.store(reflection)
        results = store.query(MemoryQuery(failure_type="failing_test"))
    """

    def __init__(self, store_dir: str = "data/reflections") -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def store(self, reflection: Reflection) -> str:
        """Store a reflection record.

        Args:
            reflection: Reflection to store.

        Returns:
            The reflection ID.
        """
        # Write to date-partitioned file
        date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
        filepath = self.store_dir / f"reflections_{date_str}.jsonl"

        with open(filepath, "a") as f:
            f.write(reflection.model_dump_json() + "\n")

        logger.info(
            "reflection_stored",
            reflection_id=reflection.reflection_id,
            failure_type=reflection.failure_type,
            filepath=str(filepath),
        )
        return reflection.reflection_id

    def query(self, query: MemoryQuery) -> list[Reflection]:
        """Query reflections matching the criteria.

        Scans all JSONL files in the store directory.

        Args:
            query: Query parameters.

        Returns:
            List of matching Reflection objects.
        """
        results: list[Reflection] = []

        for filepath in sorted(self.store_dir.glob("reflections_*.jsonl")):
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
                            reflection = Reflection.model_validate_json(line)
                        except Exception:
                            continue

                        if self._matches(reflection, query):
                            results.append(reflection)
            except OSError:
                continue

        return results

    def get_by_id(self, reflection_id: str) -> Optional[Reflection]:
        """Retrieve a specific reflection by ID.

        Args:
            reflection_id: The reflection ID to look up.

        Returns:
            Reflection if found, None otherwise.
        """
        for filepath in sorted(self.store_dir.glob("reflections_*.jsonl"), reverse=True):
            try:
                with open(filepath) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            reflection = Reflection.model_validate_json(line)
                            if reflection.reflection_id == reflection_id:
                                return reflection
                        except Exception:
                            continue
            except OSError:
                continue
        return None

    def count(self) -> int:
        """Count total number of stored reflections."""
        total = 0
        for filepath in self.store_dir.glob("reflections_*.jsonl"):
            with open(filepath) as f:
                total += sum(1 for line in f if line.strip())
        return total

    def _matches(self, reflection: Reflection, query: MemoryQuery) -> bool:
        """Check if a reflection matches the query criteria."""
        if query.failure_type and reflection.failure_type != query.failure_type:
            return False
        if query.context_hash and reflection.context_hash != query.context_hash:
            return False
        if query.task_id and reflection.task_id != query.task_id:
            return False
        if query.min_confidence and reflection.confidence < query.min_confidence:
            return False
        if query.text_query:
            text = (
                f"{reflection.expected} {reflection.observed} "
                f"{reflection.root_cause_hypothesis} "
                f"{' '.join(reflection.evidence)}"
            ).lower()
            if query.text_query.lower() not in text:
                return False
        return True

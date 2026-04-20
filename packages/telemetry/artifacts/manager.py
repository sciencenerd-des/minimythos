"""Artifact management for Mythos-Agent.

Handles saving, loading, and versioning of experiment artifacts
(reflections, trajectories, checkpoints, evaluation reports).
"""

from __future__ import annotations

import json
import shutil
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class ArtifactManager:
    """Manages persistent artifact storage for experiments.

    Artifacts are stored as JSON/JSONL files in a structured directory tree.
    Each artifact is tracked with metadata including creation time, type, and content hash.
    """

    def __init__(self, base_dir: str = "data/artifacts") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        artifact_type: str,
        data: dict[str, Any],
        artifact_id: Optional[str] = None,
    ) -> str:
        """Save an artifact to disk.

        Args:
            artifact_type: Type category (e.g., 'reflection', 'trajectory', 'report').
            data: Artifact data as a serializable dictionary.
            artifact_id: Optional explicit ID; auto-generated if None.

        Returns:
            The artifact ID.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        content_hash = hashlib.sha256(
            json.dumps(data, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]

        if artifact_id is None:
            artifact_id = f"{artifact_type}_{timestamp}_{content_hash}"

        # Add metadata
        data["_meta"] = {
            "artifact_id": artifact_id,
            "artifact_type": artifact_type,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "content_hash": content_hash,
        }

        # Save to type-specific subdirectory
        type_dir = self.base_dir / artifact_type
        type_dir.mkdir(parents=True, exist_ok=True)
        filepath = type_dir / f"{artifact_id}.json"

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(
            "artifact_saved",
            artifact_id=artifact_id,
            artifact_type=artifact_type,
            filepath=str(filepath),
        )
        return artifact_id

    def load(self, artifact_id: str, artifact_type: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Load an artifact by ID.

        Args:
            artifact_id: The artifact identifier.
            artifact_type: Optional type hint to narrow search directory.

        Returns:
            Artifact data dictionary, or None if not found.
        """
        search_dirs = (
            [self.base_dir / artifact_type] if artifact_type else [self.base_dir / d for d in self.base_dir.iterdir() if d.is_dir()]
        )

        for search_dir in search_dirs:
            filepath = search_dir / f"{artifact_id}.json"
            if filepath.exists():
                with open(filepath) as f:
                    data = json.load(f)
                logger.debug("artifact_loaded", artifact_id=artifact_id)
                return data

        logger.warning("artifact_not_found", artifact_id=artifact_id)
        return None

    def list_artifacts(
        self,
        artifact_type: Optional[str] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List artifacts, optionally filtered by type.

        Args:
            artifact_type: Filter by type, or None for all.
            limit: Maximum number of artifacts to return.

        Returns:
            List of artifact metadata dictionaries.
        """
        results: list[dict[str, Any]] = []

        if artifact_type:
            search_dirs = [self.base_dir / artifact_type]
        else:
            search_dirs = [d for d in self.base_dir.iterdir() if d.is_dir()]

        for search_dir in search_dirs:
            if not search_dir.exists():
                continue
            for filepath in sorted(search_dir.glob("*.json"), reverse=True):
                if len(results) >= limit:
                    break
                try:
                    with open(filepath) as f:
                        data = json.load(f)
                    meta = data.get("_meta", {})
                    results.append({
                        "artifact_id": meta.get("artifact_id", filepath.stem),
                        "artifact_type": meta.get("artifact_type", search_dir.name),
                        "created_at": meta.get("created_at", ""),
                        "filepath": str(filepath),
                    })
                except (json.JSONDecodeError, OSError) as exc:
                    logger.warning("artifact_load_error", filepath=str(filepath), error=str(exc))

        return results

    def delete(self, artifact_id: str, artifact_type: Optional[str] = None) -> bool:
        """Delete an artifact by ID.

        Returns:
            True if deleted, False if not found.
        """
        search_dirs = (
            [self.base_dir / artifact_type] if artifact_type
            else [d for d in self.base_dir.iterdir() if d.is_dir()]
        )

        for search_dir in search_dirs:
            filepath = search_dir / f"{artifact_id}.json"
            if filepath.exists():
                filepath.unlink()
                logger.info("artifact_deleted", artifact_id=artifact_id)
                return True

        return False

    def get_artifact_path(self, artifact_id: str, artifact_type: str) -> Path:
        """Get the filesystem path for an artifact (whether or not it exists).

        Args:
            artifact_id: The artifact identifier.
            artifact_type: The artifact type subdirectory.

        Returns:
            Path to the artifact file.
        """
        return self.base_dir / artifact_type / f"{artifact_id}.json"

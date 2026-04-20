"""Patch proposal and application for the coding agent."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
from uuid import uuid4

from packages.coding.schemas import Patch, PatchResult
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class Patcher:
    """Proposes, applies, and reverts code patches.

    Patches are represented in unified diff format. The patcher can:
    - Generate a patch from original and modified content
    - Apply a patch to a file (via subprocess patch or direct string replacement)
    - Revert a previously applied patch
    - Validate a patch for basic correctness

    Usage:
        patcher = Patcher()
        patch = patcher.propose(
            file_path="src/main.py",
            original="def foo(): pass",
            modified="def foo(): return 42",
            description="Add return value to foo",
        )
        result = patcher.apply("/path/to/repo", patch)
    """

    def propose(
        self,
        file_path: str,
        original: str,
        modified: str,
        description: str = "",
        confidence: float = 0.5,
        base_hash: Optional[str] = None,
    ) -> Patch:
        """Generate a patch from original and modified content.

        Creates a unified diff between the original and modified content.

        Args:
            file_path: Target file path (relative to repo root).
            original: Original file content.
            modified: Modified file content.
            description: Human-readable description of the change.
            confidence: Confidence score [0, 1].
            base_hash: Hash of the original content for validation.

        Returns:
            Patch object with unified diff.
        """
        diff = self._make_unified_diff(file_path, original, modified)

        if base_hash is None:
            base_hash = hashlib.sha256(original.encode()).hexdigest()[:16]

        patch = Patch(
            id=f"patch_{uuid4().hex[:8]}",
            file_path=file_path,
            diff=diff,
            description=description,
            confidence=confidence,
            base_hash=base_hash,
        )

        logger.info(
            "patch_proposed",
            patch_id=patch.id,
            file_path=file_path,
            confidence=confidence,
            diff_lines=diff.count("\n"),
        )
        return patch

    def apply(self, repo_path: str, patch: Patch) -> PatchResult:
        """Apply a patch to the repository.

        Uses the subprocess `patch` command if available, falls back to
        direct file content replacement.

        Args:
            repo_path: Root directory of the repository.
            patch: Patch to apply.

        Returns:
            PatchResult indicating success or failure.
        """
        target_file = Path(repo_path) / patch.file_path

        if not target_file.is_file():
            return PatchResult(
                success=False,
                errors=[f"Target file not found: {patch.file_path}"],
            )

        # Validate base content hash
        try:
            current_content = target_file.read_text(encoding="utf-8")
            current_hash = hashlib.sha256(current_content.encode()).hexdigest()[:16]
            if patch.base_hash and current_hash != patch.base_hash:
                logger.warning(
                    "patch_base_hash_mismatch",
                    patch_id=patch.id,
                    expected=patch.base_hash,
                    actual=current_hash,
                )
        except OSError as exc:
            return PatchResult(
                success=False,
                errors=[f"Cannot read target file: {exc}"],
            )

        # Try applying via subprocess patch
        try:
            result = subprocess.run(
                ["patch", "--forward", "-p1"],
                input=patch.diff.encode(),
                capture_output=True,
                cwd=repo_path,
                timeout=30,
            )
            if result.returncode == 0:
                logger.info("patch_applied", patch_id=patch.id, method="subprocess")
                return PatchResult(
                    success=True,
                    applied_files=[patch.file_path],
                )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Fallback: direct content replacement
        return self._apply_direct(target_file, patch, current_content)

    def revert(self, repo_path: str, patch: Patch) -> PatchResult:
        """Revert a previously applied patch.

        Attempts to apply the reverse of the patch.

        Args:
            repo_path: Root directory of the repository.
            patch: Patch to revert.

        Returns:
            PatchResult indicating success or failure.
        """
        target_file = Path(repo_path) / patch.file_path

        if not target_file.is_file():
            return PatchResult(
                success=False,
                errors=[f"Target file not found: {patch.file_path}"],
            )

        try:
            result = subprocess.run(
                ["patch", "--reverse", "--forward", "-p1"],
                input=patch.diff.encode(),
                capture_output=True,
                cwd=repo_path,
                timeout=30,
            )
            if result.returncode == 0:
                logger.info("patch_reverted", patch_id=patch.id, method="subprocess")
                return PatchResult(success=True, applied_files=[patch.file_path])
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Fallback: try git checkout
        try:
            result = subprocess.run(
                ["git", "checkout", "--", patch.file_path],
                capture_output=True,
                cwd=repo_path,
                timeout=10,
            )
            if result.returncode == 0:
                logger.info("patch_reverted", patch_id=patch.id, method="git")
                return PatchResult(success=True, applied_files=[patch.file_path])
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        return PatchResult(
            success=False,
            errors=["Could not revert patch by any method"],
        )

    def validate(self, patch: Patch) -> list[str]:
        """Validate a patch for basic correctness.

        Checks that the diff is non-empty and has valid structure.

        Args:
            patch: Patch to validate.

        Returns:
            List of validation error strings (empty if valid).
        """
        errors: list[str] = []

        if not patch.diff.strip():
            errors.append("Patch diff is empty")

        if not patch.file_path.strip():
            errors.append("Patch file_path is empty")

        # Check for basic unified diff structure
        lines = patch.diff.split("\n")
        has_header = any(line.startswith("---") for line in lines[:5])
        has_target = any(line.startswith("+++") for line in lines[:5])

        if not has_header:
            errors.append("Patch missing --- header line")
        if not has_target:
            errors.append("Patch missing +++ target line")

        if patch.confidence < 0 or patch.confidence > 1:
            errors.append(f"Invalid confidence value: {patch.confidence}")

        return errors

    def _make_unified_diff(self, file_path: str, original: str, modified: str) -> str:
        """Generate a unified diff string.

        Args:
            file_path: File path for the diff header.
            original: Original content.
            modified: Modified content.

        Returns:
            Unified diff string.
        """
        import difflib

        orig_lines = original.splitlines(keepends=True)
        mod_lines = modified.splitlines(keepends=True)

        diff_lines = list(difflib.unified_diff(
            orig_lines,
            mod_lines,
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
        ))

        return "".join(diff_lines)

    def _apply_direct(
        self,
        target_file: Path,
        patch: Patch,
        current_content: str,
    ) -> PatchResult:
        """Apply a patch by directly modifying file content.

        Fallback method when subprocess patch is not available.
        Parses the unified diff and applies changes line by line.

        Args:
            target_file: Path to the target file.
            patch: Patch to apply.
            current_content: Current file content.

        Returns:
            PatchResult indicating success or failure.
        """
        try:
            lines = current_content.split("\n")
            diff_lines = patch.diff.split("\n")

            # Parse hunk headers and apply changes
            # This is a simplified parser for common cases
            result_lines: list[str] = list(lines)
            offset = 0

            i = 0
            while i < len(diff_lines):
                line = diff_lines[i]
                if line.startswith("@@"):
                    # Parse hunk header: @@ -start,count +start,count @@
                    parts = line.split("@@")[1].strip().split()
                    old_info = parts[0]  # -start,count
                    old_start = int(old_info[1:].split(",")[0]) - 1  # 0-indexed

                    # Collect changes from this hunk
                    i += 1
                    remove_lines: list[int] = []
                    add_lines: list[tuple[int, str]] = []
                    current_pos = old_start

                    while i < len(diff_lines) and not diff_lines[i].startswith("@@"):
                        hunk_line = diff_lines[i]
                        if hunk_line.startswith("-"):
                            remove_lines.append(current_pos + offset)
                            current_pos += 1
                        elif hunk_line.startswith("+"):
                            add_lines.append((current_pos + offset, hunk_line[1:]))
                        else:
                            current_pos += 1
                        i += 1

                    # Apply removals in reverse order
                    for pos in sorted(remove_lines, reverse=True):
                        if 0 <= pos < len(result_lines):
                            result_lines.pop(pos)
                            offset -= 1

                    # Apply additions in order
                    for pos, content in sorted(add_lines):
                        if 0 <= pos <= len(result_lines):
                            result_lines.insert(pos, content)
                            offset += 1

                    continue
                i += 1

            new_content = "\n".join(result_lines)
            target_file.write_text(new_content, encoding="utf-8")

            logger.info("patch_applied", patch_id=patch.id, method="direct")
            return PatchResult(
                success=True,
                applied_files=[patch.file_path],
            )

        except Exception as exc:
            logger.error("patch_apply_failed", patch_id=patch.id, error=str(exc))
            return PatchResult(
                success=False,
                errors=[f"Direct application failed: {exc}"],
            )

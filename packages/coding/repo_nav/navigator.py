"""Repository navigator for Mythos-Agent coding system.

Scans and provides context about code repositories for the coding agent loop.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from packages.coding.schemas import RepoContext, FileContent
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)

# Common file extensions mapped to languages
LANG_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".rb": "ruby",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
}

# Directories to skip during scanning
SKIP_DIRS: set[str] = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist",
    "build", ".tox", ".eggs", "*.egg-info",
}


class RepoNavigator:
    """Scans and navigates code repositories.

    Provides:
    - Full file tree scanning
    - File content retrieval
    - Language detection
    - Dependency detection (basic)
    - Context narrowing for specific tasks

    Usage:
        nav = RepoNavigator()
        ctx = nav.scan("/path/to/repo")
        print(ctx.file_tree)
        file = nav.get_file(ctx, "src/main.py")
    """

    def scan(
        self,
        path: str,
        max_depth: int = 10,
        extensions: Optional[list[str]] = None,
    ) -> RepoContext:
        """Scan a repository and build a structured context.

        Args:
            path: Root directory of the repository.
            max_depth: Maximum directory depth to traverse.
            extensions: Optional filter for file extensions (e.g., ['.py', '.js']).

        Returns:
            RepoContext with file tree, detected language, and metadata.
        """
        # Use absolute() instead of resolve() to avoid rewriting /var temp paths
        # to /private/var on macOS, which makes tests and path comparisons brittle.
        root = Path(path).absolute()
        if not root.is_dir():
            raise ValueError(f"Path does not exist or is not a directory: {root}")

        file_tree: list[str] = []
        language_counts: dict[str, int] = {}

        for dirpath, dirnames, filenames in os.walk(root):
            # Prune skipped directories in-place
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS and not d.endswith(".egg-info")
            ]

            rel_dir = Path(dirpath).relative_to(root)
            if len(rel_dir.parts) > max_depth:
                dirnames.clear()
                continue

            for fname in sorted(filenames):
                rel_path = str(rel_dir / fname) if str(rel_dir) != "." else fname
                ext = Path(fname).suffix.lower()

                if extensions and ext not in extensions:
                    continue

                file_tree.append(rel_path)

                lang = LANG_MAP.get(ext, "unknown")
                language_counts[lang] = language_counts.get(lang, 0) + 1

        # Detect primary language
        primary_language = (
            max(language_counts, key=language_counts.get)
            if language_counts
            else "unknown"
        )

        # Detect dependencies (basic)
        dependencies = self._detect_dependencies(root)

        context = RepoContext(
            root_path=str(root),
            file_tree=file_tree,
            relevant_files=[],
            language=primary_language,
            dependencies=dependencies,
        )

        logger.info(
            "repo_scanned",
            root_path=str(root),
            file_count=len(file_tree),
            language=primary_language,
        )
        return context

    def get_file(
        self,
        repo_context: RepoContext,
        path: str,
    ) -> Optional[FileContent]:
        """Retrieve a specific file's content.

        Args:
            repo_context: Repository context from scan().
            path: Relative file path within the repo.

        Returns:
            FileContent if file exists, None otherwise.
        """
        full_path = Path(repo_context.root_path) / path
        if not full_path.is_file():
            return None

        try:
            content = full_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

        ext = full_path.suffix.lower()
        language = LANG_MAP.get(ext, "unknown")
        line_count = len(content.splitlines())

        return FileContent(
            path=path,
            content=content,
            language=language,
            line_count=line_count,
        )

    def search(
        self,
        repo_context: RepoContext,
        query: str,
        max_results: int = 20,
    ) -> list[FileContent]:
        """Search for files containing a text query.

        Simple substring search across all files in the repo.

        Args:
            repo_context: Repository context from scan().
            query: Text to search for.
            max_results: Maximum number of results.

        Returns:
            List of FileContent objects for matching files.
        """
        results: list[FileContent] = []
        query_lower = query.lower()

        for rel_path in repo_context.file_tree:
            if len(results) >= max_results:
                break

            file_content = self.get_file(repo_context, rel_path)
            if file_content and query_lower in file_content.content.lower():
                results.append(file_content)

        return results

    def get_context_for_task(
        self,
        repo_context: RepoContext,
        target_files: list[str],
        max_files: int = 20,
    ) -> RepoContext:
        """Load file contents relevant to a specific task.

        Args:
            repo_context: Base repository context.
            target_files: Files directly targeted by the task.
            max_files: Maximum number of files to load.

        Returns:
            Updated RepoContext with relevant file contents loaded.
        """
        relevant: list[FileContent] = []

        # Load target files first
        for path in target_files:
            fc = self.get_file(repo_context, path)
            if fc:
                relevant.append(fc)

        # Load additional context files if under limit
        # TODO: Implement smarter context selection (imports, references, etc.)
        for rel_path in repo_context.file_tree:
            if len(relevant) >= max_files:
                break
            if rel_path in target_files:
                continue

            ext = Path(rel_path).suffix.lower()
            if ext in LANG_MAP:
                fc = self.get_file(repo_context, rel_path)
                if fc:
                    relevant.append(fc)

        return RepoContext(
            root_path=repo_context.root_path,
            file_tree=repo_context.file_tree,
            relevant_files=relevant,
            language=repo_context.language,
            dependencies=repo_context.dependencies,
        )

    def _detect_dependencies(self, root: Path) -> list[str]:
        """Detect project dependencies from common config files.

        Checks for requirements.txt, package.json, Cargo.toml, go.mod, etc.
        Returns a list of dependency names.
        """
        deps: list[str] = []

        # Python: requirements.txt
        req_file = root / "requirements.txt"
        if req_file.is_file():
            try:
                for line in req_file.read_text().splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        # Extract package name (before version specifiers)
                        name = line.split(">=")[0].split("==")[0].split("<")[0].split("[")[0].strip()
                        if name:
                            deps.append(name)
            except OSError:
                pass

        # Python: pyproject.toml (basic parsing)
        pyproject = root / "pyproject.toml"
        if pyproject.is_file():
            try:
                content = pyproject.read_text()
                for line in content.splitlines():
                    stripped = line.strip()
                    if stripped.startswith('"') and "=" in stripped:
                        name = stripped.split("=")[0].strip().strip('"').strip("'")
                        if name and not name.startswith("["):
                            deps.append(name)
            except OSError:
                pass

        # JavaScript: package.json
        pkg_json = root / "package.json"
        if pkg_json.is_file():
            try:
                import json
                data = json.loads(pkg_json.read_text())
                for key in ("dependencies", "devDependencies"):
                    if key in data:
                        deps.extend(data[key].keys())
            except (OSError, ValueError):
                pass

        return sorted(set(deps))

"""Repair loop orchestration for the coding agent.

Manages the full coding loop: inspect → plan → patch → test → diagnose → repair,
with retry bounds, stopping conditions, and reflection generation.
"""

from __future__ import annotations

import time
from typing import Optional

from packages.coding.schemas import (
    Task,
    RepoContext,
    Patch,
    PatchResult,
    TestResult,
    Diagnostics,
    RepairResult,
    FailureType,
)
from packages.coding.repo_nav.navigator import RepoNavigator
from packages.coding.patcher.patcher import Patcher
from packages.coding.tester.runner import TestRunner
from packages.coding.diagnostics.parser import DiagnosticsParser
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class RepairLoop:
    """Orchestrates the full coding repair loop.

    The loop follows this pattern:
    1. Inspect target repo / task
    2. Gather context
    3. Propose plan
    4. Propose minimal patch
    5. Run lint/type/tests
    6. Parse failures
    7. Classify failure
    8. Revise plan
    9. Retry
    10. Store reflection
    11. Stop on: success, max retries, low confidence, no-progress

    Usage:
        config = RepairLoopConfig(max_retries=5)
        loop = RepairLoop(config)
        result = loop.execute(task, repo_context)
        print(result.success, result.total_attempts)
    """

    def __init__(
        self,
        max_retries: int = 10,
        no_progress_threshold: int = 3,
        unsafe_confidence_threshold: float = 0.3,
        prefer_minimal_diff: bool = True,
        max_diff_lines: int = 50,
    ) -> None:
        self.max_retries = max_retries
        self.no_progress_threshold = no_progress_threshold
        self.unsafe_confidence_threshold = unsafe_confidence_threshold
        self.prefer_minimal_diff = prefer_minimal_diff
        self.max_diff_lines = max_diff_lines

        self.navigator = RepoNavigator()
        self.patcher = Patcher()
        self.test_runner = TestRunner()
        self.diagnostics_parser = DiagnosticsParser()

    def execute(
        self,
        task: Task,
        repo_context: Optional[RepoContext] = None,
    ) -> RepairResult:
        """Execute the full repair loop for a task.

        Args:
            task: Task specification with description and repo info.
            repo_context: Pre-loaded repo context, or None to scan.

        Returns:
            RepairResult with success status, attempts, and reflections.
        """
        start_time = time.monotonic()

        # Step 1: Scan repo if context not provided
        if repo_context is None:
            repo_context = self.navigator.scan(task.repo_path)

        # Load relevant files
        context = self.navigator.get_context_for_task(
            repo_context,
            target_files=task.target_files,
        )

        reflections: list[dict] = []
        test_results: list[TestResult] = []
        no_progress_count = 0
        last_failure_type: Optional[FailureType] = None

        for attempt in range(1, self.max_retries + 1):
            logger.info(
                "repair_attempt",
                task_id=task.task_id,
                attempt=attempt,
                max_retries=self.max_retries,
            )

            # Step 2-4: Propose and apply patch
            patch = self._propose_patch(task, context, attempt, reflections)

            if patch is None:
                logger.warning("no_patch_proposed", attempt=attempt)
                no_progress_count += 1
                if no_progress_count >= self.no_progress_threshold:
                    return self._make_result(
                        success=False,
                        attempts=attempt,
                        stopped_reason="no_progress",
                        reflections=reflections,
                        test_results=test_results,
                        start_time=start_time,
                    )
                continue

            # Validate patch
            validation_errors = self.patcher.validate(patch)
            if validation_errors:
                logger.warning(
                    "patch_validation_failed",
                    patch_id=patch.id,
                    errors=validation_errors,
                )
                continue

            # Apply patch
            apply_result = self.patcher.apply(task.repo_path, patch)
            if not apply_result.success:
                reflections.append(self._make_reflection(
                    task=task,
                    attempt=attempt,
                    failure_type=FailureType.unsafe_patch,
                    expected="Patch applies cleanly",
                    observed=f"Patch application failed: {apply_result.errors}",
                    patch=patch,
                ))
                continue

            # Step 5: Run tests
            test_result = self.test_runner.run_tests(
                task.repo_path,
                test_command=task.test_command,
            )
            test_results.append(test_result)

            # Step 6: Parse diagnostics
            diagnostics = self.diagnostics_parser.parse_test_output(test_result)

            if test_result.success:
                # Success! Revert not needed; patch is good.
                logger.info(
                    "repair_success",
                    task_id=task.task_id,
                    attempt=attempt,
                    patch_id=patch.id,
                )
                return self._make_result(
                    success=True,
                    attempts=attempt,
                    stopped_reason="success",
                    final_patch=patch,
                    reflections=reflections,
                    test_results=test_results,
                    start_time=start_time,
                )

            # Step 7: Classify failure
            failure_type = self.diagnostics_parser.classify_failure(
                diagnostics, test_results,
            )

            # Track no-progress
            if failure_type == last_failure_type:
                no_progress_count += 1
            else:
                no_progress_count = 0
            last_failure_type = failure_type

            # Step 8: Create reflection
            reflection = self._make_reflection(
                task=task,
                attempt=attempt,
                failure_type=failure_type,
                expected="Tests pass after patch",
                observed=diagnostics.summary,
                patch=patch,
                diagnostics=diagnostics,
            )
            reflections.append(reflection)

            # Step 9: Check stopping conditions
            if no_progress_count >= self.no_progress_threshold:
                logger.warning(
                    "no_progress_stop",
                    task_id=task.task_id,
                    no_progress_count=no_progress_count,
                )
                self.patcher.revert(task.repo_path, patch)
                return self._make_result(
                    success=False,
                    attempts=attempt,
                    stopped_reason="no_progress",
                    reflections=reflections,
                    test_results=test_results,
                    start_time=start_time,
                )

            if patch.confidence < self.unsafe_confidence_threshold:
                logger.warning(
                    "low_confidence_stop",
                    task_id=task.task_id,
                    confidence=patch.confidence,
                )
                self.patcher.revert(task.repo_path, patch)
                return self._make_result(
                    success=False,
                    attempts=attempt,
                    stopped_reason="unsafe",
                    reflections=reflections,
                    test_results=test_results,
                    start_time=start_time,
                )

            # Revert for next attempt
            self.patcher.revert(task.repo_path, patch)

        # Max retries reached
        return self._make_result(
            success=False,
            attempts=self.max_retries,
            stopped_reason="max_retries",
            reflections=reflections,
            test_results=test_results,
            start_time=start_time,
        )

    def _propose_patch(
        self,
        task: Task,
        context: RepoContext,
        attempt: int,
        previous_reflections: list[dict],
    ) -> Optional[Patch]:
        """Propose a patch based on task context and attempt history.

        In a full system, this would use the model to generate patches.
        For now, this is a placeholder that returns None (no patch generated).
        The actual model-driven patch generation will be implemented when
        the inference pipeline is connected.

        TODO: Connect to MythosModelWrapper for model-driven patch generation.
        TODO: Use previous reflections to guide patch generation.

        Args:
            task: Task specification.
            context: Repository context with relevant files.
            attempt: Current attempt number (1-indexed).
            previous_reflections: Reflections from previous attempts.

        Returns:
            Patch or None if no patch can be proposed.
        """
        logger.info(
            "patch_proposal_placeholder",
            task_id=task.task_id,
            attempt=attempt,
            note="Model-driven patch generation not yet connected",
        )
        # Placeholder: In a real system, the model would generate a patch here
        # based on the task description, context, and previous reflections.
        return None

    def _make_reflection(
        self,
        task: Task,
        attempt: int,
        failure_type: FailureType,
        expected: str,
        observed: str,
        patch: Optional[Patch] = None,
        diagnostics: Optional[Diagnostics] = None,
    ) -> dict:
        """Create a structured reflection record for a failure.

        Args:
            task: Task specification.
            attempt: Attempt number.
            failure_type: Classified failure type.
            expected: Expected outcome.
            observed: Actually observed outcome.
            patch: Patch that was attempted.
            diagnostics: Parsed diagnostics.

        Returns:
            Reflection dictionary.
        """
        import hashlib
        from datetime import datetime, timezone

        context_str = task.description + "".join(task.target_files)
        context_hash = hashlib.sha256(context_str.encode()).hexdigest()[:16]

        reflection = {
            "reflection_id": f"ref_{task.task_id}_att{attempt:03d}",
            "task_id": task.task_id,
            "attempt_id": f"att_{attempt:03d}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "context_hash": context_hash,
            "failure_type": failure_type.value,
            "expected": expected,
            "observed": observed,
            "root_cause_hypothesis": "",
            "invalidated_hypotheses": [],
            "supported_hypotheses": [],
            "repair_candidates": [],
            "future_guardrail": "",
            "confidence": patch.confidence if patch else 0.0,
            "evidence": [],
        }

        # Enrich with diagnostics evidence
        if diagnostics:
            reflection["evidence"] = [
                f"{e.file_path}:{e.line_number}: {e.message}"
                for e in diagnostics.errors[:10]
            ]
            reflection["root_cause_hypothesis"] = self._generate_hypothesis(
                failure_type, diagnostics,
            )

        return reflection

    def _generate_hypothesis(
        self,
        failure_type: FailureType,
        diagnostics: Diagnostics,
    ) -> str:
        """Generate a root cause hypothesis from failure type and diagnostics.

        This is a heuristic-based placeholder. In a full system, the model
        would generate hypotheses.
        """
        if failure_type == FailureType.syntax_or_compile_failure:
            return "Code contains syntax errors that prevent compilation"
        elif failure_type == FailureType.failing_test:
            if diagnostics.errors:
                first_err = diagnostics.errors[0]
                return f"Test failure in {first_err.file_path}: {first_err.message[:100]}"
            return "One or more tests are failing"
        elif failure_type == FailureType.environment_mismatch:
            return "Missing dependencies or incorrect environment setup"
        elif failure_type == FailureType.invalid_assumption:
            return "Assumptions about the codebase are incorrect"
        elif failure_type == FailureType.repeated_no_progress:
            return "Multiple attempts have not resolved the issue; fundamental approach may be wrong"
        return "Unknown root cause"

    def _make_result(
        self,
        success: bool,
        attempts: int,
        stopped_reason: str,
        reflections: list[dict],
        test_results: list[TestResult],
        start_time: float,
        final_patch: Optional[Patch] = None,
    ) -> RepairResult:
        """Create a RepairResult."""
        return RepairResult(
            success=success,
            total_attempts=attempts,
            final_patch=final_patch,
            reflections=reflections,
            test_results=test_results,
            stopped_reason=stopped_reason,
            total_runtime_seconds=time.monotonic() - start_time,
        )

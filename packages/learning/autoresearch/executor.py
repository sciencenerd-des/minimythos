"""Execution backends for the auto-research control plane."""

from __future__ import annotations

import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from packages.learning.autoresearch.schemas import TrainingStage, PerformanceSnapshot, ResearchLoopConfig
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ExecutionResult:
    """Structured result from a training or evaluation execution."""

    executed: bool
    success: bool
    command: str = ""
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0
    artifact_paths: list[str] = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.artifact_paths is None:
            self.artifact_paths = []


class TrainingExecutor(ABC):
    """Abstract execution backend for a training stage."""

    @abstractmethod
    def run(
        self,
        stage: TrainingStage,
        model_config_path: str,
        training_config_path: str,
        output_dir: str,
        extra_args: Optional[list[str]] = None,
    ) -> ExecutionResult:
        ...


class EvaluationExecutor(ABC):
    """Abstract execution backend for model evaluation."""

    @abstractmethod
    def run(
        self,
        model_config_path: str,
        eval_config_path: str,
        output_dir: str,
        extra_args: Optional[list[str]] = None,
    ) -> ExecutionResult:
        ...


class DryRunTrainingExecutor(TrainingExecutor):
    """Default executor that records planned runs without executing them.

    This keeps the control plane usable before the actual trainer is wired up.
    """

    def run(
        self,
        stage: TrainingStage,
        model_config_path: str,
        training_config_path: str,
        output_dir: str,
        extra_args: Optional[list[str]] = None,
    ) -> ExecutionResult:
        command = (
            f'"{sys.executable}" scripts/train_stage.py --stage {stage.value} '
            f"--model-config {model_config_path} --training-config {training_config_path} "
            f"--output-dir {output_dir}"
        )
        if extra_args:
            command += " " + " ".join(extra_args)
        logger.info("dry_run_training", stage=stage.value, command=command)
        return ExecutionResult(
            executed=False,
            success=False,
            command=command,
            notes="dry-run only; no trainer backend attached",
        )


class DryRunEvaluationExecutor(EvaluationExecutor):
    """Default evaluation executor that records planned runs without executing them."""

    def run(
        self,
        model_config_path: str,
        eval_config_path: str,
        output_dir: str,
        extra_args: Optional[list[str]] = None,
    ) -> ExecutionResult:
        command = (
            f'"{sys.executable}" scripts/run_eval.py --model-config {model_config_path} '
            f"--config {eval_config_path} --output-dir {output_dir}"
        )
        if extra_args:
            command += " " + " ".join(extra_args)
        logger.info("dry_run_eval", command=command)
        return ExecutionResult(
            executed=False,
            success=False,
            command=command,
            notes="dry-run only; no evaluator backend attached",
        )


class CommandTrainingExecutor(TrainingExecutor):
    """Optional command-based executor for live training runs."""

    def __init__(self, timeout: int = 60 * 60 * 24) -> None:
        self.timeout = timeout

    def run(
        self,
        stage: TrainingStage,
        model_config_path: str,
        training_config_path: str,
        output_dir: str,
        extra_args: Optional[list[str]] = None,
    ) -> ExecutionResult:
        cmd = [
            sys.executable,
            "scripts/train_stage.py",
            "--stage",
            stage.value,
            "--model-config",
            model_config_path,
            "--training-config",
            training_config_path,
            "--output-dir",
            output_dir,
        ]
        if extra_args:
            cmd.extend(extra_args)
        logger.info("training_command", command=" ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        return ExecutionResult(
            executed=True,
            success=proc.returncode == 0,
            command=" ".join(cmd),
            stdout=proc.stdout,
            stderr=proc.stderr,
            return_code=proc.returncode,
            notes="command executor",
        )


class CommandEvaluationExecutor(EvaluationExecutor):
    """Optional command-based evaluator."""

    def __init__(self, timeout: int = 60 * 60 * 6) -> None:
        self.timeout = timeout

    def run(
        self,
        model_config_path: str,
        eval_config_path: str,
        output_dir: str,
        extra_args: Optional[list[str]] = None,
    ) -> ExecutionResult:
        cmd = [
            sys.executable,
            "scripts/run_eval.py",
            "--model-config",
            model_config_path,
            "--config",
            eval_config_path,
            "--output-dir",
            output_dir,
        ]
        if extra_args:
            cmd.extend(extra_args)
        logger.info("eval_command", command=" ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        return ExecutionResult(
            executed=True,
            success=proc.returncode == 0,
            command=" ".join(cmd),
            stdout=proc.stdout,
            stderr=proc.stderr,
            return_code=proc.returncode,
            notes="command executor",
        )

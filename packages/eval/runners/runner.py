"""Live evaluation runner for coding and interactive benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from packages.core.config.models import EvalConfig, BenchmarkConfig
from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper
from packages.coding.repair_loop.loop import RepairLoop
from packages.coding.schemas import Task
from packages.eval.metrics.computer import MetricComputer, TaskEvalResult
from packages.eval.reports.report import EvalReport
from packages.envs.registry import build_default_registry
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvalRunSummary:
    report: EvalReport
    checkpoint_path: str = ""
    notes: str = ""
    task_count: int = 0
    env_count: int = 0


class LiveEvalRunner:
    """Run live evaluation over coding and interactive benchmarks."""

    def __init__(self, model: MythosModelWrapper) -> None:
        self.model = model
        self.metric_computer = MetricComputer()
        self.registry = build_default_registry()

    def run(
        self,
        config: EvalConfig,
        output_dir: str,
        checkpoint_path: str = "",
    ) -> EvalRunSummary:
        report = EvalReport(name=config.name, config_hash=self._config_hash(config))
        task_count = 0
        env_count = 0

        for bench in config.benchmarks:
            if bench.type == "coding":
                results = self._run_coding_benchmark(bench)
                task_count += len(results)
                for r in results:
                    report.add_task_result(r)
            elif bench.type in {"gymnasium", "minigrid", "babyai", "crafter", "procgen", "textworld", "nethack", "toy_grid"}:
                results = self._run_env_benchmark(bench)
                env_count += len(results)
                for r in results:
                    report.add_task_result(r)
            elif bench.type == "arc":
                results = self._run_arc_benchmark(bench)
                env_count += len(results)
                for r in results:
                    report.add_task_result(r)
            else:
                logger.warning("unknown_benchmark_type", type=bench.type)

        metrics = report.finalize()
        filepath = report.save(output_dir)
        logger.info("evaluation_complete", report=filepath, metrics=metrics.__dict__)
        return EvalRunSummary(
            report=report,
            checkpoint_path=checkpoint_path,
            notes=f"saved={filepath}",
            task_count=task_count,
            env_count=env_count,
        )

    def _run_coding_benchmark(self, bench: BenchmarkConfig) -> list[TaskEvalResult]:
        results: list[TaskEvalResult] = []
        if not bench.tasks_dir:
            return results

        tasks_dir = Path(bench.tasks_dir)
        if not tasks_dir.exists():
            return results

        repair = RepairLoop(max_retries=bench.max_attempts)
        for task_file in sorted(tasks_dir.glob("*.json")):
            try:
                with open(task_file) as fh:
                    raw = json.load(fh)
                task = Task.model_validate(raw)
            except Exception as exc:
                logger.warning("coding_task_load_failed", file=str(task_file), error=str(exc))
                continue

            try:
                outcome = repair.execute(task)
                results.append(
                    TaskEvalResult(
                        task_id=task.task_id,
                        success=outcome.success,
                        score=1.0 if outcome.success else 0.0,
                        attempts=outcome.total_attempts,
                        runtime_seconds=outcome.total_runtime_seconds,
                        patch_size_lines=len(outcome.final_patch.diff.splitlines()) if outcome.final_patch else 0,
                        regression_count=0 if outcome.success else 1,
                        details={"stopped_reason": outcome.stopped_reason},
                    )
                )
            except Exception as exc:
                logger.error("coding_task_failed", task_id=task.task_id, error=str(exc))
                results.append(
                    TaskEvalResult(
                        task_id=task.task_id,
                        success=False,
                        score=0.0,
                        attempts=bench.max_attempts,
                        runtime_seconds=0.0,
                        details={"error": str(exc)},
                    )
                )
        return results

    def _run_env_benchmark(self, bench: BenchmarkConfig) -> list[TaskEvalResult]:
        results: list[TaskEvalResult] = []
        env_name = self._benchmark_env_name(bench)
        episodes = bench.num_episodes or 1

        for episode_idx in range(episodes):
            try:
                result = self._run_single_env_episode(env_name, bench, episode_idx)
                results.append(result)
            except Exception as exc:
                logger.error("env_benchmark_failed", env_name=env_name, error=str(exc))
                results.append(
                    TaskEvalResult(
                        task_id=f"{env_name}_{episode_idx}",
                        success=False,
                        score=0.0,
                        attempts=1,
                        runtime_seconds=0.0,
                        details={"error": str(exc)},
                    )
                )
        return results

    def _run_single_env_episode(
        self,
        env_name: str,
        bench: BenchmarkConfig,
        episode_idx: int,
    ) -> TaskEvalResult:
        if ":" in env_name:
            family, env_id = env_name.split(":", 1)
        else:
            family, env_id = env_name, None

        kwargs: dict[str, Any] = {}
        if env_id:
            if family in {"gymnasium", "minigrid", "babyai", "nethack"}:
                kwargs["env_id"] = env_id
            elif family == "procgen":
                kwargs["env_name"] = env_id
            elif family == "textworld":
                kwargs["game_file"] = env_id
        elif bench.env_name:
            kwargs["env_name"] = bench.env_name
        if bench.game_file:
            kwargs["game_file"] = bench.game_file
        try:
            env = self.registry.create(family, **kwargs)
        except Exception as exc:
            logger.warning("eval_env_unavailable", env_name=env_name, error=str(exc))
            return TaskEvalResult(
                task_id=f"{family}:{env_id or family}:{episode_idx}",
                success=False,
                score=0.0,
                attempts=1,
                runtime_seconds=0.0,
                details={"skipped": True, "reason": str(exc)},
            )
        obs, info = env.reset(seed=bench.seed + episode_idx if bench.seed is not None else None)
        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        try:
            for _ in range(bench.max_steps):
                action = self._policy_action(obs, env.action_space())
                step = env.step(action)
                obs = step.observation
                total_reward += step.reward
                steps += 1
                terminated = step.terminated
                truncated = step.truncated
                if terminated or truncated:
                    break
        finally:
            env.close()

        success = bool(terminated and total_reward > 0)
        return TaskEvalResult(
            task_id=f"{family}:{env_id or family}:{episode_idx}",
            success=success,
            score=float(total_reward),
            attempts=1,
            runtime_seconds=float(steps),
            patch_size_lines=0,
            details={"terminated": terminated, "truncated": truncated},
        )

    def _run_arc_benchmark(self, bench: BenchmarkConfig) -> list[TaskEvalResult]:
        # ARC adapter is intentionally generic: load JSON tasks from a directory if present.
        if not bench.dataset_dir:
            return []
        dataset = Path(bench.dataset_dir)
        if not dataset.exists():
            return []
        results: list[TaskEvalResult] = []
        for idx, task_file in enumerate(sorted(dataset.glob("*.json"))):
            try:
                with open(task_file) as fh:
                    raw = json.load(fh)
                # Generic adapter: the task file should contain an observation/action curriculum,
                # but we keep the loader intentionally open-ended.
                score = 0.0
                if isinstance(raw, dict):
                    score = float(raw.get("score", 0.0))
                results.append(
                    TaskEvalResult(
                        task_id=f"arc_{idx}",
                        success=score >= 1.0,
                        score=score,
                        attempts=raw.get("attempts", 1) if isinstance(raw, dict) else 1,
                        runtime_seconds=0.0,
                        details={"source": str(task_file)},
                    )
                )
            except Exception as exc:
                results.append(
                    TaskEvalResult(
                        task_id=f"arc_{idx}",
                        success=False,
                        score=0.0,
                        attempts=1,
                        runtime_seconds=0.0,
                        details={"error": str(exc)},
                    )
                )
        return results

    def _benchmark_env_name(self, bench: BenchmarkConfig) -> str:
        if bench.type in {"gymnasium", "minigrid", "babyai", "nethack"} and bench.env_id:
            return f"{bench.type}:{bench.env_id}"
        if bench.type == "procgen" and bench.env_name:
            return f"procgen:{bench.env_name}"
        if bench.type == "textworld" and bench.game_file:
            return f"textworld:{bench.game_file}"
        return bench.type

    def _policy_action(self, observation: Any, action_space: Any) -> Any:
        tokens = self._tokenize_observation(observation)
        input_ids = torch.tensor([tokens], dtype=torch.long, device=self.model.device)
        hidden = self.model.encode_hidden(input_ids, n_loops=self.model.get_config().mythos.max_loop_iters)
        if "action" in self.model._heads:
            logits = self.model._heads["action"](hidden).logits[:, -1, :]
            action_idx = int(torch.argmax(logits, dim=-1).item())
        else:
            action_idx = 0
        return self._index_to_action(action_idx, action_space)

    def _tokenize_observation(self, observation: Any) -> list[int]:
        text = self._stringify(observation)
        vocab = self.model.get_config().mythos.vocab_size
        return [ord(ch) % vocab for ch in text][:1024] or [0]

    def _stringify(self, observation: Any) -> str:
        if isinstance(observation, dict):
            try:
                return json.dumps(observation, sort_keys=True, default=str)
            except Exception:
                return str(observation)
        return str(observation)

    def _index_to_action(self, action_index: int, action_space: Any) -> Any:
        if hasattr(action_space, "n"):
            return int(action_index) % int(action_space.n)
        if isinstance(action_space, list) and action_space:
            return action_space[int(action_index) % len(action_space)]
        if hasattr(action_space, "sample"):
            return action_space.sample()
        return int(action_index)

    def _config_hash(self, config: EvalConfig) -> str:
        payload = config.model_dump_json()
        import hashlib

        return hashlib.sha256(payload.encode()).hexdigest()[:16]

"""Architecture search policy for auto-research."""

from __future__ import annotations

from typing import Optional
from uuid import uuid4

from packages.core.config.models import MythosModelConfig, MythosConfig, HeadsConfig
from packages.learning.autoresearch.schemas import ArchitectureProposal, PerformanceSnapshot
from packages.learning.autoresearch.monitor import PerformanceMonitor
from packages.planner.mcts.search import ArchitectureMCTSPlanner
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


class ArchitectureSearchPolicy:
    """Heuristic policy that mutates model architecture from observed metrics.

    The goal is not arbitrary novelty; the goal is to discover architectures
    that improve capability-per-parameter under local-first constraints.
    """

    def __init__(
        self,
        model_min_name: str = "mythos_3b_research",
        selection_metric: str = "task_success_rate",
        max_candidates: int = 8,
        parameter_budget_b: float = 4.0,
        search_mode: str = "heuristic",
        mcts_iterations: int = 64,
    ) -> None:
        self.model_min_name = model_min_name
        self.selection_metric = selection_metric
        self.max_candidates = max_candidates
        self.parameter_budget_b = parameter_budget_b
        self.search_mode = search_mode
        self.mcts_iterations = mcts_iterations
        self.mcts = ArchitectureMCTSPlanner()

    def propose_next(
        self,
        current_model: MythosModelConfig | MythosConfig,
        history: list[PerformanceSnapshot],
        monitor: PerformanceMonitor,
        source_signal: str = "plateau",
    ) -> ArchitectureProposal | None:
        if not history:
            return None

        last = history[-1]
        metrics = last.metrics
        mutations: dict[str, object] = {}
        rationale: list[str] = []
        expected_gain: list[str] = []
        risks: list[str] = []

        if isinstance(current_model, MythosModelConfig):
            arch = current_model.mythos
            heads = current_model.heads
            parent_name = current_model.name
        else:
            arch = current_model
            heads = HeadsConfig()
            parent_name = getattr(current_model, "name", self.model_min_name)

        # Core heuristic: if the model is underthinking, give it more recurrent depth;
        # if it is unstable or regressive, strengthen sharing and reduce top-k breadth.
        no_progress = metrics.get("no_progress_rate", 0.0)
        regression = metrics.get("regression_count", 0.0)
        success = metrics.get("task_success_rate", 0.0)
        runtime = metrics.get("runtime_mean", 0.0)
        held_out = metrics.get("held_out_generalization", 0.0)

        if self.search_mode == "mcts":
            mutations, rationale, expected_gain, risks = self._propose_via_mcts(
                arch=arch,
                heads=heads,
                metrics=metrics,
            )
        else:
            if no_progress >= 0.25:
                mutations["mythos.max_loop_iters"] = min(arch.max_loop_iters + 4, 32)
                mutations["mythos.act_threshold"] = max(arch.act_threshold - 0.02, 0.90)
                rationale.append("High no-progress suggests insufficient recurrent depth or late halting.")
                expected_gain.append("Improve obstruction recovery and deeper reasoning")
                risks.append("Longer inference time")

            if regression >= 1:
                mutations["mythos.n_shared_experts"] = min(arch.n_shared_experts + 1, 8)
                mutations["mythos.n_experts_per_tok"] = max(2, arch.n_experts_per_tok - 1)
                rationale.append("Regressions suggest over-specialized routing; increase shared basis.")
                expected_gain.append("Improve stability and reduce brittle routing")
                risks.append("Possible throughput reduction")

            if success < 0.35 and held_out < 0.35:
                mutations["heads.world_state.enabled"] = True
                mutations["heads.world_state.latent_dim"] = max(
                    heads.world_state.latent_dim or 64,
                    128,
                )
                mutations["heads.hypothesis.enabled"] = True
                rationale.append("Poor generalization suggests better latent world-state and hypothesis scaffolding.")
                expected_gain.append("Improve planning and recovery on novel tasks")
                risks.append("More auxiliary loss complexity")

            if runtime < 0.0:  # unreachable but keeps the branch explicit for future calibration
                pass

            if not mutations:
                mutations["mythos.q_lora_rank"] = min(arch.q_lora_rank + 128, 2048)
                mutations["mythos.kv_lora_rank"] = min(arch.kv_lora_rank + 64, 1024)
                mutations["mythos.lora_rank"] = min(arch.lora_rank + 4, 64)
                rationale.append("No strong failure signal; explore richer latent capacity and adapters.")
                expected_gain.append("Potentially improve compositional capacity")
                risks.append("Higher memory/compute cost")

        proposed = self._apply_mutations(current_model, mutations)
        proposal = ArchitectureProposal(
            parent_model_path=parent_name,
            proposed_model_path=proposed.name,
            rationale="; ".join(rationale),
            mutation_summary=mutations,
            expected_gain=expected_gain,
            risks=risks,
            source_signal=source_signal,
        )
        logger.info(
            "architecture_proposal_generated",
            proposal_id=proposal.proposal_id,
            model=proposal.proposed_model_path,
            mutations=mutations,
        )
        return proposal

    def _propose_via_mcts(
        self,
        arch: MythosConfig,
        heads: HeadsConfig,
        metrics: dict[str, float],
    ) -> tuple[dict[str, object], list[str], list[str], list[str]]:
        actions = self._candidate_actions(arch, heads, metrics)
        root_state = {"actions": []}

        def expand_fn(state: dict[str, object]) -> list[str]:
            used = set(state.get("actions", []))
            return [a for a in actions if a not in used]

        def transition_fn(state: dict[str, object], action: str) -> dict[str, object]:
            return {"actions": list(state.get("actions", [])) + [action]}

        def reward_fn(state: dict[str, object]) -> float:
            return self._score_actions(list(state.get("actions", [])), arch, heads, metrics)

        plan = self.mcts.search(
            root_state=root_state,
            expand_fn=expand_fn,
            transition_fn=transition_fn,
            reward_fn=reward_fn,
            iterations=self.mcts_iterations,
        )
        actions_seq = list(plan.actions)
        if not actions_seq and plan.state is not None:
            actions_seq = list(plan.state.get("actions", []))
        mutations = self._actions_to_mutations(actions_seq, arch, heads)
        rationale = [f"MCTS selected actions: {', '.join(actions_seq)}"] if actions_seq else ["MCTS found no improving action bundle."]
        expected_gain = self._expected_gain_for_actions(actions_seq)
        risks = self._risks_for_actions(actions_seq)
        return mutations, rationale, expected_gain, risks

    def _candidate_actions(
        self,
        arch: MythosConfig,
        heads: HeadsConfig,
        metrics: dict[str, float],
    ) -> list[str]:
        actions: list[str] = []
        if metrics.get("no_progress_rate", 0.0) >= 0.20:
            actions.extend(["increase_depth", "lower_halting"])
        if metrics.get("regression_count", 0.0) >= 1:
            actions.extend(["increase_shared_experts", "reduce_topk"])
        if metrics.get("task_success_rate", 0.0) < 0.35 or metrics.get("held_out_generalization", 0.0) < 0.35:
            actions.extend(["enable_world_state", "enable_hypothesis"])
        actions.append("increase_adapter_capacity")
        return list(dict.fromkeys(actions))[: self.max_candidates]

    def _score_actions(
        self,
        actions: list[str],
        arch: MythosConfig,
        heads: HeadsConfig,
        metrics: dict[str, float],
    ) -> float:
        score = 0.0
        no_progress = metrics.get("no_progress_rate", 0.0)
        regression = metrics.get("regression_count", 0.0)
        success = metrics.get("task_success_rate", 0.0)
        held_out = metrics.get("held_out_generalization", 0.0)

        if "increase_depth" in actions:
            score += no_progress * 2.0
        if "lower_halting" in actions:
            score += no_progress * 1.0
        if "increase_shared_experts" in actions:
            score += regression * 2.0
        if "reduce_topk" in actions:
            score += regression * 1.0
        if "enable_world_state" in actions:
            score += (1.0 - held_out) * 2.0
        if "enable_hypothesis" in actions:
            score += (1.0 - held_out) * 1.5
        if "increase_adapter_capacity" in actions:
            score += max(0.2, 1.0 - success) * 0.5
        score -= 0.05 * max(0, len(actions) - 2)
        return score

    def _actions_to_mutations(
        self,
        actions: list[str],
        arch: MythosConfig,
        heads: HeadsConfig,
    ) -> dict[str, object]:
        mutations: dict[str, object] = {}
        for action in actions:
            if action == "increase_depth":
                mutations["mythos.max_loop_iters"] = min(max(arch.max_loop_iters + 4, 8), 32)
            elif action == "lower_halting":
                mutations["mythos.act_threshold"] = max(arch.act_threshold - 0.02, 0.90)
            elif action == "increase_shared_experts":
                mutations["mythos.n_shared_experts"] = min(arch.n_shared_experts + 1, 8)
            elif action == "reduce_topk":
                mutations["mythos.n_experts_per_tok"] = max(2, arch.n_experts_per_tok - 1)
            elif action == "enable_world_state":
                mutations["heads.world_state.enabled"] = True
                mutations["heads.world_state.latent_dim"] = max(heads.world_state.latent_dim or 64, 128)
            elif action == "enable_hypothesis":
                mutations["heads.hypothesis.enabled"] = True
                mutations["heads.hypothesis.num_hypotheses"] = max(heads.hypothesis.num_hypotheses or 5, 8)
            elif action == "increase_adapter_capacity":
                mutations["mythos.q_lora_rank"] = min(arch.q_lora_rank + 128, 2048)
                mutations["mythos.kv_lora_rank"] = min(arch.kv_lora_rank + 64, 1024)
                mutations["mythos.lora_rank"] = min(arch.lora_rank + 4, 64)
        return mutations

    def _expected_gain_for_actions(self, actions: list[str]) -> list[str]:
        mapping = {
            "increase_depth": "Improve deeper reasoning",
            "lower_halting": "Allow more compute on harder tasks",
            "increase_shared_experts": "Reduce routing brittleness",
            "reduce_topk": "Reduce over-specialization",
            "enable_world_state": "Improve latent planning",
            "enable_hypothesis": "Improve structured failure hypotheses",
            "increase_adapter_capacity": "Increase post-training adaptability",
        }
        return [mapping[a] for a in actions if a in mapping]

    def _risks_for_actions(self, actions: list[str]) -> list[str]:
        risks: list[str] = []
        if "increase_depth" in actions:
            risks.append("Higher inference cost")
        if "increase_shared_experts" in actions or "reduce_topk" in actions:
            risks.append("Possible throughput reduction")
        if "enable_world_state" in actions or "enable_hypothesis" in actions:
            risks.append("More auxiliary objectives")
        if "increase_adapter_capacity" in actions:
            risks.append("Higher memory usage")
        return risks or ["Exploratory mutation bundle"]

    def _apply_mutations(
        self,
        model: MythosModelConfig | MythosConfig,
        mutations: dict[str, object],
    ) -> MythosModelConfig:
        if isinstance(model, MythosModelConfig):
            data = model.model_dump()
            base_name = model.name
        else:
            data = MythosModelConfig(mythos=model).model_dump()
            base_name = getattr(model, "name", self.model_min_name)

        for key, value in mutations.items():
            path = key.split(".")
            cursor = data
            for part in path[:-1]:
                cursor = cursor[part]
            cursor[path[-1]] = value

        # preserve the old name as prefix, but stamp a mutation tag
        data["name"] = f"{base_name}_mut_{uuid4().hex[:8]}"
        return MythosModelConfig(**data)

"""Beam search planner for Mythos-Agent.

Searches over candidate action sequences by expanding the top-K
candidates at each step, using a world model for evaluation.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SearchNode:
    """A node in the beam search tree.

    Attributes:
        action_sequence: Ordered list of actions taken so far.
        score: Cumulative score for this action sequence.
        state: Current predicted state (from world model).
        depth: Current depth in the search tree.
    """

    action_sequence: list[dict] = field(default_factory=list)
    score: float = 0.0
    state: dict = field(default_factory=dict)
    depth: int = 0

    def __lt__(self, other: SearchNode) -> bool:
        # Higher score = better, so negate for min-heap
        return self.score > other.score


class BeamSearchPlanner:
    """Beam search over candidate action sequences.

    At each step, expands the top `beam_width` candidates by evaluating
    all possible next actions using a scoring function. The scoring function
    can integrate world model predictions, value estimates, and policy priors.

    Args:
        beam_width: Number of candidates to keep at each step.
        max_depth: Maximum search depth.
        temperature: Softmax temperature for action scoring.

    Usage:
        planner = BeamSearchPlanner(beam_width=5, max_depth=10)
        plan = planner.search(
            initial_state={},
            action_space=[{"type": "patch"}, {"type": "test"}, {"type": "inspect"}],
            score_fn=my_score_fn,
        )
    """

    def __init__(
        self,
        beam_width: int = 5,
        max_depth: int = 10,
        temperature: float = 1.0,
    ) -> None:
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.temperature = temperature

    def search(
        self,
        initial_state: dict,
        action_space: list[dict],
        score_fn: callable,
        stop_fn: Optional[callable] = None,
        max_depth: Optional[int] = None,
    ) -> list[SearchNode]:
        """Run beam search over the action space.

        Args:
            initial_state: Starting state dictionary.
            action_space: List of possible actions (dict with 'type' and params).
            score_fn: Function(state, action_sequence) → float.
            stop_fn: Optional function(state) → bool, stops search if True.
            max_depth: Override max depth for this search.

        Returns:
            List of SearchNode results sorted by score (best first).
        """
        depth = max_depth or self.max_depth

        # Initialize beam with empty action sequence
        initial_node = SearchNode(
            action_sequence=[],
            score=0.0,
            state=initial_state,
            depth=0,
        )
        beam: list[SearchNode] = [initial_node]
        results: list[SearchNode] = []

        for step in range(depth):
            candidates: list[SearchNode] = []

            for node in beam:
                # Check stop condition
                if stop_fn and stop_fn(node.state):
                    results.append(node)
                    continue

                # Expand: try each action
                for action in action_space:
                    new_sequence = node.action_sequence + [action]
                    score = score_fn(node.state, new_sequence)

                    new_node = SearchNode(
                        action_sequence=new_sequence,
                        score=score,
                        state=node.state,  # In real use, updated by world model
                        depth=node.depth + 1,
                    )
                    candidates.append(new_node)

            if not candidates:
                break

            # Keep top beam_width candidates
            candidates.sort(key=lambda n: n.score, reverse=True)
            beam = candidates[: self.beam_width]

        # Add remaining beam to results
        results.extend(beam)
        results.sort(key=lambda n: n.score, reverse=True)

        logger.info(
            "beam_search_complete",
            num_results=len(results),
            best_score=results[0].score if results else 0,
            max_depth=depth,
        )
        return results

    def replan(
        self,
        previous_plan: list[dict],
        obstruction: str,
        initial_state: dict,
        action_space: list[dict],
        score_fn: callable,
    ) -> list[SearchNode]:
        """Replan after an obstruction is encountered.

        Uses the obstruction information to adjust scoring, penalizing
        action sequences similar to the previous plan.

        Args:
            previous_plan: The failed plan's action sequence.
            obstruction: Description of what went wrong.
            initial_state: Current state (after obstruction).
            action_space: Available actions.
            score_fn: Scoring function.

        Returns:
            New search results avoiding the obstruction.
        """
        def adjusted_score_fn(state: dict, action_sequence: list[dict]) -> float:
            base_score = score_fn(state, action_sequence)
            # Penalize sequences too similar to the failed plan
            similarity = self._sequence_similarity(action_sequence, previous_plan)
            return base_score * (1.0 - 0.5 * similarity)

        return self.search(
            initial_state=initial_state,
            action_space=action_space,
            score_fn=adjusted_score_fn,
        )

    def _sequence_similarity(self, seq_a: list[dict], seq_b: list[dict]) -> float:
        """Compute similarity between two action sequences (0 to 1)."""
        if not seq_a or not seq_b:
            return 0.0

        # Simple overlap metric
        types_a = [a.get("type", "") for a in seq_a]
        types_b = [b.get("type", "") for b in seq_b]

        matches = sum(1 for a, b in zip(types_a, types_b) if a == b)
        max_len = max(len(types_a), len(types_b))
        return matches / max_len if max_len > 0 else 0.0

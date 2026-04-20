"""Monte Carlo Tree Search utilities for planning and architecture search."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MCTSNode:
    state: Any
    parent: Optional[MCTSNode] = None
    action: Any = None
    children: list[MCTSNode] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    untried_actions: list[Any] = field(default_factory=list)

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def best_child(self, exploration_constant: float = 1.414) -> MCTSNode:
        best = None
        best_score = float("-inf")
        for child in self.children:
            if child.visits == 0:
                score = float("inf")
            else:
                exploit = child.value / child.visits
                explore = exploration_constant * math.sqrt(math.log(self.visits + 1) / child.visits)
                score = exploit + explore
            if score > best_score:
                best = child
                best_score = score
        return best or self.children[0]

    def add_child(self, action: Any, state: Any, actions: list[Any]) -> MCTSNode:
        child = MCTSNode(state=state, parent=self, action=action, untried_actions=list(actions))
        self.children.append(child)
        return child

    def backpropagate(self, reward: float) -> None:
        node: Optional[MCTSNode] = self
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent


class MonteCarloTreeSearch:
    """Generic MCTS over arbitrary state/action spaces."""

    def __init__(self, exploration_constant: float = 1.414, rollout_depth: int = 8) -> None:
        self.exploration_constant = exploration_constant
        self.rollout_depth = rollout_depth

    def search(
        self,
        root_state: Any,
        expand_fn: Callable[[Any], list[Any]],
        transition_fn: Callable[[Any, Any], Any],
        reward_fn: Callable[[Any], float],
        iterations: int = 128,
    ) -> MCTSNode:
        root = MCTSNode(state=root_state, untried_actions=expand_fn(root_state))

        for _ in range(iterations):
            node = root
            state = root_state

            # Selection
            while node.children and node.is_fully_expanded():
                node = node.best_child(self.exploration_constant)
                state = node.state

            # Expansion
            if node.untried_actions:
                action = random.choice(node.untried_actions)
                node.untried_actions.remove(action)
                next_state = transition_fn(state, action)
                actions = expand_fn(next_state)
                node = node.add_child(action, next_state, actions)
                state = next_state

            # Rollout
            reward = self._rollout(state, expand_fn, transition_fn, reward_fn)

            # Backprop
            node.backpropagate(reward)

        logger.info(
            "mcts_search_complete",
            visits=root.visits,
            value=root.value,
            children=len(root.children),
        )
        return root

    def _rollout(
        self,
        state: Any,
        expand_fn: Callable[[Any], list[Any]],
        transition_fn: Callable[[Any, Any], Any],
        reward_fn: Callable[[Any], float],
    ) -> float:
        current = state
        for _ in range(self.rollout_depth):
            actions = expand_fn(current)
            if not actions:
                break
            action = random.choice(actions)
            current = transition_fn(current, action)
        return reward_fn(current)


@dataclass
class MutationPlan:
    actions: list[Any] = field(default_factory=list)
    score: float = 0.0
    state: Any = None


class ArchitectureMCTSPlanner:
    """Convenience wrapper for architecture mutation search."""

    def __init__(self, exploration_constant: float = 1.414, rollout_depth: int = 4) -> None:
        self.mcts = MonteCarloTreeSearch(exploration_constant=exploration_constant, rollout_depth=rollout_depth)

    def search(
        self,
        root_state: Any,
        expand_fn: Callable[[Any], list[Any]],
        transition_fn: Callable[[Any, Any], Any],
        reward_fn: Callable[[Any], float],
        iterations: int = 64,
    ) -> MutationPlan:
        root = self.mcts.search(root_state, expand_fn, transition_fn, reward_fn, iterations=iterations)
        if not root.children:
            return MutationPlan(actions=[], score=reward_fn(root_state), state=root_state)

        best_child = max(root.children, key=lambda c: (c.value / max(c.visits, 1)))
        return MutationPlan(
            actions=self._reconstruct_actions(best_child),
            score=best_child.value / max(best_child.visits, 1),
            state=best_child.state,
        )

    def _reconstruct_actions(self, node: MCTSNode) -> list[Any]:
        actions: list[Any] = []
        current: Optional[MCTSNode] = node
        while current is not None and current.parent is not None:
            actions.append(current.action)
            current = current.parent
        return list(reversed(actions))

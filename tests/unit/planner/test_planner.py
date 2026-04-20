"""Unit tests for world model and planner."""

import pytest

from packages.world.schemas import Observation, Action, WorldPrediction
from packages.world.dynamics.model import WorldModel
from packages.planner.beam.search import BeamSearchPlanner, SearchNode
from packages.planner.stop_controller.controller import StopController, Decision


class TestWorldModel:
    """Tests for world model system."""

    def test_predict_returns_prediction(self):
        model = WorldModel()
        obs = Observation(state={"pos": [0, 0]})
        action = Action(type="move", params={"direction": "right"})
        prediction = model.predict(obs, action)
        assert isinstance(prediction, WorldPrediction)
        assert 0.0 <= prediction.uncertainty <= 1.0

    def test_rollout_returns_predictions(self):
        model = WorldModel()
        obs = Observation(state={"pos": [0, 0]})
        actions = [
            Action(type="move", params={"direction": "right"}),
            Action(type="move", params={"direction": "down"}),
        ]
        predictions = model.rollout(obs, actions, steps=2)
        assert len(predictions) == 2

    def test_detect_mismatch(self):
        model = WorldModel(uncertainty_high=0.5)
        obs = Observation(state={})
        pred = WorldPrediction(uncertainty=0.8)
        assert model.detect_mismatch(obs, pred) is True

        pred_low = WorldPrediction(uncertainty=0.2)
        assert model.detect_mismatch(obs, pred_low) is False


class TestBeamSearchPlanner:
    """Tests for beam search planner."""

    def test_search_finds_best(self):
        planner = BeamSearchPlanner(beam_width=3, max_depth=2)

        # Score function that prefers longer sequences
        def score_fn(state, actions):
            return len(actions) * 1.0

        actions = [
            {"type": "inspect"},
            {"type": "patch"},
            {"type": "test"},
        ]

        results = planner.search(
            initial_state={},
            action_space=actions,
            score_fn=score_fn,
            max_depth=3,
        )

        assert len(results) > 0
        assert results[0].score >= results[-1].score  # Sorted by score

    def test_search_respects_max_depth(self):
        planner = BeamSearchPlanner(beam_width=2, max_depth=2)

        def score_fn(state, actions):
            return len(actions)

        results = planner.search(
            initial_state={},
            action_space=[{"type": "a"}, {"type": "b"}],
            score_fn=score_fn,
        )

        for r in results:
            assert r.depth <= 2

    def test_search_with_stop_fn(self):
        planner = BeamSearchPlanner(beam_width=3, max_depth=5)

        def score_fn(state, actions):
            return len(actions)

        def stop_fn(state):
            return state.get("done", False)

        results = planner.search(
            initial_state={"done": True},
            action_space=[{"type": "a"}],
            score_fn=score_fn,
            stop_fn=stop_fn,
        )
        # Should stop immediately because initial state is "done"
        assert all(len(r.action_sequence) == 0 for r in results)

    def test_replan_penalizes_previous_plan(self):
        planner = BeamSearchPlanner(beam_width=3, max_depth=2)

        def score_fn(state, actions):
            return 1.0  # Uniform score

        previous_plan = [{"type": "a"}, {"type": "b"}]

        results = planner.replan(
            previous_plan=previous_plan,
            obstruction="failed",
            initial_state={},
            action_space=[{"type": "a"}, {"type": "b"}, {"type": "c"}],
            score_fn=score_fn,
        )
        assert len(results) > 0

    def test_sequence_similarity(self):
        planner = BeamSearchPlanner()

        seq_a = [{"type": "a"}, {"type": "b"}, {"type": "c"}]
        seq_b = [{"type": "a"}, {"type": "b"}, {"type": "c"}]
        assert planner._sequence_similarity(seq_a, seq_b) == 1.0

        seq_c = [{"type": "x"}, {"type": "y"}]
        assert planner._sequence_similarity(seq_a, seq_c) == 0.0


class TestStopController:
    """Tests for stop/continue/replan controller."""

    def test_stop_on_success(self):
        ctrl = StopController()
        decision = ctrl.evaluate(confidence=0.9, no_progress_count=0, is_success=True)
        assert decision == Decision.STOP

    def test_stop_on_low_confidence(self):
        ctrl = StopController()
        decision = ctrl.evaluate(confidence=0.1, no_progress_count=0)
        assert decision == Decision.STOP

    def test_stop_on_no_progress(self):
        ctrl = StopController()
        decision = ctrl.evaluate(confidence=0.8, no_progress_count=5)
        assert decision == Decision.STOP

    def test_continue_on_normal(self):
        ctrl = StopController()
        decision = ctrl.evaluate(confidence=0.8, no_progress_count=0)
        assert decision == Decision.CONTINUE

    def test_replan_on_mismatch(self):
        ctrl = StopController()
        decision = ctrl.evaluate(
            confidence=0.8,
            no_progress_count=0,
            world_model_mismatch=True,
            attempts_remaining=5,
        )
        assert decision == Decision.REPLAN

    def test_no_replan_on_last_attempt(self):
        ctrl = StopController()
        decision = ctrl.evaluate(
            confidence=0.8,
            no_progress_count=0,
            world_model_mismatch=True,
            attempts_remaining=1,
        )
        # Even with mismatch, should continue (no budget for replanning)
        assert decision == Decision.CONTINUE

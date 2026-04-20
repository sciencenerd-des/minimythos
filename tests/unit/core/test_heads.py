"""Unit tests for auxiliary prediction heads."""

import pytest
import torch

from packages.core.heads.base import HeadBase, HeadOutput
from packages.core.heads.action_head import ActionHead
from packages.core.heads.value_head import ValueHead
from packages.core.heads.stop_head import StopHead
from packages.core.heads.world_state_head import WorldStateHead
from packages.core.heads.hypothesis_head import HypothesisHead
from packages.core.heads.patch_score_head import PatchScoreHead


DIM = 64
BATCH = 2
SEQ = 8


class TestActionHead:
    def test_forward_shape(self):
        head = ActionHead(dim=DIM, num_actions=10)
        hidden = torch.randn(BATCH, SEQ, DIM)
        output = head.forward(hidden)
        assert output.logits.shape == (BATCH, SEQ, 10)
        assert output.probs is not None
        assert output.probs.shape == (BATCH, SEQ, 10)

    def test_loss_computes(self):
        head = ActionHead(dim=DIM, num_actions=10)
        hidden = torch.randn(BATCH, SEQ, DIM)
        targets = torch.randint(0, 10, (BATCH, SEQ))
        output = head.forward(hidden)
        loss = head.loss(output, targets)
        assert loss.shape == ()
        assert loss.item() >= 0

    def test_name(self):
        assert ActionHead(dim=DIM).name == "action"


class TestValueHead:
    def test_forward_shape(self):
        head = ValueHead(dim=DIM)
        hidden = torch.randn(BATCH, SEQ, DIM)
        output = head.forward(hidden)
        assert output.logits.shape == (BATCH, SEQ)

    def test_loss_computes(self):
        head = ValueHead(dim=DIM)
        hidden = torch.randn(BATCH, SEQ, DIM)
        targets = torch.randn(BATCH, SEQ)
        output = head.forward(hidden)
        loss = head.loss(output, targets)
        assert loss.shape == ()


class TestStopHead:
    def test_forward_shape(self):
        head = StopHead(dim=DIM)
        hidden = torch.randn(BATCH, SEQ, DIM)
        output = head.forward(hidden)
        assert output.logits.shape == (BATCH, SEQ, 2)
        assert output.probs.shape == (BATCH, SEQ, 2)

    def test_should_stop(self):
        head = StopHead(dim=DIM)
        hidden = torch.randn(1, 1, DIM)
        result = head.should_stop(hidden)
        assert isinstance(result, bool)


class TestWorldStateHead:
    def test_forward_shape(self):
        head = WorldStateHead(dim=DIM, latent_dim=32)
        hidden = torch.randn(BATCH, SEQ, DIM)
        output = head.forward(hidden)
        assert output.logits.shape == (BATCH, SEQ, 32)


class TestHypothesisHead:
    def test_forward_shape(self):
        head = HypothesisHead(dim=DIM, num_hypotheses=5)
        hidden = torch.randn(BATCH, SEQ, DIM)
        output = head.forward(hidden)
        assert output.logits.shape == (BATCH, SEQ, 5)

    def test_top_hypotheses(self):
        head = HypothesisHead(dim=DIM, num_hypotheses=5)
        hidden = torch.randn(1, 4, DIM)
        indices, scores = head.top_hypotheses(hidden, k=3)
        assert indices.shape == (1, 3)
        assert scores.shape == (1, 3)


class TestPatchScoreHead:
    def test_forward_shape(self):
        head = PatchScoreHead(dim=DIM)
        hidden = torch.randn(BATCH, SEQ, DIM)
        output = head.forward(hidden)
        assert output.logits.shape == (BATCH, SEQ)

    def test_score_patch(self):
        head = PatchScoreHead(dim=DIM)
        hidden = torch.randn(1, 1, DIM)
        score = head.score_patch(hidden)
        assert 0.0 <= score <= 1.0

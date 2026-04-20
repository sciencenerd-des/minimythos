"""Sequence modeling trainer for pretraining / SFT / preference.

This is a small, honest baseline trainer that can run locally on tiny-to-medium
OpenMythos configs. It consumes JSONL manifests or synthetic fallback data and
optimizes next-token prediction plus optional auxiliary-head losses when labels
are provided.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SequenceExample:
    input_ids: list[int]
    labels: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreferenceExample:
    chosen: list[int]
    rejected: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingMetrics:
    stage: str
    steps: int
    loss: float
    aux_loss: float
    token_count: int
    samples: int
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "steps": self.steps,
            "loss": self.loss,
            "aux_loss": self.aux_loss,
            "token_count": self.token_count,
            "samples": self.samples,
            "notes": self.notes,
        }


class SequenceManifestLoader:
    """Load sequence / preference examples from JSONL manifests."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def load_sequence_examples(
        self,
        manifest_path: str | Path,
        max_samples: Optional[int] = None,
    ) -> list[SequenceExample]:
        path = Path(manifest_path)
        if not path.exists():
            return []

        examples: list[SequenceExample] = []
        with open(path) as fh:
            for line in fh:
                if max_samples is not None and len(examples) >= max_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "input_ids" in row and "labels" in row:
                    examples.append(
                        SequenceExample(
                            input_ids=[int(x) % self.vocab_size for x in row["input_ids"]],
                            labels=[int(x) % self.vocab_size for x in row["labels"]],
                            metadata=row.get("metadata", {}),
                        )
                    )
                elif "text" in row:
                    toks = self.text_to_tokens(row["text"])
                    if len(toks) > 1:
                        examples.append(
                            SequenceExample(
                                input_ids=toks[:-1],
                                labels=toks[1:],
                                metadata=row.get("metadata", {}),
                            )
                        )
        return examples

    def load_preference_examples(
        self,
        manifest_path: str | Path,
        max_samples: Optional[int] = None,
    ) -> list[PreferenceExample]:
        path = Path(manifest_path)
        if not path.exists():
            return []
        examples: list[PreferenceExample] = []
        with open(path) as fh:
            for line in fh:
                if max_samples is not None and len(examples) >= max_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "chosen" in row and "rejected" in row:
                    examples.append(
                        PreferenceExample(
                            chosen=[int(x) % self.vocab_size for x in row["chosen"]],
                            rejected=[int(x) % self.vocab_size for x in row["rejected"]],
                            metadata=row.get("metadata", {}),
                        )
                    )
        return examples

    def text_to_tokens(self, text: str) -> list[int]:
        return [ord(ch) % self.vocab_size for ch in text]


class SequenceTrainer:
    """Simple next-token trainer for OpenMythos."""

    def __init__(
        self,
        wrapper: MythosModelWrapper,
        learning_rate: float = 1e-4,
        batch_size: int = 2,
        max_steps: int = 20,
        n_loops_train: Optional[int] = None,
        gradient_accumulation_steps: int = 1,
        device: Optional[torch.device] = None,
    ) -> None:
        self.wrapper = wrapper
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.n_loops_train = n_loops_train or wrapper.get_config().mythos.max_loop_iters
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.device = device or wrapper.device
        self.optimizer = torch.optim.AdamW(wrapper.parameters(), lr=learning_rate)

    def train_sequence_examples(
        self,
        examples: list[SequenceExample],
        stage: str,
        output_dir: str,
    ) -> TrainingMetrics:
        if not examples:
            examples = self._synthetic_examples(num_examples=max(4, self.batch_size * 4))

        self.wrapper.train()
        total_loss = 0.0
        aux_loss = 0.0
        total_tokens = 0
        steps = 0
        accumulation_steps = 0
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self._iter_batches(examples)):
            if step >= self.max_steps:
                break

            input_ids = self._pad([ex.input_ids for ex in batch]).to(self.device)
            labels = self._pad([ex.labels for ex in batch]).to(self.device)

            logits = self.wrapper.model(input_ids, n_loops=self.n_loops_train)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))

            # Auxiliary losses if head supervision is present in metadata.
            hidden = self.wrapper.encode_hidden(input_ids, n_loops=self.n_loops_train)
            hidden_loss: torch.Tensor | float = 0.0
            if "value_targets" in batch[0].metadata and "value" in self.wrapper._heads:
                value_targets = torch.tensor([ex.metadata["value_targets"] for ex in batch], device=self.device, dtype=torch.float32)
                value_pred = self.wrapper._heads["value"](hidden).logits.mean(dim=-1)
                hidden_loss = hidden_loss + F.mse_loss(value_pred, value_targets)
            if "action_targets" in batch[0].metadata and "action" in self.wrapper._heads:
                action_targets = torch.tensor([ex.metadata["action_targets"] for ex in batch], device=self.device, dtype=torch.long)
                action_pred = self.wrapper._heads["action"](hidden).logits[:, -1, :]
                hidden_loss = hidden_loss + F.cross_entropy(action_pred, action_targets)

            total = loss + hidden_loss
            (total / self.gradient_accumulation_steps).backward()
            accumulation_steps += 1
            if accumulation_steps >= self.gradient_accumulation_steps:
                torch.nn.utils.clip_grad_norm_(list(self.wrapper.parameters()), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                accumulation_steps = 0

            token_count = int(labels.numel())
            total_tokens += token_count
            total_loss += float(loss.detach().item())
            aux_loss += float(hidden_loss if isinstance(hidden_loss, float) else hidden_loss.detach().item())
            steps += 1

        if accumulation_steps > 0:
            torch.nn.utils.clip_grad_norm_(list(self.wrapper.parameters()), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        checkpoint_dir = Path(output_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = checkpoint_dir / f"{stage}_checkpoint.pt"
        torch.save(self.wrapper.state_dict(), ckpt_path)
        logger.info("sequence_train_complete", stage=stage, steps=steps, checkpoint=str(ckpt_path))
        return TrainingMetrics(
            stage=stage,
            steps=steps,
            loss=total_loss / max(steps, 1),
            aux_loss=aux_loss / max(steps, 1),
            token_count=total_tokens,
            samples=len(examples),
            notes=f"checkpoint={ckpt_path}",
        )

    def train_preference_examples(
        self,
        examples: list[PreferenceExample],
        stage: str,
        output_dir: str,
    ) -> TrainingMetrics:
        if not examples:
            # fallback to synthetic preference pairs
            examples = [
                PreferenceExample(
                    chosen=[1, 2, 3, 4],
                    rejected=[4, 3, 2, 1],
                    metadata={},
                )
                for _ in range(max(4, self.batch_size * 2))
            ]

        self.wrapper.train()
        total_loss = 0.0
        steps = 0
        total_tokens = 0
        accumulation_steps = 0
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self._iter_pref_batches(examples)):
            if step >= self.max_steps:
                break
            chosen = self._pad([ex.chosen for ex in batch]).to(self.device)
            rejected = self._pad([ex.rejected for ex in batch]).to(self.device)

            chosen_logits = self.wrapper.model(chosen, n_loops=self.n_loops_train)
            rejected_logits = self.wrapper.model(rejected, n_loops=self.n_loops_train)

            chosen_score = chosen_logits.log_softmax(-1).gather(-1, chosen[:, 1:].unsqueeze(-1)).mean()
            rejected_score = rejected_logits.log_softmax(-1).gather(-1, rejected[:, 1:].unsqueeze(-1)).mean()
            loss = F.softplus(-(chosen_score - rejected_score))
            (loss / self.gradient_accumulation_steps).backward()
            accumulation_steps += 1
            if accumulation_steps >= self.gradient_accumulation_steps:
                torch.nn.utils.clip_grad_norm_(list(self.wrapper.parameters()), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                accumulation_steps = 0

            total_loss += float(loss.detach().item())
            total_tokens += int(chosen.numel() + rejected.numel())
            steps += 1

        if accumulation_steps > 0:
            torch.nn.utils.clip_grad_norm_(list(self.wrapper.parameters()), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        checkpoint_dir = Path(output_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = checkpoint_dir / f"{stage}_checkpoint.pt"
        torch.save(self.wrapper.state_dict(), ckpt_path)
        logger.info("preference_train_complete", stage=stage, steps=steps, checkpoint=str(ckpt_path))
        return TrainingMetrics(
            stage=stage,
            steps=steps,
            loss=total_loss / max(steps, 1),
            aux_loss=0.0,
            token_count=total_tokens,
            samples=len(examples),
            notes=f"checkpoint={ckpt_path}",
        )

    def _iter_batches(self, examples: list[SequenceExample]):
        for i in range(0, len(examples), self.batch_size):
            yield examples[i : i + self.batch_size]

    def _iter_pref_batches(self, examples: list[PreferenceExample]):
        for i in range(0, len(examples), self.batch_size):
            yield examples[i : i + self.batch_size]

    def _pad(self, sequences: list[list[int]], pad_value: int = 0) -> torch.Tensor:
        max_len = max(len(seq) for seq in sequences)
        out = torch.full((len(sequences), max_len), pad_value, dtype=torch.long)
        for idx, seq in enumerate(sequences):
            out[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out

    def _synthetic_examples(self, num_examples: int = 8) -> list[SequenceExample]:
        rng = random.Random(42)
        vocab = self.wrapper.get_config().mythos.vocab_size
        examples: list[SequenceExample] = []
        for _ in range(num_examples):
            length = rng.randint(6, 16)
            seq = [rng.randint(0, vocab - 1) for _ in range(length)]
            examples.append(SequenceExample(input_ids=seq[:-1], labels=seq[1:]))
        return examples

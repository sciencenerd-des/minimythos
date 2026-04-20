"""Real RL rollout collection and post-training updates.

This module connects open-source interactive environments to the post-training
executor using a simple but honest local-first training loop:
- serialize observations to tokens
- query the recurrent core and action/value heads
- choose actions from policy logits
- collect real environment rewards
- apply a REINFORCE-style update to action/value heads when available
- persist rollouts to replay for later training
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from packages.core.openmythos_wrapper.wrapper import MythosModelWrapper
from packages.envs.registry import build_default_registry
from packages.learning.replay.buffer import ReplayBuffer, ReplaySample
from packages.telemetry.logging.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RLTransition:
    observation_text: str
    tokens: list[int]
    action_index: int
    reward: float
    done: bool
    logits: list[float] = field(default_factory=list)
    value: float = 0.0


@dataclass
class RLEpisodeResult:
    env_name: str
    steps: int
    total_reward: float
    success: bool
    transitions: list[RLTransition] = field(default_factory=list)
    notes: str = ""


@dataclass
class RLPostTrainSummary:
    stage: str
    env_name: str
    episodes: int
    mean_return: float
    mean_steps: float
    replay_samples: int
    checkpoint_path: str
    notes: str = ""


class ObservationTokenizer:
    """Serialize arbitrary observations into token IDs."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def encode(self, observation: Any) -> list[int]:
        text = self._stringify(observation)
        if not text:
            text = "<empty>"
        return [ord(ch) % self.vocab_size for ch in text][:1024]

    def _stringify(self, observation: Any) -> str:
        if observation is None:
            return ""
        if isinstance(observation, str):
            return observation
        if isinstance(observation, (int, float, bool)):
            return str(observation)
        if isinstance(observation, dict):
            try:
                return json.dumps(observation, sort_keys=True, default=str)
            except Exception:
                return str(observation)
        if isinstance(observation, (list, tuple)):
            try:
                return json.dumps(observation, default=str)
            except Exception:
                return str(observation)
        if hasattr(observation, "tolist"):
            try:
                return json.dumps(observation.tolist())
            except Exception:
                return str(observation)
        return str(observation)


class RLPostTrainer:
    """Collect real environment rollouts and perform post-training updates."""

    def __init__(
        self,
        wrapper: MythosModelWrapper,
        replay_buffer: Optional[ReplayBuffer] = None,
        learning_rate: float = 5e-5,
        n_loops: Optional[int] = None,
        rollout_batch_size: int = 8,
        max_steps: int = 200,
        update_epochs: int = 1,
    ) -> None:
        self.wrapper = wrapper
        self.replay_buffer = replay_buffer or ReplayBuffer()
        self.learning_rate = learning_rate
        self.n_loops = n_loops or wrapper.get_config().mythos.max_loop_iters
        self.rollout_batch_size = rollout_batch_size
        self.max_steps = max_steps
        self.update_epochs = update_epochs
        self.tokenizer = ObservationTokenizer(wrapper.get_config().mythos.vocab_size)
        self.registry = build_default_registry()
        self.optimizer = torch.optim.AdamW(wrapper.parameters(), lr=learning_rate)

    def train_curriculum(
        self,
        env_names: list[Any],
        episodes_per_env: int,
        output_dir: str,
        stage: str = "rl_posttrain",
        seed: Optional[int] = None,
    ) -> RLPostTrainSummary:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        returns: list[float] = []
        step_counts: list[int] = []
        total_replay = 0
        last_checkpoint = Path(output_dir) / f"{stage}_checkpoint.pt"

        for env_spec in env_names:
            env_name, env_kwargs = self._normalize_env_spec(env_spec)
            for episode_idx in range(episodes_per_env):
                ep_seed = None if seed is None else seed + episode_idx
                episode = self.collect_episode(env_name, seed=ep_seed, env_kwargs=env_kwargs)
                returns.append(episode.total_reward)
                step_counts.append(episode.steps)
                total_replay += self._store_episode(episode, env_name)
                self._policy_update(episode)
                logger.info(
                    "rl_episode_complete",
                    env_name=env_name,
                    steps=episode.steps,
                    return_=episode.total_reward,
                    success=episode.success,
                )

        torch.save(self.wrapper.state_dict(), last_checkpoint)
        summary = RLPostTrainSummary(
            stage=stage,
            env_name=env_names[-1] if env_names else "",
            episodes=len(returns),
            mean_return=sum(returns) / max(len(returns), 1),
            mean_steps=sum(step_counts) / max(len(step_counts), 1),
            replay_samples=total_replay,
            checkpoint_path=str(last_checkpoint),
            notes="live RL curriculum collected",
        )
        return summary

    def collect_episode(
        self,
        env_name: str,
        seed: Optional[int] = None,
        env_kwargs: Optional[dict[str, Any]] = None,
    ) -> RLEpisodeResult:
        env_kwargs = env_kwargs or {}
        family = env_name
        spec_name = env_name
        if ":" in env_name:
            family, spec_name = env_name.split(":", 1)

        try:
            if family in {"gymnasium", "minigrid", "babyai", "nethack"} and "env_id" not in env_kwargs:
                env_kwargs = {**env_kwargs, "env_id": spec_name}
            elif family == "procgen" and "env_name" not in env_kwargs:
                env_kwargs = {**env_kwargs, "env_name": spec_name}
            elif family == "textworld" and "game_file" not in env_kwargs and spec_name != family:
                env_kwargs = {**env_kwargs, "game_file": spec_name}
            env = self.registry.create(family, **env_kwargs) if family != "toy_grid" else self.registry.create(family, **env_kwargs)
        except Exception as exc:
            logger.warning("rl_env_unavailable", env_name=env_name, error=str(exc))
            return RLEpisodeResult(env_name=env_name, steps=0, total_reward=0.0, success=False, transitions=[], notes=f"skipped:{exc}")
        obs, info = env.reset(seed=seed)
        transitions: list[RLTransition] = []
        total_reward = 0.0

        try:
            for step in range(self.max_steps):
                obs_text = self._serialize_obs(obs)
                tokens = self.tokenizer.encode(obs_text)
                input_ids = torch.tensor([tokens], dtype=torch.long, device=self.wrapper.device)
                hidden = self.wrapper.encode_hidden(input_ids, n_loops=self.n_loops)

                action_index, logits, value = self._select_action(hidden, env.action_space())
                action = self._index_to_action(action_index, env.action_space())
                step_result = env.step(action)

                transition = RLTransition(
                    observation_text=obs_text,
                    tokens=tokens,
                    action_index=int(action_index),
                    reward=float(step_result.reward),
                    done=bool(step_result.terminated or step_result.truncated),
                    logits=logits,
                    value=value,
                )
                transitions.append(transition)
                total_reward += float(step_result.reward)
                obs = step_result.observation
                if step_result.terminated or step_result.truncated:
                    break
        finally:
            env.close()

        success = total_reward > 0.0
        return RLEpisodeResult(
            env_name=env_name,
            steps=len(transitions),
            total_reward=total_reward,
            success=success,
            transitions=transitions,
            notes=info.get("goal", "" ) if isinstance(info, dict) else "",
        )

    def _select_action(self, hidden: torch.Tensor, action_space: Any) -> tuple[int, list[float], float]:
        if "action" in self.wrapper._heads:
            logits = self.wrapper._heads["action"](hidden).logits[:, -1, :]
            probs = torch.softmax(logits, dim=-1)
            action_index = int(torch.multinomial(probs, num_samples=1).item())
            logits_list = logits.detach().cpu().tolist()[0]
        else:
            n = self._action_space_n(action_space)
            action_index = random.randrange(max(n, 1))
            logits_list = [0.0] * max(n, 1)
        value = 0.0
        if "value" in self.wrapper._heads:
            value = float(self.wrapper._heads["value"](hidden).logits[:, -1].detach().cpu().item())
        return action_index, logits_list, value

    def _policy_update(self, episode: RLEpisodeResult) -> None:
        if "action" not in self.wrapper._heads:
            return

        if not episode.transitions:
            return

        self.wrapper.train()
        returns = self._discounted_returns([t.reward for t in episode.transitions])
        loss_terms = []

        for transition, ret in zip(episode.transitions, returns):
            input_ids = torch.tensor([transition.tokens], dtype=torch.long, device=self.wrapper.device)
            hidden = self.wrapper.encode_hidden(input_ids, n_loops=self.n_loops)
            action_logits = self.wrapper._heads["action"](hidden).logits[:, -1, :]
            log_probs = torch.log_softmax(action_logits, dim=-1)
            log_prob = log_probs[0, transition.action_index]
            advantage = torch.tensor(ret, dtype=torch.float32, device=self.wrapper.device)
            loss_terms.append(-log_prob * advantage)

            if "value" in self.wrapper._heads:
                value_pred = self.wrapper._heads["value"](hidden).logits[:, -1]
                value_target = torch.tensor([ret], dtype=torch.float32, device=self.wrapper.device)
                loss_terms.append(F.mse_loss(value_pred, value_target))

        loss = torch.stack([term if term.ndim == 0 else term.squeeze() for term in loss_terms]).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.wrapper.parameters()), 1.0)
        self.optimizer.step()

    def _store_episode(self, episode: RLEpisodeResult, env_name: str) -> int:
        count = 0
        for idx, transition in enumerate(episode.transitions):
            sample = ReplaySample(
                id=f"{env_name.replace(':', '_')}_{idx}_{count}",
                data={
                    "env_name": env_name,
                    "observation_text": transition.observation_text,
                    "tokens": transition.tokens,
                    "action_index": transition.action_index,
                    "reward": transition.reward,
                    "done": transition.done,
                    "logits": transition.logits,
                    "value": transition.value,
                    "episode_return": episode.total_reward,
                },
                priority=max(abs(episode.total_reward), 1.0),
                tags=["rl", env_name.split(":", 1)[0], "posttrain"],
                source="rl_posttrain",
            )
            self.replay_buffer.add(sample)
            count += 1
        return count

    def _discounted_returns(self, rewards: list[float], gamma: float = 0.99) -> list[float]:
        running = 0.0
        out: list[float] = []
        for reward in reversed(rewards):
            running = reward + gamma * running
            out.append(running)
        return list(reversed(out))

    def _serialize_obs(self, obs: Any) -> str:
        if isinstance(obs, dict):
            try:
                return json.dumps(obs, sort_keys=True, default=str)
            except Exception:
                return str(obs)
        return str(obs)

    def _normalize_env_spec(self, env_spec: Any) -> tuple[str, dict[str, Any]]:
        if isinstance(env_spec, str):
            if ":" in env_spec:
                family, spec = env_spec.split(":", 1)
                if family == "textworld":
                    return family, {"game_file": spec}
                if family == "procgen":
                    return family, {"env_name": spec}
                return family, {"env_id": spec}
            return env_spec, {}
        if isinstance(env_spec, dict):
            family = str(env_spec.get("type") or env_spec.get("family") or env_spec.get("name") or "toy_grid")
            kwargs = dict(env_spec.get("kwargs", {}))
            for key in ("env_id", "env_name", "game_file", "seed", "max_steps", "width", "height"):
                if key in env_spec and env_spec[key] is not None:
                    kwargs[key] = env_spec[key]
            return family, kwargs
        return str(env_spec), {}

    def _index_to_action(self, action_index: int, action_space: Any) -> Any:
        if hasattr(action_space, "n"):
            return int(action_index) % int(action_space.n)
        if isinstance(action_space, list) and action_space:
            return action_space[int(action_index) % len(action_space)]
        if hasattr(action_space, "sample"):
            return action_space.sample()
        return int(action_index)

    def _action_space_n(self, action_space: Any) -> int:
        if hasattr(action_space, "n"):
            return int(action_space.n)
        if isinstance(action_space, list):
            return len(action_space)
        return 1

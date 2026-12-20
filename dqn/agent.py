"""DQN agent: epsilon-greedy behaviour, replay, and a delayed target network.

`variant` selects the algorithm, not a different training loop:
- "dqn":          MLP + vanilla max target          (course baseline)
- "double":       MLP + Double DQN target
- "dueling":      dueling MLP + vanilla max target
- "dueling_double": dueling MLP + Double DQN target
- "atari":        Nature CNN + vanilla max target
- "atari_double": Nature CNN + Double DQN target
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dqn.bellman import td_target
from dqn.networks import AtariQNetwork, DuelingQNetwork, QNetwork
from dqn.replay_buffer import ReplayBuffer


VARIANTS = {
    "dqn": {"network": "mlp", "double": False, "dueling": False},
    "double": {"network": "mlp", "double": True, "dueling": False},
    "dueling": {"network": "mlp", "double": False, "dueling": True},
    "dueling_double": {"network": "mlp", "double": True, "dueling": True},
    "atari": {"network": "cnn", "double": False, "dueling": False},
    "atari_double": {"network": "cnn", "double": True, "dueling": False},
}


class DQNAgent:
    def __init__(
        self,
        n_observations: int | tuple[int, ...],
        n_actions: int,
        variant: str = "dqn",
        gamma: float = 0.99,
        lr: float = 1e-3,
        batch_size: int = 64,
        memory_size: int = 10_000,
        target_update_every: int = 1_000,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        epsilon_decay_steps: int | None = None,
        loss: str = "mse",
        grad_clip: float | None = 10.0,
        state_dtype: np.dtype = np.float32,
        device: torch.device | None = None,
    ):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Choose from {sorted(VARIANTS)}.")
        spec = VARIANTS[variant]
        self.variant = variant
        self.double = spec["double"]
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon_decay_steps = epsilon_decay_steps
        self.grad_clip = grad_clip
        self.loss_name = loss
        self.device = device or torch.device("cpu")
        self.learn_steps = 0
        self.n_actions = n_actions

        if spec["network"] == "cnn":
            if not isinstance(n_observations, tuple):
                raise ValueError("Atari variants expect state_shape as a tuple, e.g. (4, 84, 84).")
            self.policy = AtariQNetwork(n_actions).to(self.device)
            state_shape = n_observations
        else:
            n_obs = n_observations if isinstance(n_observations, int) else int(np.prod(n_observations))
            net_cls = DuelingQNetwork if spec["dueling"] else QNetwork
            self.policy = net_cls(n_obs, n_actions).to(self.device)
            state_shape = (n_obs,)

        self.target = _clone_module(self.policy)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.memory = ReplayBuffer(memory_size, state_shape, state_dtype=state_dtype)

    def epsilon_at(self, episode: int = 0, step: int = 0) -> float:
        """Episode-wise geometric decay, or linear decay over environment steps."""
        if self.epsilon_decay_steps is not None:
            fraction = min(1.0, step / max(1, self.epsilon_decay_steps))
            return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)
        return max(self.epsilon_end, self.epsilon_start * (self.epsilon_decay ** episode))

    @torch.no_grad()
    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        return self.greedy_action(state)

    @torch.no_grad()
    def greedy_action(self, state: np.ndarray) -> int:
        tensor = _state_tensor(state, self.device)
        q_values = self.policy(tensor)
        return int(q_values.argmax(dim=1).item())

    @torch.no_grad()
    def max_q(self, state: np.ndarray) -> float:
        tensor = _state_tensor(state, self.device)
        return float(self.policy(tensor).max(dim=1).values.item())

    def push(self, state, action, reward, next_state, done) -> None:
        self.memory.push(state, action, reward, next_state, done)

    def learn(self) -> float | None:
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size, self.device)
        q_values = self.policy(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            online_next_q = self.policy(next_states)
            target_next_q = self.target(next_states)
            targets = td_target(
                online_next_q, target_next_q, rewards, dones, self.gamma, double=self.double
            )

        if self.loss_name == "huber":
            loss = F.smooth_l1_loss(q_values, targets)
        elif self.loss_name == "mse":
            loss = F.mse_loss(q_values, targets)
        else:
            raise ValueError(self.loss_name)

        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip)
        self.optimizer.step()

        self.learn_steps += 1
        if self.target_update_every > 0 and self.learn_steps % self.target_update_every == 0:
            self.sync_target()
        return float(loss.item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.policy.state_dict())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "variant": self.variant,
                "policy": self.policy.state_dict(),
                "target": self.target.state_dict(),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(checkpoint["policy"])
        self.target.load_state_dict(checkpoint["target"])
        self.policy.eval()
        self.target.eval()


def _clone_module(module: nn.Module) -> nn.Module:
    clone = type(module)(**_constructor_kwargs(module))
    clone.load_state_dict(module.state_dict())
    clone.to(next(module.parameters()).device)
    clone.eval()
    for parameter in clone.parameters():
        parameter.requires_grad_(False)
    return clone


def _constructor_kwargs(module: nn.Module) -> dict:
    if isinstance(module, AtariQNetwork):
        conv = module.conv[0]
        return {"n_actions": module.fc[-1].out_features, "in_channels": conv.in_channels}
    if isinstance(module, DuelingQNetwork):
        return {
            "n_observations": module.feature[0].in_features,
            "n_actions": module.advantage.out_features,
            "hidden": module.feature[0].out_features,
        }
    if isinstance(module, QNetwork):
        return {
            "n_observations": module.layer1.in_features,
            "n_actions": module.layer3.out_features,
            "hidden": module.layer1.out_features,
        }
    raise TypeError(type(module))


def _state_tensor(state: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.as_tensor(np.asarray(state), device=device).unsqueeze(0)
    if tensor.dtype == torch.uint8:
        tensor = tensor.float()
    return tensor

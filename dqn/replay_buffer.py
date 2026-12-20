"""Fixed-size experience replay.

Transitions are stored in preallocated NumPy arrays and sampled uniformly.
Uniform replay breaks the temporal correlation of consecutive environment
steps, which is the reason a neural Q-function can be trained off-policy
(Mnih et al., 2015).
"""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, state_shape: tuple[int, ...], state_dtype: np.dtype = np.float32):
        self.capacity = int(capacity)
        self.state_shape = tuple(state_shape)
        self.state_dtype = np.dtype(state_dtype)
        self.states = np.zeros((self.capacity, *self.state_shape), dtype=self.state_dtype)
        self.next_states = np.zeros((self.capacity, *self.state_shape), dtype=self.state_dtype)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        # `done` is True only on a true terminal (the pole fell, a life/game ended).
        # Time-limit truncation must stay False so the Bellman target still bootstraps.
        self.dones[self.position] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        if self.size < batch_size:
            raise ValueError(f"Need at least {batch_size} transitions, have {self.size}.")
        index = np.random.randint(0, self.size, size=batch_size)
        states = torch.as_tensor(self.states[index], device=device)
        actions = torch.as_tensor(self.actions[index], dtype=torch.int64, device=device)
        rewards = torch.as_tensor(self.rewards[index], device=device)
        next_states = torch.as_tensor(self.next_states[index], device=device)
        dones = torch.as_tensor(self.dones[index], device=device)
        if states.dtype == torch.uint8:
            states = states.float()
            next_states = next_states.float()
        return states, actions, rewards, next_states, dones

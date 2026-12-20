"""Bellman targets for DQN and Double DQN.

The one-step action-value backup is

    y = r + gamma * (1 - done) * Q_target(s', a*)

Vanilla DQN (Mnih et al., 2015) chooses and evaluates a* with the same
network:

    a* = argmax_a Q_target(s', a)

That max over noisy estimates is biased upward. Double DQN (van Hasselt,
Guez and Silver, 2016) decouples the two roles:

    a* = argmax_a Q_online(s', a)
    y  = r + gamma * (1 - done) * Q_target(s', a*)
"""

from __future__ import annotations

import torch


def td_target(
    online_next_q: torch.Tensor,
    target_next_q: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    double: bool,
) -> torch.Tensor:
    """Return a (batch,) tensor of Bellman targets. Inputs are detached by the caller."""
    if online_next_q.shape != target_next_q.shape:
        raise ValueError(
            f"Q heads disagree: online {tuple(online_next_q.shape)} vs target {tuple(target_next_q.shape)}"
        )
    if double:
        # The online net only picks the action. The target net scores it.
        next_actions = online_next_q.argmax(dim=1, keepdim=True)
        next_q = target_next_q.gather(1, next_actions).squeeze(1)
    else:
        next_q = target_next_q.max(dim=1).values
    return rewards + gamma * next_q * (1.0 - dones)

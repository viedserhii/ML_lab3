"""Q-function approximators.

CartPole uses a fully connected network with the same widths as the course
baseline (4 -> 128 -> 128 -> n_actions). The dueling variant keeps that trunk
and splits the head into a state value and an advantage stream (Wang et al.,
2016). Atari uses the convolutional network from Mnih et al., 2015.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Baseline MLP. Input (B, n_obs) -> Q-values (B, n_actions)."""

    def __init__(self, n_observations: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.layer1 = nn.Linear(n_observations, hidden)
        self.layer2 = nn.Linear(hidden, hidden)
        self.layer3 = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)


class DuelingQNetwork(nn.Module):
    """Dueling head: Q(s, a) = V(s) + A(s, a) - mean_a A(s, a).

    Subtracting the mean advantage makes V and A identifiable. Without it any
    constant can move from V into A and leave Q unchanged, so the two streams
    fight each other during gradient descent.
    """

    def __init__(self, n_observations: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(n_observations, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class AtariQNetwork(nn.Module):
    """Nature DQN conv net.

    Expected input is a stack of 4 grayscale frames, shape (B, 4, 84, 84),
    with pixel values in [0, 255]. Scaling by 1/255 happens inside forward so
    the replay buffer can keep uint8 frames.

    Spatial size, with no padding:
        84 --(8x8, s=4)--> 20 --(4x4, s=2)--> 9 --(3x3, s=1)--> 7
        flattened conv output: 64 * 7 * 7 = 3136
        then 3136 -> 512 -> n_actions
    """

    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        # uint8 frames arrive as float 0..255 after the replay buffer cast.
        if x.max() > 1.5:
            x = x / 255.0
        features = self.conv(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)

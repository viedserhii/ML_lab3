"""Small numeric checks for the Bellman target and the network shapes.

Run with: python -m dqn.checks
"""

from __future__ import annotations

import torch

from dqn.bellman import td_target
from dqn.networks import AtariQNetwork, DuelingQNetwork, QNetwork


def check_td_target() -> None:
    # Batch of 2, 2 actions. Rewards are 1 and 0. Only the first transition ends.
    online = torch.tensor([[0.0, 3.0], [4.0, 1.0]])
    target = torch.tensor([[5.0, 1.0], [2.0, 9.0]])
    rewards = torch.tensor([1.0, 0.5])
    dones = torch.tensor([0.0, 1.0])
    gamma = 0.5

    vanilla = td_target(online, target, rewards, dones, gamma, double=False)
    # Vanilla max uses the target head: max(5, 1) = 5 and max(2, 9) = 9.
    # Second transition is terminal, so its bootstrap is dropped.
    expected_vanilla = torch.tensor([1.0 + 0.5 * 5.0, 0.5])
    if not torch.allclose(vanilla, expected_vanilla):
        raise AssertionError(f"vanilla target {vanilla} != {expected_vanilla}")

    double = td_target(online, target, rewards, dones, gamma, double=True)
    # Online argmax picks action 1 then action 0. Target scores those actions: 1 and 2.
    expected_double = torch.tensor([1.0 + 0.5 * 1.0, 0.5])
    if not torch.allclose(double, expected_double):
        raise AssertionError(f"double target {double} != {expected_double}")

    # The classic overestimation pattern: the noisy target max is 5, but the
    # action the online net actually prefers is only worth 1 on the target net.
    gap = float((vanilla - double)[0])
    if gap != 2.0:
        raise AssertionError(f"expected an overestimation gap of 2, got {gap}")
    print("td_target: vanilla y =", vanilla.tolist(), " double y =", double.tolist())


def check_shapes() -> None:
    mlp = QNetwork(4, 2)
    dueling = DuelingQNetwork(4, 2)
    cnn = AtariQNetwork(6)
    state = torch.zeros(8, 4)
    pixels = torch.randint(0, 256, (8, 4, 84, 84))
    q = mlp(state)
    q_d = dueling(state)
    q_c = cnn(pixels)
    assert q.shape == (8, 2), q.shape
    assert q_d.shape == (8, 2), q_d.shape
    assert q_c.shape == (8, 6), q_c.shape
    # Advantage stream is zero-mean, so a constant shift between value and
    # advantage cannot change Q. Compare against a hand expansion.
    features = dueling.feature(state)
    value = dueling.value(features)
    advantage = dueling.advantage(features)
    manual = value + advantage - advantage.mean(dim=1, keepdim=True)
    if not torch.allclose(q_d, manual):
        raise AssertionError("dueling forward disagrees with the V + A - mean(A) formula")
    print("shapes: mlp", tuple(q.shape), " dueling", tuple(q_d.shape), " cnn", tuple(q_c.shape))
    print("cnn flattened width", cnn.fc[0].in_features)


def main() -> None:
    check_td_target()
    check_shapes()
    print("checks passed")


if __name__ == "__main__":
    main()

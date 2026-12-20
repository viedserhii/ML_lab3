"""Train a pixel Double DQN on Pong.

The observation is the raw ALE frame after the preprocessing in `atari_env.py`
(grayscale, 84x84, max-pooled flicker, stack of 4). The network is the Nature
CNN. Metrics are written to CSV and to a TensorBoard log.

A full Atari run in the literature is on the order of 10 million agent steps
(Mnih et al., 2015; van Hasselt et al., 2016). This script takes a step budget
from `--steps` because the lab machine is CPU-only. The notebook discusses
what that budget can and cannot show.

Usage:
    python -m dqn.train_atari --steps 200000
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dqn.agent import DQNAgent
from dqn.atari_env import make_atari


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "atari"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(steps: int, seed: int, variant: str) -> None:
    torch.set_num_threads(os.cpu_count() or 4)
    set_seed(seed)
    out = OUT_DIR / f"{variant}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out / "tb"))

    env = make_atari("ALE/Pong-v5", seed=seed)
    n_actions = int(env.action_space.n)
    state_shape = tuple(int(v) for v in env.observation_space.shape)
    agent = DQNAgent(
        n_observations=state_shape,
        n_actions=n_actions,
        variant=variant,
        gamma=0.99,
        lr=1e-4,
        batch_size=32,
        memory_size=15_000,
        target_update_every=1_000,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=max(1, steps // 2),
        loss="huber",
        grad_clip=10.0,
        state_dtype=np.uint8,
    )

    learning_starts = 5_000
    train_freq = 4
    csv_path = out / "metrics.csv"
    csv_file = csv_path.open("w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["episode", "step", "return", "loss", "epsilon", "mean_q"])

    state, _ = env.reset(seed=seed)
    episode = 1
    episode_return = 0.0
    episode_losses: list[float] = []
    recent_returns: list[float] = []

    for step in range(1, steps + 1):
        epsilon = agent.epsilon_at(step=step)
        action = agent.select_action(np.asarray(state), epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.push(state, action, reward, next_state, bool(terminated))
        state = next_state
        episode_return += reward

        if step > learning_starts and step % train_freq == 0:
            loss = agent.learn()
            if loss is not None:
                episode_losses.append(loss)
                writer.add_scalar("loss", loss, step)

        if terminated or truncated:
            mean_loss = float(np.mean(episode_losses)) if episode_losses else 0.0
            q_value = agent.max_q(np.asarray(state))
            recent_returns.append(episode_return)
            writer.add_scalar("episode_return", episode_return, step)
            writer.add_scalar("epsilon", epsilon, step)
            writer.add_scalar("mean_q_terminal_state", q_value, step)
            csv_writer.writerow([episode, step, episode_return, mean_loss, epsilon, q_value])
            csv_file.flush()
            window = recent_returns[-10:]
            print(
                f"ep {episode} step {step}/{steps} return {episode_return:.1f} "
                f"last10 {np.mean(window):.2f} loss {mean_loss:.4f} eps {epsilon:.3f}",
                flush=True,
            )
            episode += 1
            episode_return = 0.0
            episode_losses = []
            state, _ = env.reset()

        if step % 50_000 == 0:
            agent.save(out / f"model_{step}.pt")

    agent.save(out / "model.pt")
    csv_file.close()
    writer.close()
    env.close()
    print("saved", out / "model.pt", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=("atari", "atari_double"), default="atari_double")
    args = parser.parse_args()
    train(args.steps, args.seed, args.variant)


if __name__ == "__main__":
    main()

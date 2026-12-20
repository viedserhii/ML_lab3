"""Train DQN, Double DQN and Dueling DQN on CartPole-v1.

The baseline hyperparameters follow the course notebook
`dqn_examples/cart_pole/dqn_training.ipynb`: Adam 1e-3, gamma 0.99, batch 64,
replay 10_000, epsilon 1 -> 0.01 with a per-episode factor 0.995, MLP 128-128,
MSE loss, target refresh every 1_000 gradient steps.

One deliberate change: a transition is marked terminal only when the pole
falls (`terminated`). The course script also stops the backup on the 500-step
time limit. That limit is a truncation, not a physical end of the episode, so
bootstrapping should continue.

Usage (from the lab root):
    python -m dqn.train_cartpole
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from dqn.agent import DQNAgent
from dqn.evaluate import evaluate


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "cartpole"

VARIANTS = ("dqn", "double", "dueling", "dueling_double")
SEEDS = (0, 1, 2)
EPISODES = 500
EVAL_EVERY = 25
EVAL_EPISODES = 3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(config: dict) -> dict:
    variant = config["variant"]
    seed = config["seed"]
    episodes = config["episodes"]
    target_update_every = config["target_update_every"]
    threads = config.get("threads", 1)
    torch.set_num_threads(threads)
    set_seed(seed)

    env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")
    n_obs = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)
    agent = DQNAgent(
        n_observations=n_obs,
        n_actions=n_actions,
        variant=variant,
        gamma=0.99,
        lr=1e-3,
        batch_size=64,
        memory_size=10_000,
        target_update_every=target_update_every,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        loss="mse",
        grad_clip=10.0,
    )

    rewards: list[float] = []
    losses: list[float] = []
    epsilons: list[float] = []
    eval_episodes: list[int] = []
    eval_returns: list[float] = []
    eval_q: list[float] = []
    eval_discounted: list[float] = []

    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        epsilon = agent.epsilon_at(episode=episode)
        episode_reward = 0.0
        episode_losses: list[float] = []
        while True:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.push(state, action, float(reward), next_state, bool(terminated))
            loss = agent.learn()
            if loss is not None:
                episode_losses.append(loss)
            state = next_state
            episode_reward += float(reward)
            if terminated or truncated:
                break
        rewards.append(episode_reward)
        losses.append(float(np.mean(episode_losses)) if episode_losses else 0.0)
        epsilons.append(epsilon)

        if (episode + 1) % EVAL_EVERY == 0 or episode == 0:
            stats = evaluate(agent, eval_env, EVAL_EPISODES, greedy=True)
            eval_episodes.append(episode + 1)
            eval_returns.append(stats["mean_return"])
            eval_q.append(stats["mean_q"])
            eval_discounted.append(stats["mean_discounted"])
            print(
                f"{variant} seed {seed} ep {episode + 1}/{episodes} "
                f"train {episode_reward:.0f} greedy {stats['mean_return']:.1f} "
                f"Q {stats['mean_q']:.1f} G {stats['mean_discounted']:.1f} "
                f"gap {stats['q_gap']:.1f} eps {epsilon:.3f}",
                flush=True,
            )

    env.close()
    eval_env.close()

    tag = f"{variant}_seed{seed}_target{target_update_every}"
    out = OUT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    agent.save(out / "model.pt")
    payload = {
        "variant": variant,
        "seed": seed,
        "episodes": episodes,
        "target_update_every": target_update_every,
        "rewards": rewards,
        "losses": losses,
        "epsilons": epsilons,
        "eval_episodes": eval_episodes,
        "eval_returns": eval_returns,
        "eval_q": eval_q,
        "eval_discounted": eval_discounted,
        "final_greedy": eval_returns[-1],
    }
    (out / "metrics.json").write_text(json.dumps(payload))
    return payload


def _worker(config: dict) -> dict:
    return train_one(config)


def build_configs() -> list[dict]:
    configs = []
    for variant in VARIANTS:
        for seed in SEEDS:
            configs.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "episodes": EPISODES,
                    "target_update_every": 1_000,
                }
            )
    # Target-network ablation on the vanilla net, one seed.
    # Period 1 means the target is a copy of the online net after every update,
    # which removes the frozen-target trick. Period 5000 refreshes very slowly.
    for period in (1, 5_000):
        configs.append(
            {
                "variant": "dqn",
                "seed": 0,
                "episodes": EPISODES,
                "target_update_every": period,
            }
        )
    return configs


def main() -> None:
    import multiprocessing as mp

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configs = build_configs()
    # Skip runs that already finished so a restarted job does not redo them.
    pending = []
    for config in configs:
        tag = f"{config['variant']}_seed{config['seed']}_target{config['target_update_every']}"
        if (OUT_DIR / tag / "metrics.json").exists():
            print("skip", tag, flush=True)
        else:
            pending.append(config)
    if not pending:
        print("nothing to train")
        return

    cpu = os.cpu_count() or 4
    workers = min(len(pending), max(1, cpu // 2))
    threads = max(1, cpu // workers)
    for config in pending:
        config["threads"] = threads
    print(f"training {len(pending)} runs on {workers} workers, {threads} threads each", flush=True)

    if workers == 1:
        for config in pending:
            _worker(config)
        return

    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        pool.map(_worker, pending)
    print("cartpole training finished", flush=True)


if __name__ == "__main__":
    main()

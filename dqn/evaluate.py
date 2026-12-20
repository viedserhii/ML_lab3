"""Greedy evaluation and optional frame capture."""

from __future__ import annotations

import numpy as np

from dqn.agent import DQNAgent


def discounted_return(rewards: list[float], gamma: float) -> float:
    total = 0.0
    scale = 1.0
    for reward in rewards:
        total += scale * reward
        scale *= gamma
    return total


def run_episode(agent: DQNAgent, env, greedy: bool = True, capture: bool = False, max_steps: int | None = None):
    state, info = env.reset()
    q_start = agent.max_q(np.asarray(state))
    rewards: list[float] = []
    frames: list[np.ndarray] = []
    steps = 0
    while True:
        if capture:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
        epsilon = 0.0 if greedy else agent.epsilon_at(episode=10**9, step=10**9)
        action = agent.greedy_action(np.asarray(state)) if greedy else agent.select_action(np.asarray(state), epsilon)
        state, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        steps += 1
        if terminated or truncated or (max_steps is not None and steps >= max_steps):
            if capture:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            break
    result = {
        "return": float(sum(rewards)),
        "discounted_return": discounted_return(rewards, agent.gamma),
        "q_start": q_start,
        "steps": steps,
        "frames": frames,
    }
    return result


def evaluate(agent: DQNAgent, env, episodes: int, greedy: bool = True) -> dict:
    returns = []
    discounted = []
    q_values = []
    for _ in range(episodes):
        episode = run_episode(agent, env, greedy=greedy, capture=False)
        returns.append(episode["return"])
        discounted.append(episode["discounted_return"])
        q_values.append(episode["q_start"])
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "returns": returns,
        "mean_discounted": float(np.mean(discounted)),
        "mean_q": float(np.mean(q_values)),
        "q_gap": float(np.mean(q_values) - np.mean(discounted)),
    }

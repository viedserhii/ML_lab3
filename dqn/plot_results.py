"""Draw the CartPole comparison figures from saved metrics.json files."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "cartpole"

COLORS = {
    "dqn": "#1f77b4",
    "double": "#ff7f0e",
    "dueling": "#2ca02c",
    "dueling_double": "#d62728",
}
LABELS = {
    "dqn": "DQN",
    "double": "Double DQN",
    "dueling": "Dueling DQN",
    "dueling_double": "Dueling + Double",
}


def load_runs() -> list[dict]:
    runs = []
    for path in sorted(OUT_DIR.glob("*/metrics.json")):
        runs.append(json.loads(path.read_text()))
    if not runs:
        raise FileNotFoundError(f"No metrics under {OUT_DIR}")
    return runs


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def _group(runs: list[dict], target: int) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        if run["target_update_every"] == target:
            grouped[run["variant"]].append(run)
    return grouped


def plot_learning_curves(runs: list[dict], path: Path) -> None:
    grouped = _group(runs, 1000)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    window = 20
    for variant, items in grouped.items():
        series = [np.asarray(item["rewards"], dtype=float) for item in items]
        length = min(len(s) for s in series)
        stacked = np.stack([s[:length] for s in series])
        smoothed = np.stack([moving_average(s, window) for s in stacked])
        x = np.arange(window, length + 1)
        mean = smoothed.mean(axis=0)
        std = smoothed.std(axis=0)
        axes[0].plot(x, mean, color=COLORS[variant], label=LABELS[variant])
        axes[0].fill_between(x, mean - std, mean + std, color=COLORS[variant], alpha=0.18)

        eval_x = np.asarray(items[0]["eval_episodes"])
        eval_stack = np.stack([np.asarray(item["eval_returns"], dtype=float)[: len(eval_x)] for item in items])
        eval_mean = eval_stack.mean(axis=0)
        eval_std = eval_stack.std(axis=0)
        axes[1].plot(eval_x, eval_mean, color=COLORS[variant], marker="o", ms=3, label=LABELS[variant])
        axes[1].fill_between(eval_x, eval_mean - eval_std, eval_mean + eval_std, color=COLORS[variant], alpha=0.18)

    for axis, title, ylabel in (
        (axes[0], "Training return (epsilon-greedy)", "Episode return, 20-ep mean"),
        (axes[1], "Greedy evaluation return", "Mean return over 3 episodes"),
    ):
        axis.axhline(500, color="gray", ls="--", lw=0.8)
        axis.set_title(title)
        axis.set_xlabel("Episode")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, 520)
        axis.legend(frameon=False)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_overestimation(runs: list[dict], path: Path) -> None:
    grouped = _group(runs, 1000)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for variant, items in grouped.items():
        x = np.asarray(items[0]["eval_episodes"])
        q = np.stack([np.asarray(item["eval_q"], dtype=float)[: len(x)] for item in items]).mean(axis=0)
        g = np.stack([np.asarray(item["eval_discounted"], dtype=float)[: len(x)] for item in items]).mean(axis=0)
        axes[0].plot(x, q, color=COLORS[variant], label=f"{LABELS[variant]} max Q")
        axes[1].plot(x, q - g, color=COLORS[variant], label=LABELS[variant])
    # Discounted return is almost the same shape for every solved policy, so one
    # reference curve is enough: the DQN mean, drawn on the Q plot.
    dqn_items = grouped["dqn"]
    x = np.asarray(dqn_items[0]["eval_episodes"])
    g = np.stack([np.asarray(item["eval_discounted"], dtype=float)[: len(x)] for item in dqn_items]).mean(axis=0)
    axes[0].plot(x, g, color="black", ls="--", label="DQN discounted return")
    axes[0].set_title("Predicted max Q versus realised return")
    axes[0].set_ylabel("Value")
    axes[1].set_title("Overestimation gap  max Q(s0) - G")
    axes[1].axhline(0, color="gray", ls="--", lw=0.8)
    axes[1].set_ylabel("Gap")
    for axis in axes:
        axis.set_xlabel("Episode")
        axis.legend(frameon=False, fontsize=8)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_loss(runs: list[dict], path: Path) -> None:
    grouped = _group(runs, 1000)
    fig, axis = plt.subplots(figsize=(6.4, 4))
    for variant, items in grouped.items():
        series = [np.asarray(item["losses"], dtype=float) for item in items]
        length = min(len(s) for s in series)
        smoothed = np.stack([moving_average(s[:length], 20) for s in series])
        x = np.arange(20, length + 1)
        axis.plot(x, smoothed.mean(axis=0), color=COLORS[variant], label=LABELS[variant])
    axis.set_xlabel("Episode")
    axis.set_ylabel("MSE, 20-episode mean")
    axis.set_title("Bellman loss during CartPole training")
    axis.legend(frameon=False)
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_target_ablation(runs: list[dict], path: Path) -> None:
    chosen = [
        run
        for run in runs
        if run["variant"] == "dqn" and run["seed"] == 0 and run["target_update_every"] in (1, 1000, 5000)
    ]
    fig, axis = plt.subplots(figsize=(6.2, 4))
    for run in sorted(chosen, key=lambda item: item["target_update_every"]):
        rewards = np.asarray(run["rewards"], dtype=float)
        smooth = moving_average(rewards, 20)
        period = run["target_update_every"]
        label = "every step (no frozen target)" if period == 1 else f"every {period} updates"
        axis.plot(np.arange(20, len(rewards) + 1), smooth, label=label)
    axis.set_xlabel("Episode")
    axis.set_ylabel("Training return, 20-ep mean")
    axis.set_title("Target-network period, vanilla DQN, seed 0")
    axis.legend(frameon=False)
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_summary(runs: list[dict], path: Path) -> None:
    summary = []
    for run in runs:
        tail = run["eval_returns"][-3:]
        summary.append(
            {
                "variant": run["variant"],
                "seed": run["seed"],
                "target_update_every": run["target_update_every"],
                "final_greedy": run["eval_returns"][-1],
                "mean_greedy_last3": float(np.mean(tail)),
                "final_q_gap": run["eval_q"][-1] - run["eval_discounted"][-1],
            }
        )
    path.write_text(json.dumps(summary, indent=2))


def main() -> None:
    runs = load_runs()
    plot_learning_curves(runs, OUT_DIR / "learning_curves.png")
    plot_overestimation(runs, OUT_DIR / "overestimation.png")
    plot_loss(runs, OUT_DIR / "loss_curves.png")
    plot_target_ablation(runs, OUT_DIR / "target_ablation.png")
    write_summary(runs, OUT_DIR / "summary.json")
    print("wrote plots to", OUT_DIR)


if __name__ == "__main__":
    main()

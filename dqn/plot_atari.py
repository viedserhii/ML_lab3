"""Plot Pong episode return and Bellman loss from metrics.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "atari"


def _load(path: Path) -> dict[str, np.ndarray]:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No episodes logged in {path}")
    return {key: np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) < 2:
        return values
    window = min(window, len(values))
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot(run_dir: Path) -> None:
    data = _load(run_dir / "metrics.csv")
    returns = data["return"]
    loss = data["loss"]
    steps = data["step"]
    smooth = moving_average(returns, min(10, len(returns)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(steps, returns, color="#9ecae1", lw=0.8, label="Episode return")
    offset = len(returns) - len(smooth)
    axes[0].plot(steps[offset:], smooth, color="#08519c", lw=2, label="10-episode mean")
    axes[0].axhline(0, color="gray", ls="--", lw=0.8)
    axes[0].set_xlabel("Agent step")
    axes[0].set_ylabel("Clipped return")
    axes[0].set_title("Pong return")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, loss, color="#e6550d", lw=1)
    axes[1].set_xlabel("Agent step")
    axes[1].set_ylabel("Smooth-L1 loss")
    axes[1].set_title("Bellman loss at episode end")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "pong_curves.png", dpi=140)
    plt.close(fig)
    print(
        f"episodes {len(returns)}  first10 {returns[:10].mean():.2f}  "
        f"last10 {returns[-10:].mean():.2f}  best {returns.max():.2f}"
    )


def main() -> None:
    runs = sorted(p for p in OUT_DIR.iterdir() if (p / "metrics.csv").exists())
    if not runs:
        raise FileNotFoundError(f"No Atari metrics under {OUT_DIR}")
    for run in runs:
        print(run.name)
        plot(run)


if __name__ == "__main__":
    main()

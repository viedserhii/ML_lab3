"""Save a short rgb_array clip of a greedy policy."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import gymnasium as gym
import numpy as np

from dqn.agent import DQNAgent
from dqn.atari_env import AtariPreprocess


def record_cartpole(model_path: str | Path, out_path: str | Path, max_steps: int = 300) -> None:
    """Roll out a greedy policy and draw the cart and pole with Pillow.

    Gymnasium's built-in renderer needs pygame, which is not required for the
    algorithm. The drawing uses the same state the network sees: cart position
    and pole angle.
    """
    env = gym.make("CartPole-v1")
    checkpoint = _peek_variant(model_path)
    agent = DQNAgent(4, 2, variant=checkpoint)
    agent.load(model_path)
    frames = _rollout_cartpole(agent, env, max_steps)
    env.close()
    _write(frames, out_path, fps=30)


def record_pong(model_path: str | Path, out_path: str | Path, max_steps: int = 450) -> None:
    env = gym.make(
        "ALE/Pong-v5",
        render_mode="rgb_array",
        frameskip=1,
        repeat_action_probability=0.0,
    )
    env = AtariPreprocess(env)
    n_actions = int(env.action_space.n)
    agent = DQNAgent((4, 84, 84), n_actions, variant="atari_double", state_dtype=np.uint8)
    agent.load(model_path)
    frames = _rollout(agent, env, max_steps)
    env.close()
    _write(frames, out_path, fps=15)


def _rollout_cartpole(agent: DQNAgent, env, max_steps: int) -> list[np.ndarray]:
    state, _ = env.reset()
    frames = [draw_cartpole(state)]
    for _ in range(max_steps):
        action = agent.greedy_action(np.asarray(state))
        state, _, terminated, truncated, _ = env.step(action)
        frames.append(draw_cartpole(state))
        if terminated or truncated:
            break
    return frames


def draw_cartpole(state) -> np.ndarray:
    import math
    from PIL import Image, ImageDraw

    width, height = 600, 400
    image = Image.new("RGB", (width, height), (248, 249, 252))
    pen = ImageDraw.Draw(image)
    pen.line([(40, 280), (560, 280)], fill=(180, 186, 194), width=4)
    cart_x = width / 2 + float(state[0]) * 90.0
    cart_y = 280
    pen.rounded_rectangle([cart_x - 42, cart_y - 16, cart_x + 42, cart_y + 16], radius=4, fill=(36, 99, 168))
    length = 130.0
    theta = float(state[2])
    tip_x = cart_x + length * math.sin(theta)
    tip_y = cart_y - length * math.cos(theta)
    pen.line([(cart_x, cart_y), (tip_x, tip_y)], fill=(176, 58, 46), width=8)
    pen.ellipse([tip_x - 8, tip_y - 8, tip_x + 8, tip_y + 8], fill=(176, 58, 46))
    return np.asarray(image)


def _rollout(agent: DQNAgent, env, max_steps: int) -> list[np.ndarray]:
    state, _ = env.reset()
    frames = []
    for _ in range(max_steps):
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        action = agent.greedy_action(np.asarray(state))
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            break
    if not frames:
        raise RuntimeError("No frames were captured. The env must use render_mode='rgb_array'.")
    return frames


def _write(frames: list[np.ndarray], out_path: str | Path, fps: int) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".gif":
        imageio.mimsave(out_path, frames, duration=1.0 / fps, loop=0)
    else:
        imageio.mimsave(out_path, frames, fps=fps)
    print(f"wrote {out_path} ({len(frames)} frames)")


def _peek_variant(path: str | Path) -> str:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint.get("variant", "dqn")

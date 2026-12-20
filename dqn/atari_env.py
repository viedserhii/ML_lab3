"""Raw-pixel Atari preprocessing, matching the Nature DQN pipeline.

Each agent step:
1. Repeat the chosen action for `frame_skip` emulator frames and sum the reward.
2. Max-pool the last two grayscale frames. Atari sprites flicker every other
   frame; the max keeps them visible.
3. Resize to 84x84.
4. Stack the last 4 processed frames so the network can infer velocity.

The observation that enters the CNN has shape (4, 84, 84) and dtype uint8.
"""

from __future__ import annotations

from collections import deque

import ale_py
import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

gym.register_envs(ale_py)


class AtariPreprocess(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        frame_skip: int = 4,
        stack_size: int = 4,
        screen_size: int = 84,
        noop_max: int = 30,
        clip_reward: bool = True,
    ):
        super().__init__(env)
        self.frame_skip = frame_skip
        self.stack_size = stack_size
        self.screen_size = screen_size
        self.noop_max = noop_max
        self.clip_reward = clip_reward
        self._frames: deque[np.ndarray] = deque(maxlen=stack_size)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(stack_size, screen_size, screen_size),
            dtype=np.uint8,
        )
        self.lives = 0

    def _process(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (self.screen_size, self.screen_size), interpolation=cv2.INTER_AREA)

    def _stack(self) -> np.ndarray:
        return np.stack(self._frames, axis=0)

    def reset(self, **kwargs):
        frame, info = self.env.reset(**kwargs)
        noops = np.random.randint(1, self.noop_max + 1) if self.noop_max > 0 else 0
        for _ in range(noops):
            frame, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                frame, info = self.env.reset(**kwargs)
        processed = self._process(frame)
        for _ in range(self.stack_size):
            self._frames.append(processed)
        self.lives = int(info.get("lives", 0))
        return self._stack(), info

    def step(self, action: int):
        total_reward = 0.0
        terminated = False
        truncated = False
        info: dict = {}
        previous = None
        current = None
        for _ in range(self.frame_skip):
            frame, reward, terminated, truncated, info = self.env.step(action)
            total_reward += float(reward)
            previous = current
            current = frame
            if terminated or truncated:
                break
        pooled = current if previous is None else np.maximum(current, previous)
        self._frames.append(self._process(pooled))
        if self.clip_reward:
            total_reward = float(np.clip(total_reward, -1.0, 1.0))
        return self._stack(), total_reward, terminated, truncated, info


def make_atari(env_id: str = "ALE/Pong-v5", render_mode: str | None = None, seed: int | None = None):
    """Build one preprocessed Atari env.

    `frameskip=1` is required: ALE's default skip is a random draw from (2, 5),
    and this wrapper applies its own fixed skip of 4. Sticky actions are turned
    off so a short CPU run is not dominated by action noise.
    """
    env = gym.make(
        env_id,
        render_mode=render_mode,
        frameskip=1,
        repeat_action_probability=0.0,
    )
    env = AtariPreprocess(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env

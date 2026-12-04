"""Gymnasium environment for sequentially selecting a scene-image crop."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image


class RegionSelectionEnv(gym.Env):
    """Move/shrink a crop and stop when it is ready for classification.

    The label is private environment state and is never part of observations or
    ``info``. Set ``training_rewards=False`` for evaluation so the label does
    not affect rewards either.
    """

    metadata = {"render_modes": []}

    UP, DOWN, LEFT, RIGHT, SHRINK, STOP = range(6)

    def __init__(self, classifier, max_steps: int = 8, observation_size: int = 224,
                 step_fraction: float = 0.2, shrink_factor: float = 0.8,
                 step_cost: float = 0.01, training_rewards: bool = True):
        super().__init__()
        if max_steps < 1 or observation_size < 1:
            raise ValueError("max_steps and observation_size must be positive")
        if not 0.0 < step_fraction <= 1.0 or not 0.0 < shrink_factor < 1.0:
            raise ValueError("step_fraction must be in (0, 1] and shrink_factor in (0, 1)")
        self.classifier = classifier
        self.max_steps = max_steps
        self.observation_size = observation_size
        self.step_fraction = step_fraction
        self.shrink_factor = shrink_factor
        self.step_cost = step_cost
        self.training_rewards = training_rewards
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(3, observation_size, observation_size), dtype=np.uint8
        )
        self._image = None
        self._label = None
        self._box = None
        self._best_box = None
        self._best_probs = None
        self._last_confidence = None
        self._steps = 0
        self._classifier_calls = 0
        self._done = True

    def _render_box(self, box) -> np.ndarray:
        x0, y0, x1, y1 = box
        h, w = self._image.shape[:2]
        crop = self._image[y0:y1, x0:x1]
        resized = Image.fromarray(crop, mode="RGB").resize(
            (self.observation_size, self.observation_size), Image.Resampling.BILINEAR
        )
        return np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1).copy()

    def _predict_box(self, box) -> np.ndarray:
        state = self._render_box(box).transpose(1, 2, 0)
        self._classifier_calls += 1
        return self.classifier.predict_proba(state)

    def _observation(self) -> np.ndarray:
        return self._render_box(self._box)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        image = options.get("image")
        if image is None:
            raise ValueError("reset(options={...}) requires an 'image' RGB array")
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("image must be an HWC RGB array")
        self._image = image
        self._label = options.get("label") if self.training_rewards else None
        h, w = image.shape[:2]
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        self._box = (x0, y0, x0 + side, y0 + side)
        self._steps = 0
        self._classifier_calls = 0
        self._done = False
        self._best_box = self._box
        self._best_probs = self._predict_box(self._box)
        self._last_confidence = (
            float(self._best_probs[self._label]) if self._label is not None else 0.0
        )
        return self._observation(), {"classifier_calls": self._classifier_calls}

    def _move(self, action: int):
        x0, y0, x1, y1 = self._box
        h, w = self._image.shape[:2]
        crop_w, crop_h = x1 - x0, y1 - y0
        dx, dy = round(crop_w * self.step_fraction), round(crop_h * self.step_fraction)
        if action == self.UP:
            y0 -= dy
        elif action == self.DOWN:
            y0 += dy
        elif action == self.LEFT:
            x0 -= dx
        elif action == self.RIGHT:
            x0 += dx
        elif action == self.SHRINK:
            new_w = max(24, round(crop_w * self.shrink_factor))
            new_h = max(24, round(crop_h * self.shrink_factor))
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            crop_w, crop_h = min(new_w, w), min(new_h, h)
            x0, y0 = cx - crop_w // 2, cy - crop_h // 2
            x1, y1 = x0 + crop_w, y0 + crop_h
        x0 = int(np.clip(x0, 0, w - crop_w))
        y0 = int(np.clip(y0, 0, h - crop_h))
        self._box = (x0, y0, x0 + crop_w, y0 + crop_h)

    def step(self, action):
        if self._done:
            raise RuntimeError("Episode is finished; call reset() before step()")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")
        reward = 0.0
        terminated = truncated = False
        if action == self.STOP:
            terminated = True
            if self.training_rewards and self._label is not None:
                reward = 1.0 if int(np.argmax(self._best_probs)) == self._label else -1.0
            self._done = True
        else:
            self._move(action)
            probs = self._predict_box(self._box)
            self._steps += 1
            if float(probs.max()) >= float(self._best_probs.max()):
                self._best_box, self._best_probs = self._box, probs
            if self.training_rewards and self._label is not None:
                confidence = float(probs[self._label])
                reward = confidence - self._last_confidence - self.step_cost
                self._last_confidence = confidence
            if self._steps >= self.max_steps:
                # The step limit is part of this task's episode definition,
                # so it is an MDP termination rather than an external timeout.
                terminated = True
                self._done = True
        if self._done:
            self._box = self._best_box
        info = {
            "classifier_calls": self._classifier_calls,
            "steps": self._steps,
            "selected_prediction": int(np.argmax(self._best_probs)),
            "selected_confidence": float(self._best_probs.max()),
        }
        return self._observation(), float(reward), terminated, truncated, info

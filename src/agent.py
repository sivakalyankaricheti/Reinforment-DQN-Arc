"""Replay buffer and DQN/Double-DQN learning agent."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .networks import build_q_network


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.items = deque(maxlen=capacity)

    def __len__(self):
        return len(self.items)

    def add(self, state, action, reward, next_state, done):
        self.items.append(Transition(np.asarray(state, dtype=np.uint8).copy(), int(action),
                                     float(reward), np.asarray(next_state, dtype=np.uint8).copy(), bool(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.items, batch_size)
        return (
            np.stack([item.state for item in batch]),
            np.asarray([item.action for item in batch], dtype=np.int64),
            np.asarray([item.reward for item in batch], dtype=np.float32),
            np.stack([item.next_state for item in batch]),
            np.asarray([item.done for item in batch], dtype=np.float32),
        )


class DQNAgent:
    def __init__(self, n_actions=6, architecture="dqn", double=False, gamma=0.99,
                 learning_rate=1e-4, replay_capacity=512, batch_size=16,
                 target_update=500, device=None):
        if target_update < 1 or batch_size < 1 or not 0.0 <= gamma <= 1.0:
            raise ValueError("target_update and batch_size must be positive; gamma must be in [0, 1]")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.n_actions = n_actions
        self.architecture = architecture
        self.double = double
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.online = build_q_network(architecture, n_actions).to(self.device)
        self.target = build_q_network(architecture, n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(replay_capacity)
        self.learn_steps = 0

    @torch.inference_mode()
    def act(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        tensor = torch.as_tensor(np.asarray(state), device=self.device).unsqueeze(0)
        return int(self.online(tensor).argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.replay.add(state, action, reward, next_state, done)

    def learn(self):
        if len(self.replay) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        states = torch.as_tensor(states, device=self.device)
        actions = torch.as_tensor(actions, device=self.device)
        rewards = torch.as_tensor(rewards, device=self.device)
        next_states = torch.as_tensor(next_states, device=self.device)
        dones = torch.as_tensor(dones, device=self.device)
        q_value = self.online(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            if self.double:
                next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target(next_states).max(dim=1).values
            target = rewards + self.gamma * (1.0 - dones) * next_q
        loss = nn.functional.smooth_l1_loss(q_value, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: str | Path, **metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": self.online.state_dict(), "architecture": self.architecture,
                    "double": self.double, "n_actions": self.n_actions, **metadata}, path)

    def load(self, path: str | Path):
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.online.load_state_dict(payload["model_state"])
        self.target.load_state_dict(self.online.state_dict())
        return payload

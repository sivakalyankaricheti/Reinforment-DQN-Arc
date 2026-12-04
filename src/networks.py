"""CNN Q-networks for the image-region search project.

Inputs are RGB image batches in NCHW layout. Values may be uint8 [0, 255]
or floating point [0, 1]/[0, 255]. The model returns one Q-value per action.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvEncoder(nn.Module):
    """Compact convolutional encoder shared by all architecture variants."""

    def __init__(self, in_channels: int = 3, feature_dim: int = 256) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.projection = nn.Sequential(
            nn.Linear(128 * 4 * 4, feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected a 4D NCHW batch, got shape {tuple(images.shape)}")
        if images.shape[1] != 3:
            raise ValueError(f"Expected 3 RGB channels in NCHW layout, got {images.shape[1]}")
        images = images.float()
        if images.detach().amax() > 1.0:
            images = images / 255.0
        return self.projection(self.features(images))


class DQN(nn.Module):
    """Vanilla CNN-DQN with a single action-value output head."""

    def __init__(self, n_actions: int, feature_dim: int = 256) -> None:
        super().__init__()
        if n_actions < 1:
            raise ValueError("n_actions must be positive")
        self.encoder = ConvEncoder(feature_dim=feature_dim)
        # Match the dueling streams' parameter budget while keeping a single
        # action-value stream for a fair architecture comparison.
        self.q_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, n_actions),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.q_head(self.encoder(images))


class DuelingDQN(nn.Module):
    """CNN-DQN with separate state-value and action-advantage streams."""

    def __init__(self, n_actions: int, feature_dim: int = 256) -> None:
        super().__init__()
        if n_actions < 1:
            raise ValueError("n_actions must be positive")
        self.encoder = ConvEncoder(feature_dim=feature_dim)
        self.value_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, n_actions),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        value = self.value_head(features)
        advantage = self.advantage_head(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


def build_q_network(architecture: str, n_actions: int, feature_dim: int = 256) -> nn.Module:
    """Construct an architecture by its CLI/config-friendly name."""
    choices = {"dqn": DQN, "dueling": DuelingDQN}
    try:
        network = choices[architecture.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown architecture {architecture!r}; choose from {tuple(choices)}") from exc
    return network(n_actions=n_actions, feature_dim=feature_dim)

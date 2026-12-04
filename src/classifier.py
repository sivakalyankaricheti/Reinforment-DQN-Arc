"""Frozen ResNet-18 classifier used to score candidate image crops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from .data import CLASS_NAMES

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def classifier_transform(training: bool = False):
    ops = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        ops = [transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)), transforms.RandomHorizontalFlip()]
    ops.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(ops)


def create_classifier(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def load_classifier(checkpoint: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = create_classifier(pretrained=False)
    model.load_state_dict(payload["model_state"] if "model_state" in payload else payload)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class FrozenClassifier:
    """Inference adapter from uint8 HWC crops to class probabilities."""

    def __init__(self, model: nn.Module, device: torch.device | str = "cpu") -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.transform = classifier_transform(training=False)

    @torch.inference_mode()
    def predict_proba(self, image: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
        tensor = self.transform(pil).unsqueeze(0).to(self.device)
        return self.model(tensor).softmax(dim=1)[0].cpu().numpy()

"""Train the frozen scene classifier used by the DQN crop environment."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .classifier import classifier_transform, create_classifier
from .data import CLASS_NAMES, SceneDataset, collect_records, limit_per_class, stratified_split


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("models/classifier.pt"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--max-train-per-class", type=int, default=None,
                        help="Balanced subset for pilot runs; omit to use every training image")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not initialize from ImageNet weights")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = collect_records(args.data_dir, "seg_train")
    train_records, val_records = stratified_split(records, args.validation_fraction, args.seed)
    if args.max_train_per_class is not None:
        train_records = limit_per_class(train_records, args.max_train_per_class, args.seed)
    train_loader = DataLoader(SceneDataset(train_records, classifier_transform(True)), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(SceneDataset(val_records, classifier_transform(False)), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    model = create_classifier(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = model(images.to(device))
                labels = labels.to(device)
                correct += (logits.argmax(dim=1) == labels).sum().item()
                total += labels.numel()
        accuracy = correct / max(1, total)
        print(f"epoch={epoch} train_loss={total_loss / len(train_records):.4f} val_accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({"model_state": model.state_dict(), "class_names": CLASS_NAMES,
                        "validation_accuracy": accuracy, "seed": args.seed}, args.output)
    print(f"best_validation_accuracy={best_accuracy:.4f} checkpoint={args.output}")


if __name__ == "__main__":
    main()

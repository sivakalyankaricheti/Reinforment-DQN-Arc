"""Evaluate a saved region-selection agent on the held-out Kaggle test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .agent import DQNAgent
from .classifier import FrozenClassifier, load_classifier
from .data import CLASS_NAMES, collect_records
from .environment import RegionSelectionEnv
from .evaluation import evaluate_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--classifier", type=Path, default=Path("models/classifier.pt"))
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Optional quick evaluation subset")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=Path("runs/test_metrics.json"))
    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.agent, map_location=device, weights_only=False)
    agent = DQNAgent(architecture=payload["architecture"], double=payload.get("double", False), device=device)
    agent.load(args.agent)
    classifier = FrozenClassifier(load_classifier(args.classifier, device), device)
    env = RegionSelectionEnv(classifier, max_steps=args.max_steps, training_rewards=False)
    records = collect_records(args.data_dir, "seg_test")
    metrics = evaluate_records(records, classifier, agent, env, CLASS_NAMES, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"samples": metrics["samples"], "full_image": metrics["full_image"]["accuracy"],
                      "selected_crop": metrics["selected_crop"]["accuracy"],
                      "mean_steps": metrics["mean_steps"], "mean_classifier_calls": metrics["mean_classifier_calls"],
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

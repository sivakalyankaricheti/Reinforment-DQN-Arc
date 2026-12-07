"""Build measured pilot data and charts from the local DQN pilot artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "reports" / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import gymnasium

from src.networks import build_q_network

NAMES = ("dqn", "dueling", "double-dueling")
DISPLAY = {"dqn": "CNN-DQN", "dueling": "Dueling DQN", "double-dueling": "Double Dueling"}
CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
COLORS = {"dqn": "#3568A8", "dueling": "#E38B2C", "double-dueling": "#4E9B72"}


def load_runs(pilot: Path):
    runs = {}
    for name in NAMES:
        folder = pilot / "runs" / name
        metrics = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
        with (folder / "training.csv").open(encoding="utf-8", newline="") as stream:
            train = list(csv.DictReader(stream))
        runs[name] = {"metrics": metrics, "training": train}
    classifier = torch.load(pilot / "models" / "classifier.pt", map_location="cpu", weights_only=False)
    models = {}
    for arch in ("dqn", "dueling"):
        model = build_q_network(arch, n_actions=6)
        models[arch] = sum(p.numel() for p in model.parameters())
    models["double-dueling"] = models["dueling"]
    return runs, classifier, models


def save_figures(runs, parameters, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})

    # Test-set accuracy and macro F1, with the full-image classifier baseline.
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    labels = ["Full-image\nbaseline", "CNN-DQN\ncrop", "Dueling DQN\ncrop", "Double Dueling\ncrop"]
    accuracy = [runs["dqn"]["metrics"]["full_image"]["accuracy"]] + [runs[n]["metrics"]["selected_crop"]["accuracy"] for n in NAMES]
    f1 = [runs["dqn"]["metrics"]["full_image"]["macro_f1"]] + [runs[n]["metrics"]["selected_crop"]["macro_f1"] for n in NAMES]
    x = np.arange(len(labels))
    width = 0.34
    b1 = ax.bar(x - width / 2, accuracy, width, color="#3568A8", label="Accuracy")
    b2 = ax.bar(x + width / 2, f1, width, color="#76A5D7", label="Macro F1")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_xticks(x, labels)
    ax.set_title("Pilot test performance (60 balanced images)", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    ax.bar_label(b1, fmt="%.2f", padding=2, fontsize=9)
    ax.bar_label(b2, fmt="%.2f", padding=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "test_performance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Inference effort and wall-clock measurement.
    fig, ax1 = plt.subplots(figsize=(8.0, 4.5))
    x = np.arange(len(NAMES))
    calls = [runs[n]["metrics"]["mean_classifier_calls"] for n in NAMES]
    steps = [runs[n]["metrics"]["mean_steps"] for n in NAMES]
    seconds = [runs[n]["metrics"]["elapsed_seconds"] for n in NAMES]
    ax1.bar(x - 0.18, steps, width=0.36, color="#E38B2C", label="Mean crop moves")
    ax1.bar(x + 0.18, calls, width=0.36, color="#4E9B72", label="Agent classifier calls / image")
    ax1.set_ylabel("Mean per image")
    ax1.set_xticks(x, [DISPLAY[n] for n in NAMES])
    ax1.grid(axis="y", alpha=0.2)
    ax2 = ax1.twinx()
    ax2.plot(x, seconds, color="#6A4C93", marker="o", linewidth=2, label="Evaluation time")
    ax2.set_ylabel("Seconds for 60 images")
    ax1.set_title("Interaction and evaluation cost", loc="left", weight="bold")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, frameon=False, ncols=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "interaction_cost.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Ten-episode moving average of the observed training return.
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for name in NAMES:
        rewards = np.asarray([float(row["reward"]) for row in runs[name]["training"]])
        window = min(10, len(rewards))
        smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window, len(rewards) + 1), smooth, label=DISPLAY[name], color=COLORS[name], linewidth=1.8)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (10-episode mean)")
    ax.set_title("Training reward during the pilot", loc="left", weight="bold")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "training_reward.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Parameter counts expose that architecture complexity is closely matched.
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    x = np.arange(3)
    vals = [parameters[n] / 1e6 for n in NAMES]
    bars = ax.bar(x, vals, color=[COLORS[n] for n in NAMES], width=0.6)
    ax.set_xticks(x, [DISPLAY[n] for n in NAMES])
    ax.set_ylabel("Trainable parameters (millions)")
    ax.set_title("Q-network size (shared CNN encoder)", loc="left", weight="bold")
    ax.set_ylim(0, 0.9)
    ax.grid(axis="y", alpha=0.2)
    ax.bar_label(bars, labels=[f"{parameters[n]:,}" for n in NAMES], padding=3)
    fig.tight_layout()
    fig.savefig(out / "network_parameters.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Per-class selected-crop F1 for the dueling pilot, since predictions are
    # identical across these 60 images for all three variants.
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    per_class = runs["dueling"]["metrics"]["selected_crop"]["per_class"]
    scores = [per_class[name]["f1"] for name in CLASSES]
    bars = ax.bar(CLASSES, scores, color="#4E9B72")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 score")
    ax.set_title("Selected-crop F1 by class (10 test images per class)", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(axis="x", rotation=18)
    ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "class_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=Path(r"D:\DQNProjectData\pilot"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    runs, classifier, parameters = load_runs(args.pilot_dir)
    results = {
        "dataset": {"name": "Intel Image Classification", "train_images": 14034, "test_images": 3000,
                    "test_subset": 60, "images_per_class": 10},
        "classifier": {"architecture": "ResNet-18, ImageNet initialized, fine-tuned pilot",
                       "train_cap_per_class": 400, "validation_accuracy": classifier["validation_accuracy"]},
        "agent_config": {"seed": 42, "episodes": 80, "max_steps": 4, "batch_size": 8,
                         "replay_capacity": 256, "target_update_steps": 100, "epsilon_decay_steps": 400,
                         "device": "CPU"},
        "software": {"python": platform.python_version(), "pytorch": torch.__version__,
                     "torchvision": torchvision.__version__, "gymnasium": gymnasium.__version__},
        "network_parameters": parameters,
        "variants": {},
    }
    for name in NAMES:
        metric = runs[name]["metrics"]
        rows = runs[name]["training"]
        results["variants"][name] = {
            "display_name": DISPLAY[name], "test_samples": metric["samples"],
            "full_image": metric["full_image"], "selected_crop": metric["selected_crop"],
            "mean_steps": metric["mean_steps"], "mean_classifier_calls": metric["mean_classifier_calls"],
            "evaluation_seconds": metric["elapsed_seconds"],
            "validation_crop_accuracy": float(rows[-1]["val_crop_accuracy"]),
            "training_reward": [float(row["reward"]) for row in rows],
            "training_loss": [float(row["mean_loss"]) for row in rows if row["mean_loss"]],
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = args.output_dir / "figures"
    save_figures(runs, parameters, figures)
    (args.output_dir / "pilot_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.output_dir / 'pilot_results.json'} and charts to {figures}")


if __name__ == "__main__":
    main()

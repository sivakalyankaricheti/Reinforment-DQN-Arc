"""Aggregate held-out test JSON files from repeated architecture runs."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def parse_result(value: str):
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("use NAME=PATH for each --result")
    return name, Path(path)


def mean_std(values):
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", action="append", type=parse_result, required=True,
                        help="repeat as --result dqn=D:/runs/dqn-seed42/test_metrics.json")
    parser.add_argument("--output", type=Path, default=Path("runs/comparison.md"))
    args = parser.parse_args()
    grouped = defaultdict(list)
    for name, path in args.result:
        payload = json.loads(path.read_text(encoding="utf-8"))
        grouped[name].append(payload)
    lines = [
        "# Held-Out Architecture Comparison", "",
        "Values are mean ± standard deviation across supplied seed runs. No runs are inferred or fabricated.", "",
        "| Variant | Seeds | Full-image accuracy | Selected-crop accuracy | Macro F1 | Mean steps | Mean classifier calls |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    summary = {}
    for name, runs in sorted(grouped.items()):
        metrics = {
            "full_image_accuracy": [r["full_image"]["accuracy"] for r in runs],
            "selected_crop_accuracy": [r["selected_crop"]["accuracy"] for r in runs],
            "selected_crop_macro_f1": [r["selected_crop"]["macro_f1"] for r in runs],
            "mean_steps": [r["mean_steps"] for r in runs],
            "mean_classifier_calls": [r["mean_classifier_calls"] for r in runs],
        }
        summary[name] = {key: {"mean": mean_std(values)[0], "std": mean_std(values)[1]}
                         for key, values in metrics.items()}
        display = [f"{mean_std(values)[0]:.4f} ± {mean_std(values)[1]:.4f}" for values in metrics.values()]
        lines.append(f"| {name} | {len(runs)} | " + " | ".join(display) + " |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {args.output} and {args.output.with_suffix('.json')}")


if __name__ == "__main__":
    main()

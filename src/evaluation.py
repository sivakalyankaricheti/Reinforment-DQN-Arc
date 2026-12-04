"""Label-safe policy evaluation and classification metrics."""

from __future__ import annotations

import time

import numpy as np
from .data import ImageRecord, load_rgb


def classification_metrics(truth: list[int], predictions: list[int], class_names):
    n_classes = len(class_names)
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for actual, predicted in zip(truth, predictions):
        matrix[actual, predicted] += 1
    precision, recall, f1 = [], [], []
    for index in range(n_classes):
        tp = matrix[index, index]
        p = tp / max(1, matrix[:, index].sum())
        r = tp / max(1, matrix[index, :].sum())
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / max(1e-12, p + r))
    return {
        "accuracy": float(np.trace(matrix) / max(1, matrix.sum())),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                  "support": int(matrix[i, :].sum())}
            for i, name in enumerate(class_names)
        },
    }


def evaluate_records(records: list[ImageRecord], classifier, agent, env,
                     class_names, limit: int | None = None):
    """Evaluate full-image and greedy crop accuracy; labels never reach policy."""
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        if limit < len(records):
            rng = np.random.default_rng(2026)
            selected = []
            base, remainder = divmod(limit, len(class_names))
            for label in range(len(class_names)):
                group = [record for record in records if record.label == label]
                quota = min(len(group), base + int(label < remainder))
                if quota:
                    selected.extend(group[i] for i in rng.choice(len(group), size=quota, replace=False))
            rng.shuffle(selected)
            records = selected
    truth, full_preds, crop_preds = [], [], []
    steps, calls = [], []
    start = time.perf_counter()
    for record in records:
        image = load_rgb(record)
        full_preds.append(int(classifier.predict_proba(image).argmax()))
        # Label is intentionally omitted: evaluation has no label-dependent reward or stopping.
        state, _ = env.reset(options={"image": image})
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.act(state, epsilon=0.0)
            state, _, terminated, truncated, info = env.step(action)
        crop_preds.append(int(info["selected_prediction"]))
        steps.append(int(info["steps"]))
        calls.append(int(info["classifier_calls"]))
        truth.append(record.label)
    elapsed = time.perf_counter() - start
    return {
        "samples": len(records),
        "full_image": classification_metrics(truth, full_preds, class_names),
        "selected_crop": classification_metrics(truth, crop_preds, class_names),
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
        "mean_classifier_calls": float(np.mean(calls)) if calls else 0.0,
        "elapsed_seconds": elapsed,
    }

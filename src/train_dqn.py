"""Train CNN-DQN or Dueling DQN to select image regions."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from .agent import DQNAgent
from .classifier import FrozenClassifier, load_classifier
from .data import CLASS_NAMES, collect_records, load_rgb, stratified_split
from .environment import RegionSelectionEnv
from .evaluation import evaluate_records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--classifier", type=Path, default=Path("models/classifier.pt"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--architecture", choices=("dqn", "dueling"), default="dqn")
    parser.add_argument("--double", action="store_true", help="Use Double-DQN target selection/evaluation")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--replay-capacity", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--target-update", type=int, default=500)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=20000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir or Path("runs") / f"{args.architecture}{'-double' if args.double else ''}-seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_train = collect_records(args.data_dir, "seg_train")
    train_records, val_records = stratified_split(all_train, args.validation_fraction, args.seed)
    model = load_classifier(args.classifier, device)
    classifier = FrozenClassifier(model, device)
    env = RegionSelectionEnv(classifier, max_steps=args.max_steps, training_rewards=True)
    eval_env = RegionSelectionEnv(classifier, max_steps=args.max_steps, training_rewards=False)
    agent = DQNAgent(architecture=args.architecture, double=args.double, gamma=args.gamma,
                     learning_rate=args.learning_rate, replay_capacity=args.replay_capacity,
                     batch_size=args.batch_size, target_update=args.target_update, device=device)
    log_path = output_dir / "training.csv"
    best_accuracy = -1.0
    global_steps = 0
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("episode", "steps", "epsilon", "reward", "mean_loss", "val_crop_accuracy"))
        writer.writeheader()
        for episode in range(1, args.episodes + 1):
            record = random.choice(train_records)
            image = load_rgb(record)
            state, _ = env.reset(options={"image": image, "label": record.label})
            episode_reward = 0.0
            losses = []
            terminated = truncated = False
            step_count = 0
            while not (terminated or truncated):
                fraction = min(1.0, global_steps / max(1, args.epsilon_decay_steps))
                epsilon = args.epsilon_start + fraction * (args.epsilon_end - args.epsilon_start)
                action = agent.act(state, epsilon)
                next_state, reward, terminated, truncated, _ = env.step(action)
                agent.remember(state, action, reward, next_state, terminated or truncated)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                state = next_state
                episode_reward += reward
                global_steps += 1
                step_count += 1
            val_accuracy = ""
            if episode % args.eval_every == 0 or episode == args.episodes:
                metrics = evaluate_records(val_records, classifier, agent, eval_env, CLASS_NAMES, args.eval_samples)
                val_accuracy = metrics["selected_crop"]["accuracy"]
                if val_accuracy > best_accuracy:
                    best_accuracy = val_accuracy
                    agent.save(output_dir / "best.pt", episode=episode, validation_accuracy=best_accuracy,
                              seed=args.seed, class_names=CLASS_NAMES)
                with (output_dir / "validation.json").open("w", encoding="utf-8") as f:
                    json.dump(metrics, f, indent=2)
                print(f"episode={episode} val_crop_accuracy={val_accuracy:.4f} best={best_accuracy:.4f}")
            row = {"episode": episode, "steps": step_count, "epsilon": epsilon,
                   "reward": episode_reward, "mean_loss": float(np.mean(losses)) if losses else "",
                   "val_crop_accuracy": val_accuracy}
            writer.writerow(row)
            stream.flush()
            if episode % 25 == 0 or episode == args.episodes:
                agent.save(output_dir / "latest.pt", episode=episode, seed=args.seed, class_names=CLASS_NAMES)
    print(f"training_log={log_path} best_checkpoint={output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

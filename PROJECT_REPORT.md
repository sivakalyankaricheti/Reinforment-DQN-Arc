# Deep Q-Network Architectures for Image-Region Selection

## Abstract

This project investigates whether a Deep Q-Network can learn to select useful image regions for a fixed scene classifier. Using the Intel Image Classification dataset, an agent moves and shrinks a rectangular crop before selecting it for classification. The study compares a conventional CNN-DQN with a dueling-head DQN, then evaluates Double DQN as a separate target-estimation variant. The code reports full-image and selected-crop classification metrics, interaction cost, and run time. No experimental outcome is claimed until the prescribed runs have been completed on the downloaded dataset.

## Motivation and question

The supplied ECE 2026 project brief proposes using reinforcement learning to reduce the effect of irrelevant visual context. This implementation turns that proposal into a discrete crop-search problem. The primary question is:

> Under the same convolutional encoder and training budget, does a dueling Q head improve crop-selection performance over a standard Q head?

A secondary question is whether Double DQN target calculation changes value overestimation or evaluation performance. Double DQN is an algorithmic modification, so it is reported independently from the architecture comparison.

## Dataset and labels

The source is the [Intel Image Classification dataset on Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). Its six labels are buildings, forest, glacier, mountain, sea, and street. The downloaded archive contains 14,034 labeled training images and 3,000 labeled test images across these classes. The implementation reads the original nested `seg_train` and `seg_test` folders. It creates a deterministic, stratified validation split from the training directory and reserves the labeled test directory for final evaluation. The unlabeled `seg_pred` images are not used to compute metrics.

Class indices are fixed in alphabetical order in `src/data.py`. Images are loaded from disk as needed rather than preloading the full corpus into memory. Random seeds are configurable.

## System design

### Scene classifier

A ResNet-18 classifier is fine-tuned for the six categories with ImageNet initialization by default. It is trained first and then frozen. The classifier receives a resized RGB crop with ImageNet normalization and returns six class probabilities. The full-image classifier provides the required baseline. Training from scratch is available for environments where pretrained weights cannot be downloaded.

### Crop-search environment

Each episode contains one image. The initial crop is the largest centered square. The six discrete actions move the crop up, down, left, or right, shrink it, or stop. Crop boundaries are clamped to the image. An episode ends when the agent stops or reaches the configured step limit. The crop with the highest classifier maximum confidence encountered during the episode is returned as the selected crop.

The Q-network observation is only the current RGB crop, resized to 224 × 224. No label, classifier score, or crop coordinate is included in the observation. This makes the problem partially observable: identical-looking crops at different positions can produce the same observation. This choice follows the brief's image-only state description; crop coordinates could be studied later as an explicit state-representation ablation.

### Reward and label isolation

During training, reward is the change in classifier confidence for the ground-truth class, minus a small per-move cost. Stopping adds +1 when the best crop predicts the correct class and -1 otherwise. The label is held only inside the training environment to calculate this reward; it is not returned in the observation or `info` dictionary.

For validation and test evaluation, the environment is constructed with training rewards disabled and reset without labels. The agent acts greedily from the crop observation. Labels are accessed only by the external metric code after crop selection. Thus labels cannot affect evaluation actions, stopping, or the selected region.

### Q-network variants

All variants use the same compact four-layer convolutional encoder and a 256-dimensional feature projection.

| Variant | Architecture | Bellman target |
|---|---|---|
| CNN-DQN | Shared encoder and one linear action-value head | `r + γ max_a Q_target(s', a)` |
| Dueling DQN | Shared encoder, scalar value stream, action-advantage stream | Same standard target |
| Double Dueling DQN | Same dueling network | Online network selects next action; target network evaluates it |

The dueling network combines streams as `Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)`. Experience replay, a periodically synchronized target network, epsilon-greedy exploration, the Adam optimizer, and the Huber loss are shared across runs. Double DQN changes only next-action selection/evaluation.

## Experimental protocol

1. Train the six-class ResNet-18 on the training split, selecting the checkpoint by validation accuracy.
2. Freeze that checkpoint for every RL run. Keep preprocessing, data partitions, action set, reward, episode limit, and classifier identical.
3. Run the three variants with matched hyperparameters and at least three seeds.
4. Select checkpoints using validation selected-crop accuracy only.
5. Evaluate each selected checkpoint once on the held-out test directory.
6. Report mean and standard deviation across seeds; include compute and interaction costs alongside accuracy.

Primary metrics are full-image baseline accuracy, selected-crop accuracy, macro precision, macro recall, and macro F1. Efficiency metrics are mean episode steps, classifier calls per image, training episodes, and elapsed evaluation time. Per-class scores and confusion matrices are written to JSON. Training reward and loss are logged to CSV.

### Planned runs

| Run | Network | Double target | Seeds |
|---|---|---:|---|
| A | CNN-DQN | No | 42, 43, 44 |
| B | Dueling DQN | No | 42, 43, 44 |
| C | Dueling DQN | Yes | 42, 43, 44 |

Keep the default run directory naming or provide unique `--output-dir` paths so outputs are not overwritten. If compute is limited, begin with a small pilot, document the reduced budget, then perform the final matched runs.

## Running the project

Install `requirements.txt`, download and extract the Kaggle archive to `data/`, and follow the commands in `README.md`. The implementation is split across `src/data.py`, `src/classifier.py`, `src/environment.py`, `src/networks.py`, `src/agent.py`, `src/train_classifier.py`, `src/train_dqn.py`, and `src/evaluate.py`.

## Limitations

- The dataset and model checkpoints are not stored in the repository; dataset access may require Kaggle credentials.
- The classifier confidence reward uses labels during training. It is valid for this supervised dataset experiment but does not represent a label-free deployment setting.
- Image-only crop observations make the environment partially observable because the agent is not told crop location or scale.
- A fixed pretrained classifier means this study evaluates crop selection for one classifier, not joint end-to-end RL/classifier learning.
- Accuracy gains are empirical questions. A crop can remove useful context and additional classifier calls increase inference cost.

## References

1. Mnih et al. (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). *Nature*, 518, 529-533.
2. van Hasselt, Guez, and Silver (2016). [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461). *AAAI*.
3. Wang et al. (2016). [Dueling Network Architectures for Deep Reinforcement Learning](https://proceedings.mlr.press/v48/wangf16.html). *ICML*.

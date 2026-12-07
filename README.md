# DQN Architectures for Image-Region Selection

This project studies Deep Q-Network (DQN) architectures for selecting informative regions in natural-scene images. It follows the supplied ECE 2026 brief and uses the Intel Image Classification classes: buildings, forest, glacier, mountain, sea, and street.

## Research question

Does separating state value from action advantage (a dueling head) improve region-search learning over a standard CNN Q-network, and does Double DQN's action-selection target further improve stability?

## Planned comparisons

| Variant | Q-network | TD target | What it isolates |
|---|---|---|---|
| CNN-DQN | Shared CNN + one Q-value head | Standard target network | Baseline architecture |
| Dueling DQN | Shared CNN + value and advantage heads | Standard target network | Value/advantage factorization |
| Double Dueling DQN | Same dueling model | Online network selects; target network evaluates | Reduced maximization bias |

Keep the optimizer, replay capacity, batch size, epsilon schedule, reward, action set, image splits, and training budget fixed across variants. Run multiple random seeds and report mean and spread. Double DQN is an algorithmic target change, not a neural-network architecture change; label it separately in results.

## Task formulation

- **Observation:** current RGB crop, resized to 224 × 224. A useful extension is to append normalized crop coordinates and scale so the agent knows where the crop is on the original image.
- **Actions:** move up/down/left/right, shrink the crop, or stop and select the current region. Clamp crop coordinates to image bounds.
- **Episode:** one source image, with a fixed maximum number of steps. Keep and return the best-scoring crop found so far.
- **Classifier:** a frozen pretrained image classifier produces probabilities for the six classes.
- **Training reward:** change in ground-truth-class confidence, with a small step cost and a terminal reward for a correct selected crop. Do not feed the label to the observation or action policy.
- **Evaluation:** labels may be used for offline metrics only. They must not affect observations, actions, crop choice, or termination decisions.

This reward is a design proposal to make credit assignment explicit; compare against a simpler terminal-only reward if budget permits. The full-image classifier is the required baseline. Also report selected-crop accuracy, average steps, inference calls, and elapsed time so an accuracy gain is not reported without its computational cost.

## Architecture notes

The network implementation in `src/networks.py` provides a shared convolutional encoder and standard or dueling Q heads. It accepts NCHW tensors and normalizes uint8-like pixels inside the model. The action count is configurable.

For dueling aggregation, the implementation uses

`Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)`

which keeps the value/advantage decomposition identifiable. The convolutional trunk and parameter budget should be held constant when comparing heads.

## Dataset setup

Download the archive from [Intel Image Classification on Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) and extract it under `data/`. The archive has been downloaded and extracted for this project to `D:\DQNProjectData` because the workspace drive lacks room for both the archive and extracted images. The loader accepts the original layout (`seg_train/seg_train/<class>` and `seg_test/seg_test/<class>`), or a root containing the six class folders. The `seg_pred` directory has no labels and is not used for accuracy. A reproducible stratified validation split is made from the training set; the test set is reserved for final evaluation.

Kaggle may require an account and API token. One option is the Kaggle CLI: install it, configure your Kaggle API credentials as described by Kaggle, then run `kaggle datasets download -d puneet6060/intel-image-classification -p data --unzip`. Keep credentials, image files, and model weights out of Git.

## Setup and run

Python 3.10+ is recommended. Install dependencies with `python -m pip install -r requirements.txt`, then download the dataset as above.

1. Train the fixed image classifier: `python -m src.train_classifier --data-dir D:\DQNProjectData --output models/classifier.pt`
2. Train a DQN variant: `python -m src.train_dqn --data-dir D:\DQNProjectData --classifier models/classifier.pt --architecture dueling --double --episodes 5000`
3. Evaluate on the held-out test split: `python -m src.evaluate --data-dir D:\DQNProjectData --classifier models/classifier.pt --agent runs/dueling-double-seed42/best.pt`

The scripts accept `--help` for configuration options. For the full three-variant, three-seed comparison, run `scripts/run_comparison.ps1`. It trains the classifier only when its checkpoint is absent, trains each DQN variant, evaluates each best validation checkpoint on the held-out test set, and aggregates the results to `runs/comparison.md` and `.json`. Set a smaller `-Episodes` or `-Seeds` list for a pilot and clearly identify it as such. Checkpoints and run outputs are written under `models/` and `runs/` by default, both excluded from version control.

## Pilot report

The 15-page implementation and pilot-performance report is `output/pdf/DQN_Architecture_Performance_Report.pdf`. It includes the measured CPU pilot, its limitations, and five charts. The underlying per-agent checkpoints, CSV logs, and evaluation JSON are stored outside the repository in `D:\DQNProjectData\pilot`; `reports/build_assets.py` aggregates those artifacts and recreates the figures and summary JSON.

## Run in Google Colab

Open the [DQN architecture comparison notebook in Google Colab](https://colab.research.google.com/github/sivakalyankaricheti/Reinforment-DQN-Arc/blob/main/notebooks/DQN_Architectures_Google_Colab.ipynb). Select a GPU runtime, run the cells in order, and provide a Kaggle API token if prompted. The default quick mode runs a small pilot; change `RUN_MODE` to `"benchmark"` for the three-seed full comparison. The notebook saves checkpoints, logs, and comparison results in the Colab runtime; download or copy any files you want to keep before the session ends.

## Evaluation and interpretation

Evaluation reports full-image classifier accuracy, selected-crop accuracy, precision, recall, macro F1, average steps, and classifier calls. The agent receives only image crops. Ground-truth labels are used inside the training environment to calculate reward and by evaluation code for metrics; they never enter the agent observation, action selection, or crop selection at evaluation. Run at least three seeds for a final comparison and report mean ± standard deviation. Do not claim an improvement until results from the downloaded dataset have actually been produced.

The code is a runnable research scaffold; dataset training and comparative results require downloading the Kaggle archive and training the classifier and agents on a machine with PyTorch installed. The brief's expected outcomes are hypotheses, not observed results.

## References

- Mnih et al. (2015), [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236).
- van Hasselt, Guez & Silver (2016), [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461).
- Wang et al. (2016), [Dueling Network Architectures for Deep Reinforcement Learning](https://proceedings.mlr.press/v48/wangf16.html).

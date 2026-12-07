"""Build a 15-page implementation and measured-pilot report."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
REPORTS = Path(__file__).resolve().parent
RESULTS = json.loads((REPORTS / "pilot_results.json").read_text(encoding="utf-8"))
FIGURES = REPORTS / "figures"
OUTPUT = ROOT / "output" / "pdf" / "DQN_Architecture_Performance_Report.pdf"
NAVY = colors.HexColor("#315B7D")
BLUE = colors.HexColor("#3568A8")
PALE = colors.HexColor("#EEF3F7")
GRAY = colors.HexColor("#59636E")


def build_styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle(name="CoverTitle", parent=s["Title"], fontName="Times-Bold", fontSize=26,
                         leading=31, alignment=TA_CENTER, textColor=NAVY, spaceAfter=12))
    s.add(ParagraphStyle(name="CoverSub", parent=s["Normal"], fontName="Times-Roman", fontSize=14,
                         leading=19, alignment=TA_CENTER, textColor=GRAY, spaceAfter=8))
    s.add(ParagraphStyle(name="H1x", parent=s["Heading1"], fontName="Times-Bold", fontSize=16,
                         leading=19, textColor=NAVY, spaceBefore=2, spaceAfter=9, keepWithNext=True))
    s.add(ParagraphStyle(name="H2x", parent=s["Heading2"], fontName="Times-Bold", fontSize=11,
                         leading=14, textColor=BLUE, spaceBefore=7, spaceAfter=4, keepWithNext=True))
    s.add(ParagraphStyle(name="Bodyx", parent=s["BodyText"], fontName="Times-Roman", fontSize=10,
                         leading=14, alignment=TA_LEFT, spaceAfter=8))
    s.add(ParagraphStyle(name="Smallx", parent=s["BodyText"], fontName="Times-Roman", fontSize=8,
                         leading=10.4, spaceAfter=4))
    s.add(ParagraphStyle(name="Captionx", parent=s["BodyText"], fontName="Times-Italic", fontSize=8,
                         leading=10, alignment=TA_CENTER, textColor=GRAY, spaceBefore=3, spaceAfter=7))
    s.add(ParagraphStyle(name="TableHeadx", parent=s["Normal"], fontName="Times-Bold", fontSize=7.8,
                         leading=9.4, textColor=colors.white))
    s.add(ParagraphStyle(name="TableCellx", parent=s["Normal"], fontName="Times-Roman", fontSize=8.2,
                         leading=10.6, textColor=colors.black))
    s.add(ParagraphStyle(name="Codex", parent=s["Code"], fontName="Courier", fontSize=7.1,
                         leading=8.8, textColor=colors.HexColor("#203040"), spaceAfter=0))
    return s


S = build_styles()


def para(text, style="Bodyx"):
    return Paragraph(text, S[style])


def table(headers, rows, widths, font_size=None):
    cells = [[para(str(value), "TableHeadx") for value in headers]]
    cells.extend([[para(str(value), "TableCellx") for value in row] for row in rows])
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D2DA")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for row in range(2, len(cells), 2):
        commands.append(("BACKGROUND", (0, row), (-1, row), PALE))
    t.setStyle(TableStyle(commands))
    return t


def figure(filename, caption, max_height=7.3 * cm, width=17 * cm):
    img = Image(str(FIGURES / filename))
    scale = min(width / img.imageWidth, max_height / img.imageHeight)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    img.hAlign = "CENTER"
    return [img, para(caption, "Captionx")]


def codebox(text):
    t = Table([[Preformatted(text.strip("\n"), S["Codex"])]], colWidths=[17 * cm], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F5F7")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#C9D2DA")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#D6DEE5"))
    canvas.setLineWidth(0.45)
    canvas.line(1.8 * cm, height - 1.15 * cm, width - 1.8 * cm, height - 1.15 * cm)
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(GRAY)
    if doc.page > 1:
        canvas.drawString(1.8 * cm, height - 0.9 * cm, "DQN ARCHITECTURES | IMPLEMENTATION AND PILOT")
    canvas.drawRightString(width - 1.8 * cm, 0.8 * cm, f"Page {doc.page} of 15")
    canvas.restoreState()


def build_story():
    variants = RESULTS["variants"]
    story = []

    # 1. Cover
    story += [Spacer(1, 3.1 * cm), para("Deep Q-Network Architectures", "CoverTitle"),
              para("Implementation, agent comparison, code execution, and measured performance", "CoverSub"),
              Spacer(1, 0.7 * cm),
              para("Image-region selection for six-class natural-scene classification", "CoverSub"),
              Spacer(1, 1.2 * cm),
              table(["Report details", "Recorded scope"], [
                  ["Project", "ECE 2026 Deep Reinforcement Learning for Improving Image Classification Accuracy"],
                  ["Dataset", "Intel Image Classification, six scene classes"],
                  ["Execution", "CPU pilot, seed 42, 80 episodes per agent"],
                  ["Evaluation", "Balanced pilot subset: 60 labeled test images, 10 per class"],
                  ["Interpretation", "Measured pilot only; not a full-test, multi-seed benchmark"],
              ], [4.1 * cm, 12.9 * cm]), Spacer(1, 1.2 * cm),
              para("Prepared from the supplied project brief, source code, checkpoints, training logs, and evaluation artifacts.", "CoverSub"),
              PageBreak()]

    # 2. Executive summary
    story += [para("1. Executive summary", "H1x"),
              para("This report documents an implemented image-region selection workflow and compares three value-based agents: CNN-DQN, Dueling DQN, and Double Dueling DQN. A frozen ResNet-18 scores candidate crops while each agent learns a sequence of crop movements and a stop action.", "Bodyx"),
              para("The recorded pilot trained each agent for 80 episodes with one random seed, then evaluated the saved policies and full-image classifier on the same balanced sample of 60 test images. All four evaluation conditions produced 48 correct predictions out of 60 (80.0%). Macro F1 was 0.783. Region selection therefore did not improve accuracy in this pilot.", "Bodyx"),
              para("The variants differed in interaction cost. CNN-DQN stopped immediately and used one agent crop-classifier call per image. Dueling DQN averaged 1.40 crop moves and 2.40 agent calls. Double Dueling averaged 0.33 moves and 1.33 calls. These results show different behaviors, but one seed and a short run are not enough to rank the architectures reliably.", "Bodyx"),
              table(["Measured pilot finding", "Result"], [
                  ["Classifier validation accuracy", f"{RESULTS['classifier']['validation_accuracy']:.2%}"],
                  ["Full-image test-subset accuracy", f"{variants['dqn']['full_image']['accuracy']:.1%} (48/60)"],
                  ["Selected-crop accuracy, all variants", "80.0% (48/60)"],
                  ["Selected-crop macro F1", f"{variants['dqn']['selected_crop']['macro_f1']:.3f}"],
                  ["Number of independent seeds", "1; no confidence interval"],
              ], [7.6 * cm, 9.4 * cm]),
              para("The defensible conclusion is narrow: the end-to-end implementation executed and generated comparable pilot measurements, but it does not demonstrate an accuracy gain from crop selection.", "Bodyx"),
              para("The practical cost comparison is also relevant. Counting the separate full-image prediction plus agent crop calls, the pilot used about 2.00 calls per image for CNN-DQN, 3.40 for Dueling DQN, and 2.33 for Double Dueling. CNN-DQN therefore matched the measured accuracy with the fewest calls, though its immediate-stop policy means it did not learn useful exploration in this run.", "Bodyx"),
              para("Because the evaluation has only 60 cases and one seed, these point estimates should guide the next experiment rather than serve as a final model selection decision.", "Bodyx"), PageBreak()]

    # 3. Problem and questions
    story += [para("2. Problem framing and research questions", "H1x"),
              para("Natural-scene classifiers can use both relevant objects and surrounding context. This project tests whether an agent can inspect a sequence of image regions and choose one crop for a fixed classifier. The agent controls the crop; the classifier continues to make the six-class prediction.", "Bodyx"),
              para("The primary architecture question is whether separating state value from action advantage improves action-value learning over a single Q-value head when the convolutional encoder and training settings are held nearly constant. A related algorithm question asks whether Double DQN's next-action calculation changes learning behavior.", "Bodyx"),
              para("The comparison separates two kinds of change. Dueling DQN changes the network head by estimating a state value and action advantages. Double DQN changes the Bellman target: the online model chooses the next action and the target model evaluates it. Double Dueling uses both changes.", "Bodyx"),
              para("Success is not defined as a higher reward alone. The practical outcome is selected-crop classification quality relative to a full-image baseline, interpreted alongside calls, steps, and wall time. A crop that preserves the baseline accuracy but needs more classifier evaluations may be a less efficient choice.", "Bodyx"),
              para("The supplied brief also names REINFORCE and SARSA as possible comparisons. This implementation focuses on DQN architecture variants, matching the requested topic. It does not claim that DQN outperforms those other algorithms.", "Bodyx"),
              para("Research questions", "H2x"),
              table(["Question", "Evidence in this report"], [
                  ["Does a dueling head improve pilot accuracy?", "Selected-crop accuracy and macro F1 on the same balanced test subset."],
                  ["Does Double DQN change policy behavior?", "Mean crop moves, classifier calls, reward, and evaluation time."],
                  ["Does region selection beat the full-image baseline?", "Paired pilot metrics; results are descriptive due to sample size."],
              ], [7.0 * cm, 10.0 * cm]),
              para("Formal task view", "H2x"),
              para("The agent observes the current crop s_t, selects one of six discrete actions a_t, receives reward r_t, and observes the resulting crop s_(t+1). The learning target estimates the discounted return over a finite episode. The final action can stop search; otherwise the episode ends at the four-move pilot horizon. The classifier is an external fixed scorer, so the Q-network learns a crop policy rather than class logits.", "Bodyx"),
              para("The main dependent measures are selected-crop accuracy and macro F1. Average moves and classifier calls quantify search effort. Training return and validation crop accuracy show learning behavior, but the held-out test subset remains the evidence used to compare against the full-image baseline.", "Bodyx"), PageBreak()]

    # 4. Dataset
    train_counts = [("buildings", 2191), ("forest", 2271), ("glacier", 2404),
                    ("mountain", 2512), ("sea", 2274), ("street", 2382)]
    test_counts = [("buildings", 437), ("forest", 474), ("glacier", 553),
                   ("mountain", 525), ("sea", 510), ("street", 501)]
    story += [para("3. Dataset and data handling", "H1x"),
              para('The source dataset is the <link href="https://www.kaggle.com/datasets/puneet6060/intel-image-classification" color="#0563C1">Intel Image Classification dataset on Kaggle</link>. The extracted corpus contains 14,034 labeled training images and 3,000 labeled test images. The six folder names provide the target labels.', "Bodyx"),
              table(["Class", "Training images", "Test images"], [
                  [name, f"{tr:,}", f"{te:,}"] for (name, tr), (_, te) in zip(train_counts, test_counts)
              ] + [["Total", "14,034", "3,000"]], [7.0 * cm, 5.0 * cm, 5.0 * cm]),
              Spacer(1, 0.2 * cm),
              para("Images are loaded from their class folders as needed rather than keeping the entire dataset in memory. The code fixes a class-index order in the data module so training labels and classifier outputs remain aligned. A seeded stratified split reserves 15 percent of the training directory for validation. The separate labeled test folder is not used for training or checkpoint selection.", "Bodyx"),
              para("For the classifier pilot, training was capped at 400 images per class, or at most 2,400 training examples after the split. This balanced cap shortened CPU execution. The test metric run used 10 randomly selected images per class, giving 60 examples total. The unlabeled prediction folder was excluded from accuracy calculations.", "Bodyx"),
              para("The balanced test subset makes class-level scores easy to compare, but it is small. A single image changes a class recall by 10 percentage points. The resulting 80 percent accuracy should be treated as a pilot estimate, not as the dataset's generalization accuracy.", "Bodyx"),
              table(["Data use", "Images", "Purpose"], [
                  ["Training directory", "14,034", "Classifier and RL image pool."],
                  ["Validation split", "About 2,106", "Stratified 15 percent split; checkpoint selection."],
                  ["Capped classifier train pool", "Up to 2,400", "400 examples per class for the CPU pilot."],
                  ["Pilot test sample", "60", "10 examples per class; descriptive pilot only."],
                  ["Full labeled test set", "3,000", "Reserved for a later final benchmark."],
              ], [5.1 * cm, 2.7 * cm, 9.2 * cm]),
              para("These roles are kept separate to reduce evaluation leakage. The pilot test subset is drawn from the test directory only after training settings are fixed; the prediction folder has no labels and cannot supply accuracy scores.", "Bodyx"), PageBreak()]

    # 5. Implementation and execution environment
    story += [para("4. Implementation and execution environment", "H1x"),
              para("The run used the local project implementation and saved its outputs under D:\\DQNProjectData\\pilot. The code and artifacts include the frozen classifier checkpoint, per-agent best and latest checkpoints, 80-row training CSV files, validation metrics, and test metrics. The aggregate JSON and figures in this report were rebuilt from those per-run artifacts.", "Bodyx"),
              table(["Component", "Recorded execution"], [
                  ["Python", RESULTS["software"]["python"]],
                  ["PyTorch", RESULTS["software"]["pytorch"]],
                  ["TorchVision", RESULTS["software"]["torchvision"]],
                  ["Gymnasium", RESULTS["software"]["gymnasium"]],
                  ["Device", "CPU; CUDA unavailable"],
                  ["Q-network parameters", f"{RESULTS['network_parameters']['dqn']:,} standard; {RESULTS['network_parameters']['dueling']:,} dueling"],
              ], [6.2 * cm, 10.8 * cm]),
              para("Before report generation, the asset builder re-read the classifier checkpoint and the three run directories, parsed each training CSV and test metrics JSON, counted the current model parameters, and regenerated the charts. It completed successfully and rewrote reports/pilot_results.json. This confirms that the report's aggregate values are derived from saved execution artifacts rather than typed into the chart script.", "Bodyx"),
              para("The project source separates data discovery, classifier inference, environment transitions, Q-networks, replay learning, training, and evaluation. This structure lets the same environment and classifier be reused across the three agent variants.", "Bodyx"),
              table(["Artifact", "Recorded location or contents"], [
                  ["Classifier checkpoint", "pilot/models/classifier.pt"],
                  ["Agent checkpoints", "pilot/runs/<variant>/best.pt and latest.pt"],
                  ["Training history", "One 80-row training.csv per variant."],
                  ["Evaluation", "validation.json and test_metrics.json per variant."],
                  ["Report inputs", "reports/pilot_results.json and five chart PNGs."],
              ], [5.0 * cm, 12.0 * cm]),
              para("The saved artifacts make the pilot auditable: the run can be inspected without relying on a narrative summary alone. Checkpoints identify the selected policies, CSV files contain episode reward and loss, and JSON files preserve confusion matrices and timing metrics.", "Bodyx"), PageBreak()]

    # 6. Classifier
    story += [para("5. Classifier implementation and execution", "H1x"),
              para("The environment uses a ResNet-18 image classifier initialized from ImageNet weights and fine-tuned for the six scene classes. It is frozen during Q-learning. Each candidate crop is resized to 224 by 224 pixels and normalized using the pretrained model's expected channel statistics before inference.", "Bodyx"),
              para("In the recorded classifier pilot, training used a balanced cap of 400 examples per class. The saved checkpoint's validation accuracy was 83.38 percent on the stratified validation split. This provides a useful but imperfect reward model: the agent can only improve as far as the fixed classifier's crop predictions allow.", "Bodyx"),
              para("A full-image baseline is measured by passing the entire source image through the same classifier preprocessing. Region-based measurements pass the selected crop through that same classifier. Keeping one classifier fixed isolates the effect of crop choice from changes in classifier weights.", "Bodyx"),
              para("The classifier was not jointly trained with the agent. Its weights are frozen so an observed difference in the agent runs is attributable to the Q-learning policy rather than simultaneous classifier adaptation. This also means the study does not test end-to-end co-training.", "Bodyx"),
              para("Observed classifier result", "H2x"),
              table(["Measure", "Pilot value", "Interpretation"], [
                  ["Validation accuracy", "83.38%", "Measured on the held-out validation split."],
                  ["Training cap", "400 images per class", "Balanced CPU pilot subset."],
                  ["Classifier calls", "One per candidate crop", "Calls contribute to interaction cost."],
              ], [4.5 * cm, 3.5 * cm, 9.0 * cm]),
              para("A more complete benchmark should use the entire training set, validate the classifier independently, and report full-test baseline metrics before attributing any change to the agent.", "Bodyx"),
              para("The training transform applies a random resized crop and horizontal flip before converting pixels to tensors and applying ImageNet normalization. Validation and inference resize deterministically to 224 by 224 and use the same normalization. The classifier output head has six logits, one for each fixed class index.", "Bodyx"),
              table(["Stage", "Classifier input/output"], [
                  ["Input", "RGB crop; resize to 224 x 224."],
                  ["Normalization", "ImageNet channel means and standard deviations."],
                  ["Backbone", "ResNet-18 initialized from ImageNet weights."],
                  ["Output", "Six logits, converted to class probabilities."],
                  ["RL phase", "Classifier frozen; policy learner updates Q-network only."],
              ], [4.2 * cm, 12.8 * cm]), PageBreak()]

    # 7. Environment
    story += [para("6. Region-selection environment", "H1x"),
              para("Each episode presents one RGB scene image. The initial observation is a centered square crop covering the largest square that fits inside the image. After each action, the environment extracts the new rectangle and resizes it to the agent's 224 by 224 observation. The classifier sees the same crop in HWC RGB form and returns six class probabilities.", "Bodyx"),
              table(["Action index", "Action", "Effect"], [
                  ["0", "Move up", "Shift the crop upward by a fraction of its height."],
                  ["1", "Move down", "Shift the crop downward."],
                  ["2", "Move left", "Shift the crop to the left."],
                  ["3", "Move right", "Shift the crop to the right."],
                  ["4", "Shrink", "Reduce width and height around the current center."],
                  ["5", "Stop", "Return the best-confidence crop observed so far."],
              ], [2.4 * cm, 3.3 * cm, 11.3 * cm]),
              Spacer(1, 0.2 * cm),
              para("The environment clamps crop coordinates to image boundaries. A movement limit ends an episode if the agent does not stop. The best crop is tracked throughout exploration and returned when an episode ends, so a later low-confidence crop does not replace a stronger candidate.", "Bodyx"),
              para("The state contains only the current crop image. It does not include crop coordinates, scale, class probabilities, or labels. Consequently, the task is partially observable: the same visual crop at different image locations can produce indistinguishable states. A coordinate-augmented observation is a reasonable future ablation, but it was not part of this comparison.", "Bodyx"),
              para("For a box b_t = (x0, y0, x1, y1), the crop width and height are w_t = x1 - x0 and h_t = y1 - y0. A move changes the origin by approximately 0.2 w_t or 0.2 h_t, while shrink multiplies both dimensions by 0.8 around the box center. The adjusted rectangle is clipped so it remains inside the source image.", "Bodyx"),
              table(["Environment field", "Pilot value"], [
                  ["Observation shape", "3 x 224 x 224, uint8 RGB"],
                  ["Action space", "6 discrete actions"],
                  ["Move fraction", "0.20 of current crop dimension"],
                  ["Shrink factor", "0.80 per shrink action"],
                  ["Episode movement limit", "4 in the pilot"],
              ], [6.0 * cm, 11.0 * cm]),
              para("Interaction cycle", "H2x"),
              table(["Observe", "Choose", "Apply and score", "Finish"], [[
                  "Resize current crop to the Q-network input.",
                  "Use epsilon-greedy selection during training; greedy argmax during evaluation.",
                  "Move or shrink the rectangle, clamp it, and query classifier probabilities.",
                  "Stop or reach the move limit; return the best-confidence crop encountered.",
              ]], [4.1 * cm, 4.1 * cm, 4.5 * cm, 4.3 * cm]), PageBreak()]

    # 8. Reward and leakage
    story += [para("7. Reward design and label isolation", "H1x"),
              para("During training, a movement receives the change in the classifier's probability for the ground-truth class, minus a small movement cost. Stopping receives a positive terminal reward if the best crop predicts the correct label and a negative reward otherwise. This shaping provides a learning signal before the end of the episode while retaining a task-level correctness reward.", "Bodyx"),
              para("Ground-truth labels are private to the training environment. They are used to calculate the reward but are not returned in the observation or environment info. This distinction matters because a crop-search policy must learn from images and actions, not read the answer label.", "Bodyx"),
              para("For validation and test evaluation, the environment is constructed with training rewards disabled and reset without a label. The policy acts greedily on the crop observation. Evaluation code reads the true label only after the crop is selected, to calculate accuracy, precision, recall, F1, and the confusion matrix. The label therefore cannot influence the test action or crop choice.", "Bodyx"),
              para("A confidence-delta reward can favor a crop that raises the correct-class probability even if its predicted class remains incorrect. Conversely, a high-confidence wrong prediction can affect the confidence-based best-crop rule. Future experiments should compare this shaping with terminal-only reward and evaluate alternative label-free crop scoring strategies.", "Bodyx"),
              table(["Phase", "Label available to agent?", "Label use"], [
                  ["Training", "No", "Environment uses label internally to compute reward."],
                  ["Validation", "No", "Metric code compares final prediction after selection."],
                  ["Test", "No", "Metric code compares final prediction after selection."],
              ], [3.0 * cm, 4.2 * cm, 9.8 * cm]),
              para("The shaped part of the movement reward is r_t = p_t(y) - p_(t-1)(y) - 0.01, where p_t(y) is the classifier probability assigned to the true class for the current crop. The stop action adds +1 when the best-confidence crop predicts the true class and -1 otherwise. Reaching the movement cap ends the episode without applying the stop bonus.", "Bodyx"),
              table(["Signal", "Purpose", "Risk to monitor"], [
                  ["Confidence change", "Provides step-level feedback about the true-class score.", "May reward small probability changes that do not alter the predicted class."],
                  ["Movement cost", "Discourages unnecessary exploration.", "If too large, it can favor immediate stopping."],
                  ["Stop correctness bonus", "Connects the final decision to classification success.", "Sparse and noisy in short episodes."],
              ], [4.1 * cm, 6.1 * cm, 6.8 * cm]),
              para("The pilot's immediate-stop behavior for CNN-DQN is consistent with a learned or over-selected stop action, but it does not identify the cause. Reward scale, exploration duration, and policy undertraining should be tested separately before changing the reward design.", "Bodyx"), PageBreak()]

    # 9. Architecture and graph
    story += [para("8. Compared Q-network architectures", "H1x"),
              para("All variants share the same four-layer convolutional encoder and a 256-feature projection. The standard DQN head estimates one action value per action. The dueling design estimates a scalar state value and a separate advantage for each action, then combines them as Q(s,a) = V(s) + A(s,a) - mean_a A(s,a). Subtracting the mean advantage identifies the otherwise non-unique decomposition.", "Bodyx"),
              table(["Variant", "Network head", "Target calculation"], [
                  ["CNN-DQN", "Shared encoder plus action-value MLP", "Target network supplies max next-state value."],
                  ["Dueling DQN", "Shared encoder plus value and advantage streams", "Standard DQN target."],
                  ["Double Dueling", "Same dueling streams", "Online model selects next action; target model evaluates it."],
              ], [3.3 * cm, 7.4 * cm, 6.3 * cm]),
              Spacer(1, 0.15 * cm),
              para("The parameter counts differ by 639 out of roughly 834 thousand, or about 0.08 percent. The two neural architectures therefore have a closely matched capacity. Double Dueling has the same parameters as Dueling DQN because Double DQN changes target calculation rather than model shape.", "Bodyx")]
    story += figure("network_parameters.png", "Figure 1. Trainable parameters counted from the instantiated PyTorch models.", 6.0 * cm)
    story += [para("In this task, the value stream can represent whether the current crop state is generally promising, while the advantage stream distinguishes which movement or stop action is better there. The proposed benefit is most relevant when many actions have similar effects. The pilot is too short to establish that this decomposition improves learning.", "Bodyx"),
              para("The shared encoder maps pixels to a compact feature vector before the Q head estimates six action values. Pooling to a fixed spatial grid means the model can accept resized crops consistently while retaining coarse visual layout. Pixel inputs arrive as uint8 and are scaled to the [0, 1] range inside the encoder.", "Bodyx"),
              table(["Encoder stage", "Operation", "Feature map"], [
                  ["1", "5 x 5 convolution, stride 2, 32 channels", "32 x 112 x 112"],
                  ["2", "3 x 3 convolution, stride 2, 64 channels", "64 x 56 x 56"],
                  ["3", "3 x 3 convolution, stride 2, 128 channels", "128 x 28 x 28"],
                  ["4", "3 x 3 convolution, stride 2, 128 channels", "128 x 14 x 14"],
                  ["Projection", "Adaptive pool to 4 x 4, then linear layer", "256 features"],
              ], [2.4 * cm, 9.2 * cm, 5.4 * cm]), PageBreak()]

    # 10. Learning loop and code
    story += [para("9. DQN learning loop and executed code", "H1x"),
              para("The implementation uses epsilon-greedy actions, a uniform replay buffer, a separate target network, the Adam optimizer, Huber loss, gradient clipping, and periodic hard target updates. Replay transitions contain state, action, reward, next state, and a terminal flag. Pixel observations are stored as uint8 to reduce replay memory.", "Bodyx"),
              para("The standard and Double-DQN targets differ only in how the next-state action is selected and evaluated:", "Bodyx"),
              codebox("""# Standard DQN\nwith torch.no_grad():\n    next_q = target(next_states).max(dim=1).values\n    target_q = rewards + gamma * (1 - done) * next_q\n\n# Double DQN\nwith torch.no_grad():\n    next_action = online(next_states).argmax(dim=1, keepdim=True)\n    next_q = target(next_states).gather(1, next_action).squeeze(1)\n    target_q = rewards + gamma * (1 - done) * next_q"""),
              Spacer(1, 0.2 * cm),
              para("The code was executed in the project environment and produced a trained classifier checkpoint plus best/latest checkpoints, training logs, validation JSON, and test JSON for each agent. The report builder then re-read those files and generated the graphs. The reproduced run summary below comes from those saved outputs.", "Bodyx"),
              table(["Run", "Training rows", "Learner loss values", "Validation crop accuracy"], [
                  ["CNN-DQN", "80 episodes", "77 updates", "70%"],
                  ["Dueling DQN", "80 episodes", "77 updates", "70%"],
                  ["Double Dueling", "80 episodes", "77 updates", "70%"],
              ], [4.5 * cm, 4.0 * cm, 4.0 * cm, 4.5 * cm]),
              para("Each transition is appended to replay before learning. Once the buffer contains a full batch, the learner samples transitions uniformly, predicts Q(s,a) for the recorded action, forms a one-step target, and minimizes smooth L1 (Huber) loss. Gradients are clipped to a maximum norm of 10. The target model is synchronized with the online model every 100 learner updates.", "Bodyx"),
              table(["Training loop step", "Purpose"], [
                  ["Select action", "Epsilon-greedy exploration; epsilon declines over 400 steps."],
                  ["Record transition", "Store state, action, reward, next state, and episode-end flag."],
                  ["Update Q-network", "Fit sampled Q-values to the bootstrapped target."],
                  ["Sync target", "Copy online weights every 100 optimizer steps."],
                  ["Checkpoint", "Save best validation policy and periodic latest policy."],
              ], [4.2 * cm, 12.8 * cm]),
              para("For each sampled transition, the learner gathers Q(s,a) for the action actually taken. It compares that prediction with the reward plus the discounted next-state value, unless the episode ended. The Huber loss is less sensitive to large temporal-difference errors than squared error, which is useful while early Q estimates are still changing rapidly.", "Bodyx"),
              para("The target network changes only at synchronization intervals, so the value used to construct the target remains temporarily fixed while the online network learns. This separates the moving target from the weights being optimized and reduces feedback instability.", "Bodyx"), PageBreak()]

    # 11. Protocol and commands
    story += [para("10. Pilot protocol and reproducible execution", "H1x"),
              para("The pilot used the same classifier, data subset, action space, episode limit, and optimization settings for all variants. Each agent used one seed, 80 episodes, at most four crop movements, batch size 8, replay capacity 256, target synchronization every 100 learner updates, and epsilon decay over 400 environment steps. The test sample was stratified to include 10 images from each class.", "Bodyx"),
              table(["Setting", "Recorded value"], [
                  ["Seed / episodes", "42 / 80 per agent"],
                  ["Episode movement limit", "4"],
                  ["Batch size / replay capacity", "8 / 256"],
                  ["Target network update", "Every 100 learner steps"],
                  ["Epsilon decay", "400 environment steps"],
                  ["Evaluation subset", "60 images, balanced across six classes"],
                  ["Device", "CPU"],
              ], [7.0 * cm, 10.0 * cm]),
              para("Equivalent reproduction command for the CNN-DQN setting (change the architecture and Double flag for the other variants):", "Bodyx"),
              codebox("""python -m src.train_dqn `
  --data-dir D:\\DQNProjectData `
  --classifier D:\\DQNProjectData\\pilot\\models\\classifier.pt `
  --architecture dqn --episodes 80 --max-steps 4 --batch-size 8 `
  --replay-capacity 256 --target-update 100 `
  --epsilon-decay-steps 400 --seed 42 `
  --output-dir D:\\DQNProjectData\\pilot\\runs\\dqn"""),
              Spacer(1, 0.2 * cm),
              para("The 60-image test subset is a pilot check and must not be used repeatedly for tuning. A final report should select hyperparameters on validation data, then evaluate the full labeled test split once for each preselected model.", "Bodyx"),
              table(["Variant command change", "How the run differs"], [
                  ["Dueling DQN", "Set --architecture dueling; omit --double."],
                  ["Double Dueling", "Set --architecture dueling and add --double."],
                  ["CNN-DQN", "Use --architecture dqn; omit --double."],
              ], [5.0 * cm, 12.0 * cm]),
              para("After each training run, evaluate the saved best checkpoint with the same held-out subset and unique output path. The equivalent evaluation invocation is:", "Bodyx"),
              codebox("""python -m src.evaluate --data-dir D:\\DQNProjectData `
  --classifier D:\\DQNProjectData\\pilot\\models\\classifier.pt `
  --agent D:\\DQNProjectData\\pilot\\runs\\dqn\\best.pt `
  --limit 60 --output D:\\DQNProjectData\\pilot\\runs\\dqn\\test_metrics.json"""),
              para("The project artifacts record 80 training rows and 77 learner updates per agent. A separate 60-case test file exists for each variant, and the full-image baseline is recorded alongside it. The evaluation timer covers inference over the 60 samples on CPU, not training time.", "Bodyx"), PageBreak()]

    # 12. Training curve
    mean_rewards = {n: sum(v["training_reward"]) / len(v["training_reward"]) for n, v in variants.items()}
    reward_summary = {
        n: (statistics.stdev(v["training_reward"]), min(v["training_reward"]), max(v["training_reward"]))
        for n, v in variants.items()
    }
    story += [para("11. Training behavior and reward curve", "H1x"),
              para("The figure plots a ten-episode moving mean of the recorded shaped return. Rewards combine the change in true-class confidence, a movement cost, and the terminal correctness reward. The short training traces fluctuate because an episode can terminate early, the epsilon policy explores, and confidence differences vary by image.", "Bodyx")]
    story += figure("training_reward.png", "Figure 2. Ten-episode moving mean of training reward across the 80-episode pilot.", 8.0 * cm)
    story += [table(["Variant", "Mean recorded episode reward", "Interpretation"], [
                  ["CNN-DQN", f"{mean_rewards['dqn']:.3f}", "Highest raw mean in this run; not a stable ranking."],
                  ["Dueling DQN", f"{mean_rewards['dueling']:.3f}", "Reward varied across episodes."],
                  ["Double Dueling", f"{mean_rewards['double-dueling']:.3f}", "Reward varied across episodes."],
              ], [3.8 * cm, 4.3 * cm, 8.9 * cm]),
              Spacer(1, 0.15 * cm),
              para("The mean return is descriptive and is not interchangeable with classification accuracy. CNN-DQN's mean was 0.492, Dueling DQN's was 0.418, and Double Dueling's was 0.431. The difference is based on one short run, so it may reflect exploration and image order rather than an architecture effect. The curves do not demonstrate convergence.", "Bodyx"),
              para("All three agents had a recorded validation selected-crop accuracy of 70 percent at the final evaluation. The validation subset was used for checkpoint selection; the test results were kept as a separate final pilot pass.", "Bodyx"),
              table(["Variant", "Reward SD", "Minimum", "Maximum"], [
                  ["CNN-DQN", f"{reward_summary['dqn'][0]:.3f}", f"{reward_summary['dqn'][1]:.3f}", f"{reward_summary['dqn'][2]:.3f}"],
                  ["Dueling DQN", f"{reward_summary['dueling'][0]:.3f}", f"{reward_summary['dueling'][1]:.3f}", f"{reward_summary['dueling'][2]:.3f}"],
                  ["Double Dueling", f"{reward_summary['double-dueling'][0]:.3f}", f"{reward_summary['double-dueling'][1]:.3f}", f"{reward_summary['double-dueling'][2]:.3f}"],
              ], [5.0 * cm, 4.0 * cm, 4.0 * cm, 4.0 * cm]),
              para("The wide reward ranges reflect the terminal correctness bonus and image-to-image variation. A 10-episode smoother reduces visual noise but does not remove dependence between adjacent episodes or provide an uncertainty interval. Replicated seeds are required to estimate run-to-run variation.", "Bodyx"), PageBreak()]

    # 13. Test metrics
    baseline = variants["dqn"]["full_image"]
    result_rows = [["Full-image classifier", f"{baseline['accuracy']:.1%}", f"{baseline['macro_precision']:.3f}",
                    f"{baseline['macro_recall']:.3f}", f"{baseline['macro_f1']:.3f}"]]
    for name in ("dqn", "dueling", "double-dueling"):
        v = variants[name]["selected_crop"]
        result_rows.append([variants[name]["display_name"], f"{v['accuracy']:.1%}", f"{v['macro_precision']:.3f}",
                            f"{v['macro_recall']:.3f}", f"{v['macro_f1']:.3f}"])
    story += [para("12. Test-subset classification performance", "H1x"),
              para("The full-image baseline and all three region-selection conditions scored 80.0 percent accuracy on the same 60 images. Each condition produced 48 correct predictions. Macro precision was 0.832, macro recall was 0.800, and macro F1 was 0.783. The selected crops did not improve any aggregate metric in this pilot.", "Bodyx"),
              table(["Condition", "Accuracy", "Macro precision", "Macro recall", "Macro F1"], result_rows,
                    [5.1 * cm, 2.4 * cm, 3.0 * cm, 3.0 * cm, 2.8 * cm]),
              Spacer(1, 0.1 * cm)]
    story += figure("test_performance.png", "Figure 3. Accuracy and macro F1 for the full-image baseline and each selected-crop policy; n = 60.", 7.7 * cm)
    cmatrix = variants["dqn"]["selected_crop"]["confusion_matrix"]
    labels = ["bldgs", "forest", "glacier", "mtn", "sea", "street"]
    matrix_rows = [[labels[i]] + [str(value) for value in cmatrix[i]] for i in range(6)]
    story += [para("Confusion matrix: actual class by predicted class", "H2x"),
              table(["Actual / predicted"] + labels, matrix_rows,
                    [3.8 * cm] + [2.2 * cm] * 6),
              para("The matrix shows perfect sample recall for buildings, forest, and sea. The main errors were glaciers predicted as mountains or sea, and streets predicted as buildings. These are sample counts, not stable class-level estimates.", "Bodyx"),
              para("The crop policy chooses among evaluated crops using classifier confidence, not the true label. The baseline uses the whole image, whereas the initial agent view is the largest centered square crop. Equal aggregate scores therefore do not imply that the policy selected the same pixels as the baseline. They show only that predictions and aggregate metrics matched on this sample.", "Bodyx"),
              para("Because the three test subsets are paired and small, the identical scores are evidence of no observed pilot gain, not evidence that the architectures are equivalent in general.", "Bodyx"), PageBreak()]

    # 14. Efficiency and class performance
    story += [para("13. Interaction cost and class-level results", "H1x"),
              para("CNN-DQN stopped on the initial crop for all 60 test images, averaging zero moves and one agent classifier call per image. Dueling DQN averaged 1.40 moves and 2.40 agent calls. Double Dueling averaged 0.33 moves and 1.33 calls. The full-image baseline was measured separately, adding one baseline call per image to the total comparison pipeline.", "Bodyx")]
    story += figure("interaction_cost.png", "Figure 4. Crop moves, agent classifier calls per image, and wall time for the 60-image evaluation.", 6.3 * cm)
    story += [para("Evaluation took 4.81 seconds for CNN-DQN, 8.28 seconds for Dueling DQN, and 6.30 seconds for Double Dueling on the recorded CPU setup. These times are local to this machine and batch; they should not be generalized to other hardware.", "Bodyx"),
              para("Per-class selected-crop F1 was highest for forest (0.952) and lowest for street (0.571). Glacier scored 0.706. Each class contributes only ten images, so one prediction changes recall by ten points. These values identify pilot error patterns but do not support detailed claims about class difficulty.", "Bodyx")]
    story += figure("class_f1.png", "Figure 5. Selected-crop F1 by class for the dueling pilot; 10 test images per class.", 5.0 * cm)
    story += [para("All agents had identical confusion matrices on the sampled test set. The architecture comparison therefore produced different interaction patterns without changing the predictions on this particular sample.", "Bodyx"), PageBreak()]

    # 15. Conclusions and references
    story += [para("14. Conclusions, limitations, and next steps", "H1x"),
              para("The pilot executed the implemented data pipeline, frozen classifier, Gymnasium crop environment, replay-based learner, three DQN variants, and held-out evaluation. All selected-crop agents matched the full-image baseline at 80 percent accuracy and 0.783 macro F1 on the balanced 60-image subset. CNN-DQN used the fewest crop calls because it stopped immediately; the other variants explored more without improving the measured predictions.", "Bodyx"),
              para("These results do not establish that DQN region selection helps classification. The agent training budget was only 80 episodes, the evaluation covered 60 of 3,000 test images, and only one seed was run. The report presents a valid execution pilot, not a statistically conclusive benchmark.", "Bodyx"),
              para("The pilot has four important limits. First, the short training budget may explain the immediate-stop policy and low validation crop accuracy. Second, the balanced 60-image subset is too small to resolve modest differences. Third, only one seed was executed, so the plotted traces do not represent run-to-run uncertainty. Fourth, the frozen classifier makes the reward stationary but limits the system to crops the classifier can already score well.", "Bodyx"),
              para("Recommended next steps", "H2x"),
              table(["Step", "Action"], [
                  ["1. Expand training", "Train each variant for the planned 5,000 episodes on the full training split."],
                  ["2. Repeat seeds", "Run at least three seeds and report means and standard deviations."],
                  ["3. Use validation", "Tune reward, epsilon, and stopping only on validation data."],
                  ["4. Test once", "Evaluate selected checkpoints on all 3,000 labeled test images."],
                  ["5. Inspect crops", "Save crop overlays, stop rates, crop area, and confidence trajectories."],
              ], [4.0 * cm, 13.0 * cm]),
              para("A future comparison should report per-seed test metrics only after all architecture and reward choices are fixed. It should also save sample crop overlays so visual behavior can be checked alongside numeric scores. The current report does not imply that a later 5,000-episode benchmark will improve accuracy; that remains an empirical question.", "Bodyx"),
              para("References", "H2x"),
              para('[1] Mnih et al. (2015). <link href="https://doi.org/10.1038/nature14236" color="#0563C1">Human-level control through deep reinforcement learning</link>. Nature 518, 529-533.', "Smallx"),
              para('[2] van Hasselt, Guez, and Silver (2016). <link href="https://arxiv.org/abs/1509.06461" color="#0563C1">Deep Reinforcement Learning with Double Q-learning</link>. AAAI.', "Smallx"),
              para('[3] Wang et al. (2016). <link href="https://proceedings.mlr.press/v48/wangf16.html" color="#0563C1">Dueling Network Architectures for Deep Reinforcement Learning</link>. ICML.', "Smallx"),
              para('[4] Intel Image Classification dataset, <link href="https://www.kaggle.com/datasets/puneet6060/intel-image-classification" color="#0563C1">Kaggle source</link>.', "Smallx"),
              para("The supplied ECE 2026 project brief defines the intended region-selection task and evaluation goals.", "Smallx")]
    return story


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=1.8 * cm, leftMargin=1.8 * cm,
                            topMargin=1.55 * cm, bottomMargin=1.35 * cm,
                            title="Deep Q-Network Architectures: Implementation and Pilot Performance",
                            author="DQN Project", subject="15-page implementation and measured-pilot report")
    doc.build(build_story(), onFirstPage=header_footer, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()

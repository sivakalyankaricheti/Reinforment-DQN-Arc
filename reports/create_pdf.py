"""Create the final PDF report from measured pilot results and charts."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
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


def styles():
    s = getSampleStyleSheet()
    s.add(ParagraphStyle(name="ReportTitle", parent=s["Title"], fontName="Times-Bold", fontSize=23,
                         leading=27, textColor=colors.black, alignment=TA_CENTER, spaceAfter=8))
    s.add(ParagraphStyle(name="ReportSub", parent=s["Normal"], fontName="Times-Roman", fontSize=13,
                         leading=16, textColor=GRAY, alignment=TA_CENTER, spaceAfter=7))
    s.add(ParagraphStyle(name="ReportH1", parent=s["Heading1"], fontName="Times-Bold", fontSize=15,
                         leading=18, textColor=colors.black, spaceBefore=8, spaceAfter=5, keepWithNext=True))
    s.add(ParagraphStyle(name="ReportH2", parent=s["Heading2"], fontName="Times-Bold", fontSize=11.5,
                         leading=14, textColor=NAVY, spaceBefore=5, spaceAfter=3, keepWithNext=True))
    s.add(ParagraphStyle(name="ReportBody", parent=s["BodyText"], fontName="Times-Roman", fontSize=9.5,
                         leading=13, spaceAfter=6, alignment=TA_LEFT))
    s.add(ParagraphStyle(name="ReportSmall", parent=s["BodyText"], fontName="Times-Roman", fontSize=8,
                         leading=10, spaceAfter=3))
    s.add(ParagraphStyle(name="ReportCaption", parent=s["BodyText"], fontName="Times-Italic", fontSize=8,
                         leading=10, alignment=TA_CENTER, textColor=GRAY, spaceBefore=2, spaceAfter=7))
    s.add(ParagraphStyle(name="ReportMeta", parent=s["Normal"], fontName="Times-Roman", fontSize=9,
                         textColor=GRAY, alignment=TA_CENTER, spaceAfter=10))
    s.add(ParagraphStyle(name="TableHead", parent=s["Normal"], fontName="Times-Bold", fontSize=7.6,
                         leading=9, textColor=colors.white))
    s.add(ParagraphStyle(name="TableCell", parent=s["Normal"], fontName="Times-Roman", fontSize=7.6,
                         leading=9, textColor=colors.black))
    return s


def para(text, style):
    return Paragraph(text, style)


def make_table(headers, rows, widths, style_set, font_size=None):
    head = [para(str(v), style_set["TableHead"]) for v in headers]
    body = [[para(str(v), style_set["TableCell"]) for v in row] for row in rows]
    table = Table([head] + body, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D2DA")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        *[("BACKGROUND", (0, row), (-1, row), PALE) for row in range(2, len(rows) + 1, 2)],
    ]))
    return table


def figure(filename, caption, width=17 * cm):
    path = FIGURES / filename
    img = Image(str(path))
    scale = min(width / img.imageWidth, 10.0 * cm / img.imageHeight)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    img.hAlign = "CENTER"
    return KeepTogether([img, para(caption, S["ReportCaption"])])


def header_footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#D6DEE5"))
    canvas.setLineWidth(0.5)
    canvas.line(1.9 * cm, height - 1.15 * cm, width - 1.9 * cm, height - 1.15 * cm)
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(1.9 * cm, height - 0.9 * cm, "DQN ARCHITECTURES | ECE 2026")
    canvas.drawRightString(width - 1.9 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    global S
    S = styles()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=1.9 * cm, leftMargin=1.9 * cm,
                            topMargin=1.55 * cm, bottomMargin=1.5 * cm,
                            title="Deep Q-Network Architectures for Image-Region Selection",
                            author="DQN Project")
    story = []
    variants = RESULTS["variants"]

    story.append(Spacer(1, 0.45 * cm))
    story.append(para("Deep Q-Network Architectures<br/>for Image-Region Selection", S["ReportTitle"]))
    story.append(para("Implementation, agent comparison, and measured pilot performance", S["ReportSub"]))
    story.append(para("ECE 2026 | 5 December 2026", S["ReportMeta"]))
    story.append(para("Executive summary", S["ReportH1"]))
    story.append(para(
        "On a balanced 60-image pilot test sample, all three region-selection agents matched the "
        "full-image classifier at <b>80.0% accuracy and 0.783 macro F1</b>. None improved classification "
        "accuracy. Dueling DQN used the most crop moves and classifier calls; Double Dueling reduced "
        "that interaction cost but still did not beat the baseline. These are pilot results from one seed "
        "and 80 training episodes, not a final benchmark.", S["ReportBody"]))
    for label, content in [
        ("Classifier pilot:", "A pretrained ResNet-18 fine-tuned with a balanced cap of 400 training images per class produced a saved validation checkpoint at 83.4% accuracy."),
        ("Agent comparison:", "CNN-DQN, Dueling DQN, and Double Dueling each reached 48 correct predictions out of 60 on the same balanced test subset."),
        ("Efficiency:", "Mean crop moves were 0.00, 1.40, and 0.33 per image. All selected-crop macro F1 scores were identical at 0.783."),
        ("Conclusion:", "This pilot shows the workflow runs end to end, but it does not support a claim that DQN region selection improves accuracy. Larger, multi-seed runs are still needed."),
    ]:
        story.append(para(f"<b>{label}</b> {content}", S["ReportBody"]))
    story.append(para("Project implementation", S["ReportH1"]))
    story.append(para(
        "The implementation follows the ECE 2026 brief: a discrete-action agent searches an image using a rectangular "
        "crop, and a fixed classifier scores candidate crops. The six scene categories are buildings, forest, glacier, "
        "mountain, sea, and street. The labeled Kaggle test split contains 3,000 images; the reported pilot evaluates "
        "a seeded, stratified subset of 60 images, with 10 images per class.", S["ReportBody"]))
    story.append(para("Classifier and environment", S["ReportH2"]))
    story.append(para(
        "The classifier is a ResNet-18 initialized from ImageNet weights and fine-tuned for the six classes, then frozen "
        "during agent training. An episode starts from the largest centered square crop. The agent can move the crop up, "
        "down, left, or right, shrink it, or stop. Crops are resized to 224 x 224. The episode ends on stop or after the "
        "configured movement limit, and the crop with the highest class confidence encountered is returned.", S["ReportBody"]))
    story.append(para(
        "For training, reward is the change in ground-truth-class confidence, minus a small movement cost, plus a "
        "terminal correctness reward. Labels remain private to training reward calculation. Validation and test episodes "
        "run without labels in the environment, so labels cannot influence actions, stopping, or crop selection.", S["ReportBody"]))
    story.append(para("DQN variants", S["ReportH2"]))
    story.append(make_table(["Agent", "Q-network", "Target calculation"], [
        ["CNN-DQN", "Shared CNN encoder and single Q head", "Target network selects the maximum next-state value"],
        ["Dueling DQN", "Shared encoder, value stream, and advantage stream", "Standard DQN target"],
        ["Double Dueling", "Same dueling architecture", "Online network selects; target network evaluates"],
    ], [3.0 * cm, 6.4 * cm, 7.0 * cm], S))
    story.append(PageBreak())
    story.append(para("Network size and parameter budget", S["ReportH1"]))
    story.append(para(
        "All variants share the same four-layer CNN encoder. Dueling values are combined as Q(s,a) = V(s) + A(s,a) - "
        "mean over actions of A(s,a). The standard and dueling networks contain 834,246 and 833,607 trainable parameters, "
        "a difference of 639 (0.08%). Double DQN changes the learning target, not the network architecture.", S["ReportBody"]))
    story.append(figure("network_parameters.png", "Figure 1. Trainable Q-network parameters, counted from the instantiated PyTorch models."))
    story.append(make_table(["Encoder stage", "Operation", "Output size"], [
        ["1", "Conv 5 x 5, stride 2, 32 channels + ReLU", "32 x 112 x 112"],
        ["2", "Conv 3 x 3, stride 2, 64 channels + ReLU", "64 x 56 x 56"],
        ["3", "Conv 3 x 3, stride 2, 128 channels + ReLU", "128 x 28 x 28"],
        ["4", "Conv 3 x 3, stride 2, 128 channels + ReLU", "128 x 14 x 14"],
        ["Projection", "Adaptive average pool 4 x 4; linear projection", "256 features"],
    ], [2.4 * cm, 9.0 * cm, 5.0 * cm], S))

    story.append(PageBreak())
    story.append(para("Pilot protocol", S["ReportH1"]))
    story.append(make_table(["Setting", "Pilot value"], [
        ["Dataset", "Intel Image Classification; 14,034 labeled training and 3,000 labeled test images"],
        ["Classifier", "ImageNet-initialized ResNet-18; 400 training images per class; selected validation checkpoint"],
        ["Evaluation subset", "60 test images, stratified as 10 per class; identical subset for each agent"],
        ["Agent training", "80 episodes per variant; seed 42; maximum 4 crop moves per episode"],
        ["Optimization", "Batch 8; replay capacity 256; target update every 100 learner steps; epsilon decay over 400 steps"],
        ["Hardware", "CPU training and inference; CUDA unavailable in this run"],
        ["Software", f"Python {RESULTS['software']['python']}; PyTorch {RESULTS['software']['pytorch']}; TorchVision {RESULTS['software']['torchvision']}; Gymnasium {RESULTS['software']['gymnasium']}"],
        ["Test usage", "One pilot pass per variant; not the final full-test evaluation"],
    ], [4.1 * cm, 12.3 * cm], S))
    story.append(Spacer(1, 0.15 * cm))
    story.append(para(
        "Metrics include accuracy, macro precision, macro recall, macro F1, mean crop moves, agent classifier calls "
        "per image, and wall-clock time for the 60-image evaluation. Agent-call counts exclude the separate full-image "
        "baseline prediction. This one-seed pilot has no confidence interval; small differences are not statistically reliable.", S["ReportBody"]))
    story.append(para("Measured results", S["ReportH1"]))
    baseline = variants["dqn"]["full_image"]
    table_rows = [["Full-image baseline", f"{baseline['accuracy']:.1%}", f"{baseline['macro_precision']:.3f}",
                   f"{baseline['macro_recall']:.3f}", f"{baseline['macro_f1']:.3f}", "-", "1 baseline call", "-"]]
    for name in ("dqn", "dueling", "double-dueling"):
        run = variants[name]
        metric = run["selected_crop"]
        table_rows.append([run["display_name"], f"{metric['accuracy']:.1%}", f"{metric['macro_precision']:.3f}",
                           f"{metric['macro_recall']:.3f}", f"{metric['macro_f1']:.3f}", f"{run['mean_steps']:.2f}",
                           f"{run['mean_classifier_calls']:.2f}", f"{run['evaluation_seconds']:.2f} s"])
    story.append(make_table(["Evaluation", "Acc.", "Macro P", "Macro R", "Macro F1", "Moves", "Agent calls", "Time (s)"],
                            table_rows, [3.3 * cm, 1.3 * cm, 1.45 * cm, 1.45 * cm, 1.45 * cm, 1.55 * cm, 1.85 * cm, 1.7 * cm], S))
    story.append(Spacer(1, 0.15 * cm))
    story.append(para(
        "All three agents matched the baseline at 48/60 correct predictions (80.0%). Macro precision was 0.833, "
        "macro recall 0.800, and macro F1 0.783 for both the baseline and selected crops. The agent policies did not "
        "change aggregate class metrics on this sample.", S["ReportBody"]))
    story.append(figure("test_performance.png", "Figure 2. Full-image baseline versus selected-crop accuracy and macro F1 on the balanced pilot test subset."))

    story.append(PageBreak())
    story.append(para("Interaction cost and learning signal", S["ReportH1"]))
    story.append(para(
        "CNN-DQN stopped immediately on every test image and averaged one crop-classifier call per image. Dueling DQN "
        "averaged 1.40 moves and 2.40 agent calls; Double Dueling averaged 0.33 moves and 1.33 agent calls. Because the "
        "full-image baseline is also evaluated separately, total measured pipeline calls include one additional baseline "
        "call per image. Evaluation took 4.81, 8.28, and 6.30 seconds for the three agents on the same CPU setup.", S["ReportBody"]))
    story.append(figure("interaction_cost.png", "Figure 3. Mean crop moves and agent classifier calls per image; line shows elapsed seconds for all 60 images."))
    story.append(figure("training_reward.png", "Figure 4. Ten-episode moving mean of shaped training reward. Short, single-seed traces are noisy and do not establish convergence."))
    story.append(para("Class-level performance", S["ReportH1"]))
    story.append(para(
        "Selected-crop F1 was strongest for forest (0.952) and weakest for street (0.571) in the ten-image-per-class "
        "sample. Glacier F1 was 0.706. These scores are descriptive because each class contributes only ten test images.", S["ReportBody"]))
    story.append(figure("class_f1.png", "Figure 5. Dueling DQN selected-crop F1 by class; all variants had the same per-class aggregate metrics on this subset."))

    story.append(para("Interpretation and next steps", S["ReportH1"]))
    story.append(para(
        "The pilot demonstrates that the implemented data loader, frozen classifier, Gymnasium crop environment, replay "
        "buffer, DQN/dueling/Double-DQN learning paths, and evaluation scripts run together. It does not show an accuracy "
        "benefit from region search. The short training budget likely leaves the policies undertrained; the vanilla policy's "
        "immediate-stop behavior also shows that the reward and exploration schedule need further study.", S["ReportBody"]))
    for label, content in [
        ("Complete the benchmark:", "Train each variant for the planned 5,000 episodes on the full training split and repeat with at least three seeds."),
        ("Use the full test set once:", "After selecting checkpoints and hyperparameters on validation data, evaluate all 3,000 labeled test images and report mean and standard deviation across seeds."),
        ("Inspect policy behavior:", "Save example images with selected rectangles and report stop frequency, selected crop area, and confidence change during each episode."),
        ("Tune reward and state:", "Compare terminal-only reward with confidence-delta shaping. Consider adding normalized crop coordinates as a separate partially observable-state ablation."),
        ("Report cost fairly:", "Separate baseline classifier calls from agent crop calls and include total inference calls, wall time, and per-class metrics."),
    ]:
        story.append(para(f"<b>{label}</b> {content}", S["ReportBody"]))
    story.append(para("References", S["ReportH1"]))
    story.append(para("Project brief: Deep Reinforcement Learning for Improving Image Classification Accuracy, ECE 2026, supplied with the project.", S["ReportSmall"]))
    story.append(para('Dataset: <link href="https://www.kaggle.com/datasets/puneet6060/intel-image-classification" color="#0563C1">Intel Image Classification</link>.', S["ReportSmall"]))
    story.append(para('Mnih et al. (2015), <link href="https://doi.org/10.1038/nature14236" color="#0563C1">Human-level control through deep reinforcement learning</link>. Nature 518, 529-533.', S["ReportSmall"]))
    story.append(para('van Hasselt, Guez, and Silver (2016), <link href="https://arxiv.org/abs/1509.06461" color="#0563C1">Deep Reinforcement Learning with Double Q-learning</link>. AAAI.', S["ReportSmall"]))
    story.append(para('Wang et al. (2016), <link href="https://proceedings.mlr.press/v48/wangf16.html" color="#0563C1">Dueling Network Architectures for Deep Reinforcement Learning</link>. ICML.', S["ReportSmall"]))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    from create_15page_report import main
    main()

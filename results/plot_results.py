"""Regenerate the README plots from the two published result tables.

Figure design follows the scientific-visualization guidance in Kassis et al.
(2026), https://doi.org/10.48550/arXiv.2609.00065.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RESULTS = Path(__file__).resolve().parent
ROOT = RESULTS.parent
BLUE = "#006b9f"
ORANGE = "#a34b06"


def read_rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def draw_training():
    history = read_rows("training_history.csv")
    epochs = [int(row["epoch"]) for row in history]
    loss = [float(row["train_loss"]) for row in history]
    dice = [float(row["val_mean_dice"]) for row in history]
    best = max(range(len(dice)), key=dice.__getitem__)

    fig, (ax_loss, ax_dice) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    ax_loss.plot(epochs, loss, "o-", color=BLUE, linewidth=2, markersize=4)
    ax_loss.set(title="Training loss · 12 volumes", ylabel="BCE + soft Dice loss", ylim=(0, 1.05))
    ax_dice.plot(epochs, dice, "s-", color=ORANGE, linewidth=2, markersize=4)
    ax_dice.axvline(epochs[best], color="#636363", linestyle="--", linewidth=1)
    ax_dice.annotate(
        f"Epoch {epochs[best]} · {dice[best]:.4f}",
        (epochs[best], dice[best]), xytext=(0, 13), textcoords="offset points", ha="center",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    ax_dice.set(title="Internal validation · 4 volumes", ylabel="Mean 3D Dice", ylim=(0, 1))
    for axis in (ax_loss, ax_dice):
        axis.set(xlabel="Epoch", xticks=epochs)
    fig.savefig(ROOT / "training_curve.png", dpi=170, facecolor="white")
    plt.close(fig)


def draw_comparison():
    cases = read_rows("validation_comparison.csv")
    volumes = [row["volume_id"] for row in cases]
    positions = list(range(len(volumes)))
    before = [x - 0.19 for x in positions]
    after = [x + 0.19 for x in positions]
    fig, (ax_dice, ax_fp) = plt.subplots(1, 2, figsize=(9, 4.0), layout="constrained")
    for axis, values_before, values_after in (
        (ax_dice,
         [float(row["dice_rater1_before"]) for row in cases],
         [float(row["dice_rater1_after"]) for row in cases]),
        (ax_fp,
         [100 * int(row["empty_rater1_fp_before"]) / int(row["empty_rater1_total"]) for row in cases],
         [100 * int(row["empty_rater1_fp_after"]) / int(row["empty_rater1_total"]) for row in cases]),
    ):
        original = axis.bar(before, values_before, 0.34, color=BLUE, label="Original prediction")
        filtered = axis.bar(after, values_after, 0.34, color="#fff2db", edgecolor=ORANGE,
                            hatch="///", linewidth=1.2, label="Largest 3D component")
        axis.set(xlabel="Validation volume", xticks=positions, xticklabels=volumes)
    fig.legend(handles=[original, filtered], loc="outside upper center", ncols=2)
    ax_dice.set(title="Ovary mask overlap", ylabel="3D Dice", ylim=(0, 1))
    ax_fp.set(title="Foreground on annotated-empty slices", ylabel="Empty slices with prediction", ylim=(0, 100))
    ax_fp.yaxis.set_major_formatter(PercentFormatter(100))
    fig.savefig(ROOT / "prediction_results.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dedede",
        "axes.grid.axis": "y", "legend.frameon": False,
    }):
        draw_training()
        draw_comparison()

"""Render selected USOVA3D slices and predictions on their original grid."""

import argparse
import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from data_loader import discover_volumes, load_volume
from review import _load_prediction


RATER1_COLOR = "#5DE2E7"
RATER2_COLOR = "#FFD166"
PREDICTION_COLOR = "#F6A0DB"


def _parse_slice(value):
    match = re.fullmatch(r"(vol[0-9]+):([0-9]+)", value)
    if not match:
        raise argparse.ArgumentTypeError("Use volN:Z with a nonnegative zero-based Z index, e.g. vol2:102.")
    return match[1], int(match[2])


def _load_slices(data_dir, predictions_dir, selection, profile_only):
    requests = defaultdict(list)
    for offset, (volume_id, z) in enumerate(selection):
        requests[volume_id].append((offset, z))

    rater1 = {record.volume_id: record for record in discover_volumes(data_dir, rater=1)}
    missing = requests.keys() - rater1.keys()
    if missing:
        raise ValueError(f"Volumes absent from the annotated training archive: {', '.join(sorted(missing))}.")
    rater2 = {} if profile_only else {record.volume_id: record for record in discover_volumes(data_dir, rater=2)}
    panels, profiles = [None] * len(selection), {}
    for volume_id, slices in requests.items():
        record = rater1[volume_id]
        if profile_only:
            record = replace(record, mask_member=None, rater=None)
        reference = load_volume(record)
        pred = _load_prediction(predictions_dir / f"{volume_id}.npz", reference)
        if np.any((pred != 0) & (pred != 1)):
            raise ValueError(f"{volume_id}: prediction must contain only binary labels 0 and 1.")

        for _, z in slices:
            if z >= pred.shape[0]:
                raise ValueError(f"{volume_id}: Z={z} is outside the zero-based range 0–{pred.shape[0] - 1}.")
        if profile_only:
            profiles[volume_id] = (np.count_nonzero(pred, axis=(1, 2)), [z for _, z in slices])
            continue
        second = load_volume(rater2[volume_id])
        for offset, z in slices:
            panels[offset] = (
                reference.image[z].copy(), reference.mask[z].copy(), second.mask[z].copy(), pred[z].copy(),
            )
    return profiles if profile_only else panels


def _draw_contour(axis, mask, color, linestyle):
    if not mask.any():
        return
    height, width = mask.shape
    # Pad by one background pixel so masks touching the border have a contour.
    axis.contour(
        np.arange(-1, width + 1), np.arange(-1, height + 1), np.pad(mask, 1),
        levels=[0.5], colors=[color], linewidths=1.4, linestyles=linestyle,
    )
    axis.set_xlim(-0.5, width - 0.5)
    axis.set_ylim(height - 0.5, -0.5)


def _render(selection, panels, output, profile_only):
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
    except ImportError as error:
        raise ImportError("Matplotlib is needed to render figures. Install matplotlib>=3.7.") from error

    if profile_only:
        columns = min(2, len(panels))
        rows = (len(panels) + columns - 1) // columns
        width = 4.7 * columns
    else:
        columns, rows = 3, len(selection)
        width = 3.15 * columns
    figure = Figure(figsize=(width, 2.7 * rows + 0.85), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False)

    if profile_only:
        figure.suptitle("Predicted ovary area by slice", fontsize=15, fontweight="bold")
        for axis in axes.flat[len(panels):]:
            axis.set_axis_off()
        for axis, (volume_id, (counts, indices)) in zip(axes.flat, panels.items()):
            axis.set_title(volume_id, loc="left", fontsize=12, fontweight="bold")
            axis.plot(np.arange(counts.size), counts, color="#1A6A73", lw=1.8)
            axis.set_xlabel("Z index (zero-based)")
            axis.set_ylabel("Foreground pixels")
            axis.set_xlim(-0.02 * counts.size, 1.02 * counts.size - 1)
            axis.set_ylim(-0.03 * max(1, counts.max()), 1.12 * max(1, counts.max()))
            axis.grid(axis="y", color="#DDE4EB", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            markers = list(dict.fromkeys(indices))
            axis.scatter(markers, counts[markers], color="#9E3B79", edgecolor="white", s=34, zorder=3)
            axis.set_title(" · ".join(f"Z {z}: {counts[z]:,} px" for z in markers), loc="right", fontsize=9)
    else:
        figure.suptitle("Ovary segmentation by slice", fontsize=15, fontweight="bold")
        for axes_row, (volume_id, z), (image, rater1, rater2, pred) in zip(axes, selection, panels):
            for axis in axes_row:
                axis.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="upper")
                axis.set_axis_off()
            axes_row[0].set_title(f"{volume_id}   ·   Z = {z}\nUltrasound", fontsize=11)
            axes_row[1].set_title("Expert contours", fontsize=11)
            axes_row[2].set_title("Model contour", fontsize=11)
            _draw_contour(axes_row[1], rater1, RATER1_COLOR, "solid")
            _draw_contour(axes_row[1], rater2, RATER2_COLOR, "dashed")
            _draw_contour(axes_row[2], pred, PREDICTION_COLOR, "solid")
        figure.legend(
            handles=[
                Line2D([], [], color="#14838A", lw=2, label="Expert 1"),
                Line2D([], [], color="#9B6600", lw=2, ls="--", label="Expert 2"),
                Line2D([], [], color="#A93D83", lw=2, label="Model"),
            ],
            loc="outside lower center", ncols=3, frameon=False,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, format="png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True, help="Directory containing prediction NPZs")
    parser.add_argument("--slice", type=_parse_slice, action="append", required=True, help="volN:Z, zero based; repeat in display order")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    parser.add_argument("--profile-only", action="store_true", help="Show only per-Z predicted foreground pixel counts")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".png":
        parser.error("--output must end in .png.")

    try:
        panels = _load_slices(args.data_dir, args.predictions_dir, args.slice, args.profile_only)
        _render(args.slice, panels, args.output, args.profile_only)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(args.output)


if __name__ == "__main__":
    main()

"""Review predicted foreground on validation slices left empty by rater 1."""

import argparse
import json
from pathlib import Path

import numpy as np

from data_loader import discover_volumes, load_volume


def review_slices(rater1, rater2, pred):
    """Find slices for research review against two independent ovary masks."""
    masks = tuple(np.asarray(mask) for mask in (rater1, rater2, pred))
    if masks[0].ndim != 3 or not masks[0].size or any(mask.shape != masks[0].shape for mask in masks):
        raise ValueError("The two annotations and prediction must share a nonempty (Z, Y, X) grid.")
    if any(np.any((mask != 0) & (mask != 1)) for mask in masks):
        raise ValueError("Annotations and prediction must use binary labels 0 and 1.")
    rater1, rater2, pred = (mask.astype(bool, copy=False) for mask in masks)

    rater1_empty = ~rater1.any(axis=(1, 2))
    rater2_empty = ~rater2.any(axis=(1, 2))
    candidates = rater1_empty & pred.any(axis=(1, 2))
    both_empty = candidates & rater2_empty
    disagreement = candidates & ~rater2_empty
    rater2_overlap = (pred & rater2).any(axis=(1, 2))
    return {
        "counts": {
            "rater1_empty_slices": np.count_nonzero(rater1_empty),
            "both_raters_empty_slices": np.count_nonzero(rater1_empty & rater2_empty),
            "rater1_empty_slices_with_prediction": np.count_nonzero(candidates),
            "both_raters_empty_slices_with_prediction": np.count_nonzero(both_empty),
            "rater1_empty_slices_with_prediction_and_rater2_annotation": np.count_nonzero(disagreement),
            "rater1_empty_slices_with_prediction_overlapping_rater2": np.count_nonzero(disagreement & rater2_overlap),
        },
        "both_raters_empty_z_indices_zero_based": np.flatnonzero(both_empty).tolist(),
        "rater_disagreement_slices": [
            {"z_index_zero_based": z, "prediction_overlaps_rater2": bool(rater2_overlap[z])}
            for z in np.flatnonzero(disagreement).tolist()
        ],
    }


def _load_prediction(path, reference):
    with np.load(path, allow_pickle=False) as data:
        required = {"mask", "spacing_zyx", "origin_zyx"}
        if not required.issubset(data.files):
            raise ValueError(f"{path.name}: expected mask, spacing_zyx and origin_zyx.")
        mask = data["mask"]
        spacing = data["spacing_zyx"]
        origin = data["origin_zyx"]
    if (mask.shape != reference.image.shape
            or not np.array_equal(spacing, reference.spacing_zyx)
            or not np.array_equal(origin, reference.origin_zyx)):
        raise ValueError(f"{path.name}: prediction does not match the original image shape, spacing and origin.")
    return mask


def _read_validation_ids(split_file):
    with split_file.open(encoding="utf-8") as stream:
        split = json.load(stream)
    if not isinstance(split, dict):
        raise ValueError("The split file must be a JSON object.")
    ids = split.get("val")
    if not isinstance(ids, list) or not ids or any(not isinstance(value, str) for value in ids):
        raise ValueError("The split file must provide a nonempty list of validation IDs under 'val'.")
    if len(set(ids)) != len(ids) or set(ids).intersection(split.get("train", [])):
        raise ValueError("Validation IDs must be unique and disjoint from training IDs.")
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    volume_ids = _read_validation_ids(args.split_file)
    records = {
        rater: {
            record.volume_id: record
            for record in discover_volumes(args.data_dir, split="train", rater=rater)
        }
        for rater in (1, 2)
    }
    for rater, available in records.items():
        missing = sorted(set(volume_ids) - available.keys())
        if missing:
            raise ValueError(f"Volumes absent from the training archive for rater {rater}: {', '.join(missing)}.")

    cases = []
    for volume_id in volume_ids:
        reference = load_volume(records[1][volume_id])
        second = load_volume(records[2][volume_id])
        path = args.predictions_dir / f"{volume_id}.npz"
        pred = _load_prediction(path, reference)
        if reference.mask is None or second.mask is None:
            raise ValueError(f"{volume_id}: both ovary annotations are required.")
        cases.append({
            "volume_id": volume_id,
            "shape_zyx": list(pred.shape),
            **review_slices(reference.mask, second.mask, pred),
        })

    summary = {
        key: sum(case["counts"][key] for case in cases)
        for key in cases[0]["counts"]
    }
    report = {
        "dataset": "USOVA3D 2019",
        "partition": "internal_validation_from_official_training_archive",
        "reference_rater": 1,
        "comparison_rater": 2,
        "z_index_base": 0,
        "definition": (
            "A candidate slice has predicted foreground and no foreground in rater 1's mask. "
            "Candidates are grouped by the presence of foreground in rater 2's mask. "
            "Overlap means at least one foreground voxel shared by the prediction and rater 2's mask."
        ),
        "volume_count": len(cases),
        "summary": summary,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()

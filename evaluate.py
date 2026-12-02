"""Evaluate binary segmentation on complete USOVA3D volumes."""

import argparse
import json
from pathlib import Path

import numpy as np

from predict import add_inference_arguments, configure_runtime, load_checkpoint, predict_volume, save_prediction


def _binary_masks(target, pred):
    target = np.asarray(target)
    pred = np.asarray(pred)
    if target.shape != pred.shape or target.ndim != 3 or not target.size:
        raise ValueError("Target and prediction must be nonempty volumes on the same (Z, Y, X) grid.")
    for mask in (target, pred):
        if mask.dtype != bool and np.any((mask != 0) & (mask != 1)):
            raise ValueError("Target and prediction must contain only binary labels 0 and 1.")
    return target.astype(bool, copy=False), pred.astype(bool, copy=False)


def _dice(target, pred, total_voxels):
    if total_voxels == 0:
        return 1.0
    return 2 * np.count_nonzero(target & pred) / total_voxels


def dice_score(target, pred):
    """Return 3D foreground Dice, with 1.0 for two empty masks."""
    target, pred = _binary_masks(target, pred)
    return _dice(target, pred, np.count_nonzero(target) + np.count_nonzero(pred))


def _checked_spacing(spacing_zyx):
    spacing = np.asarray(spacing_zyx, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Millimetre spacing must contain three positive, finite values in (Z, Y, X) order.")
    return spacing


def _hd95(directed_from, directed_to, sampling=None):
    from scipy import ndimage

    distances_to = ndimage.distance_transform_edt(~directed_to, sampling=sampling)[directed_from]
    distances_from = ndimage.distance_transform_edt(~directed_from, sampling=sampling)[directed_to]
    return float(max(np.percentile(distances_to, 95), np.percentile(distances_from, 95)))


def metrics(target, pred, spacing_zyx=None):
    """Score the full volume. Pass spacing only when its millimetre units are verified."""
    target, pred = _binary_masks(target, pred)
    spacing = None if spacing_zyx is None else _checked_spacing(spacing_zyx)
    target_voxels = np.count_nonzero(target)
    pred_voxels = np.count_nonzero(pred)
    hd95_voxels = hd95_mm = None
    if target_voxels and pred_voxels:
        try:
            from scipy import ndimage
        except ImportError as error:
            raise ImportError("SciPy is required to calculate the HD95 metric.") from error
        target_surface = target & ~ndimage.binary_erosion(target)
        pred_surface = pred & ~ndimage.binary_erosion(pred)
        # Padding with background at the image border is part of binary_erosion.
        hd95_voxels = _hd95(target_surface, pred_surface)
        if spacing is not None:
            hd95_mm = _hd95(target_surface, pred_surface, sampling=spacing)

    empty_target_slices = ~target.any(axis=(1, 2))
    empty_slice_count = np.count_nonzero(empty_target_slices)
    empty_slice_fp = np.count_nonzero(empty_target_slices & pred.any(axis=(1, 2)))
    error_voxels = pred_voxels - target_voxels
    voxel_volume_ml = None if spacing is None else float(np.prod(spacing)) / 1000.0
    return {
        "dice": _dice(target, pred, target_voxels + pred_voxels),
        "hd95_voxels": hd95_voxels,
        "hd95_mm": hd95_mm,
        "target_voxels": target_voxels,
        "predicted_voxels": pred_voxels,
        "volume_error_voxels": error_voxels,
        "absolute_volume_error_voxels": abs(error_voxels),
        "target_volume_ml": None if voxel_volume_ml is None else target_voxels * voxel_volume_ml,
        "predicted_volume_ml": None if voxel_volume_ml is None else pred_voxels * voxel_volume_ml,
        "volume_error_ml": None if voxel_volume_ml is None else error_voxels * voxel_volume_ml,
        "absolute_volume_error_ml": None if voxel_volume_ml is None else abs(error_voxels) * voxel_volume_ml,
        "empty_target_slice_count": empty_slice_count,
        "empty_target_slice_false_positive_count": empty_slice_fp,
        "empty_target_slice_false_positive_rate": None if not empty_slice_count else empty_slice_fp / empty_slice_count,
        "empty_target_volume_false_positive": None if target_voxels else pred_voxels > 0,
    }


def summarize(cases):
    scored = [case["metrics"] for case in cases if case["metrics"] is not None]
    empty_slice_count = sum(row["empty_target_slice_count"] for row in scored)
    empty_slice_fp = sum(row["empty_target_slice_false_positive_count"] for row in scored)
    empty_volume_results = [
        row["empty_target_volume_false_positive"]
        for row in scored
        if row["empty_target_volume_false_positive"] is not None
    ]
    summary = {
        "volume_count": len(cases),
        "scored_volume_count": len(scored),
        "unscored_volume_count": len(cases) - len(scored),
        "empty_target_slice_count": empty_slice_count,
        "empty_target_slice_false_positive_count": empty_slice_fp,
        "empty_target_slice_false_positive_rate": None if not empty_slice_count else empty_slice_fp / empty_slice_count,
        "empty_target_volume_count": len(empty_volume_results),
        "empty_target_volume_false_positive_count": sum(empty_volume_results),
    }
    for key in ("dice", "hd95_voxels", "hd95_mm", "absolute_volume_error_voxels",
                "volume_error_ml", "absolute_volume_error_ml"):
        values = [row[key] for row in scored if row[key] is not None]
        summary[f"{key}_n_defined"] = len(values)
        summary[f"{key}_mean"] = float(np.mean(values)) if values else None
        summary[f"{key}_median"] = float(np.median(values)) if values else None
    return summary


def _read_mm_spacing(path):
    if path is None:
        return {}
    with path.open(encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, dict):
        raise ValueError("The spacing file must map volume IDs to verified (Z, Y, X) spacing in millimetres.")
    return {volume_id: _checked_spacing(spacing).tolist() for volume_id, spacing in values.items()}


def _select_records(data_dir, split_file, split):
    from data_loader import discover_volumes

    with split_file.open(encoding="utf-8") as stream:
        config = json.load(stream)
    ids = config.get(split)
    if not isinstance(ids, list) or not ids or any(not isinstance(value, str) for value in ids):
        raise ValueError(f"The split file must provide a nonempty list of volume IDs under '{split}'.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"The split file repeats volume IDs under '{split}'.")
    if split == "val" and set(ids).intersection(config.get("train", [])):
        raise ValueError("The split file assigns overlapping IDs to train and val.")
    rater = config.get("rater", 1)
    dataset_partition = "train" if split == "val" else "test"
    records = discover_volumes(data_dir, split=dataset_partition, rater=rater)
    available = {record.volume_id: record for record in records}
    missing = sorted(set(ids) - available.keys())
    if missing:
        raise ValueError(f"Volumes not found in the official {dataset_partition} partition: {', '.join(missing)}.")
    return [available[volume_id] for volume_id in ids]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_arguments(parser)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "official_test"), default="val")
    parser.add_argument("--spacing-mm-file", type=Path, help="Optional JSON mapping IDs to verified Z, Y, X spacing in mm")
    args = parser.parse_args(argv)

    from data_loader import load_volume

    records = _select_records(args.data_dir, args.split_file, args.split)
    spacing_mm = _read_mm_spacing(args.spacing_mm_file)
    device = configure_runtime(args.device, args.threads)
    model, image_size, threshold = load_checkpoint(args.checkpoint, device)
    cases = []
    for record in records:
        volume = load_volume(record, cache_dir=args.cache_dir)
        pred = predict_volume(model, volume.image, image_size, threshold, device, args.batch_size,
                              keep_largest=args.keep_largest_component)
        npz_path, vtk_path = save_prediction(
            args.output_dir / "predictions" / record.volume_id, pred, volume.spacing_zyx, volume.origin_zyx
        )
        physical_spacing = spacing_mm.get(record.volume_id)
        case_metrics = None if volume.mask is None else metrics(volume.mask, pred, physical_spacing)
        cases.append({
            "volume_id": record.volume_id,
            "rater": record.rater,
            "spacing_native_zyx": list(volume.spacing_zyx),
            "spacing_mm_zyx": physical_spacing,
            "mask_npz": npz_path.relative_to(args.output_dir).as_posix(),
            "mask_vtk": vtk_path.relative_to(args.output_dir).as_posix(),
            "metrics": case_metrics,
            "status": "prediction_only_missing_reference" if case_metrics is None else "scored",
        })
        print(f"{record.volume_id}: {cases[-1]['status']}")

    report = {
        "split": args.split,
        "checkpoint": str(args.checkpoint.resolve()),
        "split_file": str(args.split_file.resolve()),
        "image_size": image_size,
        "threshold": threshold,
        "postprocessing": "largest_3d_component_6_connected" if args.keep_largest_component else "none",
        "metric_notes": {
            "dice": "Computed on all slices; 1 if both masks are empty.",
            "hd95": "Maximum of directed 95th-percentile surface distances; undefined if either mask is empty.",
            "hd95_voxels": "Measured in voxel index space, with unit spacing on every axis.",
            "physical_metrics": "Available only with explicitly supplied millimetre spacing for a volume.",
            "volume_error": "Predicted foreground volume minus annotated foreground volume.",
        },
        "summary": summarize(cases),
        "cases": cases,
    }
    report_path = args.output_dir / f"{args.split}_evaluation.json"
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(report_path)


if __name__ == "__main__":
    main()

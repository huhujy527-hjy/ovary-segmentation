"""Predict a binary ovary mask for every slice of a USOVA3D volume."""

import argparse
import numbers
from pathlib import Path

import numpy as np


def keep_largest_component(mask):
    """Keep the largest face-connected foreground object in a 3D mask."""
    from scipy import ndimage

    labels, count = ndimage.label(mask)
    if count < 2:
        return mask
    sizes = np.bincount(labels.ravel())
    largest = 1 + int(sizes[1:].argmax())
    return labels == largest


def predict_volume(model, volume, image_size, threshold=0.5, device="cpu", batch_size=16, *,
                   keep_largest=False):
    """Return a boolean (Z, Y, X) mask on the original image grid."""
    import torch
    from torch.nn import functional as F

    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3 or not volume.size:
        raise ValueError("The input image must be a nonempty (Z, Y, X) volume.")
    if not np.isfinite(volume).all() or volume.min() < 0 or volume.max() > 1:
        raise ValueError("Image intensities must be finite and normalized to [0, 1].")
    if not isinstance(image_size, numbers.Integral) or image_size < 1:
        raise ValueError("image_size must be a positive integer.")
    if not isinstance(batch_size, numbers.Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1, exclusive.")

    spatial_shape = volume.shape[1:]
    result = np.empty(volume.shape, dtype=bool)
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(volume), batch_size):
                stop = start + batch_size
                slices = np.ascontiguousarray(volume[start:stop, None])
                if not slices.flags.writeable:
                    slices = slices.copy()
                images = torch.from_numpy(slices).to(device)
                resized = F.interpolate(
                    images, size=(image_size, image_size), mode="bilinear", align_corners=False
                )
                logits = model(resized)
                expected_shape = (len(images), 1, image_size, image_size)
                if logits.shape != expected_shape:
                    raise ValueError(f"Expected model logits with shape {expected_shape}, got {tuple(logits.shape)}.")
                original_logits = F.interpolate(
                    logits, size=spatial_shape, mode="bilinear", align_corners=False
                )
                result[start:stop] = (original_logits[:, 0].sigmoid() >= threshold).cpu().numpy()
    finally:
        model.train(was_training)
    return keep_largest_component(result) if keep_largest else result


def load_checkpoint(path, device):
    """Load the weights and settings produced by train.py."""
    import torch

    from model import UNet2D

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_state", "model_config", "image_size", "threshold"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"{path} is not a checkpoint produced by train.py.")
    model = UNet2D(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint["image_size"], checkpoint["threshold"]


def save_prediction(base_path, mask, spacing_zyx, origin_zyx):
    """Save the mask as NumPy data and axis-aligned legacy VTK."""
    base_path = Path(base_path)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.ndim != 3 or not mask.size:
        raise ValueError("The output mask must be a nonempty (Z, Y, X) volume.")
    if not all(len(values) == 3 for values in (spacing_zyx, origin_zyx)):
        raise ValueError("Spacing and origin must each contain three (Z, Y, X) values.")
    if not all(np.isfinite(spacing_zyx)) or any(value <= 0 for value in spacing_zyx):
        raise ValueError("Spacing must contain positive, finite values.")
    if not all(np.isfinite(origin_zyx)):
        raise ValueError("Origin must contain finite values.")

    npz_path = base_path.with_suffix(".npz")
    vtk_path = base_path.with_suffix(".vtk")
    np.savez_compressed(npz_path, mask=mask, spacing_zyx=spacing_zyx, origin_zyx=origin_zyx)
    dims_xyz = " ".join(str(value) for value in reversed(mask.shape))
    origin_xyz = " ".join(np.format_float_positional(float(value), trim="-") for value in reversed(origin_zyx))
    spacing_xyz = " ".join(np.format_float_positional(float(value), trim="-") for value in reversed(spacing_zyx))
    header = (
        "# vtk DataFile Version 1.0\nOvary segmentation\nBINARY\n"
        "DATASET STRUCTURED_POINTS\n"
        f"DIMENSIONS {dims_xyz}\nSPACING {spacing_xyz}\nORIGIN {origin_xyz}\n"
        f"POINT_DATA {mask.size}\nSCALARS scalars unsigned_char\nLOOKUP_TABLE default\n"
    )
    with vtk_path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(mask.tobytes(order="C"))
    return npz_path, vtk_path


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return result


def add_inference_arguments(parser):
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a PyTorch device name")
    parser.add_argument("--threads", type=positive_int, help="Number of PyTorch CPU threads")
    parser.add_argument("--batch-size", type=positive_int, default=16, help="Slices per inference batch")
    parser.add_argument("--cache-dir", type=Path, help="Optional cache for converted volume data")
    parser.add_argument("--keep-largest-component", action="store_true",
                        help="Keep only the largest 3D foreground component for single-ovary volumes")


def configure_runtime(device, threads):
    import torch

    if threads is not None:
        torch.set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_inference_arguments(parser)
    parser.add_argument("--split", choices=("train", "test"), default="test", help="Official dataset partition")
    parser.add_argument("--volume-id", action="append", help="Volume to predict (repeatable). Default: all volumes")
    args = parser.parse_args(argv)

    from data_loader import discover_volumes, load_volume

    records = discover_volumes(args.data_dir, split=args.split)
    if args.volume_id:
        available = {record.volume_id: record for record in records}
        missing = sorted(set(args.volume_id) - available.keys())
        if missing:
            parser.error(f"Volume IDs not found in {args.split}: {', '.join(missing)}")
        records = [available[volume_id] for volume_id in dict.fromkeys(args.volume_id)]
    if not records:
        parser.error(f"No volumes found in {args.split}.")

    device = configure_runtime(args.device, args.threads)
    model, image_size, threshold = load_checkpoint(args.checkpoint, device)
    for record in records:
        volume = load_volume(record, cache_dir=args.cache_dir)
        mask = predict_volume(model, volume.image, image_size, threshold, device, args.batch_size,
                              keep_largest=args.keep_largest_component)
        npz_path, vtk_path = save_prediction(
            args.output_dir / record.volume_id, mask, volume.spacing_zyx, volume.origin_zyx
        )
        print(f"{record.volume_id}: {npz_path}, {vtk_path}")


if __name__ == "__main__":
    main()

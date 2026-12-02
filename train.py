"""Train a binary ovary model with a fixed, volume-level validation split."""

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from data_loader import discover_volumes, load_volume
from model import UNet2D
from predict import predict_volume


def make_split(records, val_count, seed):
    ordered = sorted(records, key=lambda record: record.volume_id)
    ids = [record.volume_id for record in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("The training archive contains duplicate volume IDs.")
    if not 0 < val_count < len(ordered):
        raise ValueError(f"--val-volumes must be between 1 and {len(ordered) - 1}.")
    val_ids = {record.volume_id for record in random.Random(seed).sample(ordered, val_count)}
    train = [record for record in ordered if record.volume_id not in val_ids]
    val = [record for record in ordered if record.volume_id in val_ids]
    return train, val


def make_train_dataset(records, image_size, cache_dir):
    images, masks = [], []
    size = (image_size, image_size)
    for record in records:
        volume = load_volume(record, cache_dir)
        print(f"Preparing {record.volume_id}: {volume.image.shape}", flush=True)
        if volume.mask is None or not volume.mask.any():
            raise ValueError(f"Missing or empty ovary annotation for {record.volume_id}.")
        images.append(F.interpolate(
            torch.from_numpy(volume.image[:, None]), size=size, mode="bilinear", align_corners=False
        ))
        masks.append(F.interpolate(
            torch.from_numpy(volume.mask[:, None]), size=size, mode="nearest-exact"
        ))
    return TensorDataset(torch.cat(images), torch.cat(masks))


def segmentation_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probabilities = logits.sigmoid()
    intersection = (probabilities * target).sum(dim=(1, 2, 3))
    size = (probabilities + target).sum(dim=(1, 2, 3))
    dice_loss = (1 - (2 * intersection + 1) / (size + 1)).mean()
    return bce + dice_loss


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, dtype=torch.float32, non_blocking=True)
        if random.random() < 0.5:
            images = images.flip((-1,))
            masks = masks.flip((-1,))
        optimizer.zero_grad(set_to_none=True)
        loss = segmentation_loss(model(images), masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.shape[0]
    return total_loss / len(loader.dataset)


def validate(model, volumes, image_size, threshold, device, batch_size):
    scores = []
    for volume in volumes:
        prediction = predict_volume(model, volume.image, image_size, threshold, device, batch_size)
        target = volume.mask.astype(bool, copy=False)
        size = int(target.sum()) + int(prediction.sum())
        score = 2 * np.count_nonzero(target & prediction) / size if size else 1.0
        scores.append(float(score))
    return scores


def save_checkpoint(output_dir, model, model_config, args, epoch, score):
    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": model_config,
        "image_size": args.image_size,
        "threshold": args.threshold,
        "epoch": epoch,
        "val_mean_dice": score,
        "rater": args.rater,
    }
    temporary = output_dir / "best.pt.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output_dir / "best.pt")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(args):
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment. Use --device cpu.")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory already contains files: {output_dir}")

    records = discover_volumes(args.data_dir, split="train", rater=args.rater)
    train, val = make_split(records, args.val_volumes, args.seed)
    official_test = discover_volumes(args.data_dir, split="test")
    output_dir.mkdir(parents=True, exist_ok=True)
    split = {
        "dataset": "USOVA3D",
        "grouping": "volume",
        "seed": args.seed,
        "rater": args.rater,
        "train": [record.volume_id for record in train],
        "val": [record.volume_id for record in val],
        "official_test": [record.volume_id for record in official_test],
    }
    write_json(output_dir / "split.json", split)
    write_json(output_dir / "config.json", {
        **vars(args),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "train_loss": "BCEWithLogits + per-slice soft Dice",
        "validation_metric": "mean of per-volume Dice on original voxel grid",
    })
    print(f"Training volumes: {split['train']}; validation volumes: {split['val']}", flush=True)

    dataset = make_train_dataset(train, args.image_size, args.cache_dir)
    validation = [load_volume(record, args.cache_dir) for record in val]
    for volume in validation:
        if volume.mask is None:
            raise ValueError(f"Missing validation annotation for {volume.record.volume_id}.")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        pin_memory=device.type == "cuda",
    )
    model_config = {"base_channels": args.base_channels, "bilinear": True}
    model = UNet2D(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_score = -1.0
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "val_mean_dice", *split["val"]])
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, loader, optimizer, device)
            scores = validate(model, validation, args.image_size, args.threshold, device, args.batch_size)
            mean_score = sum(scores) / len(scores)
            writer.writerow([epoch, loss, mean_score, *scores])
            stream.flush()
            if mean_score > best_score:
                save_checkpoint(output_dir, model, model_config, args, epoch, mean_score)
                best_score = mean_score
            print(f"Epoch {epoch}/{args.epochs} | loss {loss:.4f} | validation 3D Dice {mean_score:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Directory containing the USOVA3D archives.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir")
    parser.add_argument("--rater", type=int, choices=(1, 2), default=1)
    parser.add_argument("--val-volumes", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.base_channels, args.batch_size, args.threads) < 1:
        parser.error("Epochs, base channels, batch size and threads must be positive.")
    if args.image_size < 32 or args.image_size % 16:
        parser.error("--image-size must be a multiple of 16 and at least 32.")
    if not 0 < args.threshold < 1 or not 0 < args.learning_rate:
        parser.error("Threshold must be in (0, 1) and learning rate must be positive.")
    try:
        run(args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()

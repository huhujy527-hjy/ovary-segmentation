"""Read the USOVA3D 2019 archives without extracting or modifying them."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

import numpy as np


ARCHIVE_NAMES = {
    "train": "USOVA3DTraining_Set_2019.zip",
    "test": "USOVA3DTest_Set_2019.zip",
}
IMAGE_FILENAME = re.compile(r"vol([0-9]+)\.vtk", re.IGNORECASE)
UNIT_SPACING = (1.0, 1.0, 1.0)
CACHE_VERSION = 1


@dataclass(frozen=True)
class VolumeRecord:
    volume_id: str
    split: str
    rater: int | None
    archive: Path
    image_member: str
    mask_member: str | None


@dataclass(frozen=True)
class Volume:
    record: VolumeRecord
    image: np.ndarray
    mask: np.ndarray | None
    spacing_zyx: tuple[float, float, float]
    origin_zyx: tuple[float, float, float]
    mask_spacing_zyx: tuple[float, float, float] | None


def discover_volumes(data_dir: str | Path, split: str = "train", rater: int = 1) -> list[VolumeRecord]:
    """List stable volume IDs and selected ovary masks in the requested official split."""
    if split not in ARCHIVE_NAMES:
        raise ValueError(f"Expected split 'train' or 'test', got {split!r}")
    if rater not in (1, 2):
        raise ValueError(f"Expected rater 1 or 2, got {rater!r}")

    archive = (Path(data_dir) / ARCHIVE_NAMES[split]).resolve()
    records = []
    with ZipFile(archive) as files:
        members = files.namelist()
        member_counts = Counter(members)
        volume_ids = set()
        for member in members:
            path = PurePosixPath(member)
            match = IMAGE_FILENAME.fullmatch(path.name)
            if match is None:
                continue
            volume_id = f"vol{int(match[1])}"
            if volume_id in volume_ids:
                raise ValueError(f"{archive}: duplicate image for {volume_id}")
            volume_ids.add(volume_id)
            mask_member = None
            if split == "train":
                mask_member = str(path.with_name(f"{path.stem}_o_r{rater}.vtk"))
                count = member_counts[mask_member]
                if count != 1:
                    raise ValueError(f"{archive}: expected one {mask_member}, found {count}")
            records.append(VolumeRecord(volume_id, split, rater if mask_member else None, archive, member, mask_member))
    if not records:
        raise ValueError(f"{archive}: no volN.vtk image volumes found")
    return sorted(records, key=lambda record: int(record.volume_id[3:]))


def _header_line(stream: BinaryIO, source: str) -> list[bytes]:
    line = stream.readline(1024)
    if not line.endswith(b"\n"):
        raise ValueError(f"{source}: missing or overlong VTK header line")
    return line.split()


def _header_values(stream: BinaryIO, source: str, key: bytes, count: int) -> list[bytes]:
    tokens = _header_line(stream, source)
    if len(tokens) != count + 1 or tokens[0] != key:
        raise ValueError(f"{source}: invalid {key.decode()} header")
    return tokens[1:]


def _read_vtk(files: ZipFile, member: str) -> tuple[np.ndarray, tuple, tuple]:
    """Read the binary STRUCTURED_POINTS unsigned-char subset used by these archives."""
    size = files.getinfo(member).file_size
    with files.open(member) as stream:
        if _header_line(stream, member)[:4] != [b"#", b"vtk", b"DataFile", b"Version"]:
            raise ValueError(f"{member}: expected a legacy VTK file")
        _header_line(stream, member)  # Free-text comment may contain non-ASCII bytes.
        if _header_line(stream, member) != [b"BINARY"]:
            raise ValueError(f"{member}: expected binary VTK data")
        if _header_values(stream, member, b"DATASET", 1) != [b"STRUCTURED_POINTS"]:
            raise ValueError(f"{member}: expected VTK STRUCTURED_POINTS")

        dimensions = tuple(int(value) for value in _header_values(stream, member, b"DIMENSIONS", 3))
        spacing = tuple(float(value) for value in _header_values(stream, member, b"SPACING", 3))
        origin = tuple(float(value) for value in _header_values(stream, member, b"ORIGIN", 3))
        points = int(_header_values(stream, member, b"POINT_DATA", 1)[0])
        if min(dimensions) <= 0 or points != math.prod(dimensions):
            raise ValueError(f"{member}: dimensions and VTK point count do not agree")
        if not all(math.isfinite(value) and value > 0 for value in spacing):
            raise ValueError(f"{member}: voxel spacing must be positive and finite")
        if not all(math.isfinite(value) for value in origin):
            raise ValueError(f"{member}: origin must be finite")

        scalars = _header_line(stream, member)
        if len(scalars) not in (3, 4) or scalars[0] != b"SCALARS" or scalars[2:] not in (
            [b"unsigned_char"], [b"unsigned_char", b"1"]
        ):
            raise ValueError(f"{member}: expected one unsigned-char scalar per point")
        if _header_values(stream, member, b"LOOKUP_TABLE", 1) != [b"default"]:
            raise ValueError(f"{member}: expected default scalar lookup table")
        if size - stream.tell() != points:
            raise ValueError(f"{member}: payload size does not match VTK point count")
        payload = stream.read()

    # Legacy VTK stores the x coordinate fastest. C-order reshaping yields [z, y, x].
    return np.frombuffer(payload, dtype=np.uint8).reshape(dimensions[::-1]), spacing[::-1], origin[::-1]


def _read_arrays(record: VolumeRecord) -> dict[str, np.ndarray]:
    with ZipFile(record.archive) as files:
        image, spacing, origin = _read_vtk(files, record.image_member)
        arrays = {
            "image": image,
            "spacing_zyx": np.asarray(spacing),
            "origin_zyx": np.asarray(origin),
        }
        if record.mask_member is not None:
            mask, mask_spacing, mask_origin = _read_vtk(files, record.mask_member)
            if image.shape != mask.shape or not np.allclose(origin, mask_origin):
                raise ValueError(f"{record.volume_id}: image and ovary-mask shape or origin differs")
            # Several 2019 masks use unit spacing even when the aligned image has
            # non-unit spacing. Treat those masks as index-aligned to the image.
            if mask_spacing != UNIT_SPACING and not np.allclose(spacing, mask_spacing):
                raise ValueError(f"{record.volume_id}: incompatible image and ovary-mask spacings")
            if np.any((mask != 0) & (mask != 1) & (mask != 255)):
                raise ValueError(f"{record.mask_member}: expected binary 0/1 or 0/255 ovary labels")
            if mask.max() == 255 and (mask == 1).any():
                raise ValueError(f"{record.mask_member}: mixed 1 and 255 foreground encodings")
            arrays["mask"] = np.not_equal(mask, 0).astype(np.uint8)
            arrays["mask_spacing_zyx"] = np.asarray(mask_spacing)
        return arrays


def _cache_path(record: VolumeRecord, cache_dir: str | Path) -> Path:
    stat = record.archive.stat()
    signature = (CACHE_VERSION, str(record.archive), stat.st_size, stat.st_mtime_ns, record.image_member, record.mask_member)
    digest = hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{record.split}-{record.volume_id}-{digest[:16]}.npz"


def _write_cache(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, **arrays)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_volume(record: VolumeRecord, cache_dir: str | Path | None = None) -> Volume:
    """Load float32 [0, 1] intensities and binary labels in (Z, Y, X) order.

    The exposed geometry is the image's raw VTK geometry. VTK does not declare
    units, so the values alone do not establish millimetres or millilitres.
    """
    if cache_dir is None:
        arrays = _read_arrays(record)
    else:
        path = _cache_path(record, cache_dir)
        try:
            with np.load(path, allow_pickle=False) as cached:
                names = ["image", "spacing_zyx", "origin_zyx"]
                if record.mask_member is not None:
                    names.extend(["mask", "mask_spacing_zyx"])
                arrays = {name: cached[name] for name in names}
        except (FileNotFoundError, BadZipFile, ValueError, KeyError):
            arrays = _read_arrays(record)
            _write_cache(path, arrays)

    image = arrays["image"].astype(np.float32) / np.float32(255)
    return Volume(
        record=record,
        image=image,
        mask=arrays.get("mask"),
        spacing_zyx=tuple(arrays["spacing_zyx"].tolist()),
        origin_zyx=tuple(arrays["origin_zyx"].tolist()),
        mask_spacing_zyx=tuple(arrays["mask_spacing_zyx"].tolist()) if "mask_spacing_zyx" in arrays else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the original USOVA3D archives and optionally cache the volumes.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the untouched 2019 ZIP files")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--rater", type=int, choices=[1, 2], default=1)
    parser.add_argument("--cache-dir", type=Path, help="Optional output directory for reusable NumPy caches")
    args = parser.parse_args()

    splits = ARCHIVE_NAMES if args.split == "all" else (args.split,)
    for split in splits:
        records = discover_volumes(args.data_dir, split, args.rater)
        for record in records:
            volume = load_volume(record, cache_dir=args.cache_dir)
            annotation = "unlabeled" if volume.mask is None else f"{np.count_nonzero(volume.mask)} foreground voxels"
            print(f"{split} {record.volume_id} {volume.image.shape} spacing={volume.spacing_zyx} {annotation}")
        print(f"{split}: {len(records)} volumes")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create tiny synthetic WSI-feature files for a CPU smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


SCALES = np.array([b"5x", b"10x", b"20x", b"40x"])


def save_split(path: Path, slide_ids: list[str], labels: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.array([np.asarray(slide_ids, dtype=object), np.asarray(labels, dtype=np.int64)], dtype=object)
    np.save(path, payload)


def write_feature(path: Path, rng: np.random.Generator, label: int, patch_dim: int, regions: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    features = rng.normal(0.0, 1.0, size=(regions, 85, patch_dim)).astype("float32")
    features[:, :, :4] += float(label) * 0.45

    x = np.linspace(0.0, 1.0, regions, dtype="float32")
    y = rng.uniform(0.0, 1.0, size=regions).astype("float32")
    parent_coords = np.stack([x, y], axis=1)
    coords = np.repeat(parent_coords[:, None, :], 85, axis=1).astype("float32")

    with h5py.File(path, "w") as h5:
        h5.create_dataset("features", data=features)
        h5.create_dataset("coords", data=coords)


def write_anchor(path: Path, rng: np.random.Generator, label: int, patch_dim: int, anchors: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = rng.normal(0.0, 1.0, size=(anchors, patch_dim)).astype("float32")
    text = image + rng.normal(0.0, 0.15, size=(anchors, patch_dim)).astype("float32")
    text[:, :4] += float(label) * 0.35
    scale_info = np.resize(SCALES, anchors)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("image_features", data=image)
        h5.create_dataset("text_features", data=text)
        h5.create_dataset("scale_info", data=scale_info)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/example_smoke")
    parser.add_argument("--patch-dim", type=int, default=32)
    parser.add_argument("--regions", type=int, default=6)
    parser.add_argument("--anchors", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    root = Path(args.out)
    features_dir = root / "features"
    conch_dir = root / "conch"
    labels_dir = root / "labels"
    rng = np.random.default_rng(args.seed)

    split_ids = {
        "train": [f"SMOKE_{idx:03d}" for idx in range(8)],
        "val": [f"SMOKE_{idx:03d}" for idx in range(8, 10)],
        "test": [f"SMOKE_{idx:03d}" for idx in range(10, 12)],
    }
    split_labels = {
        "train": [0, 1, 0, 1, 0, 1, 0, 1],
        "val": [0, 1],
        "test": [0, 1],
    }

    for split, slide_ids in split_ids.items():
        labels = split_labels[split]
        save_split(labels_dir / f"fold0_{split}.npy", slide_ids, labels)
        for slide_id, label in zip(slide_ids, labels):
            write_feature(features_dir / f"{slide_id}.h5", rng, label, args.patch_dim, args.regions)
            write_anchor(conch_dir / "fold0" / split / f"{slide_id}.h5", rng, label, args.patch_dim, args.anchors)

    print(f"Wrote synthetic smoke data to {root}")


if __name__ == "__main__":
    main()

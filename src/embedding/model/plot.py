# visualize embeddings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from embedding.io.xray import processed_path, raw_path
from embedding.model.inference import encode_images, load_encoder

# main body region = first digit of the anatomy axis in the IRMA code (TTTT-DDD-AAA-BBB)
IRMA_REGIONS = {
    "1": "whole body",
    "2": "cranium",
    "3": "spine",
    "4": "upper extremity",
    "5": "chest",
    "6": "breast",
    "7": "abdomen",
    "8": "pelvis",
    "9": "lower extremity",
}
LABEL_FILES = {"train": "ImageCLEFmed2009_train_codes.02.csv", "test": "ImageCLEFmed2009_test_codes.03.csv"}


def load_irma_labels(data_dir: str | Path = "data") -> pd.DataFrame:
    """`image_id`, `split`, `irma_code` and body `region` for every image, from the raw IRMA code files."""
    frames = []
    for split, name in LABEL_FILES.items():
        codes = pd.read_csv(raw_path(data_dir) / name, sep=";", dtype=str, usecols=["image_id", "irma_code"])
        frames.append(codes.assign(split=split))
    labels = pd.concat(frames, ignore_index=True)
    labels["region"] = labels.irma_code.str.split("-").str[2].str[0].map(IRMA_REGIONS).fillna("unknown")
    return labels


def pca(x: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Project rows of `x` onto their top principal components.
    Returns `(projected (N, n_components), explained variance ratio per component)`."""
    x = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    var = s**2
    return x @ vt[:n_components].T, var[:n_components] / var.sum()


def plot_pca(
    embeddings: np.ndarray,
    labels: list[str] | np.ndarray | None = None,
    title: str = "PCA of x-ray embeddings",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """2D PCA scatter of `embeddings`, coloured by `labels` if given."""
    points, ratio = pca(embeddings, 2)
    ax = ax or plt.subplots(figsize=(8, 7))[1]
    if labels is None:
        ax.scatter(points[:, 0], points[:, 1], s=4, alpha=0.6)
    else:
        labels = np.asarray(labels)
        cmap = plt.get_cmap("tab10")
        for i, name in enumerate(sorted(set(labels))):
            mask = labels == name
            ax.scatter(points[mask, 0], points[mask, 1], s=4, alpha=0.6, color=cmap(i % 10), label=f"{name} ({mask.sum()})")
        ax.legend(markerscale=3, fontsize=8, loc="best")
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%} variance)")
    ax.set_title(title)
    return ax


def embed_split(
    checkpoint: str | Path | None,
    data_dir: str | Path = "data",
    splits: list[str] = ("test",),
    max_images: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Encode the preprocessed images of `splits` with the encoder in `checkpoint`
    (None = the pretrained backbone before any x-ray training). Returns `(embeddings, metadata with labels)`."""
    meta = pd.read_csv(processed_path(data_dir) / "metadata.csv", dtype=str)
    meta = meta[meta.split.isin(splits)]
    if max_images and len(meta) > max_images:
        meta = meta.sample(max_images, random_state=seed)
    meta = meta.merge(load_irma_labels(data_dir), on=["image_id", "split"], how="left").reset_index(drop=True)
    meta["region"] = meta.region.fillna("unknown")

    model = load_encoder(checkpoint)
    embeddings = encode_images(model, [processed_path(data_dir) / p for p in meta.path])
    return embeddings, meta

# visualize embeddings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from embedding.data.xray import processed_path, raw_path
from embedding.networks.inference import encode_images, load_encoder

LABEL_FILE = "Data_Entry_2017.csv"


def load_nih_labels(data_dir: str | Path = "data") -> pd.DataFrame:
    """`image_id`, `patient_id`, `findings` (all labels, `|`-separated), `finding` (the single label, or
    "multiple" if there are several), chest x-ray `view` (PA/AP), `sex` and `age` for every image,
    from the raw NIH `Data_Entry_2017.csv`."""
    columns = {
        "Image Index": "image_id",
        "Patient ID": "patient_id",
        "Finding Labels": "findings",
        "View Position": "view",
        "Patient Gender": "sex",
        "Patient Age": "age",
    }
    labels = pd.read_csv(raw_path(data_dir) / LABEL_FILE, dtype=str, usecols=list(columns)).rename(columns=columns)
    labels["image_id"] = labels.image_id.str.removesuffix(".png")
    labels["finding"] = labels.findings.where(~labels.findings.str.contains("|", regex=False), "multiple")
    return labels


def pca(x: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Project rows of `x` onto their top principal components.
    Returns `(projected (N, n_components), explained variance ratio per component)`."""
    x = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    var = s**2
    return x @ vt[:n_components].T, var[:n_components] / var.sum()


def _scatter_2d(points: np.ndarray, labels: list[str] | np.ndarray | None, ax: plt.Axes | None) -> plt.Axes:
    ax = ax or plt.subplots(figsize=(8, 7))[1]
    if labels is None:
        ax.scatter(points[:, 0], points[:, 1], s=4, alpha=0.6)
    else:
        labels = np.asarray(labels)
        names = sorted(set(labels))
        cmap = plt.get_cmap("tab10" if len(names) <= 10 else "tab20")
        for i, name in enumerate(names):
            mask = labels == name
            ax.scatter(points[mask, 0], points[mask, 1], s=4, alpha=0.6, color=cmap(i % cmap.N), label=f"{name} ({mask.sum()})")
        ax.legend(markerscale=3, fontsize=8, loc="best")
    return ax


def plot_pca_2d(
    embeddings: np.ndarray,
    labels: list[str] | np.ndarray | None = None,
    title: str = "PCA of x-ray embeddings",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """2D PCA scatter of `embeddings`, coloured by `labels` if given."""
    points, ratio = pca(embeddings, 2)
    ax = _scatter_2d(points, labels, ax)
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%} variance)")
    ax.set_title(title)
    return ax

# def plot_pca_3d(
#     embeddings: np.ndarray,
#     labels: list[str] | np.ndarray | None = None,
#     title: str = "PCA of x-ray embeddings",
#     ax: plt.Axes | None = None,
# ) -> plt.Axes:
#     return None

def t_sne(
    x: np.ndarray,
    n_components: int = 2,
    perplexity: float = 30.0,
    pca_dims: int | None = 50,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """scikit-learn t-SNE of the rows of `x`, after reducing them to `pca_dims` with PCA as the sklearn docs recommend.
    Returns `(projected (N, n_components), final KL divergence)`."""
    if pca_dims and x.shape[1] > pca_dims:
        x = PCA(pca_dims, random_state=seed).fit_transform(x)
    tsne = TSNE(n_components, perplexity=perplexity, init="pca", learning_rate="auto", random_state=seed)
    return tsne.fit_transform(x), float(tsne.kl_divergence_)


def plot_t_sne_2d(
    embeddings: np.ndarray,
    labels: list[str] | np.ndarray | None = None,
    title: str = "t-SNE of x-ray embeddings",
    ax: plt.Axes | None = None,
    perplexity: float = 30.0,
    seed: int = 0,
) -> plt.Axes:
    """2D t-SNE scatter of `embeddings`, coloured by `labels` if given."""
    points, kl = t_sne(embeddings, 2, perplexity=perplexity, seed=seed)
    ax = _scatter_2d(points, labels, ax)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(f"{title}\nperplexity {perplexity:g}, KL {kl:.3f}")
    return ax

def embed_split(
    checkpoint: str | Path | None,
    data_dir: str | Path = "data",
    splits: list[str] = ("test",),
    max_images: int | None = None,
    seed: int = 0,
    image_ids: list[str] | pd.Series | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Encode the preprocessed images of `splits` (only those in `image_ids`, if given) with the encoder in `checkpoint`
    (None = the pretrained backbone before any x-ray training). Returns `(embeddings, metadata with labels)`."""
    meta = pd.read_csv(processed_path(data_dir) / "metadata.csv", dtype=str)
    meta = meta[meta.split.isin(splits)]
    if image_ids is not None:
        meta = meta[meta.image_id.isin(image_ids)]
    if max_images and len(meta) > max_images:
        meta = meta.sample(max_images, random_state=seed)
    meta = meta.merge(load_nih_labels(data_dir), on="image_id", how="left").reset_index(drop=True)
    meta["finding"] = meta.finding.fillna("unknown")

    # INFERENCE: load the checkpoint (None = pretrained backbone), then turn every image into one embedding vector
    model = load_encoder(checkpoint)
    embeddings = encode_images(model, [processed_path(data_dir) / p for p in meta.path])
    return embeddings, meta


def embed_cached(
    cache_file: str | Path,
    checkpoint: str | Path | None,
    data_dir: str | Path = "data",
    splits: list[str] = ("test",),
    max_images: int | None = None,
    image_ids: list[str] | pd.Series | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """`embed_split`, saved to `cache_file` (.pkl) the first time and read from it afterwards, as long as the same images
    are asked for and the checkpoint file hasn't changed since (otherwise it encodes again and overwrites the file).
    A deleted checkpoint is fine as long as its cache holds the same images."""
    missing = checkpoint is not None and not Path(checkpoint).exists()
    key = {
        "checkpoint": None if checkpoint is None else str(Path(checkpoint).resolve()),
        "modified": None if checkpoint is None or missing else Path(checkpoint).stat().st_mtime,
        "splits": sorted(splits),
        "max_images": max_images,
        "image_ids": None if image_ids is None else sorted(image_ids),
    }
    cache_file = Path(cache_file)
    if cache_file.exists():
        saved = pd.read_pickle(cache_file)
        if saved["key"] == key or (missing and {**saved["key"], "modified": None} == key):
            return saved["embeddings"], saved["meta"]
    if missing:
        raise FileNotFoundError(f"{checkpoint} is gone and {cache_file} doesn't hold these images")
    embeddings, meta = embed_split(checkpoint, data_dir, list(splits), max_images, image_ids=image_ids)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"key": key, "embeddings": embeddings, "meta": meta}, cache_file)
    return embeddings, meta


# one-hue sequential ramp, light (near 0) -> dark
_BLUES = ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def plot_cluster_profiles(predicted: np.ndarray, true_share: np.ndarray, sizes: np.ndarray, columns: list[str],
                          healthy: np.ndarray | None = None, title: str = "",
                          predicted_name: str = "mean predicted probability") -> plt.Figure:
    """What each cluster means: two heatmaps, one row per cluster (largest first), one column per finding.
    Left: `predicted` (k, 14), e.g. the mean predicted probability of each finding over the cluster's training images;
    right: `true_share` (k, 14), the share of them that really have it. `sizes` (k,): training images per cluster;
    `healthy` (k,), optional: the share of them with "No Finding", shown in the row labels."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    cmap = LinearSegmentedColormap.from_list("blues", _BLUES)
    order = np.argsort(-sizes)
    vmax = max(float(np.max(predicted)), float(np.max(true_share)), 1e-6)
    fig, axes = plt.subplots(1, 2, figsize=(2 + 0.62 * 2 * len(columns), 1.5 + 0.36 * len(order)), layout="constrained",
                             sharey=True)
    for ax, values, name in zip(axes, (predicted, true_share), (predicted_name, "share that really have it")):
        v = values[order]
        im = ax.imshow(v, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for (i, j), value in np.ndenumerate(v):
            if value >= 0.005:
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if value > 0.55 * vmax else "#1f1f1f")
        ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
        ax.set_title(name)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    labels = [f"cluster {c}: {sizes[c]:,} x-rays" + ("" if healthy is None else f", {healthy[c]:.0%} No Finding") for c in order]
    axes[0].set_yticks(range(len(order)), labels)
    fig.colorbar(im, ax=axes, shrink=0.6, format=PercentFormatter(1.0, decimals=0))
    if title:
        fig.suptitle(title)
    return fig

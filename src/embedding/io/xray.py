# preprocess dataset
"""Convert the raw IRMA x-rays (ImageCLEFmed 2009) in `data/raw/IRMA` into one format under
`data/processed`:

- 8-bit grayscale PNG
- contrast stretched between the 1st and 99th intensity percentiles
- resized with aspect ratio kept and padded with black to `size x size`
- one `metadata.csv` listing every image's path, split, IRMA image id and source file (no labels)

Use from a notebook:  from embedding.io.xray import prepare_irma; prepare_irma()
or a terminal:       python src/embedding/io/xray.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KAGGLE_DATASET = "raddar/irma-xray-dataset"
SPLITS = {"train": "ImageCLEFmed2009_train.02", "test": "ImageCLEFmed2009_test.03"}


def download_irma(raw_dir: str | Path = "data/raw/IRMA") -> Path:
    """Download the IRMA mirror from Kaggle (~1.4 GB, no Kaggle account needed); skipped if already present."""
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(raw_dir)))


def read_image(path: str | Path) -> np.ndarray:
    """Read an x-ray as a float32 grayscale array in [0, 1]."""
    with Image.open(path) as im:
        if im.mode not in ("L", "I", "I;16", "I;16B", "F"):
            im = im.convert("L")
        a = np.asarray(im)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    return (a - a.min()) / max(float(a.max() - a.min()), 1e-6)


def preprocess_image(a: np.ndarray, size: int = 256, percentiles=(1, 99)) -> Image.Image:
    lo, hi = np.percentile(a, percentiles)
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    img = Image.fromarray((a * 255).round().astype(np.uint8))

    scale = size / max(img.size)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BICUBIC)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


def collect_irma(raw_dir: str | Path) -> pd.DataFrame:
    """One row per image: split, IRMA image id and source path. Only the PNGs are used; the
    extra .tif files in the train folder are not part of the ImageCLEFmed 2009 release."""
    raw_dir = Path(raw_dir)
    rows = [
        {"image_id": p.stem, "split": split, "source": str(p)}
        for split, folder in SPLITS.items()
        for p in sorted((raw_dir / folder).rglob("*.png"))
    ]
    if not rows:
        raise FileNotFoundError(f"no IRMA images under {raw_dir}; run with --download")
    return pd.DataFrame(rows)


def _process(job: tuple[str, str, int]) -> None:
    source, out_path, size = job
    preprocess_image(read_image(source), size).save(out_path)


def preprocess_all(
    raw_dir: str | Path = "data/raw/IRMA",
    out_dir: str | Path = "data/processed",
    size: int = 256,
    workers: int | None = None,
) -> pd.DataFrame:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    meta = collect_irma(raw_dir)
    meta.insert(0, "path", [f"{split}/{image_id}.png" for split, image_id in zip(meta.split, meta.image_id)])
    for split in meta.split.unique():
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    jobs = [(src, str(out_dir / path), size) for src, path in zip(meta.source, meta.path)]
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        list(pool.map(_process, jobs, chunksize=64))

    meta["source"] = [os.path.relpath(s, raw_dir) for s in meta.source]
    meta.to_csv(out_dir / "metadata.csv", index=False)
    print(f"wrote {len(meta)} images to {out_dir}: {meta.split.value_counts().to_dict()}")
    return meta


def prepare_irma(
    raw_dir: str | Path = "data/raw/IRMA",
    out_dir: str | Path = "data/processed",
    size: int = 256,
    force: bool = False,
) -> pd.DataFrame:
    """Download (if missing) and preprocess IRMA; skipped if `out_dir` is already done unless `force`."""
    metadata = Path(out_dir) / "metadata.csv"
    if metadata.exists() and not force:
        print(f"{out_dir} already preprocessed, skipping (pass force=True to redo)")
        return pd.read_csv(metadata, dtype=str)
    download_irma(raw_dir)
    return preprocess_all(raw_dir, out_dir, size)


if __name__ == "__main__":
    prepare_irma()

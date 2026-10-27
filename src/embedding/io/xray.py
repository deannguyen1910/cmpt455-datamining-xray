# preprocess dataset
"""Convert the raw NIH ChestX-ray14 images in `<data_dir>/raw/NIH` into one format under
`<data_dir>/processed` (`data_dir` defaults to `data`, e.g. a mounted cloud disk instead):

- 8-bit grayscale PNG
- contrast stretched between the 1st and 99th intensity percentiles
- resized with aspect ratio kept and padded with black to `size x size`
- one `metadata.csv` listing every image's path, split, image id and source file (no labels)

Splits follow the dataset's official patient-wise `train_val_list.txt` ("train") and `test_list.txt` ("test").

Use from a notebook:  from embedding.io.xray import prepare_nih; prepare_nih("path/to/data")
or a terminal:       python src/embedding/io/xray.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KAGGLE_DATASET = "nih-chest-xrays/data"
SPLITS = {"train": "train_val_list.txt", "test": "test_list.txt"}


def raw_path(data_dir: str | Path = "data") -> Path:
    return Path(data_dir).expanduser() / "raw" / "NIH"


def processed_path(data_dir: str | Path = "data") -> Path:
    return Path(data_dir).expanduser() / "processed"


def download_nih(raw_dir: str | Path = "data/raw/NIH") -> Path:
    """Download NIH ChestX-ray14 from Kaggle (~45 GB); skipped if already present. If Kaggle refuses
    the anonymous download, put your API token in `~/.kaggle/kaggle.json` (or set KAGGLE_USERNAME/KAGGLE_KEY)."""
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


def collect_nih(raw_dir: str | Path) -> pd.DataFrame:
    """One row per image: split, image id (file name without `.png`) and source path. The images are
    spread over `images_001/images` ... `images_012/images`; the split lists name them by file name."""
    raw_dir = Path(raw_dir)
    sources = {p.name: p for p in raw_dir.glob("images_*/**/*.png")}
    if not sources:
        raise FileNotFoundError(f"no NIH images under {raw_dir}; run prepare_nih to download them")
    rows = [
        {"image_id": Path(name).stem, "split": split, "source": str(sources[name])}
        for split, list_file in SPLITS.items()
        for name in (raw_dir / list_file).read_text().split()
        if name in sources
    ]
    return pd.DataFrame(rows)


def _process(job: tuple[str, str, int]) -> None:
    source, out_path, size = job
    preprocess_image(read_image(source), size).save(out_path)


def preprocess_all(
    raw_dir: str | Path = "data/raw/NIH",
    out_dir: str | Path = "data/processed",
    size: int = 256,
    workers: int | None = None,
) -> pd.DataFrame:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    meta = collect_nih(raw_dir)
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


def prepare_nih(data_dir: str | Path = "data", size: int = 256, force: bool = False) -> pd.DataFrame:
    """Get NIH ChestX-ray14 ready under `data_dir`: download into `raw/NIH` unless the images are already
    there (e.g. copied in by hand), then preprocess into `processed/` unless already done or `force`."""
    raw, out = raw_path(data_dir), processed_path(data_dir)
    metadata = out / "metadata.csv"
    if metadata.exists() and not force:
        print(f"{out} already preprocessed, skipping (pass force=True to redo)")
        return pd.read_csv(metadata, dtype=str)
    if next(raw.glob("images_*/**/*.png"), None) is None:
        download_nih(raw)
    else:
        print(f"using NIH images already in {raw}")
    return preprocess_all(raw, out, size)


if __name__ == "__main__":
    prepare_nih()

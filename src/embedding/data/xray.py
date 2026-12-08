# preprocess dataset
"""Convert the raw NIH ChestX-ray14 images in `<data_dir>/raw/NIH` into one format under
`<data_dir>/processed` (`data_dir` defaults to `data`, e.g. a mounted cloud disk instead):

- 8-bit grayscale PNG
- optionally (`trim=True`) cropped to the x-ray: the scanner's black bands around it removed (`trim_border`)
- contrast stretched between the 1st and 99th intensity percentiles
- resized with aspect ratio kept and padded with black to `size x size`
- one `metadata.csv` listing every image's path, split, image id and source file (no labels)

Splits follow the dataset's official patient-wise `train_val_list.txt` ("train") and `test_list.txt` ("test").

Use from a notebook:  from embedding.data.xray import prepare_nih; prepare_nih("path/to/data")
or a terminal:       python src/embedding/data/xray.py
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


def data_dirs(file: str | Path = "data_dir.txt") -> tuple[str, str]:
    """(DATA_DIR, DATA_PROC): the folder written in `file` (`echo /content/data > data_dir.txt`), else data/ here."""
    folder = Path(file).read_text().strip() if Path(file).exists() else ""
    root = Path(folder or "data").expanduser().resolve()
    return str(root), str(root / "512_age18_65")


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


def _edge_lines(dark: np.ndarray, max_n: int) -> int:
    """How many lines from the start of `dark` are dark in a row, at most `max_n`."""
    n = 0
    while n < max_n and dark[n]:
        n += 1
    return n


def border_box(a: np.ndarray, threshold: float = 0.05, min_bright: float = 0.02, max_frac: float = 0.4) -> tuple[int, int, int, int]:
    """Pixels of black border on each side of an x-ray in [0, 1]: (top, bottom, left, right).

    A row or column is border when fewer than `min_bright` of its pixels are brighter than `threshold`, i.e. it's
    (almost) pure black, the empty part of the detector. Counted inwards from each edge and stopping at the first line
    that isn't border, so dark areas inside the x-ray (the lungs) are never touched. At most `max_frac` of the height or
    width is removed per side."""
    bright = a > threshold
    dark_rows, dark_cols = bright.mean(axis=1) < min_bright, bright.mean(axis=0) < min_bright
    h, w = a.shape
    return (_edge_lines(dark_rows, int(h * max_frac)), _edge_lines(dark_rows[::-1], int(h * max_frac)),
            _edge_lines(dark_cols, int(w * max_frac)), _edge_lines(dark_cols[::-1], int(w * max_frac)))


def trim_border(a: np.ndarray, **kwargs) -> np.ndarray:
    """`a` without its black border (see `border_box`)."""
    top, bottom, left, right = border_box(a, **kwargs)
    return a[top : a.shape[0] - bottom, left : a.shape[1] - right]


def preprocess_image(a: np.ndarray, size: int = 256, percentiles=(1, 99), trim: bool = False) -> Image.Image:
    if trim:  # before the contrast stretch, so the black border doesn't count in the percentiles
        a = trim_border(a)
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


def image_ages(raw_dir: str | Path = "data/raw/NIH") -> pd.Series:
    """The patient's age in each x-ray (index: image id), from NIH's `Data_Entry_2017.csv`. A few are impossible (above
    100, up to 414): NIH's data-entry errors."""
    entries = pd.read_csv(Path(raw_dir) / "Data_Entry_2017.csv", usecols=["Image Index", "Patient Age"])
    return entries.set_index(entries["Image Index"].str.removesuffix(".png"))["Patient Age"].rename("age")


def image_ids_by_age(raw_dir: str | Path, min_age: int, max_age: int) -> list[str]:
    """Ids of the x-rays whose patient was `min_age` to `max_age` years old (both included) when it was taken. A patient
    followed over several years can have some x-rays in the range and some out."""
    ages = image_ages(raw_dir)
    return ages.index[ages.between(min_age, max_age)].tolist()


def _process(job: tuple[str, str, int, bool]) -> None:
    source, out_path, size, trim = job
    preprocess_image(read_image(source), size, trim=trim).save(out_path)


def preprocess_all(
    raw_dir: str | Path = "data/raw/NIH",
    out_dir: str | Path = "data/processed",
    size: int = 256,
    workers: int | None = None,
    trim: bool = False,
    image_ids=None,
) -> pd.DataFrame:
    """Preprocess the x-rays in `raw_dir` into `out_dir` (`<split>/<image id>.png` and `metadata.csv`). `image_ids`: only
    these x-rays (e.g. `image_ids_by_age(raw_dir, 18, 65)`); None = all."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    meta = collect_nih(raw_dir)
    if image_ids is not None:
        meta = meta[meta.image_id.isin(set(image_ids))].reset_index(drop=True)
    meta.insert(0, "path", [f"{split}/{image_id}.png" for split, image_id in zip(meta.split, meta.image_id)])
    for split in meta.split.unique():
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    jobs = [(src, str(out_dir / path), size, trim) for src, path in zip(meta.source, meta.path)]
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

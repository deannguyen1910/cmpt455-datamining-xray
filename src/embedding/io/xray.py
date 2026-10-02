# preprocess dataset
"""Convert the raw IRMA x-rays (ImageCLEFmed 2009) in `data/raw/IRMA` into one format under
`data/processed`:

- 8-bit grayscale PNG
- contrast stretched between the 1st and 99th intensity percentiles
- resized with aspect ratio kept and padded with black to `size x size`
- one `metadata.csv` listing every image with its split, body region and IRMA code

Run:  PYTHONPATH=src python -m embedding.io.xray --raw data/raw/IRMA --out data/processed
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# first digit of the anatomy part (3rd field) of the IRMA code, e.g. 1121-127-[7]00-500

SPLITS = {
    "train": ("ImageCLEFmed2009_train.02", "ImageCLEFmed2009_train_codes.02.csv"),
    "test": ("ImageCLEFmed2009_test.03", "ImageCLEFmed2009_test_codes.03.csv"),
}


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
    """One row per labelled image: split, region, anatomy code, full IRMA code and source path."""
    raw_dir = Path(raw_dir)
    rows = []
    for split, (folder, codes) in SPLITS.items():
        files = {p.stem: p for p in (raw_dir / folder).rglob("*") if p.suffix.lower() in (".png", ".tif")}
        df = pd.read_csv(raw_dir / codes, sep=";", dtype=str)
        for image_id, code in zip(df.image_id, df.irma_code):
            if image_id not in files:
                continue
            anatomy = code.split("-")[2]
            rows.append(
                {
                    "image_id": image_id,
                    "split": split,
                    "region": IRMA_REGIONS.get(anatomy[0], "other"),
                    "anatomy": anatomy,
                    "irma_code": code,
                    "source": str(files[image_id]),
                }
            )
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
    meta.drop(columns="image_id").to_csv(out_dir / "metadata.csv", index=False)
    print(f"wrote {len(meta)} images to {out_dir}")
    print(meta.groupby(["split", "region"]).size().unstack(0).fillna(0).astype(int).to_string())
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/raw/IRMA")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int)
    args = p.parse_args()
    preprocess_all(args.raw, args.out, args.size, args.workers)


if __name__ == "__main__":
    main()

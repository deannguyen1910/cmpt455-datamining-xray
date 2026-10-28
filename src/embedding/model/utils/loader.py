from collections.abc import Collection
from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from embedding.model.utils.augmentation import TwoViews, contrastive_augment, eval_transform


class XRayDataset(Dataset):
    """Preprocessed NIH chest x-rays listed in `<data_dir>/metadata.csv`, as written by `embedding.io.xray`.

    Unlabelled: items are images only, so the same dataset serves unsupervised training and
    encoding. `.metadata` maps each item back to its NIH image id. `image_ids` keeps only those images
    (e.g. a random subset of a split).
    """

    def __init__(
        self,
        data_dir: str | Path,
        transform: Callable | None = None,
        splits: list[str] | None = None,
        image_ids: Collection[str] | None = None,
    ):
        self.data_dir = Path(data_dir)
        meta = pd.read_csv(self.data_dir / "metadata.csv", dtype=str)
        if splits:
            meta = meta[meta.split.isin(splits)]
        if image_ids is not None:
            meta = meta[meta.image_id.isin(image_ids)]
        self.metadata = meta.reset_index(drop=True)
        self.paths = [self.data_dir / p for p in self.metadata.path]
        self.transform = transform or eval_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("L"))


def contrastive_dataset(
    data_dir: str | Path,
    img_size: int = 224,
    splits: list[str] | None = ("train",),
    **filters,
) -> XRayDataset:
    """Dataset of positive pairs `(x1, x2)`: two random augmentations of the same x-ray."""
    return XRayDataset(data_dir, TwoViews(contrastive_augment(img_size)), splits, **filters)


def eval_dataset(
    data_dir: str | Path,
    img_size: int = 224,
    splits: list[str] | None = None,
    **filters,
) -> XRayDataset:
    """Dataset of single un-augmented images, for encoding into vectors."""
    return XRayDataset(data_dir, eval_transform(img_size), splits, **filters)

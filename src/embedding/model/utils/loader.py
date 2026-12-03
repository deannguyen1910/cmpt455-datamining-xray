from collections.abc import Collection
from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from embedding.model.utils.augmentation import contrastive_augment, eval_transform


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

    def load(self, i: int) -> Image.Image:
        with Image.open(self.paths[i]) as im:
            return im.convert("L")

    def __getitem__(self, i: int):
        return self.transform(self.load(i))


class ContrastivePairs(XRayDataset):
    """Positive pairs `(x1, x2)` for contrastive training, each an independent random augmentation (`transform`).

    With probability `same_patient`, `x2` comes from another x-ray of the same patient: the previous or next visit
    among this dataset's images (NIH ids are `<patient>_<visit>`). Otherwise, and always for patients with a single
    x-ray here, both views come from the same x-ray (plain SimCLR). Two visits differ in view (AP/PA), positioning,
    exposure and devices, so the model has to stop telling images apart by those.
    """

    def __init__(self, data_dir, transform, splits=None, image_ids=None, same_patient: float = 0.0):
        super().__init__(data_dir, transform, splits, image_ids)
        self.same_patient = same_patient
        # the ids are zero-padded, so sorting them sorts by patient, then visit
        order = self.metadata.image_id.sort_values().index.to_numpy()
        patient = self.metadata.image_id.str.split("_").str[0].to_numpy()[order]
        self.neighbours: list[list[int]] = [[] for _ in range(len(self))]
        for pos in range(len(order) - 1):
            if patient[pos] == patient[pos + 1]:
                a, b = int(order[pos]), int(order[pos + 1])
                self.neighbours[a].append(b)
                self.neighbours[b].append(a)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        j = i
        # torch's RNG, not `random`: DataLoader seeds it in every worker, so validation pairs repeat exactly
        if self.same_patient > 0 and self.neighbours[i] and torch.rand(()) < self.same_patient:
            j = self.neighbours[i][int(torch.randint(len(self.neighbours[i]), ()))]
        img = self.load(i)
        return self.transform(img), self.transform(img if j == i else self.load(j))


def contrastive_dataset(
    data_dir: str | Path,
    img_size: int = 224,
    splits: list[str] | None = ("train",),
    same_patient: float = 0.0,
    min_crop_scale: float = 0.7,
    max_blur_sigma: float = 1.0,
    **filters,
) -> ContrastivePairs:
    """Dataset of positive pairs `(x1, x2)`: two random augmentations of the same x-ray, or with probability
    `same_patient` of two x-rays of the same patient (see `ContrastivePairs`)."""
    transform = contrastive_augment(img_size, min_crop_scale, max_blur_sigma)
    return ContrastivePairs(data_dir, transform, splits, same_patient=same_patient, **filters)


def eval_dataset(
    data_dir: str | Path,
    img_size: int = 224,
    splits: list[str] | None = None,
    **filters,
) -> XRayDataset:
    """Dataset of single un-augmented images, for encoding into vectors."""
    return XRayDataset(data_dir, eval_transform(img_size), splits, **filters)

import torch
from PIL import Image
from torchvision.transforms import v2 as T


def contrastive_augment(img_size: int = 224) -> T.Compose:
    """Random view of an x-ray for contrastive learning.

    Two views of the same image must still show the same body part, so crops keep at least
    35% of the image and rotations stay small. There is no colour jitter because inputs
    are grayscale, only brightness/contrast changes that mimic different exposures.
    """
    return T.Compose(
        [
            T.ToImage(),
            T.RandomResizedCrop(img_size, scale=(0.35, 1.0), ratio=(0.75, 1.33), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.RandomRotation(10)], p=0.5),
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8),
            T.RandomApply([T.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.5),
            T.ToDtype(torch.float32, scale=True),
        ]
    )


def eval_transform(img_size: int = 224) -> T.Compose:
    return T.Compose(
        [
            T.ToImage(),
            T.Resize((img_size, img_size), antialias=True),
            T.ToDtype(torch.float32, scale=True),
        ]
    )


class TwoViews:
    """Apply the same random transform twice to get a positive pair `(x1, x2)`."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(img), self.transform(img)

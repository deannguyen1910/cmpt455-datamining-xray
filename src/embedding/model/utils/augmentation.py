import torch
from torchvision.transforms import v2 as T


def contrastive_augment(img_size: int = 224, min_crop_scale: float = 0.7, max_blur_sigma: float = 1.0) -> T.Compose:
    """Random view of an x-ray for contrastive learning.

    Gentle on purpose: findings such as nodules are only a few pixels wide at 224 px, so crops keep at least
    `min_crop_scale` of the image with almost no stretching, and blur is at most `max_blur_sigma` pixels (0 turns it off).
    Strong crops and blur let the model ignore small lesions and tell images apart by global cues (view, body shape).
    Rotations stay small. There is no colour jitter because inputs are grayscale, only brightness/contrast changes
    that mimic different exposures.
    """
    blur = [T.RandomApply([T.GaussianBlur(kernel_size=9, sigma=(0.1, max_blur_sigma))], p=0.5)] if max_blur_sigma > 0 else []
    return T.Compose(
        [
            T.ToImage(),
            T.RandomResizedCrop(img_size, scale=(min_crop_scale, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.RandomRotation(10)], p=0.5),
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8),
            *blur,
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

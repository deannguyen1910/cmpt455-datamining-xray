# model
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedding.networks.initializer import initialize


class ProjectionHead(nn.Module):
    """MLP that maps encoder features into the space the self-supervised loss is computed in."""

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # not inside `net`: it would renumber the last Linear and checkpoints from before dropout wouldn't load
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[-1](self.dropout(self.net[:-1](x)))


class XRayViTEncoder(nn.Module):
    """Vision Transformer that encodes grayscale x-ray images into a fixed-size vector.

    Input: (B, 1, H, W) or (B, 3, H, W) float tensor with pixel values in [0, 1].
    `encode` returns the backbone embedding (use this for clustering / PCA),
    `forward` returns the projection-head output (use this for the training loss).

    `dropout` is applied in the projection head and after the attention / MLP of every ViT block, `drop_path`
    (stochastic depth) skips a block's attention or MLP branch for random images, with a probability rising linearly
    from 0 in the first block to `drop_path` in the last. Both only act in train mode.
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch16_224.dino",
        pretrained: bool = True,
        img_size: int = 224,
        pooling: str = "token",
        projection_dim: int | None = 128,
        projection_hidden_dim: int = 2048,
        freeze_backbone: bool = False,
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        if pooling not in ("token", "avg"):
            raise ValueError(f"pooling must be 'token' (CLS) or 'avg', got {pooling!r}")

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=1,
            img_size=img_size,
            num_classes=0,
            global_pool=pooling,
            proj_drop_rate=dropout,
            drop_path_rate=drop_path,
        )
        self.img_size = img_size
        self.embed_dim = self.backbone.num_features

        cfg = self.backbone.pretrained_cfg
        mean = sum(cfg.get("mean", (0.5,))) / len(cfg.get("mean", (0.5,)))
        std = sum(cfg.get("std", (0.5,))) / len(cfg.get("std", (0.5,)))
        self.register_buffer("pixel_mean", torch.tensor(mean).view(1, 1, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(std).view(1, 1, 1, 1), persistent=False)

        self.projection = (
            ProjectionHead(self.embed_dim, projection_hidden_dim, projection_dim, dropout)
            if projection_dim
            else nn.Identity()
        )
        initialize(self)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return (x - self.pixel_mean) / self.pixel_std

    def encode(self, x: torch.Tensor, normalize: bool = False) -> torch.Tensor:
        z = self.backbone(self._prepare(x))
        return F.normalize(z, dim=-1) if normalize else z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.encode(x))

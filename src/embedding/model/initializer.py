import torch.nn as nn


def init_weights(module: nn.Module, std: float = 0.02) -> None:
    """ViT-style init: truncated-normal Linear weights, zero biases, identity norms."""
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.LayerNorm)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def initialize(model: nn.Module, include_backbone: bool = False) -> None:
    """Initialize the projection head, and the backbone too when training it from scratch.

    Leave `include_backbone=False` when the backbone was loaded with pretrained weights,
    otherwise they get overwritten.
    """
    model.projection.apply(init_weights)
    if include_backbone:
        model.backbone.apply(init_weights)

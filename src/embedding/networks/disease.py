# per-disease embeddings: a small embedding for each of the 14 findings, concatenated for k-means
# - design 2 `SharedViTHeads`: one ViT, 14 small heads reading its output
# - design 3 `PerDiseaseViTs`: 14 small ViTs trained from scratch, one per finding, about the size of the one ViT together
# Both return (embedding (B, n * head_dim), logits (B, n)); the logits train each part to recognize its finding.
# n = `n_findings`: 14 by default, fewer to learn only some findings (e.g. 1 for Infiltration alone).
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedding.networks.network import XRayViTEncoder
from embedding.evaluation.probe import FINDINGS, finding_matrix, mean_auc


class DiseaseHead(nn.Module):
    """For one finding: features -> `dim` numbers (the finding's small embedding) -> 1 logit (has the finding or not)."""

    def __init__(self, in_dim: int, dim: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.embed = nn.Linear(in_dim, dim)
        self.out = nn.Linear(dim, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.embed(self.norm(h))
        return z, self.out(F.gelu(z)).squeeze(-1)


class DiseaseHeads(nn.Module):
    """`n` `DiseaseHead`s reading the same features: one per finding, by default the 14 of `FINDINGS`."""

    def __init__(self, in_dim: int, dim: int = 8, n: int = len(FINDINGS)):
        super().__init__()
        self.heads = nn.ModuleList(DiseaseHead(in_dim, dim) for _ in range(n))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outs = [head(h) for head in self.heads]
        return torch.cat([z for z, _ in outs], dim=1), torch.stack([logit for _, logit in outs], dim=1)


def _fit_pos_embed(weights: dict, backbone: nn.Module) -> dict:
    """`weights` with its position embeddings resized to `backbone`'s grid of patches, when the ViT that made them saw
    another image size (e.g. `best.pt` at 224: 14 x 14 patches, loaded into a ViT at 448: 28 x 28). Interpolated, as timm
    does for pretrained weights at a new size."""
    from timm.layers import resample_abs_pos_embed

    pos = weights.get("backbone.pos_embed")
    if pos is None or pos.shape == backbone.pos_embed.shape:
        return weights
    return {**weights, "backbone.pos_embed": resample_abs_pos_embed(
        pos, new_size=list(backbone.patch_embed.grid_size), num_prefix_tokens=backbone.num_prefix_tokens)}


class SharedViTHeads(nn.Module):
    """Design 2: one ViT and 14 heads on its output. The ViT starts from the self-supervised checkpoint `init_from`
    (its contrastive projection head is dropped), or from DINO when `init_from` is None (`pretrained=False`: random,
    used when the weights come from a saved model anyway). `encoder_kwargs` (model name, pooling, ...) are kept in
    `self.encoder_kwargs` so a saved model can be rebuilt. `n_findings`: number of heads (14, or fewer findings)."""

    def __init__(self, init_from: str | Path | None = None, head_dim: int = 8, drop_path: float = 0.1,
                 pretrained: bool = True, encoder_kwargs: dict | None = None, n_findings: int = len(FINDINGS)):
        super().__init__()
        kwargs = dict(encoder_kwargs or {})
        state = None
        if init_from is not None:
            if not Path(init_from).exists():
                raise FileNotFoundError(f"init_from={str(init_from)!r} doesn't exist (None = start from DINO)")
            state = torch.load(init_from, map_location="cpu")
            kwargs = {**state.get("model_kwargs", {}), **kwargs}
        for k in ("pretrained", "projection_dim", "projection_hidden_dim", "dropout", "drop_path", "freeze_backbone"):
            kwargs.pop(k, None)
        self.encoder_kwargs = kwargs
        self.encoder = XRayViTEncoder(**kwargs, pretrained=pretrained and state is None, projection_dim=None, drop_path=drop_path)
        if state is not None:
            weights = {k: v for k, v in state.get("model", state).items() if k.startswith("backbone.")}
            weights = _fit_pos_embed(weights, self.encoder.backbone)
            missing = [k for k in self.encoder.load_state_dict(weights, strict=False).missing_keys if k.startswith("backbone.")]
            if missing:
                raise ValueError(f"{init_from} is missing ViT weights: {missing[:3]} ...")
        self.img_size = self.encoder.img_size
        self.heads = DiseaseHeads(self.encoder.embed_dim, head_dim, n_findings)

    def backbone_parameters(self):
        return self.encoder.parameters()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.heads(self.encoder.encode(x))


class PerDiseaseViTs(nn.Module):
    """Design 3: 14 small ViTs, one per finding, trained from scratch (no pretrained ViT is this small), each with its own
    head. With the defaults (embedding 144, depth 6, 4 attention heads) each has 1.57M parameters, 22.0M together:
    about the 21.5M of the one ViT-S of design 2, with about the same computation per image."""

    def __init__(self, head_dim: int = 8, embed_dim: int = 144, depth: int = 6, num_heads: int = 4,
                 img_size: int = 224, drop_path: float = 0.1, n_findings: int = len(FINDINGS)):
        super().__init__()
        self.img_size = img_size
        self.vits = nn.ModuleList(
            timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0, in_chans=1, img_size=img_size,
                              embed_dim=embed_dim, depth=depth, num_heads=num_heads, drop_path_rate=drop_path)
            for _ in range(n_findings)
        )
        self.heads = nn.ModuleList(DiseaseHead(embed_dim, head_dim) for _ in range(n_findings))

    def backbone_parameters(self):
        return self.vits.parameters()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.25
        outs = [head(vit(x)) for vit, head in zip(self.vits, self.heads)]
        return torch.cat([z for z, _ in outs], dim=1), torch.stack([logit for _, logit in outs], dim=1)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class FrozenHeads:
    """Design 2 on a frozen ViT: the 14 heads trained on embeddings already computed (e.g. `embed_split`), in seconds.

        heads = FrozenHeads().fit(x_train, m_train.findings, x_val, m_val.findings)
        heads.embed(x_test)          # (N, 14 * dim), for k-means
        heads.predict_proba(x_test)  # (N, 14)
    Rare findings count more in the loss (positives weighted by sqrt(negatives / positives)); training stops when the mean
    AUC on the validation embeddings hasn't improved for `patience` epochs, and keeps the best epoch.
    """

    def __init__(self, dim: int = 8, epochs: int = 100, patience: int = 10, lr: float = 1e-3, batch_size: int = 512, seed: int = 0):
        self.dim, self.epochs, self.patience, self.lr, self.batch_size, self.seed = dim, epochs, patience, lr, batch_size, seed
        self.heads: DiseaseHeads | None = None
        self.history: list[float] = []

    def fit(self, x_train: np.ndarray, findings_train, x_val: np.ndarray, findings_val) -> "FrozenHeads":
        torch.manual_seed(self.seed)
        x, y = torch.as_tensor(x_train, dtype=torch.float32), torch.from_numpy(finding_matrix(findings_train))
        xv, yv = torch.as_tensor(x_val, dtype=torch.float32), finding_matrix(findings_val)
        self.heads = DiseaseHeads(x.shape[1], self.dim)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight(y.numpy()))
        opt = torch.optim.AdamW(self.heads.parameters(), lr=self.lr, weight_decay=1e-4)
        best, best_state, bad = -1.0, None, 0
        for _ in range(self.epochs):
            self.heads.train()
            for idx in torch.randperm(len(x)).split(self.batch_size):
                loss = loss_fn(self.heads(x[idx])[1], y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            auc = mean_auc(yv, self.predict_proba(xv))
            self.history.append(auc)
            if auc > best + 1e-4:
                best, bad = auc, 0
                best_state = {k: v.clone() for k, v in self.heads.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.heads.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _run(self, x: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        self.heads.eval()
        return self.heads(torch.as_tensor(x, dtype=torch.float32))

    def embed(self, x: np.ndarray) -> np.ndarray:
        return self._run(x)[0].numpy()

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return torch.sigmoid(self._run(x)[1]).numpy()


def positive_weight(y: np.ndarray) -> torch.Tensor:
    """Loss weight of the positives of each finding: sqrt(negatives / positives), so rare findings aren't ignored
    (the full ratio, up to 500 for Hernia, makes training unstable)."""
    pos = y.sum(axis=0).clip(min=1)
    return torch.as_tensor(np.sqrt((len(y) - pos) / pos), dtype=torch.float32)

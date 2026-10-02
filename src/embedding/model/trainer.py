import argparse
import json
import os
import types
import typing
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from embedding.model.inference import get_device
from embedding.model.loss import NTXentLoss
from embedding.model.network import XRayViTEncoder
from embedding.model.scheduler import warmup_cosine
from embedding.model.utils.loader import contrastive_dataset

MODEL_FIELDS = (
    "model_name",
    "pretrained",
    "img_size",
    "pooling",
    "projection_dim",
    "projection_hidden_dim",
    "freeze_backbone",
)


@dataclass
class TrainConfig:
    # model
    model_name: str = "vit_small_patch16_224.dino"
    pretrained: bool = True
    img_size: int = 224
    pooling: str = "token"
    projection_dim: int | None = 128
    projection_hidden_dim: int = 2048
    freeze_backbone: bool = False

    # data, preprocessed by `embedding.io.xray`; IRMA's "test" split is held out for evaluation
    data_dir: str = "data/processed"
    splits: list[str] = field(default_factory=lambda: ["train"])

    # optimization
    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-4
    backbone_lr_scale: float = 0.1
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    min_lr_ratio: float = 0.01
    temperature: float = 0.1
    grad_clip: float | None = 1.0
    # memory: fp16 autocast halves activation memory; grad checkpointing recomputes ViT block
    # activations in the backward pass (~30% slower) so large batches fit in 16 GB unified memory
    amp: bool = True
    grad_checkpointing: bool = False
    # augmentation runs on the CPU; with too few workers the GPU sits idle waiting for batches
    num_workers: int = field(default_factory=lambda: min(8, max(0, (os.cpu_count() or 1) - 2)))
    seed: int = 0

    # checkpointing: `epoch_XXX.pt` every `save_every` epochs (0 disables), plus `last.pt` and `best.pt`
    checkpoint_dir: str = "pretrains"
    save_every: int = 10

    def model_kwargs(self) -> dict:
        return {k: getattr(self, k) for k in MODEL_FIELDS}

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        return cls(**json.loads(Path(path).read_text()))


def build_optimizer(
    model: XRayViTEncoder,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    backbone_lr_scale: float = 0.1,
) -> AdamW:
    """AdamW with a smaller lr for the pretrained backbone, and no weight decay on biases,
    norm layers, positional embeddings or the CLS token."""
    skip_decay = {f"backbone.{n}" for n in model.backbone.no_weight_decay()}
    groups: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        group_lr = lr * backbone_lr_scale if name.startswith("backbone.") else lr
        group_wd = 0.0 if p.ndim <= 1 or name in skip_decay else weight_decay
        groups.setdefault((group_lr, group_wd), []).append(p)
    return AdamW([{"params": ps, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), ps in groups.items()])


class Trainer:
    """Self-supervised training loop: each dataset item is a pair of augmented views `(x1, x2)`
    of the same image, and the loss pulls `model(x1)[i]` towards `model(x2)[i]`."""

    def __init__(self, config: TrainConfig, device: torch.device | None = None):
        self.config = config
        torch.manual_seed(config.seed)
        self.device = device or get_device()
        self.model = XRayViTEncoder(**config.model_kwargs()).to(self.device)
        self.model.backbone.set_grad_checkpointing(config.grad_checkpointing)
        self.loss_fn = NTXentLoss(config.temperature)
        self.optimizer = build_optimizer(self.model, config.lr, config.weight_decay, config.backbone_lr_scale)
        self.amp = config.amp and self.device.type in ("cuda", "mps")
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)
        self.scheduler: LRScheduler | None = None
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.epoch = 0
        self.history: list[float] = []

    def train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = torch.zeros((), device=self.device)
        bar = tqdm(loader, desc=f"epoch {self.epoch + 1}/{self.config.epochs}", leave=False)
        for step, (x1, x2) in enumerate(bar, 1):
            x = torch.cat([x1, x2]).to(self.device, non_blocking=True)
            z1, z2 = self.model(x).chunk(2)
            loss = self.loss_fn(z1, z2)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.config.grad_clip:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            # .item() waits for the GPU to finish; doing it every step stalls the pipeline
            total += loss.detach()
            if step % 20 == 0:
                bar.set_postfix(loss=f"{total.item() / step:.4f}")
        return total.item() / max(1, len(loader))

    def fit(self, dataset: Dataset, resume_from: str | Path | None = None) -> list[float]:
        cfg = self.config
        # drop_last: BatchNorm in the head and the contrastive loss both break on a batch of 1
        loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=cfg.num_workers > 0,
            prefetch_factor=4 if cfg.num_workers > 0 else None,
        )
        if len(loader) == 0:
            raise ValueError(f"dataset has {len(dataset)} samples, fewer than batch_size={cfg.batch_size}")

        steps = len(loader)
        self.scheduler = warmup_cosine(self.optimizer, cfg.epochs * steps, cfg.warmup_epochs * steps, cfg.min_lr_ratio)
        if resume_from is not None:
            self.load_checkpoint(resume_from)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (self.checkpoint_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

        while self.epoch < cfg.epochs:
            loss = self.train_one_epoch(loader)
            self.epoch += 1
            self.history.append(loss)
            lr = max(g["lr"] for g in self.optimizer.param_groups)
            print(f"epoch {self.epoch:3d}/{cfg.epochs}  loss {loss:.4f}  lr {lr:.2e}")

            self.save_checkpoint(self.checkpoint_dir / "last.pt")
            if loss <= min(self.history):
                self.save_checkpoint(self.checkpoint_dir / "best.pt")
            if cfg.save_every and self.epoch % cfg.save_every == 0:
                self.save_checkpoint(self.checkpoint_dir / f"epoch_{self.epoch:03d}.pt")
        return self.history

    def save_checkpoint(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "model_kwargs": self.config.model_kwargs(),
                "config": asdict(self.config),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                "scaler": self.scaler.state_dict(),
                "epoch": self.epoch,
                "history": self.history,
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state["scheduler"] is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        self.epoch = state["epoch"]
        self.history = state["history"]


def parse_args() -> tuple[TrainConfig, str | None]:
    """Build a TrainConfig from defaults, then `--config file.json`, then `--<field> value` overrides."""
    p = argparse.ArgumentParser(description="Contrastive (SimCLR) training of the x-ray ViT encoder")
    p.add_argument("--config", help="JSON file of TrainConfig fields, e.g. a previous run's config.json")
    p.add_argument("--resume", help="checkpoint to resume training from")
    for f in fields(TrainConfig):
        tp = f.type
        if isinstance(tp, types.UnionType):
            tp = next(a for a in tp.__args__ if a is not type(None))
        if typing.get_origin(tp) is list:
            p.add_argument(f"--{f.name}", nargs="+", type=typing.get_args(tp)[0])
        elif tp is bool:
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"))
        else:
            p.add_argument(f"--{f.name}", type=tp)
    args = vars(p.parse_args())

    cfg = TrainConfig.from_json(args.pop("config")) if args["config"] else TrainConfig()
    resume = args.pop("resume")
    cfg = replace(cfg, **{k: v for k, v in args.items() if v is not None})
    return cfg, resume


def main() -> None:
    cfg, resume = parse_args()
    dataset = contrastive_dataset(cfg.data_dir, cfg.img_size, cfg.splits)
    print(f"training on {len(dataset)} IRMA images from split(s) {cfg.splits}")
    Trainer(cfg).fit(dataset, resume_from=resume)


if __name__ == "__main__":
    main()

import csv
import json
import os
import time
from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm.auto import tqdm

from embedding.io.xray import processed_path
from embedding.model.inference import get_device
from embedding.model.loss import NTXentLoss
from embedding.model.network import XRayViTEncoder
from embedding.model.scheduler import warmup_cosine
from embedding.model.utils.loader import contrastive_dataset

LOG_FIELDS = ("epoch", "loss", "val_loss", "lr", "best", "seconds", "finished_at")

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

    # same folder given to `prepare_nih`; images are read from `<data_dir>/processed`.
    # NIH's official (patient-wise) "test" split is held out for evaluation
    data_dir: str = "data"
    splits: list[str] = field(default_factory=lambda: ["train"])

    # optimization; `epochs` is the maximum, training can stop earlier (see early stopping)
    epochs: int = 5
    batch_size: int = 64
    lr: float = 1e-4
    backbone_lr_scale: float = 0.1
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    min_lr_ratio: float = 0.01
    temperature: float = 0.1
    grad_clip: float | None = 1.0
    # memory: mixed precision (bf16 where supported, else fp16) halves activation memory; grad checkpointing recomputes ViT block
    # activations in the backward pass (~30% slower) so large batches fit in 16 GB unified memory
    amp: bool = True
    grad_checkpointing: bool = False
    # augmentation runs on the CPU; with too few workers the GPU sits idle waiting for batches
    num_workers: int = field(default_factory=lambda: min(8, max(0, (os.cpu_count() or 1) - 2)))
    seed: int = 0

    # early stopping: hold out `val_fraction` of the training images (unlabelled) and stop once their
    # contrastive loss hasn't dropped by more than `min_delta` for `patience` epochs (None disables).
    # With val_fraction=0 the training loss is monitored instead
    val_fraction: float = 0.1
    patience: int | None = 5
    min_delta: float = 1e-3

    # checkpointing: `epoch_XXX.pt` every `save_every` epochs (0 disables), plus `last.pt` and `best.pt`
    checkpoint_dir: str = "pretrains"
    save_every: int = 10
    # start from the weights of a previous checkpoint (e.g. its best.pt) with a fresh optimizer, lr schedule
    # and epoch count; the model fields above must match it. To continue an interrupted run, use `resume_from`
    init_from: str | None = None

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
    fused = all(p.is_cuda for ps in groups.values() for p in ps)
    return AdamW([{"params": ps, "lr": g_lr, "weight_decay": g_wd} for (g_lr, g_wd), ps in groups.items()], fused=fused)


class Trainer:
    """Self-supervised training loop: each dataset item is a pair of augmented views `(x1, x2)`
    of the same image, and the loss pulls `model(x1)[i]` towards `model(x2)[i]`."""

    def __init__(self, config: TrainConfig, device: torch.device | None = None):
        self.config = config
        torch.manual_seed(config.seed)
        self.device = device or get_device()
        model_kwargs = config.model_kwargs()
        if config.init_from:
            model_kwargs["pretrained"] = False
        self.model = XRayViTEncoder(**model_kwargs).to(self.device)
        if config.init_from:
            state = torch.load(config.init_from, map_location=self.device)
            self.model.load_state_dict(state.get("model", state))
            print(f"initialized model weights from {config.init_from} (epoch {state.get('epoch', '?')})")
        self.model.backbone.set_grad_checkpointing(config.grad_checkpointing)
        self.loss_fn = NTXentLoss(config.temperature)
        self.optimizer = build_optimizer(self.model, config.lr, config.weight_decay, config.backbone_lr_scale)
        self.amp = config.amp and self.device.type in ("cuda", "mps")
        # bf16 has fp32's range so it needs no loss scaling; fall back to fp16 + GradScaler on older GPUs
        bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.amp_dtype = torch.bfloat16 if bf16 else torch.float16
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp and not bf16)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        self.scheduler: LRScheduler | None = None
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.epoch = 0
        self.history: list[float] = []
        self.val_history: list[float] = []
        self.log: list[dict] = []  # one row per epoch, see `_write_log`
        self.log_started = False
        self.best_loss = float("inf")
        self.bad_epochs = 0

    def train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = torch.zeros((), device=self.device)
        bar = tqdm(loader, desc=f"epoch {self.epoch + 1}/{self.config.epochs}", leave=False)
        for step, (x1, x2) in enumerate(bar, 1):
            x = torch.cat([x1, x2]).to(self.device, non_blocking=True)
            with self._autocast():
                z1, z2 = self.model(x).chunk(2)
            # loss in fp32: the similarity / temperature logits overflow fp16
            loss = self.loss_fn(z1.float(), z2.float())

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.config.grad_clip:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None:
                self.scheduler.step()

            # .item() waits for the GPU to finish; doing it every step stalls the pipeline
            total += loss.detach()
            if step % 20 == 0:
                bar.set_postfix(loss=f"{total.item() / step:.4f}")
        return total.item() / max(1, len(loader))

    @torch.no_grad()
    def validate(self, dataset: Dataset) -> float:
        """Contrastive loss on held-out images. The random augmentations are re-seeded every call
        so each epoch is scored on the same pairs of views."""
        self.model.eval()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            # shuffled (same order every call): the file order puts images of the same patient in the same batch
            loader = self._loader(dataset, shuffle=True, generator=torch.Generator().manual_seed(self.config.seed))
            total, n = 0.0, 0
            for x1, x2 in loader:
                with self._autocast():
                    z1, z2 = self.model(torch.cat([x1, x2]).to(self.device, non_blocking=True)).chunk(2)
                total += self.loss_fn(z1.float(), z2.float()).item()
                n += 1
        return total / max(1, n)

    def _autocast(self) -> torch.autocast:
        return torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp)

    def _loader(self, dataset: Dataset, shuffle: bool, generator: torch.Generator | None = None) -> DataLoader:
        cfg = self.config
        # drop_last: BatchNorm in the head and the contrastive loss both break on a batch of 1
        return DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            drop_last=True,
            num_workers=cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=shuffle and generator is None and cfg.num_workers > 0,
            prefetch_factor=4 if cfg.num_workers > 0 else None,
            generator=generator,
        )

    def fit(
        self,
        dataset: Dataset,
        val_dataset: Dataset | None = None,
        resume_from: str | Path | None = None,
    ) -> list[float]:
        cfg = self.config
        loader = self._loader(dataset, shuffle=True)
        if len(loader) == 0:
            raise ValueError(f"dataset has {len(dataset)} samples, fewer than batch_size={cfg.batch_size}")

        steps = len(loader)
        self.scheduler = warmup_cosine(self.optimizer, cfg.epochs * steps, cfg.warmup_epochs * steps, cfg.min_lr_ratio)
        if resume_from is not None:
            self.load_checkpoint(resume_from)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (self.checkpoint_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

        if val_dataset is not None and len(self._loader(val_dataset, shuffle=False)) == 0:
            raise ValueError(f"validation set has {len(val_dataset)} samples, fewer than batch_size={cfg.batch_size}")

        print(f"loss of every epoch is logged to {self.checkpoint_dir / 'log.csv'}")
        while self.epoch < cfg.epochs:
            start = time.time()
            loss = self.train_one_epoch(loader)
            self.epoch += 1
            self.history.append(loss)
            lr = max(g["lr"] for g in self.optimizer.param_groups)
            msg = f"epoch {self.epoch:3d}/{cfg.epochs}  loss {loss:.4f}"
            monitored = loss
            if val_dataset is not None:
                monitored = self.validate(val_dataset)
                self.val_history.append(monitored)
                msg += f"  val_loss {monitored:.4f}"

            improved = monitored < self.best_loss - cfg.min_delta
            if improved:
                self.best_loss, self.bad_epochs = monitored, 0
            else:
                self.bad_epochs += 1
            self._write_log(loss, monitored if val_dataset is not None else None, lr, improved, time.time() - start)
            print(f"{msg}  lr {lr:.2e}" + ("  *best*" if improved else f"  (no improvement {self.bad_epochs}/{cfg.patience})"))

            self.save_checkpoint(self.checkpoint_dir / "last.pt")
            if improved:
                self.save_checkpoint(self.checkpoint_dir / "best.pt")
            if cfg.save_every and self.epoch % cfg.save_every == 0:
                self.save_checkpoint(self.checkpoint_dir / f"epoch_{self.epoch:03d}.pt")
            if cfg.patience is not None and self.bad_epochs >= cfg.patience:
                print(f"early stopping: no improvement for {cfg.patience} epochs, best loss {self.best_loss:.4f} in best.pt")
                break
        return self.history

    def _write_log(self, loss: float, val_loss: float | None, lr: float, best: bool, seconds: float) -> None:
        """Add this epoch to `<checkpoint_dir>/log.csv`. The file is started over at the first epoch of a run (including the
        earlier epochs of a resumed run), then appended to, so it can be followed with `tail -F`."""
        row = {
            "epoch": self.epoch,
            "loss": round(loss, 5),
            "val_loss": "" if val_loss is None else round(val_loss, 5),
            "lr": f"{lr:.3e}",
            "best": int(best),
            "seconds": round(seconds),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.log.append(row)
        rows = [row] if self.log_started else self.log
        with open(self.checkpoint_dir / "log.csv", "a" if self.log_started else "w", newline="") as f:
            writer = csv.DictWriter(f, LOG_FIELDS)
            if not self.log_started:
                writer.writeheader()
            writer.writerows(rows)
        self.log_started = True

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
                "val_history": self.val_history,
                "log": self.log,
                "best_loss": self.best_loss,
                "bad_epochs": self.bad_epochs,
            },
            path,
        )

    def _set_base_lrs(self, base_lrs: list[float]) -> None:
        """Switch to other base lrs (one per param group) at the scheduler's current position in the schedule."""
        if base_lrs == self.scheduler.base_lrs:
            return
        print(f"lr changed from the checkpoint's {max(self.scheduler.base_lrs):.2e} to {max(base_lrs):.2e}")
        self.scheduler.base_lrs = base_lrs
        lrs = [lr * f(self.scheduler.last_epoch) for lr, f in zip(base_lrs, self.scheduler.lr_lambdas)]
        for group, base_lr, lr in zip(self.optimizer.param_groups, base_lrs, lrs):
            group["initial_lr"], group["lr"] = base_lr, lr
        self.scheduler._last_lr = lrs

    def load_checkpoint(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        # the optimizer and scheduler states below contain the checkpoint's lr; keep this config's
        base_lrs = list(self.scheduler.base_lrs) if self.scheduler is not None else None
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state["scheduler"] is not None:
            self.scheduler.load_state_dict(state["scheduler"])
            self._set_base_lrs(base_lrs)
        if state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        self.epoch = state["epoch"]
        self.history = state["history"]
        self.val_history = state.get("val_history", [])
        # checkpoints from before the log existed only have the losses
        self.log = state.get("log") or [
            {"epoch": i, "loss": round(loss, 5), "val_loss": round(self.val_history[i - 1], 5) if i <= len(self.val_history) else ""}
            for i, loss in enumerate(self.history, 1)
        ]
        self.best_loss = state.get("best_loss", float("inf"))
        self.bad_epochs = state.get("bad_epochs", 0)


def train(
    config: TrainConfig | None = None,
    resume_from: str | Path | None = None,
    train_ids: Collection[str] | None = None,
    val_ids: Collection[str] | None = None,
) -> Trainer:
    """Contrastive (SimCLR) training of the encoder on the preprocessed NIH chest x-rays.
    `train_ids` / `val_ids` (NIH image ids) restrict training / early stopping to those images of `config.splits`;
    without `val_ids`, a random `val_fraction` of the training images is held out instead."""
    config = config or TrainConfig()
    data_dir = processed_path(config.data_dir)
    dataset = contrastive_dataset(data_dir, config.img_size, config.splits, image_ids=train_ids)
    val_dataset = None
    if val_ids is not None:
        val_dataset = contrastive_dataset(data_dir, config.img_size, config.splits, image_ids=val_ids)
    elif config.val_fraction > 0:
        n_val = round(len(dataset) * config.val_fraction)
        dataset, val_dataset = random_split(
            dataset, [len(dataset) - n_val, n_val], generator=torch.Generator().manual_seed(config.seed)
        )
    if val_dataset is not None:
        print(f"training on {len(dataset)} NIH images from split(s) {config.splits}, {len(val_dataset)} held out for early stopping")
    else:
        print(f"training on {len(dataset)} NIH images from split(s) {config.splits}")
    trainer = Trainer(config)
    trainer.fit(dataset, val_dataset, resume_from=resume_from)
    return trainer

if __name__ == "__main__":
    train()

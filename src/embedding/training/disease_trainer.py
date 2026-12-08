# supervised training of the per-disease models of `embedding.networks.disease` (designs 2 and 3) on the x-ray images
import csv
import hashlib
import json
import os
import time
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from embedding.data.xray import processed_path
from embedding.networks.disease import PerDiseaseViTs, SharedViTHeads, n_parameters, positive_weight
from embedding.networks.inference import get_device
from embedding.evaluation.plot import load_nih_labels
from embedding.evaluation.probe import FINDINGS, finding_matrix, mean_auc
from embedding.training.scheduler import warmup_cosine
from embedding.data.augmentation import contrastive_augment, eval_transform
from embedding.data.loader import XRayDataset

DESIGNS = ("shared", "separate")
DEFAULT_MODEL = "vit_small_patch16_224.dino"  # the ViT of checkpoints/best.pt
LOG_FIELDS = ("epoch", "loss", "val_auc", "lr", "best", "seconds", "finished_at")
# settings that can change between an interrupted run and its continuation (they don't change what is learned)
_FREE_SETTINGS = ("patience", "min_delta", "num_workers")


@dataclass
class DiseaseTrainConfig:
    # "shared": one ViT + 14 heads (design 2); "separate": 14 small ViTs from scratch, one per finding (design 3)
    design: str = "shared"
    # the findings to learn, by name from `FINDINGS`, e.g. ("Infiltration",) for one head on one disease; None = all 14
    findings: tuple[str, ...] | None = None
    init_from: str | None = "checkpoints/best.pt"  # shared only: the self-supervised ViT to start from (None = DINO)
    # shared, with init_from None only: the pretrained DINO ViT to start from (timm name). The default cuts a 224 x 224
    # x-ray into a 14 x 14 grid of 16-pixel patches; "vit_small_patch8_224.dino" into a 28 x 28 grid of 8-pixel patches
    model_name: str = DEFAULT_MODEL
    head_dim: int = 8  # numbers per finding in the embedding; the 14 * head_dim together go to k-means
    # separate only: size of each small ViT. The defaults give 1.57M parameters each, 22.0M for the 14 together,
    # about the 21.5M of the one ViT-S of "shared"
    small_embed_dim: int = 144
    small_depth: int = 6
    small_num_heads: int = 4
    drop_path: float = 0.1

    data_dir: str = "data"  # the folder given to `prepare_nih`
    img_size: int = 224
    min_crop_scale: float = 0.7  # augmentation of the training images, as in the self-supervised training
    max_blur_sigma: float = 1.0

    # best.pt = the epoch with the highest mean AUC of the findings on the validation images; training stops when it
    # hasn't improved by `min_delta` for `patience` epochs. Rare findings count more in the loss (see `positive_weight`)
    epochs: int = 40
    patience: int | None = 6
    min_delta: float = 1e-3
    batch_size: int = 128
    lr: float = 3e-4
    backbone_lr_scale: float = 0.1  # shared: the pretrained ViT learns 10x slower than the heads; separate: not used
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    min_lr_ratio: float = 0.01
    grad_clip: float | None = 1.0
    amp: bool = True
    num_workers: int = field(default_factory=lambda: min(8, max(0, (os.cpu_count() or 1) - 2)))
    seed: int = 0
    checkpoint_dir: str = "checkpoints/disease_shared"
    # prefix of the file names in checkpoint_dir, so they can't be mixed up with other checkpoints: "supervised" gives
    # supervised_best.pt, supervised_last.pt, supervised_log.csv, supervised_config.json; "" gives best.pt, last.pt, ...
    name: str = ""

    def __post_init__(self):
        if self.init_from is not None and self.model_name != DEFAULT_MODEL:
            raise ValueError(f"model_name={self.model_name!r} needs init_from=None: {self.init_from} already sets the ViT")
        if self.findings is not None:
            self.findings = tuple(self.findings)  # a list (e.g. from config.json) means the same run
            unknown = [f for f in self.findings if f not in FINDINGS]
            if unknown or not self.findings:
                raise ValueError(f"findings must be names from {FINDINGS}, not {unknown or 'none'}")


def learned_findings(cfg: DiseaseTrainConfig) -> list[str]:
    """The findings the model of `cfg` learns, in the order of its outputs: `cfg.findings`, or all 14 of `FINDINGS`."""
    return list(cfg.findings) if cfg.findings else list(FINDINGS)


class LabelledXRays(XRayDataset):
    """Preprocessed x-rays with their finding labels: items are (image, (n,) 0/1), one column per finding of `columns`
    (default: the 14 of `FINDINGS`, in that order)."""

    def __init__(self, data_dir, transform, image_ids: Collection[str], findings: pd.Series, columns: Sequence[str] | None = None):
        super().__init__(processed_path(data_dir), transform, image_ids=image_ids)
        y = finding_matrix(findings.loc[self.metadata.image_id])
        self.y = torch.from_numpy(y if columns is None else y[:, [FINDINGS.index(c) for c in columns]])

    def __getitem__(self, i: int):
        return self.transform(self.load(i)), self.y[i]


def build_model(cfg: DiseaseTrainConfig, pretrained: bool = True, encoder_kwargs: dict | None = None) -> nn.Module:
    """The model of `cfg`, with one head per finding of `learned_findings(cfg)`, whose names it keeps in `.findings`."""
    findings = learned_findings(cfg)
    if cfg.design == "shared":
        init_from = cfg.init_from if pretrained else None
        if encoder_kwargs is None and cfg.init_from is None:
            encoder_kwargs = {"model_name": cfg.model_name}  # saved with the model, so it is rebuilt with the same ViT
        # the ViT is built for img_size (e.g. 448: a 28 x 28 grid of 16-pixel patches), not for 224 with every input shrunk
        encoder_kwargs = {**(encoder_kwargs or {}), "img_size": cfg.img_size}
        model = SharedViTHeads(init_from, cfg.head_dim, cfg.drop_path, pretrained=pretrained, encoder_kwargs=encoder_kwargs,
                               n_findings=len(findings))
    elif cfg.design == "separate":
        model = PerDiseaseViTs(cfg.head_dim, cfg.small_embed_dim, cfg.small_depth, cfg.small_num_heads, cfg.img_size,
                               cfg.drop_path, n_findings=len(findings))
    else:
        raise ValueError(f"design must be one of {DESIGNS}, not {cfg.design!r}")
    model.findings = findings
    return model


def build_optimizer(model: nn.Module, cfg: DiseaseTrainConfig) -> torch.optim.AdamW:
    """AdamW; the pretrained ViT of "shared" gets lr * backbone_lr_scale; no weight decay on biases, norms, position
    embeddings and CLS tokens."""
    backbone = {id(p) for p in model.backbone_parameters()} if cfg.design == "shared" else set()
    groups: dict[tuple[float, float], list] = {}
    for name, p in model.named_parameters():
        lr = cfg.lr * cfg.backbone_lr_scale if id(p) in backbone else cfg.lr
        wd = 0.0 if p.ndim <= 1 or name.endswith(("pos_embed", "cls_token")) else cfg.weight_decay
        groups.setdefault((lr, wd), []).append(p)
    return torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()])


@torch.no_grad()
def predict(model: nn.Module, dataset, batch_size: int = 128, num_workers: int = 0, amp: bool = True, features: bool = False):
    """(embeddings (N, n * head_dim), probabilities (N, n), labels) of every image of `dataset`, for the model's n
    findings. With
    `features` (one shared ViT only, `SharedViTHeads`), first the ViT's own output too: (N, 384), L2-normalized like
    `embed_split`'s embeddings."""
    if features and not hasattr(model, "encoder"):
        raise ValueError("features=True needs a model with one shared ViT (design 'shared')")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == "cuda")
    feats, embs, probs, ys = [], [], [], []
    for x, y in loader:
        with _autocast(device, amp):
            x = x.to(device, non_blocking=True)
            if features:
                h = model.encoder.encode(x)
                z, logits = model.heads(h)
                feats.append(F.normalize(h.float(), dim=-1).cpu())
            else:
                z, logits = model(x)
        embs.append(z.float().cpu())
        probs.append(torch.sigmoid(logits.float()).cpu())
        ys.append(y)
    model.train(was_training)
    out = torch.cat(embs).numpy(), torch.cat(probs).numpy(), torch.cat(ys).numpy()
    return (torch.cat(feats).numpy(), *out) if features else out


def _autocast(device: torch.device, enabled: bool) -> torch.autocast:
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=enabled and device.type == "cuda")


def checkpoint_file(cfg: DiseaseTrainConfig, file: str) -> Path:
    """Where the run of `cfg` keeps `file` ("best.pt", "last.pt", "log.csv" or "config.json"), with `cfg.name` as prefix."""
    return Path(cfg.checkpoint_dir) / (f"{cfg.name}_{file}" if cfg.name else file)


def _run_settings(config: dict) -> dict:
    """The settings that define a run (all but `_FREE_SETTINGS`), with the defaults of settings added since it was saved."""
    return {k: v for k, v in asdict(DiseaseTrainConfig(**config)).items() if k not in _FREE_SETTINGS}


def _ids_digest(ids: Collection[str]) -> str:
    return hashlib.sha1("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def train_disease_model(cfg: DiseaseTrainConfig, train_ids: Collection[str], val_ids: Collection[str]) -> nn.Module:
    """Train design `cfg.design` on the x-rays `train_ids` (with their labels), choosing best.pt on `val_ids` (other
    patients). Writes best.pt, last.pt, config.json and log.csv to `cfg.checkpoint_dir` (named with the prefix
    `cfg.name`, see `checkpoint_file`); returns the model of best.pt.

    Safe to run again: if `cfg.checkpoint_dir` holds a finished run of the same settings and images, it only loads its
    best.pt; if the run was interrupted, it continues from last.pt (the end of its last full epoch). A run with other
    settings or images there is an error, so nothing is overwritten by mistake: give another `checkpoint_dir`."""
    if cfg.design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, not {cfg.design!r}")
    device = get_device()
    out = Path(cfg.checkpoint_dir)
    best_file, last_file, log_file = (checkpoint_file(cfg, f) for f in ("best.pt", "last.pt", "log.csv"))
    run = {"config": _run_settings(asdict(cfg)), "train_ids": _ids_digest(train_ids), "val_ids": _ids_digest(val_ids)}
    state = None
    if last_file.exists():
        state = torch.load(last_file, map_location="cpu")
        saved = dict(state.get("run", {}))
        if "config" in saved:
            saved["config"] = _run_settings(saved["config"])
        if saved != run:
            changed = [k for k in run["config"] if saved.get("config", {}).get(k) != run["config"][k]]
            changed += [k for k in ("train_ids", "val_ids") if saved.get(k) != run[k]]
            raise ValueError(f"{out} holds a run with other settings or images ({', '.join(changed)}): "
                             f"give another checkpoint_dir, or delete {out} to start over")
        if state["finished"]:
            print(f"{out} is already trained ({state['finished']}, best val_auc {state['best']:.4f}): loading "
                  f"{best_file.name}. Delete {out} to train again.")
            return load_disease_model(best_file, device)

    findings, learned = load_nih_labels(cfg.data_dir).set_index("image_id").findings, learned_findings(cfg)
    train_ds = LabelledXRays(cfg.data_dir, contrastive_augment(cfg.img_size, cfg.min_crop_scale, cfg.max_blur_sigma), train_ids,
                             findings, learned)
    val_ds = LabelledXRays(cfg.data_dir, eval_transform(cfg.img_size), val_ids, findings, learned)

    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, num_workers=cfg.num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=cfg.num_workers > 0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weight(train_ds.y.numpy()).to(device))
    optimizer = build_optimizer(model, cfg)
    scheduler = warmup_cosine(optimizer, cfg.epochs * len(loader), cfg.warmup_epochs * len(loader), cfg.min_lr_ratio)
    # float16 (GPUs without bfloat16) needs loss scaling; bfloat16 and float32 don't
    scaler = torch.amp.GradScaler(enabled=cfg.amp and device.type == "cuda" and not torch.cuda.is_bf16_supported())

    out.mkdir(parents=True, exist_ok=True)
    checkpoint_file(cfg, "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    first, best, bad = 1, -1.0, 0
    if state is None:
        with open(log_file, "w", newline="") as f:
            csv.DictWriter(f, LOG_FIELDS).writeheader()
    else:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first, best, bad = state["epoch"] + 1, state["best"], state["bad"]
        log = pd.read_csv(log_file)  # drop any row of an epoch that is redone
        log[log.epoch < first].to_csv(log_file, index=False)
        print(f"continuing the interrupted run in {out} from epoch {first} (best val_auc so far {best:.4f})")
    print(f"design {cfg.design!r}: {n_parameters(model) / 1e6:.2f}M parameters; training on {len(train_ds):,} x-rays, "
          f"{best_file.name} by the " + (f"AUC of {learned[0]}" if len(learned) == 1 else f"mean AUC of the {len(learned)} findings")
          + f" on {len(val_ds):,} validation x-rays; "
          f"every epoch is logged to {log_file}")

    for epoch in range(first, cfg.epochs + 1):
        torch.manual_seed(cfg.seed + epoch)  # the same shuffling and augmentation whether or not the run was resumed
        start, total = time.time(), torch.zeros((), device=device)
        model.train()
        for x, y in tqdm(loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False):
            with _autocast(device, cfg.amp):
                _, logits = model(x.to(device, non_blocking=True))
            loss = loss_fn(logits.float(), y.to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.detach()
        loss = total.item() / len(loader)
        _, probs, ys = predict(model, val_ds, cfg.batch_size, cfg.num_workers, cfg.amp)
        val_auc = mean_auc(ys, probs)
        improved = val_auc > best + cfg.min_delta
        best, bad = (val_auc, 0) if improved else (best, bad + 1)
        lr = max(g["lr"] for g in optimizer.param_groups)
        finished = None
        if cfg.patience is not None and bad >= cfg.patience:
            finished = f"stopped early at epoch {epoch}"
        elif epoch == cfg.epochs:
            finished = f"all {cfg.epochs} epochs"

        model_state = {"model": model.state_dict(), "config": asdict(cfg), "epoch": epoch, "val_auc": val_auc,
                       "encoder_kwargs": getattr(model, "encoder_kwargs", None)}
        if improved:
            torch.save(model_state, best_file)
        # last.pt: everything needed to continue, written after best.pt so a finished last.pt always has its best.pt
        torch.save({**model_state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "best": best, "bad": bad, "finished": finished, "run": run},
                   last_file)
        with open(log_file, "a", newline="") as f:
            csv.DictWriter(f, LOG_FIELDS).writerow({
                "epoch": epoch, "loss": round(loss, 5), "val_auc": round(val_auc, 5), "lr": f"{lr:.3e}", "best": int(improved),
                "seconds": round(time.time() - start), "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        print(f"epoch {epoch:3d}/{cfg.epochs}  loss {loss:.4f}  val_auc {val_auc:.4f}  lr {lr:.2e}  "
              f"{time.time() - start:.0f}s" + ("  *best*" if improved else f"  (no improvement {bad}/{cfg.patience})"))
        if finished:
            print(f"done ({finished}): best val_auc {best:.4f} in {best_file}")
            break
    return load_disease_model(best_file, device)


def load_disease_model(path: str | Path, device: torch.device | None = None) -> nn.Module:
    """The model saved by `train_disease_model` (best.pt or last.pt), in eval mode."""
    state = torch.load(path, map_location="cpu")
    cfg = DiseaseTrainConfig(**state["config"])
    model = build_model(cfg, pretrained=False, encoder_kwargs=state.get("encoder_kwargs"))
    model.load_state_dict(state["model"])
    return model.to(device or get_device()).eval()


def encode_disease(model: nn.Module, data_dir: str | Path, image_ids: Collection[str], batch_size: int = 128,
                   num_workers: int = 8, features: bool = False) -> tuple:
    """(embeddings (N, n * head_dim) for k-means, probabilities (N, n), metadata with labels) of the x-rays `image_ids`,
    un-augmented, for the model's n findings (`model.findings`; 14 for models saved before it existed). The metadata rows are in the same order as the arrays, like `embed_split`. With `features` (design
    'shared' only), first the ViT's own 384 numbers, L2-normalized: (features, embeddings, probabilities, metadata)."""
    findings = load_nih_labels(data_dir).set_index("image_id")
    ds = LabelledXRays(data_dir, eval_transform(model.img_size), image_ids, findings.findings, getattr(model, "findings", None))
    out = predict(model, ds, batch_size, num_workers, features=features)
    meta = ds.metadata.merge(findings.reset_index(), on="image_id", how="left")
    return (*out[:-1], meta)

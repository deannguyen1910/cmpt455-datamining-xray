# domain-adversarial network (lecture 07, [Ganin et al. 2016]) on frozen embeddings: a small feature extractor learns a
# representation from which the 14 findings of the labelled source x-rays can be predicted, while a domain classifier
# behind a gradient reversal layer tries to tell source from target x-rays, so the representation learns to hide the domain
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from embedding.evaluation.probe import mean_auc


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class DANN(nn.Module):
    """feature extractor G (in -> hidden -> dim), disease classifier C (dim -> n findings), domain classifier D (dim ->
    hidden -> 1) behind the gradient reversal layer: D learns to predict the domain, G receives D's gradient reversed
    (times lambda), so it learns features that make the domain hard to predict."""

    def __init__(self, in_dim: int, dim: int = 64, hidden: int = 256, n_findings: int = 14, dropout: float = 0.2):
        super().__init__()
        self.G = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.ReLU())
        self.C = nn.Linear(dim, n_findings)
        self.D = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, lam: float = 0.0):
        h = self.G(x)
        return h, self.C(h), self.D(_Reverse.apply(h, lam)).squeeze(-1)


@dataclass
class DANNConfig:
    lam: float = 1.0  # weight of the reversed domain gradient (0 = no adaptation: the source-only model)
    dim: int = 64
    hidden: int = 256
    epochs: int = 30
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0


def train_dann(x_source, y_source, x_target, x_val, y_val, cfg: DANNConfig, device=None, log=None):
    """Train on labelled source x-rays (`x_source`, (N, 14) `y_source`) and unlabelled target ones (`x_target`); keep the
    epoch with the best mean AUC on the labelled source validation x-rays (`x_val`, `y_val`; no target label is used).
    lambda rises from 0 to `cfg.lam` over training (2 / (1 + exp(-10 p)) - 1, p = share of training done), as in DANN.
    Returns the model (eval mode) and its history."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    xs, ys, xt, xv = t(x_source), t(y_source), t(x_target), t(x_val)
    model = DANN(xs.shape[1], cfg.dim, cfg.hidden, ys.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pos = ys.mean(0).clamp(min=1e-4)
    bce_y = nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos).sqrt())  # rarer findings count more (softened)
    bce_d = nn.BCEWithLogitsLoss()
    steps = int(np.ceil(len(xs) / cfg.batch_size))
    best, best_state, history = -1.0, None, []
    for epoch in range(cfg.epochs):
        model.train()
        order = torch.as_tensor(rng.permutation(len(xs)), device=device)
        tot = {"disease loss": 0.0, "domain loss": 0.0, "domain accuracy": 0.0}
        for s in range(steps):
            p = (epoch * steps + s) / (cfg.epochs * steps)
            lam = cfg.lam * (2 / (1 + np.exp(-10 * p)) - 1)
            i = order[s * cfg.batch_size:(s + 1) * cfg.batch_size]
            j = torch.as_tensor(rng.integers(0, len(xt), len(i)), device=device)
            _, logits, d_src = model(xs[i], lam)
            _, _, d_tgt = model(xt[j], lam)
            d = torch.cat([d_src, d_tgt])
            dom = torch.cat([torch.zeros_like(d_src), torch.ones_like(d_tgt)])
            loss_y, loss_d = bce_y(logits, ys[i]), bce_d(d, dom)
            opt.zero_grad()
            (loss_y + loss_d).backward()  # D minimizes loss_d; through the reversal, G maximizes it (times lambda)
            opt.step()
            tot["disease loss"] += loss_y.item() / steps
            tot["domain loss"] += loss_d.item() / steps
            tot["domain accuracy"] += ((d > 0).float() == dom).float().mean().item() / steps
        val_auc = mean_auc(np.asarray(y_val), predict_dann(model, xv)[1])
        history.append({"epoch": epoch + 1, "lambda": lam, **tot, "source val AUC": val_auc})
        if val_auc > best:
            best, best_state = val_auc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, history


@torch.no_grad()
def predict_dann(model: DANN, x, batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """(representation (N, dim), probabilities of the 14 findings (N, 14)) of the vectors `x`."""
    model.eval()
    device = next(model.parameters()).device
    x = x.to(device, torch.float32) if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    hs, ps = [], []
    for i in range(0, len(x), batch):
        h, logits, _ = model(x[i:i + batch])
        hs.append(h.cpu())
        ps.append(torch.sigmoid(logits).cpu())
    return torch.cat(hs).numpy(), torch.cat(ps).numpy()

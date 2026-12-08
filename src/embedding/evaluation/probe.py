# probes: how well the embedding separates the 14 findings, scored by AUC. `Probe` computes both after every training epoch
# (TrainConfig.select_by picks which one chooses best.pt); `probe_table` gives them per finding for a final evaluation
# - kNN: measures distances, the same thing k-means uses
# - linear: can use small directions of the embedding that k-means never sees, so a high linear AUC with a low kNN AUC
#   means the findings are there but buried (e.g. under view)
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from embedding.networks.network import XRayViTEncoder
from embedding.evaluation.plot import load_nih_labels
from embedding.data.loader import eval_dataset

FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis", "Hernia",
            "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"]


def knn_scores(
    reference: torch.Tensor, reference_y: torch.Tensor, query: torch.Tensor, k: int = 20, temperature: float = 0.07
) -> torch.Tensor:
    """(N_query, n_labels): for every query embedding, the share of its `k` nearest reference images (cosine similarity)
    that have each label. Closer neighbours count more (weight exp(similarity / temperature), as in DINO's kNN)."""
    out = []
    for chunk in query.split(1024):
        sim, idx = (chunk @ reference.T).topk(k, dim=1)
        w = (sim / temperature).exp()
        out.append((w.unsqueeze(-1) * reference_y[idx]).sum(1) / w.sum(1, keepdim=True))
    return torch.cat(out)


def finding_matrix(findings: pd.Series | np.ndarray) -> np.ndarray:
    """(N, 14) 0/1 matrix, one column per finding in `FINDINGS`, from NIH label strings such as "Effusion|Mass"."""
    return pd.Series(np.asarray(findings)).str.get_dummies("|").reindex(columns=FINDINGS, fill_value=0).to_numpy(np.float32, copy=True)


def per_finding_auc(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """AUC of every label (column); NaN for a label with only one class in `y`."""
    return np.array([roc_auc_score(y[:, j], scores[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan for j in range(y.shape[1])])


def mean_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Mean over the labels (columns) of the AUC; labels with only one class in `y` are skipped."""
    aucs = per_finding_auc(y, scores)
    return float(np.nanmean(aucs)) if np.isfinite(aucs).any() else float("nan")


def jaccard(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per x-ray, partial credit for a predicted set of findings: findings in both / findings in either.
    True {A, B} and predicted {B, C}: 1/3. Both "No Finding" (no findings at all): 1. `y_*` are (N, 14) 0/1."""
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    both, either = (y_true & y_pred).sum(axis=1), (y_true | y_pred).sum(axis=1)
    return np.where(either == 0, 1.0, both / np.maximum(either, 1))


def per_finding_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per finding (column) of yes/no predictions: (share of the x-rays with it predicted yes + share of those without it
    predicted no) / 2. 0.5 = chance, whatever the finding's rarity; NaN for a finding no x-ray has."""
    y, p = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    found = (y & p).sum(axis=0) / np.maximum(y.sum(axis=0), 1)
    cleared = (~y & ~p).sum(axis=0) / np.maximum((~y).sum(axis=0), 1)
    return np.where(y.sum(axis=0) > 0, (found + cleared) / 2, np.nan)


def set_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Scores of predicted sets of findings (N, 14) 0/1 against the true sets:
    - Jaccard: mean of `jaccard` over the x-rays (partial credit)
    - exact match: share of x-rays whose predicted set is exactly right (all or nothing)
    - mean F1 of the 14 findings: per finding, F1 of its yes/no predictions (balance of precision and recall), averaged;
      a finding that is never predicted gets 0"""
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp = (y_true & y_pred).sum(axis=0)
    f1 = 2 * tp / np.maximum(y_true.sum(axis=0) + y_pred.sum(axis=0), 1)
    return {
        "Jaccard": float(jaccard(y_true, y_pred).mean()),
        "exact match": float((y_true == y_pred).all(axis=1).mean()),
        "mean F1 of the 14 findings": float(f1.mean()),
    }


def linear_probe_scores(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, C: float = 0.1) -> np.ndarray:
    """(N_test, n_labels): probability of each label from a logistic regression fitted per label on the training
    embeddings (standardized first). `C` is the inverse regularization strength: smaller = simpler model, which matters
    for rare findings (Hernia has a few dozen images in 20,000). To tune it, compare a few values on validation
    images and report the test split with the chosen one. A label with one class in `y_train` gets a constant score."""
    out = np.full((len(x_test), y_train.shape[1]), np.nan, dtype=np.float32)
    for j in range(y_train.shape[1]):
        if 0 < y_train[:, j].sum() < len(y_train):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            out[:, j] = clf.fit(x_train, y_train[:, j]).predict_proba(x_test)[:, 1]
        else:
            out[:, j] = y_train[0, j]
    return out


def probe_table(
    x_train: np.ndarray,
    findings_train: pd.Series | np.ndarray,
    x_test: np.ndarray,
    findings_test: pd.Series | np.ndarray,
    k: int = 20,
    C: float = 0.1,
) -> pd.DataFrame:
    """kNN and linear-probe AUC of every finding, plus their mean, for embeddings from `embed_split` (length 1).
    `findings_*` are the NIH label strings (the `findings` column of `embed_split`'s metadata). The training and test
    images must come from different patients.

        (x_train, m_train), (x_test, m_test) = embed_split(...), embed_split(...)
        probe_table(x_train, m_train.findings, x_test, m_test.findings)
    """
    y_train, y_test = finding_matrix(findings_train), finding_matrix(findings_test)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    knn = knn_scores(*(torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x_train, y_train, x_test)), k=k)
    table = pd.DataFrame({
        "kNN AUC": per_finding_auc(y_test, knn.cpu().numpy()),
        "linear AUC": per_finding_auc(y_test, linear_probe_scores(x_train, y_train, x_test, C)),
        "test images with it": y_test.sum(axis=0).astype(int),
    }, index=FINDINGS)
    table.loc["mean of the 14"] = [table["kNN AUC"].mean(), table["linear AUC"].mean(), np.nan]
    return table


class Probe:
    """Mean AUC of the 14 findings (or only of `findings`, e.g. ["Infiltration"]) on validation images, from labelled
    training images (`reference`), two ways:
    - "knn_auc": each validation image scored by its `k` nearest reference images (`knn_scores`). Distances, as k-means uses
    - "linear_auc": a logistic regression per finding fitted on the reference images (`linear_probe_scores`, with `C`)

    The labels are only used to score the embedding, never in training. Reference and validation images must come from
    different patients: otherwise the nearest neighbour of an x-ray is often the same patient's other x-ray.
    """

    def __init__(
        self,
        data_dir: str | Path,
        reference_ids: Collection[str],
        val_ids: Collection[str],
        img_size: int = 224,
        k: int = 20,
        C: float = 0.1,
        batch_size: int = 256,
        num_workers: int = 0,
        findings: Sequence[str] | None = None,
    ):
        columns = list(range(len(FINDINGS))) if findings is None else [FINDINGS.index(f) for f in findings]
        labels = load_nih_labels(data_dir).set_index("image_id").findings
        processed = Path(data_dir).expanduser() / "processed"
        self.reference = eval_dataset(processed, img_size, image_ids=reference_ids)
        self.val = eval_dataset(processed, img_size, image_ids=val_ids)
        self.reference_y = finding_matrix(labels.loc[self.reference.metadata.image_id])[:, columns]
        self.val_y = finding_matrix(labels.loc[self.val.metadata.image_id])[:, columns]
        self.k, self.C, self.batch_size, self.num_workers = k, C, batch_size, num_workers

    @torch.no_grad()
    def encode(self, model: XRayViTEncoder, dataset, autocast: torch.autocast) -> torch.Tensor:
        """Backbone embeddings (length 1), as used for k-means; the projection head is not used."""
        device = next(model.parameters()).device
        loader = DataLoader(dataset, batch_size=self.batch_size, num_workers=self.num_workers, pin_memory=device.type == "cuda")
        out = []
        for x in loader:
            with autocast:
                out.append(model.encode(x.to(device, non_blocking=True), normalize=True).float())
        return torch.cat(out)

    @torch.no_grad()
    def score(self, model: XRayViTEncoder, autocast: torch.autocast | None = None) -> dict[str, float]:
        """{"knn_auc": ..., "linear_auc": ...} of the model's embeddings, both from the same encoded images."""
        was_training = model.training
        model.eval()
        autocast = autocast or torch.autocast("cpu", enabled=False)
        reference = self.encode(model, self.reference, autocast)
        val = self.encode(model, self.val, autocast)
        model.train(was_training)
        reference_y = torch.from_numpy(self.reference_y).to(reference.device)
        knn = knn_scores(reference, reference_y, val, self.k).cpu().numpy()
        linear = linear_probe_scores(reference.cpu().numpy(), self.reference_y, val.cpu().numpy(), self.C)
        return {"knn_auc": mean_auc(self.val_y, knn), "linear_auc": mean_auc(self.val_y, linear)}

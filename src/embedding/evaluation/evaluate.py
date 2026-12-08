# final models: metrics and figures from (N, 14) finding scores and (N, 16) class shares
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_curve

from embedding.evaluation.probe import FINDINGS, finding_matrix, per_finding_auc, per_finding_balanced_accuracy

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#7d5fd1"]
GRAY, GRID = "#9c9c9c", "#e5e5e5"


def mean_auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(np.nanmean(per_finding_auc(y, scores)))


class Evaluation:
    """Labels of every split (`meta[split]`) and the metrics. Yes/no answer: score above the training prevalence."""

    def __init__(self, meta: dict):
        self.meta = meta
        self.y = {split: finding_matrix(m.findings) for split, m in meta.items()}
        self.prevalence = self.y["train"].mean(axis=0)
        self.classes = np.array(sorted(meta["train"].finding.unique()))
        self.prior = meta["train"].finding.value_counts(normalize=True).reindex(self.classes).to_numpy()

    def metrics(self, scores: np.ndarray, shares: np.ndarray, split: str) -> dict:
        y, true = self.y[split], self.meta[split].finding.to_numpy()
        pred = self.classes[shares.argmax(axis=1)]
        over = self.classes[(shares / self.prior).argmax(axis=1)]
        return {"mean AUC of the 14 findings": mean_auc(y, scores),
                "balanced accuracy per disease": float(np.nanmean(per_finding_balanced_accuracy(y, scores > self.prevalence))),
                "accuracy (16 classes)": accuracy_score(true, pred),
                "balanced accuracy (16 classes)": balanced_accuracy_score(true, pred),
                "balanced accuracy (16 classes, over-represented)": balanced_accuracy_score(true, over)}

    def bootstrap_mean_auc(self, scores: np.ndarray, split: str = "test", n_boot: int = 200, seed: int = 0) -> np.ndarray:
        """Mean AUC on resamples of patients."""
        patients = self.meta[split].patient_id.to_numpy()
        groups = pd.Series(np.arange(len(patients))).groupby(patients).indices
        ids = np.array(list(groups))
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_boot):
            rows = np.concatenate([groups[p] for p in rng.choice(ids, len(ids), replace=True)])
            out.append(mean_auc(self.y[split][rows], scores[rows]))
        return np.array(out)

    def results(self, scores: dict, shares: dict, n_boot: int = 200) -> pd.DataFrame:
        """Validation and test metrics, with the 95% interval of the test mean AUC."""
        table = pd.DataFrame({"validation": self.metrics(scores["val"], shares["val"], "val"),
                              "test": self.metrics(scores["test"], shares["test"], "test")})
        boot = self.bootstrap_mean_auc(scores["test"], "test", n_boot)
        table.loc["mean AUC, 95% interval low", "test"] = np.quantile(boot, 0.025)
        table.loc["mean AUC, 95% interval high", "test"] = np.quantile(boot, 0.975)
        return table

    def describe(self, results: pd.DataFrame) -> str:
        r = results["test"]
        no_finding = (self.meta["test"].finding == "No Finding").mean()
        return (f"test mean AUC {r['mean AUC of the 14 findings']:.4f} (95% interval {r['mean AUC, 95% interval low']:.4f} "
                f"to {r['mean AUC, 95% interval high']:.4f}); balanced accuracy per disease "
                f"{r['balanced accuracy per disease']:.1%}; 16 classes: accuracy {r['accuracy (16 classes)']:.1%} "
                f"(always 'No Finding': {no_finding:.1%}), balanced accuracy {r['balanced accuracy (16 classes)']:.1%}, "
                f"over-represented {r['balanced accuracy (16 classes, over-represented)']:.1%}")

    def per_finding(self, scores: np.ndarray, split: str = "test") -> pd.DataFrame:
        y, yes = self.y[split].astype(bool), scores > self.prevalence
        table = pd.DataFrame({
            "AUC": per_finding_auc(self.y[split], scores),
            "sensitivity": (yes & y).sum(axis=0) / y.sum(axis=0),
            "specificity": (~yes & ~y).sum(axis=0) / (~y).sum(axis=0),
            f"{split} x-rays with it": y.sum(axis=0),
            "training x-rays with it": self.y["train"].sum(axis=0),
        }, index=FINDINGS)
        table["balanced accuracy"] = (table.sensitivity + table.specificity) / 2
        table.loc["mean of the 14"] = table.mean()
        return table

    def confusion(self, scores: np.ndarray, split: str = "test") -> pd.DataFrame:
        y, yes = self.y[split].astype(bool), scores > self.prevalence
        return pd.DataFrame({"found": (yes & y).sum(axis=0), "missed": (~yes & y).sum(axis=0),
                             "false alarm": (yes & ~y).sum(axis=0), "cleared": (~yes & ~y).sum(axis=0)}, index=FINDINGS)


def style_percent(table: pd.DataFrame):
    rates = [c for c in table if c in ("sensitivity", "specificity", "balanced accuracy")]
    counts = [c for c in table if c.endswith("with it")]
    return table.style.format("{:.3f}", subset=["AUC"]).format("{:.1%}", subset=rates).format("{:,.0f}", subset=counts)


# ---------------------------------------------------------------------------------------------------- figures

def _save(fig, file, dpi):
    if file is not None:
        fig.savefig(Path(file), dpi=dpi)
    return fig


def _tidy(ax, grid_axis="both"):
    ax.grid(axis=grid_axis, color=GRID)
    ax.spines[["top", "right"]].set_visible(False)


def plot_training(curves: dict, file=None):
    """{label: a run's log.csv table}."""
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for (label, curve), color in zip(curves.items(), COLORS):
        best = curve.loc[curve.val_auc.idxmax()]
        ax.plot(curve.epoch, curve.val_auc, lw=2, color=color, marker="o", ms=4,
                label=f"{label}: best {best.val_auc:.4f} (epoch {best.epoch:.0f} of {curve.epoch.max():.0f})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(title="Fine-tuning: validation mean AUC", xlabel="epoch", ylabel="mean AUC")
    _tidy(ax, "y")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, file, 90)


def plot_choose_k(table: pd.DataFrame, k_best: int, by: str, tol: float, file=None):
    best = table[by].max()
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.plot(table.index, table[by], marker="o", lw=2, color=COLORS[0])
    ax.axhspan(best - tol, best, color=COLORS[0], alpha=0.1, label=f"within {tol} of the best")
    ax.axvline(k_best, color=COLORS[1], ls="--", lw=1.5, label=f"chosen k = {k_best}")
    ax.set(xscale="log", xlabel="number of clusters k", ylabel=f"validation {by}", title="Choosing k")
    ax.set_xticks(table.index, [str(k) for k in table.index])
    _tidy(ax)
    ax.legend(fontsize=8)
    return _save(fig, file, 90)


def plot_soft_grid(grid: pd.DataFrame, k: int, chosen: tuple, by: str, file=None):
    hard = grid.query("`n nearest` == 1")[by].iloc[0]
    heat = grid.query("`n nearest` > 1").pivot(index="n nearest", columns="temperature", values=by)
    values = heat.to_numpy()
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    im = ax.imshow(values, cmap="Blues", aspect="auto")
    for i, n in enumerate(heat.index):
        for j, t in enumerate(heat.columns):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if values[i, j] > values.mean() else "black",
                    fontweight="bold" if (n, t) == chosen else "normal")
    ax.set_xticks(range(len(heat.columns)), [f"{t:g}" for t in heat.columns])
    ax.set_yticks(range(len(heat.index)), heat.index)
    ax.set(xlabel="temperature", ylabel="n nearest clusters", title=f"Validation {by}, k = {k} (hard: {hard:.3f})")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, file, 90)


def plot_per_finding(per_finding: pd.DataFrame, name: str, file=None):
    pf = per_finding.loc[FINDINGS].sort_values("AUC")
    mean = per_finding.loc["mean of the 14", "AUC"]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.barh(pf.index, pf.AUC, color=COLORS[0])
    ax.axvline(0.5, color=GRAY, ls="--", lw=1, label="chance (0.5)")
    ax.axvline(mean, color=COLORS[1], lw=1.5, label=f"mean ({mean:.3f})")
    for i, v in enumerate(pf.AUC):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set(xlim=(0.45, 1), xlabel="test AUC", title=f"Test AUC per finding: {name}")
    _tidy(ax, "x")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, file, 90)


def plot_roc(y: np.ndarray, scores: np.ndarray, per_finding: pd.DataFrame, name: str, file=None):
    """Dot: the yes/no threshold."""
    fig, axes = plt.subplots(2, 7, figsize=(21, 6.6), layout="constrained")
    for j, (ax, finding) in enumerate(zip(axes.flat, FINDINGS)):
        fpr, tpr, _ = roc_curve(y[:, j], scores[:, j])
        row = per_finding.loc[finding]
        ax.plot(fpr, tpr, color=COLORS[0], lw=2)
        ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
        ax.plot(1 - row.specificity, row.sensitivity, "o", color=COLORS[1], ms=6)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.set_title(f"{finding}\nAUC {row.AUC:.3f}", fontsize=10)
        ax.grid(color=GRID)
    for ax in axes[:, 0]:
        ax.set_ylabel("sensitivity")
    for ax in axes[-1]:
        ax.set_xlabel("1 − specificity")
    fig.suptitle(f"ROC curves: {name}, {len(y):,} test x-rays")
    return _save(fig, file, 70)


def plot_confusion(counts: pd.DataFrame, name: str, file=None):
    fig, axes = plt.subplots(2, 7, figsize=(21, 6.6), layout="constrained")
    for ax, (finding, row) in zip(axes.flat, counts.iterrows()):
        mat = np.array([[row["found"], row["missed"]], [row["false alarm"], row["cleared"]]])
        share = mat / mat.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{mat[r, c]:,}\n{share[r, c]:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if share[r, c] > 0.6 else "black")
        ax.set_xticks([0, 1], ["yes", "no"])
        ax.set_yticks([0, 1], ["has it", "doesn't"])
        ax.set_title(f"{finding}\nbalanced accuracy {(share[0, 0] + share[1, 1]) / 2:.1%}", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("true")
    for ax in axes[-1]:
        ax.set_xlabel("predicted")
    fig.suptitle(f"Confusion matrices: {name}, {int(counts.iloc[0].sum()):,} test x-rays")
    return _save(fig, file, 70)

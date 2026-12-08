# final models: fine-tuned 14 scores -> scores read through clusters named by the training labels.
# Each readout returns ({split: (N, 14) finding scores}, {split: (N, 16) class shares})
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from embedding.pipeline.baseline import encode_cached, log_odds
from embedding.mining.cluster import KMeansClassifier, kmeans_report, soft_report, soft_weights
from embedding.evaluation.evaluate import mean_auc
from embedding.mining.membership import MembershipNaming

EVAL = ("val", "test")
SELECT_BY = "mean AUC of the 14 findings"


def encode_scores(checkpoint, data_proc: str, ids: dict, cache: str) -> tuple[dict, dict]:
    """({split: (N, 14) probabilities}, {split: metadata}); `cache` is a path with "{split}"."""
    p, meta = {}, {}
    for split, image_ids in ids.items():
        _, _, p[split], m = encode_cached(cache.format(split=split), checkpoint, data_proc, image_ids)
        meta[split] = m.reset_index(drop=True)
    return p, meta


def mean_log_odds(models: list[dict]) -> dict:
    return {split: np.mean([log_odds(p[split]) for p in models], axis=0) for split in models[0]}


def standardize(x: dict) -> dict:
    scale = StandardScaler().fit(x["train"])
    return {split: scale.transform(v) for split, v in x.items()}


def mean_of(readouts: list[dict]) -> dict:
    return {split: np.mean([r[split] for r in readouts], axis=0) for split in readouts[0]}


# ---------------------------------------------------------------------------------------------------- k-means

def class_columns(km: KMeansClassifier, classes: np.ndarray) -> np.ndarray:
    return pd.DataFrame(km.share, columns=km.classes).reindex(columns=classes, fill_value=0).to_numpy()


def soft_kmeans(km: KMeansClassifier, x: dict, n: int, temperature: float, y_train: np.ndarray, classes: np.ndarray,
                splits=EVAL) -> tuple[dict, dict]:
    """Each x-ray mixes its `n` nearest clusters (n = 1: hard k-means)."""
    findings, shares = km.cluster_means(y_train), class_columns(km, classes)
    w = {split: soft_weights(km, x[split], n, temperature) for split in splits}
    return {split: w[split] @ findings for split in splits}, {split: w[split] @ shares for split in splits}


def choose_k(x: dict, meta: dict, ks, by: str = SELECT_BY, tol: float = 0.002) -> tuple[int, pd.DataFrame, dict]:
    """The smallest k within `tol` of the best validation score: (k, table, {k: KMeansClassifier})."""
    rows, models = [], {}
    for k in ks:
        _, s, models[k] = kmeans_report(x["train"], meta["train"], x["val"], meta["val"], k)
        rows.append({"k": k, **s})
    table = pd.DataFrame(rows).set_index("k")
    best = table[by].max()
    return int(table.index[table[by] >= best - tol].min()), table, models


def choose_soft(km: KMeansClassifier, x: dict, meta: dict, n_nearest=(1, 3, 5, 10, 20, 50),
                temperatures=(0.25, 0.5, 1, 2, 4), by: str = SELECT_BY) -> tuple[int, float, pd.DataFrame]:
    """The best (n, temperature) on validation: (n, temperature, grid)."""
    grid = []
    for n in n_nearest:
        for t in temperatures if n > 1 else [1]:
            grid.append({"n nearest": n, "temperature": t, **soft_report(km, x["val"], meta["train"], meta["val"], n, t)[1]})
    grid = pd.DataFrame(grid)
    chosen = grid.loc[grid[by].idxmax()]
    return int(chosen["n nearest"]), float(chosen["temperature"]), grid


# ---------------------------------------------------------------------------------------------------- Gaussian mixture

def fit_gmm(x_train: np.ndarray, k: int = 100, seed: int = 0) -> GaussianMixture:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return GaussianMixture(k, covariance_type="full", reg_covar=1e-4, max_iter=200, tol=1e-3, n_init=1,
                               init_params="k-means++", random_state=seed).fit(x_train)


def gmm_memberships(gmm: GaussianMixture, x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """P(component | x)^(1/temperature), normalized."""
    logp = gmm._estimate_weighted_log_prob(x) / temperature
    logp -= logp.max(axis=1, keepdims=True)
    w = np.exp(logp)
    return w / w.sum(axis=1, keepdims=True)


def gmm_readout(gmm: GaussianMixture, x: dict, meta_train: pd.DataFrame, temperature: float,
                splits=EVAL) -> tuple[dict, dict]:
    naming = MembershipNaming(gmm_memberships(gmm, x["train"], temperature), meta_train)
    w = {split: gmm_memberships(gmm, x[split], temperature) for split in splits}
    return {split: naming.scores(w[split]) for split in splits}, {split: w[split] @ naming.class_share for split in splits}


# ---------------------------------------------------------------------------------------------------- combination

def combine(weights: dict, readouts: dict, split: str) -> np.ndarray:
    return sum(w * readouts[name][split] for name, w in weights.items() if w) / sum(weights.values())


def greedy_weights(readouts: dict, y_val: np.ndarray, steps: int = 25) -> tuple[dict, pd.DataFrame]:
    """Greedy ensemble selection (Caruana et al. 2004) on validation: ({name: times chosen}, history)."""
    counts, history = {name: 0 for name in readouts}, []
    for step in range(1, steps + 1):
        trials = {name: mean_auc(y_val, combine(counts | {name: counts[name] + 1}, readouts, "val")) for name in readouts}
        pick = max(trials, key=trials.get)
        counts[pick] += 1
        history.append({"step": step, "added": pick, "validation mean AUC": trials[pick], "weights": dict(counts)})
    history = pd.DataFrame(history)
    best = history.loc[history["validation mean AUC"].idxmax()]
    return {name: w for name, w in best.weights.items() if w}, history.drop(columns="weights")

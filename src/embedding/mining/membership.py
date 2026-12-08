# any clustering used as a classifier, scored exactly like kmeans_report: hard labels (OPTICS, hierarchical, ensembles,
# constrained k-means, ...) or soft memberships (Gaussian mixture responsibilities, NMF factors, ...)
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, adjusted_rand_score, balanced_accuracy_score, normalized_mutual_info_score,
                             rand_score, roc_auc_score, silhouette_score)

from embedding.evaluation.probe import FINDINGS, finding_matrix, jaccard, per_finding_auc, per_finding_balanced_accuracy, set_scores


def as_weights(assignment: np.ndarray, k: int | None = None) -> np.ndarray:
    """(N, k) membership weights, rows summing to 1, from either cluster numbers (N,) (0 .. k-1: one-hot) or a (N, k)
    matrix of non-negative weights (normalized per row; an all-zero row stays zero)."""
    a = np.asarray(assignment)
    if a.ndim == 1:
        k = int(a.max()) + 1 if k is None else k
        w = np.zeros((len(a), k))
        w[np.arange(len(a)), a] = 1.0
        return w
    w = np.clip(np.asarray(a, dtype=np.float64), 0, None)
    total = w.sum(axis=1, keepdims=True)
    return np.divide(w, total, out=np.zeros_like(w), where=total > 0)


class MembershipNaming:
    """Clusters named by the training x-rays, as `KMeansClassifier` does, but for any (hard or soft) membership.

    A cluster's share of a finding (or class) is the membership-weighted mean over the training x-rays: with hard
    memberships, the share among its members. A cluster with no training x-ray gets the shares of all of them. A new
    x-ray's share is the membership-weighted mean of its clusters' shares: with a hard membership, its one cluster's.
    The sets of findings (Jaccard, exact match, F1) are per cluster, from each training x-ray's main cluster."""

    def __init__(self, w_fit: np.ndarray, meta_fit: pd.DataFrame, max_findings: int = 3, k: int | None = None):
        w = as_weights(w_fit, k)
        self.k = w.shape[1]
        y = finding_matrix(meta_fit.findings).astype(np.float64)
        mass = w.sum(axis=0)
        empty = mass <= 1e-12

        def shares(values: np.ndarray) -> np.ndarray:
            s = (w.T @ values) / np.where(empty, 1, mass)[:, None]
            s[empty] = values.mean(axis=0)
            return s

        self.finding_share = shares(y)  # (k, 14)
        self.any_share = shares((meta_fit.findings != "No Finding").to_numpy(np.float64)[:, None])[:, 0]  # (k,)
        classes = pd.Series(np.asarray(meta_fit.finding))
        self.classes = np.array(sorted(classes.unique()))
        codes = pd.Categorical(classes, categories=self.classes).codes
        self.class_share = shares(np.eye(len(self.classes))[codes])  # (k, n_classes)
        self.prior = classes.value_counts(normalize=True).reindex(self.classes).to_numpy()
        self.y_mean = y.mean(axis=0)
        self.size = mass

        # sets of findings, as KMeansClassifier.set_finding_sets: from each training x-ray's main cluster
        main = w.argmax(axis=1)
        order = np.argsort(-self.finding_share, axis=1)
        self.finding_sets = np.zeros((self.k, len(FINDINGS)), bool)
        for c in range(self.k):
            members = y[(main == c) & (w.sum(axis=1) > 0)].astype(bool)
            if len(members) == 0:
                continue
            candidates = np.zeros((max_findings + 1, len(FINDINGS)), bool)
            for m in range(1, max_findings + 1):
                candidates[m, order[c, :m]] = True
            self.finding_sets[c] = candidates[np.argmax([jaccard(members, s[None]).mean() for s in candidates])]

    def scores(self, w: np.ndarray) -> np.ndarray:
        """(N, 14): each x-ray's share of every finding."""
        return as_weights(w, self.k) @ self.finding_share


def membership_report(w_fit: np.ndarray, meta_fit: pd.DataFrame, w_test: np.ndarray, meta_test: pd.DataFrame,
                      max_findings: int = 3, k: int | None = None) -> tuple[pd.Series, dict, MembershipNaming]:
    """`kmeans_report`'s metrics for any clustering: `w_fit` and `w_test` are the cluster numbers (N,) or soft memberships
    (N, k) of the training x-rays (which name the clusters) and of the held-out ones (which are scored). With the hard
    k-means labels of the same clusters, the numbers are exactly those of `kmeans_report`; with soft memberships, those
    of `soft_report` (the sets of findings then come from each held-out x-ray's main cluster). With cluster numbers, give
    the number of clusters `k` when some may be empty among the training x-rays (default: the largest number + 1 there)."""
    if k is None and np.ndim(w_fit) == 1 and np.ndim(w_test) == 1:
        k = int(max(np.max(w_fit), np.max(w_test))) + 1
    naming = MembershipNaming(w_fit, meta_fit, max_findings, k)
    w = as_weights(w_test, naming.k)
    y_test = finding_matrix(meta_test.findings)
    share = w @ naming.finding_share
    over = share > naming.y_mean  # per disease: more common in the x-ray's cluster(s) than overall
    aucs = pd.Series(per_finding_auc(y_test, share), index=FINDINGS)
    class_share = w @ naming.class_share
    summary = {
        "mean AUC of the 14 findings": float(aucs.mean()),
        "AUC finding or not": roc_auc_score(meta_test.findings != "No Finding", w @ naming.any_share),
        **set_scores(y_test, naming.finding_sets[w.argmax(axis=1)]),
        "balanced accuracy per disease": float(np.nanmean(per_finding_balanced_accuracy(y_test, over))),
        "accuracy (16 classes)": accuracy_score(meta_test.finding, naming.classes[class_share.argmax(axis=1)]),
        "balanced accuracy (16 classes)": balanced_accuracy_score(meta_test.finding, naming.classes[class_share.argmax(axis=1)]),
        "balanced accuracy (16 classes, over-represented)": balanced_accuracy_score(
            meta_test.finding, naming.classes[(class_share / naming.prior).argmax(axis=1)]),
    }
    return aucs, summary, naming


PERCENT = ("accuracy", "Jaccard", "exact match", "share", "purity")


def style_table(table: pd.DataFrame, decimals: int = 3):
    """A results table for display: columns about accuracy, Jaccard, exact match or shares as percentages, other numbers
    with `decimals` decimals, counts (integer columns) with thousands separators."""
    num = table.select_dtypes("number").columns
    pct = [c for c in num if any(p in str(c) for p in PERCENT)]
    ints = [c for c in num if c not in pct and pd.api.types.is_integer_dtype(table[c])]
    rest = [c for c in num if c not in pct and c not in ints]
    return (table.style.format(f"{{:.{decimals}f}}", subset=rest, na_rep="").format("{:.1%}", subset=pct, na_rep="")
            .format("{:,}", subset=ints))


def purity(clusters: np.ndarray, classes: np.ndarray) -> float:
    """Share of the x-rays that belong to their cluster's most common class (lecture 03, external criteria)."""
    table = pd.crosstab(np.asarray(clusters), np.asarray(classes)).to_numpy()
    return float(table.max(axis=1).sum() / table.sum())


def cluster_entropy(clusters: np.ndarray, classes: np.ndarray) -> float:
    """Size-weighted mean entropy (bits) of the classes inside each cluster: 0 = every cluster has one class."""
    table = pd.crosstab(np.asarray(clusters), np.asarray(classes)).to_numpy().astype(np.float64)
    size = table.sum(axis=1)
    p = table / size[:, None]
    h = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(axis=1)
    return float((h * size).sum() / size.sum())


def validation_scores(clusters: np.ndarray, meta: pd.DataFrame, x: np.ndarray | None = None, sample: int = 10_000,
                      seed: int = 0) -> dict[str, float]:
    """Lecture 03's cluster validation criteria for hard `clusters` of the x-rays of `meta` (one per row):
    - external, against the 16 classes (14 findings, "No Finding", "multiple"): purity, entropy (lower is better), Rand
      index, adjusted Rand index (0 = chance, 1 = identical), normalized mutual information
    - internal, if the vectors `x` are given: silhouette coefficient (Euclidean, on `sample` random x-rays, as it
      compares all pairs: -1 bad, 0 indifferent, 1 good; > 0.5 reasonable structure)
    Purity is dominated by "No Finding" (about 54% of x-rays), so read it next to entropy and NMI."""
    clusters, classes = np.asarray(clusters), np.asarray(meta.finding)
    out = {
        "purity": purity(clusters, classes),
        "entropy (bits)": cluster_entropy(clusters, classes),
        "Rand index": rand_score(classes, clusters),
        "adjusted Rand index": adjusted_rand_score(classes, clusters),
        "NMI": normalized_mutual_info_score(classes, clusters),
    }
    if x is not None and len(np.unique(clusters)) > 1:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(x), min(sample, len(x)), replace=False)
        out["silhouette"] = float(silhouette_score(x[idx], clusters[idx])) if len(np.unique(clusters[idx])) > 1 else np.nan
    return out


def nearest_assign(x_ref: np.ndarray, labels_ref: np.ndarray, x_new: np.ndarray, batch: int = 4096) -> np.ndarray:
    """(N_new,): the cluster of each new x-ray's nearest reference x-ray (Euclidean): how a clustering that can't place
    new points (hierarchical, OPTICS, ...) is extended to more training or held-out x-rays."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=1).fit(x_ref)
    out = np.empty(len(x_new), dtype=np.asarray(labels_ref).dtype)
    for i in range(0, len(x_new), batch):
        out[i:i + batch] = np.asarray(labels_ref)[nn.kneighbors(x_new[i:i + batch], return_distance=False)[:, 0]]
    return out

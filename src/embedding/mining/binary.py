# one disease at a time (e.g. Infiltration): has it or not. Scores x-rays from k-means clusters (the share of the disease
# among the cluster's training x-rays) or from a classifier's probability, and describes what the clusters hold
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from embedding.mining.cluster import KMeansClassifier
from embedding.evaluation.probe import FINDINGS


def has_finding(findings: pd.Series | np.ndarray, disease: str) -> np.ndarray:
    """(N,) bool: the x-rays whose NIH label string (e.g. "Effusion|Infiltration") includes `disease`, alone or not."""
    return np.array([disease in str(f).split("|") for f in np.asarray(findings)])


def disease_or_healthy(findings: pd.Series | np.ndarray, disease: str) -> np.ndarray:
    """(N,) bool: the x-rays with `disease` or with "No Finding". Scoring only these leaves out the x-rays with other
    diseases: the easier question "the disease or healthy?" instead of "the disease or anything else?"."""
    return has_finding(findings, disease) | (np.asarray(findings) == "No Finding")


def yes_no_scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Scores of yes/no predictions `pred` against the truth `y` (both (N,) bool):
    - accuracy: share of all x-rays answered right (compare with always answering no: the share without the disease)
    - sensitivity (recall): share of the x-rays with the disease that are predicted yes
    - specificity: share of those without it that are predicted no
    - balanced accuracy: (sensitivity + specificity) / 2; 50% = chance, however rare the disease
    - precision: share of the yes predictions that are right
    - F1: balance of precision and sensitivity
    - predicted yes: share of all x-rays predicted yes (compare with the share that have it)"""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp, fn = (y & pred).sum(), (~y & pred).sum(), (y & ~pred).sum()
    sensitivity = tp / max(y.sum(), 1)
    specificity = (~y & ~pred).sum() / max((~y).sum(), 1)
    return {
        "accuracy": float((y == pred).mean()),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced accuracy": float((sensitivity + specificity) / 2),
        "precision": float(tp / max(tp + fp, 1)),
        "F1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "predicted yes": float(pred.mean()),
    }


def binary_report(findings: pd.Series | np.ndarray, disease: str, score: np.ndarray,
                  pred: np.ndarray | None = None) -> dict[str, float]:
    """How well `score` (higher = more likely, e.g. a probability or a cluster's share) and the yes/no predictions `pred`
    find `disease` in x-rays with the NIH label strings `findings`:
    - AUC: the disease against everything else (healthy x-rays and those with other diseases); 0.5 = chance
    - AUC vs healthy: the disease against "No Finding" only (x-rays with only other diseases left out)
    - the scores of `yes_no_scores` for `pred`, if given"""
    y, keep = has_finding(findings, disease), disease_or_healthy(findings, disease)
    score = np.asarray(score, dtype=np.float64)
    return {
        "AUC": float(roc_auc_score(y, score)),
        "AUC vs healthy": float(roc_auc_score(y[keep], score[keep])),
        **(yes_no_scores(y, pred) if pred is not None else {}),
    }


def best_threshold(y: np.ndarray, score: np.ndarray, by: str = "balanced accuracy") -> float:
    """The threshold t (predict yes when score >= t) with the best `by` ("balanced accuracy" or "F1") on these x-rays.
    Choose it on validation x-rays, then use it on the test x-rays."""
    y, score = np.asarray(y, bool), np.asarray(score, dtype=np.float64)
    candidates = np.unique(np.quantile(score, np.linspace(0, 1, 1001)))
    return float(max(candidates, key=lambda t: yes_no_scores(y, score >= t)[by]))


def kmeans_disease(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, k: int, seed: int = 0):
    """K-means with `k` clusters on the training vectors `x_train`, without labels; then each cluster is described by the
    share of its training x-rays with the disease (`y_train`, (N,) bool: the labels only name the clusters).

    Returns (the fitted `KMeansClassifier`, share of each cluster (k,), each test x-ray's cluster (N_test,)). A test x-ray's
    score is its cluster's share; a cluster says yes when its share is above the share among all training x-rays."""
    km = KMeansClassifier(k, seed).fit(x_train, np.asarray(y_train, bool))  # CLUSTER (no labels), then NAME
    share = km.cluster_means(np.asarray(y_train, np.float64))[:, 0]
    return km, share, km.kmeans.predict(x_test)


def cluster_profile(km: KMeansClassifier, meta_train: pd.DataFrame, disease: str) -> pd.DataFrame:
    """One row per cluster of `km` (fitted on the training x-rays of `meta_train`, same order), most `disease` first, and a
    last row for all training x-rays: its x-rays and patients, share with the disease (and times the overall share),
    share with "No Finding", share of AP (bedside) x-rays, share of men and mean age. If the clusters differ more in view,
    sex or age than in the disease, k-means grouped how the x-rays were taken and who the patients are."""
    m = meta_train.reset_index(drop=True).assign(
        cluster=km.kmeans.labels_, disease=has_finding(meta_train.findings, disease),
        healthy=(meta_train.findings == "No Finding").to_numpy(), AP=(meta_train.view == "AP").to_numpy(),
        man=(meta_train.sex == "M").to_numpy(), age=pd.to_numeric(meta_train.age, errors="coerce").to_numpy())

    def describe(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"x-rays": len(g), "patients": g.patient_id.nunique(), f"with {disease}": g.disease.mean(),
                          "No Finding": g.healthy.mean(), "AP view": g.AP.mean(), "men": g.man.mean(), "mean age": g.age.mean()})

    table = m.groupby("cluster").apply(describe, include_groups=False).sort_values(f"with {disease}", ascending=False)
    table.loc["all training x-rays"] = describe(m)
    table.insert(3, "x overall", table[f"with {disease}"] / m.disease.mean())
    return table


def per_disease_table(km: KMeansClassifier, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray,
                      findings=FINDINGS) -> pd.DataFrame:
    """Each disease as its own yes/no question, answered by the clusters of `km` (k-means fitted on the training x-rays,
    whose labels are `y_train`, (N, n) 0/1 with one column per disease of `findings`): a test x-ray (`x_test`, labels
    `y_test`) is a yes when the disease is more common among its cluster's training x-rays than among all training
    x-rays (the rule of "balanced accuracy per disease" of `cluster.kmeans_report`).

    One row per disease and a last row with the mean: test x-rays with it, AUC of the cluster's share, accuracy, accuracy
    of always answering no, balanced accuracy (50% = chance), sensitivity and specificity."""
    y_train, y_test = np.asarray(y_train, bool), np.asarray(y_test, bool)
    share = km.cluster_means(y_train.astype(np.float64))[km.kmeans.predict(x_test)]  # (N_test, n)
    yes = share > y_train.mean(axis=0)
    rows = {}
    for j, disease in enumerate(findings):
        y, scores = y_test[:, j], yes_no_scores(y_test[:, j], yes[:, j])
        rows[disease] = {
            "test x-rays with it": int(y.sum()),
            "AUC": float(roc_auc_score(y, share[:, j])) if 0 < y.sum() < len(y) else np.nan,
            "accuracy": scores["accuracy"],
            "always no": float(1 - y.mean()),
            "balanced accuracy": scores["balanced accuracy"],
            "sensitivity": scores["sensitivity"],
            "specificity": scores["specificity"],
        }
    table = pd.DataFrame(rows).T
    table.loc[f"mean of the {len(findings)}"] = table.mean()
    table.loc[f"mean of the {len(findings)}", "test x-rays with it"] = np.nan
    return table


def confusion_counts(km: KMeansClassifier, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray,
                     findings=FINDINGS) -> pd.DataFrame:
    """The confusion matrix of each disease as counts, with the yes/no rule of `per_disease_table` (same arguments): one
    row per disease, with "found" (has it, yes), "missed" (has it, no), "false alarm" (doesn't, yes) and "cleared"
    (doesn't, no)."""
    y_train, y_test = np.asarray(y_train, bool), np.asarray(y_test, bool)
    yes = km.cluster_means(y_train.astype(np.float64))[km.kmeans.predict(x_test)] > y_train.mean(axis=0)
    return pd.DataFrame({
        "found": (y_test & yes).sum(axis=0), "missed": (y_test & ~yes).sum(axis=0),
        "false alarm": (~y_test & yes).sum(axis=0), "cleared": (~y_test & ~yes).sum(axis=0),
    }, index=list(findings))

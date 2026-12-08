# per-disease prediction: one yes/no classifier per finding on the embeddings, so an x-ray can get several findings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from embedding.evaluation.probe import FINDINGS, finding_matrix, jaccard, per_finding_auc


class FindingClassifier:
    """One logistic regression per finding on the embeddings (the linear probe of `embedding.evaluation.probe`), each with
    its own threshold. An x-ray gets every finding whose probability reaches its threshold: several, or none ("No Finding").

        clf = FindingClassifier().fit(x_train, m_train.findings).set_thresholds(x_val, m_val.findings)
        clf.predict_labels(x_test)  # e.g. ["Effusion|Infiltration", "No Finding", ...]

    `findings` are NIH label strings such as "Effusion|Mass". `C` is the inverse regularization strength
    (smaller = simpler model). Thresholds come from validation images of other patients than the training images.
    """

    def __init__(self, C: float = 0.1):
        self.C = C
        self.models: list = []
        self.thresholds = np.full(len(FINDINGS), 0.5)

    def fit(self, x: np.ndarray, findings) -> "FindingClassifier":
        y = finding_matrix(findings)
        self.models = []
        for j in range(len(FINDINGS)):
            if 0 < y[:, j].sum() < len(y):
                self.models.append(make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000)).fit(x, y[:, j]))
            else:  # a finding with only one class in the training images: always that class
                self.models.append(float(y[0, j]))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """(N, 14): probability of each finding in `FINDINGS`."""
        return np.stack([m.predict_proba(x)[:, 1] if not isinstance(m, float) else np.full(len(x), m) for m in self.models], axis=1)

    def set_thresholds(self, x: np.ndarray, findings) -> "FindingClassifier":
        """For each finding, the threshold with the best F1 (balance of precision and recall) on these images.
        A finding without positives here is never predicted."""
        y, proba = finding_matrix(findings), self.predict_proba(x)
        for j in range(len(FINDINGS)):
            if y[:, j].sum() == 0:
                self.thresholds[j] = np.inf
                continue
            precision, recall, thresholds = precision_recall_curve(y[:, j], proba[:, j])
            f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
            self.thresholds[j] = thresholds[np.argmax(f1)]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """(N, 14) 0/1: the findings each x-ray is predicted to have."""
        return (self.predict_proba(x) >= self.thresholds).astype(int)

    def predict_labels(self, x: np.ndarray) -> list[str]:
        """NIH-style label strings: "Effusion|Mass", or "No Finding" when no finding passes its threshold."""
        return ["|".join(f for f, on in zip(FINDINGS, row) if on) or "No Finding" for row in self.predict(x)]


def multilabel_report(findings, proba: np.ndarray, predicted: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Scores of per-finding predictions against the true NIH labels `findings`.
    Per finding (table): AUC of the probabilities, then precision, recall and F1 of the yes/no predictions.
    Overall (dict): mean AUC and F1 of the 14 findings; Jaccard = partial credit per x-ray (true {A, B}, predicted
    {B, C}: 1/3; see `probe.jaccard`), averaged; exact match = share of x-rays whose predicted set of findings is exactly
    right (including "No Finding"); findings per x-ray, true and predicted."""
    y = finding_matrix(findings).astype(int)
    table = pd.DataFrame({
        "AUC": per_finding_auc(y, proba),
        "precision": [precision_score(y[:, j], predicted[:, j], zero_division=0) for j in range(len(FINDINGS))],
        "recall": [recall_score(y[:, j], predicted[:, j], zero_division=0) for j in range(len(FINDINGS))],
        "F1": [f1_score(y[:, j], predicted[:, j], zero_division=0) for j in range(len(FINDINGS))],
        "x-rays with it": y.sum(axis=0),
        "predicted with it": predicted.sum(axis=0),
    }, index=FINDINGS)
    summary = {
        "mean AUC": float(np.nanmean(table.AUC)),
        "mean F1": float(table.F1.mean()),
        "Jaccard": float(jaccard(y, predicted).mean()),
        "exact match": float((y == predicted).all(axis=1).mean()),
        "No Finding right": float((predicted[y.sum(axis=1) == 0].sum(axis=1) == 0).mean()),
        "findings per x-ray (true)": float(y.sum(axis=1).mean()),
        "findings per x-ray (predicted)": float(predicted.sum(axis=1).mean()),
    }
    return table, summary

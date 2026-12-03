# k-means on the embeddings, used as a classifier
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from embedding.model.probe import FINDINGS, finding_matrix, jaccard, per_finding_auc, per_finding_balanced_accuracy, set_scores


class KMeansClassifier:
    """K-means on the embeddings, then every cluster predicts the most common training label in it.
    The labels only name the clusters, they are not used to form them."""

    def __init__(self, k: int, seed: int = 0):
        self.kmeans = KMeans(k, n_init=4, random_state=seed)

    def fit(self, x: np.ndarray, y: np.ndarray | pd.Series) -> "KMeansClassifier":
        self.kmeans.fit(x)  # CLUSTER: x = the embedding vectors from inference; no labels used here
        return self.set_labels(y)

    def set_labels(self, y: np.ndarray | pd.Series) -> "KMeansClassifier":
        """Name the fitted clusters with other labels of the same training images, without clustering again."""
        # NAME: for each cluster, the share of its training images with each label
        share = pd.crosstab(self.kmeans.labels_, np.asarray(y), normalize="index")
        self.classes = share.columns.to_numpy()
        self.share = share.reindex(range(self.kmeans.n_clusters)).fillna(0).to_numpy()  # (k, n_classes)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """(N, n_classes): the share of each training label in the image's cluster."""
        # PREDICT: new vector -> nearest cluster centre -> that cluster's label shares
        return self.share[self.kmeans.predict(x)]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes[self.predict_proba(x).argmax(axis=1)]  # PREDICT: the cluster's most common label

    def cluster_means(self, values: np.ndarray) -> np.ndarray:
        """(k, columns of `values`): the mean of `values` (one row per training image) over each cluster's training
        images; e.g. with the 0/1 matrix of the 14 findings, the share of each finding in each cluster."""
        values = np.asarray(values, dtype=np.float64).reshape(len(self.kmeans.labels_), -1)
        k = self.kmeans.n_clusters
        sums = np.zeros((k, values.shape[1]))
        np.add.at(sums, self.kmeans.labels_, values)
        return sums / np.bincount(self.kmeans.labels_, minlength=k).clip(min=1)[:, None]

    def sizes(self) -> np.ndarray:
        """(k,): training images in each cluster."""
        return np.bincount(self.kmeans.labels_, minlength=self.kmeans.n_clusters)

    def set_finding_sets(self, findings, max_findings: int = 3) -> "KMeansClassifier":
        """Name every fitted cluster with a SET of findings, so an x-ray can be predicted to have several. `findings`:
        NIH label strings (e.g. "Effusion|Mass") of the same training images. A cluster's set is "No Finding" (empty) or
        its 1 to `max_findings` most common findings, whichever has the best mean Jaccard (`probe.jaccard`) on the
        cluster's training images: the multi-label version of naming a cluster by its most common label."""
        y = finding_matrix(findings).astype(bool)
        order = np.argsort(-self.cluster_means(y), axis=1)  # (k, 14): findings from most to least common
        self.finding_sets = np.zeros((self.kmeans.n_clusters, len(FINDINGS)), bool)
        for c in range(self.kmeans.n_clusters):
            members = y[self.kmeans.labels_ == c]
            if len(members) == 0:
                continue
            candidates = np.zeros((max_findings + 1, len(FINDINGS)), bool)  # row m: the m most common findings
            for m in range(1, max_findings + 1):
                candidates[m, order[c, :m]] = True
            self.finding_sets[c] = candidates[np.argmax([jaccard(members, s[None]).mean() for s in candidates])]
        return self

    def predict_findings(self, x: np.ndarray) -> np.ndarray:
        """(N, 14) 0/1: the set of findings of each image's cluster (`set_finding_sets` first); none = "No Finding"."""
        return self.finding_sets[self.kmeans.predict(x)]


def kmeans_scores(clf: KMeansClassifier, x: np.ndarray, y: np.ndarray | pd.Series, y_train: np.ndarray | pd.Series) -> dict:
    """Scores of `clf` on held-out images. `baseline` is the accuracy of always predicting the most common training label;
    `balanced accuracy` is the mean recall over the classes (1 / number of classes is chance). `AUC` only for two classes."""
    y, pred = np.asarray(y), clf.predict(x)
    scores = {
        "accuracy": accuracy_score(y, pred),
        "baseline": float(np.mean(y == pd.Series(np.asarray(y_train)).mode()[0])),
        "balanced accuracy": balanced_accuracy_score(y, pred),
        "classes predicted": len(set(pred)),
    }
    if len(clf.classes) == 2:
        scores["AUC"] = roc_auc_score(y == clf.classes[1], clf.predict_proba(x)[:, 1])
    return scores


def kmeans_report(x_fit: np.ndarray, meta_fit: pd.DataFrame, x_test: np.ndarray, meta_test: pd.DataFrame, k: int,
                  seed: int = 0, max_findings: int = 3) -> tuple[pd.Series, dict, KMeansClassifier]:
    """K-means with `k` clusters on the training vectors `x_fit`, scored on held-out images `x_test` (vectors of the same
    kind, e.g. embeddings or disease scores). `meta_*` are the metadata of `embed_split` (columns `findings`, `finding`).

    A test image's score for a finding = the share of the training images in its cluster that have it. Returns
    - per-finding AUC of those scores (Series indexed by `FINDINGS`; NaN if the test images have one class only),
    - summary:
      - mean AUC of the 14 findings, and AUC finding or not (any finding vs "No Finding")
      - sets of findings: each cluster predicts a set ("No Finding" or up to `max_findings` findings, see
        `KMeansClassifier.set_finding_sets`), scored with partial credit by `probe.set_scores`: Jaccard (true {A, B},
        predicted {B, C}: 1/3), exact match, mean F1 of the 14 findings
      - balanced accuracy per disease: for each disease separately, a cluster says yes when the disease is more common
        among its training images than among all of them (the yes/no rule with the best balanced accuracy); then
        (share of the test images with it found + share without it cleared) / 2, averaged. Partial credit, chance 50%;
        it says yes often (about half the diseases per image), so it compares designs, not a usable diagnosis
      - accuracy and balanced accuracy of the 16 classes (14 findings, "No Finding", "multiple"; each cluster predicts
        its most common): all or nothing, and any two x-rays with several findings count as the same class
    - the fitted `KMeansClassifier` (named with the 16 classes and with sets of findings)."""
    km = KMeansClassifier(k, seed).fit(x_fit, meta_fit.finding)  # CLUSTER (no labels), then NAME with the 16 classes
    km.set_finding_sets(meta_fit.findings, max_findings)  # ... and with sets of findings
    cluster = km.kmeans.predict(x_test)  # PREDICT: the nearest cluster centre of each test image
    y_fit, y_test = finding_matrix(meta_fit.findings), finding_matrix(meta_test.findings)
    share = km.cluster_means(y_fit)[cluster]  # (N_test, 14)
    over = share > y_fit.mean(axis=0)  # per disease: more common in the image's cluster than overall
    aucs = pd.Series(per_finding_auc(y_test, share), index=FINDINGS)
    has_any = km.cluster_means((meta_fit.findings != "No Finding").to_numpy())[cluster, 0]
    pred = km.classes[km.share[cluster].argmax(axis=1)]
    summary = {
        "mean AUC of the 14 findings": float(aucs.mean()),
        "AUC finding or not": roc_auc_score(meta_test.findings != "No Finding", has_any),
        **set_scores(y_test, km.finding_sets[cluster]),
        "balanced accuracy per disease": float(np.nanmean(per_finding_balanced_accuracy(y_test, over))),
        "accuracy (16 classes)": accuracy_score(meta_test.finding, pred),
        "balanced accuracy (16 classes)": balanced_accuracy_score(meta_test.finding, pred),
    }
    return aucs, summary, km

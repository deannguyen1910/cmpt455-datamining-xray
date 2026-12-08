# k-means on the embeddings, used as a classifier
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from embedding.evaluation.probe import FINDINGS, finding_matrix, jaccard, per_finding_auc, per_finding_balanced_accuracy, set_scores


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


def core_distances(x: np.ndarray, min_samples: int = 10, metric: str = "cosine") -> np.ndarray:
    """(N,): the distance of every image to its `min_samples`-th nearest image, itself included (as DBSCAN counts).
    An image is a DBSCAN core image when this is at most `eps`."""
    return NearestNeighbors(n_neighbors=min_samples, metric=metric).fit(x).kneighbors(x)[0][:, -1]


class DBSCANClassifier:
    """DBSCAN on the embeddings, used like `KMeansClassifier`: every cluster predicts its most common training label.

    DBSCAN has no number of clusters to choose. An image with at least `min_samples` images (itself included) within
    distance `eps` is a core image; core images within `eps` of each other, with the images within `eps` of them, form a
    cluster; every other image is noise. The noise is kept as one more group (the last), named like the clusters.
    DBSCAN can't place new images, so a new image joins the cluster of its nearest core training image if that one is
    within `eps`, and the noise otherwise.

    Give `eps`, or `eps_quantile`: the share of training images that become core images (eps = that quantile of their
    `core_distances`), which means the same for embeddings with different distance scales. Labels only name the clusters."""

    def __init__(self, eps: float | None = None, min_samples: int = 10, eps_quantile: float | None = None,
                 metric: str = "cosine"):
        if (eps is None) == (eps_quantile is None):
            raise ValueError("give either eps or eps_quantile")
        self.eps, self.min_samples, self.eps_quantile, self.metric = eps, min_samples, eps_quantile, metric

    def fit(self, x: np.ndarray, y: np.ndarray | pd.Series) -> "DBSCANClassifier":
        if self.eps_quantile is not None:
            self.eps = float(np.quantile(core_distances(x, self.min_samples, self.metric), self.eps_quantile))
        db = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric=self.metric, n_jobs=-1).fit(x)  # CLUSTER, no labels
        self.n_clusters = int(db.labels_.max() + 1)
        self.groups_ = np.where(db.labels_ < 0, self.n_clusters, db.labels_)  # group of every training image; noise last
        core = db.core_sample_indices_
        self._core_groups = self.groups_[core]
        self._nearest_core = NearestNeighbors(n_neighbors=1, metric=self.metric).fit(x[core]) if len(core) else None
        return self.set_labels(y)

    def assign(self, x: np.ndarray) -> np.ndarray:
        """(N,): the group of new images: their nearest core image's cluster if within `eps`, else `n_clusters` (noise)."""
        if self._nearest_core is None:
            return np.full(len(x), self.n_clusters)
        dist, idx = self._nearest_core.kneighbors(x)
        return np.where(dist[:, 0] <= self.eps, self._core_groups[idx[:, 0]], self.n_clusters)

    def set_labels(self, y: np.ndarray | pd.Series) -> "DBSCANClassifier":
        """Name the groups with labels of the same training images, without clustering again. An empty group (e.g. no
        noise) gets the shares of all training images."""
        y = np.asarray(y)
        share = pd.crosstab(self.groups_, y, normalize="index")
        self.classes = share.columns.to_numpy()
        overall = pd.Series(y).value_counts(normalize=True).reindex(self.classes).to_numpy()
        share = share.reindex(range(self.n_clusters + 1))
        self.share = np.where(share.isna().to_numpy(), overall, share.to_numpy())  # (clusters + noise, n_classes)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """(N, n_classes): the share of each training label in the image's cluster (or in the noise)."""
        return self.share[self.assign(x)]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes[self.predict_proba(x).argmax(axis=1)]

    def noise_share(self, x: np.ndarray | None = None) -> float:
        """Share of the training images (or of the images `x`) that are noise."""
        groups = self.groups_ if x is None else self.assign(x)
        return float(np.mean(groups == self.n_clusters))

    def largest_share(self) -> float:
        """Share of the training images in the largest cluster (noise not counted as a cluster)."""
        clusters = self.groups_[self.groups_ < self.n_clusters]
        return float(np.bincount(clusters).max() / len(self.groups_)) if len(clusters) else 0.0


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
      - balanced accuracy of the 16 classes when each cluster predicts its most over-represented class instead (best
        for balanced accuracy; plain accuracy then drops, since "No Finding" is rarely predicted)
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
    # the class most over-represented in the cluster (its share / its share among all training images): the naming
    # with the best balanced accuracy, where "most common" mostly gives "No Finding" or "multiple"
    prior = pd.Series(np.asarray(meta_fit.finding)).value_counts(normalize=True).reindex(km.classes).to_numpy()
    pred_over = km.classes[(km.share / prior).argmax(axis=1)][cluster]
    summary = {
        "mean AUC of the 14 findings": float(aucs.mean()),
        "AUC finding or not": roc_auc_score(meta_test.findings != "No Finding", has_any),
        **set_scores(y_test, km.finding_sets[cluster]),
        "balanced accuracy per disease": float(np.nanmean(per_finding_balanced_accuracy(y_test, over))),
        "accuracy (16 classes)": accuracy_score(meta_test.finding, pred),
        "balanced accuracy (16 classes)": balanced_accuracy_score(meta_test.finding, pred),
        "balanced accuracy (16 classes, over-represented)": balanced_accuracy_score(meta_test.finding, pred_over),
    }
    return aucs, summary, km


def soft_weights(km: KMeansClassifier, x: np.ndarray, n_nearest: int = 5, temperature: float = 1.0) -> np.ndarray:
    """(N, k) soft assignment of every image to the fitted clusters of `km`: its `n_nearest` nearest cluster centres
    share it, weighted by exp(-(d² - d²_nearest) / (temperature * s)), 0 for the other clusters; rows sum to 1.
    d = distance to a centre; s = the mean squared distance of the training images to their own centre (so
    `temperature` doesn't depend on the space's scale). `n_nearest=1` (or temperature -> 0) is the usual hard k-means
    assignment; a high temperature weighs the `n_nearest` clusters equally."""
    d2 = km.kmeans.transform(x) ** 2  # (N, k)
    n_nearest = min(n_nearest, d2.shape[1])
    nearest = np.argsort(d2, axis=1)[:, :n_nearest]  # (N, n_nearest), nearest first
    d2_near = np.take_along_axis(d2, nearest, axis=1)
    scale = km.kmeans.inertia_ / len(km.kmeans.labels_)
    w = np.exp(-(d2_near - d2_near[:, :1]) / (max(temperature, 1e-12) * scale))
    weights = np.zeros_like(d2)
    np.put_along_axis(weights, nearest, w / w.sum(axis=1, keepdims=True), axis=1)
    return weights


def soft_report(km: KMeansClassifier, x_test: np.ndarray, meta_fit: pd.DataFrame, meta_test: pd.DataFrame,
                n_nearest: int = 5, temperature: float = 1.0) -> tuple[pd.Series, dict]:
    """`kmeans_report` with soft assignment (`soft_weights`) for an already fitted `km` (from `kmeans_report`, named on
    `meta_fit`): a test image's share of each finding (or class) is the weighted mean of its nearest clusters' shares
    instead of its one cluster's. Same metrics and rules as `kmeans_report`, except the sets of findings (Jaccard, exact
    match, F1), which stay per cluster. `n_nearest=1` gives exactly the numbers of `kmeans_report`."""
    w = soft_weights(km, x_test, n_nearest, temperature)  # (N_test, k)
    y_fit, y_test = finding_matrix(meta_fit.findings), finding_matrix(meta_test.findings)
    share = w @ km.cluster_means(y_fit)  # (N_test, 14)
    over = share > y_fit.mean(axis=0)
    aucs = pd.Series(per_finding_auc(y_test, share), index=FINDINGS)
    has_any = w @ km.cluster_means((meta_fit.findings != "No Finding").to_numpy())[:, 0]
    class_share = w @ km.share  # (N_test, n_classes)
    prior = pd.Series(np.asarray(meta_fit.finding)).value_counts(normalize=True).reindex(km.classes).to_numpy()
    summary = {
        "mean AUC of the 14 findings": float(aucs.mean()),
        "AUC finding or not": roc_auc_score(meta_test.findings != "No Finding", has_any),
        "balanced accuracy per disease": float(np.nanmean(per_finding_balanced_accuracy(y_test, over))),
        "accuracy (16 classes)": accuracy_score(meta_test.finding, km.classes[class_share.argmax(axis=1)]),
        "balanced accuracy (16 classes)": balanced_accuracy_score(meta_test.finding, km.classes[class_share.argmax(axis=1)]),
        "balanced accuracy (16 classes, over-represented)": balanced_accuracy_score(
            meta_test.finding, km.classes[(class_share / prior).argmax(axis=1)]),
    }
    return aucs, summary

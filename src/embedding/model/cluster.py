# k-means on the embeddings, used as a classifier
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


class KMeansClassifier:
    """K-means on the embeddings, then every cluster predicts the most common training label in it.
    The labels only name the clusters, they are not used to form them."""

    def __init__(self, k: int, seed: int = 0):
        self.kmeans = KMeans(k, n_init=4, random_state=seed)

    def fit(self, x: np.ndarray, y: np.ndarray | pd.Series) -> "KMeansClassifier":
        self.kmeans.fit(x)
        return self.set_labels(y)

    def set_labels(self, y: np.ndarray | pd.Series) -> "KMeansClassifier":
        """Name the fitted clusters with other labels of the same training images, without clustering again."""
        share = pd.crosstab(self.kmeans.labels_, np.asarray(y), normalize="index")
        self.classes = share.columns.to_numpy()
        self.share = share.reindex(range(self.kmeans.n_clusters)).fillna(0).to_numpy()  # (k, n_classes)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """(N, n_classes): the share of each training label in the image's cluster."""
        return self.share[self.kmeans.predict(x)]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes[self.predict_proba(x).argmax(axis=1)]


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

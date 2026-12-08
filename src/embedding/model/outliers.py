# outlier detection (lecture 04) on the embeddings: clustering-based (distance to the nearest centre), distance-based
# (distance to the k-th nearest neighbour) and density-based (local outlier factor), every x-ray scored against the
# training x-rays, so training, validation and test scores mean the same thing
import numpy as np
import torch


def knn(reference: np.ndarray, query: np.ndarray, k: int, exclude_self: bool = False, batch: int = 2048,
        device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(distances (N_query, k), indices (N_query, k)): the `k` nearest reference vectors of every query vector, Euclidean,
    nearest first, on the GPU if there is one. `exclude_self`: the query is the reference itself (same rows), and each
    vector's own row is skipped."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ref = torch.as_tensor(np.asarray(reference), dtype=torch.float32, device=device)
    ref_sq = (ref ** 2).sum(1)
    dists, idx = [], []
    extra = 1 if exclude_self else 0
    for start in range(0, len(query), batch):
        q = torch.as_tensor(np.asarray(query[start:start + batch]), dtype=torch.float32, device=device)
        d2 = (q ** 2).sum(1, keepdim=True) + ref_sq[None] - 2 * q @ ref.T
        if exclude_self:
            rows = torch.arange(len(q), device=device)
            d2[rows, start + rows] = float("inf")
        d, i = torch.topk(d2, k + extra, dim=1, largest=False)
        dists.append(d[:, :k].clamp(min=0).sqrt().cpu())
        idx.append(i[:, :k].cpu())
    return torch.cat(dists).numpy(), torch.cat(idx).numpy()


class OutlierScores:
    """Outlier scores of new x-rays against the training x-rays `x_train` (higher = more of an outlier):
    - "k-NN distance": distance to the `k`-th nearest training x-ray (distance-based; Knorr & Ng / Ramaswamy et al.)
    - "LOF": local outlier factor (Breunig et al. 2000): the mean local reachability density of the k nearest training
      x-rays divided by the x-ray's own. About 1 inside a cluster, > 1 where the x-ray is sparser than its neighbours,
      so it adapts to clusters of different densities, unlike the k-NN distance
    - "distance to centroid": distance to the nearest of `centers` (clustering-based; e.g. the baseline's k-means)
    Training x-rays are scored without themselves as neighbour (they are not their own nearest x-ray)."""

    def __init__(self, x_train: np.ndarray, k: int = 20, centers: np.ndarray | None = None, device: str | None = None):
        self.x_train, self.k, self.centers, self.device = np.asarray(x_train, np.float32), k, centers, device
        d, i = knn(self.x_train, self.x_train, k, exclude_self=True, device=device)
        self.k_distance = d[:, -1]  # (N_train,) distance to the k-th nearest other training x-ray
        self.lrd = self._lrd(d, i)  # (N_train,) local reachability density
        self.train = self._scores(d, i, self.x_train)

    def _lrd(self, d: np.ndarray, i: np.ndarray) -> np.ndarray:
        reach = np.maximum(d, self.k_distance[i])  # reach-dist_k(p, o) = max(k-distance(o), d(p, o))
        return 1.0 / np.maximum(reach.mean(axis=1), 1e-12)

    def _scores(self, d: np.ndarray, i: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
        out = {"k-NN distance": d[:, -1], "LOF": self.lrd[i].mean(axis=1) / self._lrd(d, i)}
        if self.centers is not None:
            out["distance to centroid"] = knn(self.centers, x, 1, device=self.device)[0][:, 0]
        return out

    def score(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """{method: (N,) scores} of new x-rays (not in the training x-rays)."""
        x = np.asarray(x, np.float32)
        d, i = knn(self.x_train, x, self.k, device=self.device)
        return self._scores(d, i, x)


def drop_outliers(x_train: np.ndarray, meta, k: int = 20, share: float = 0.05, method: str = "k-NN distance"):
    """(kept rows of `meta`, removed rows with their "score"): the top `share` by `method` removed."""
    score = OutlierScores(x_train, k).train[method]
    top = np.argsort(-score)[:int(round(share * len(meta)))]
    keep = np.setdiff1d(np.arange(len(meta)), top)
    return meta.iloc[keep], meta.iloc[top].assign(score=score[top])

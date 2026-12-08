# semi-supervised clustering (lecture 03): k-means with soft must-link / cannot-link constraints, the PCKMeans objective of
# Basu, Banerjee & Mooney (2004), which is the HMRF framework of the lecture [Basu, Bilenko & Mooney 2004] with
# squared Euclidean distortion and constant penalties per violated constraint
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans


def _pairs_matrix(pairs: np.ndarray, n: int) -> sp.csr_matrix:
    """Symmetric (n, n) 0/1 adjacency matrix of the constraint pairs (duplicates count once)."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    a = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).astype(np.float64)
    return a.tocsr()


def label_constraints(findings: pd.Series | np.ndarray, labelled: np.ndarray, partners: int = 10,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(must-link pairs, cannot-link pairs) among the `labelled` x-rays (row numbers), as background knowledge a doctor
    could give: each labelled x-ray is paired with `partners` random other labelled ones, and a pair is
    - must-link when the two have exactly the same findings (e.g. both "No Finding", or both "Effusion|Mass")
    - cannot-link when they share no finding and are not both "No Finding" (e.g. "No Finding" with "Edema", or
      "Mass" with "Emphysema")
    - left out when they overlap only partly ("Effusion" with "Effusion|Mass")."""
    rng = np.random.default_rng(seed)
    labelled = np.asarray(labelled)
    if len(labelled) < 2:
        return np.zeros((0, 2), int), np.zeros((0, 2), int)
    f = pd.Series(np.asarray(findings)).to_numpy()
    sets = [frozenset() if s == "No Finding" else frozenset(s.split("|")) for s in f]
    a = np.repeat(labelled, partners)
    b = labelled[rng.integers(0, len(labelled), len(a))]
    ml, cl = [], []
    for i, j in zip(a, b):
        if i == j:
            continue
        if f[i] == f[j]:
            ml.append((i, j))
        elif not (sets[i] & sets[j]):
            cl.append((i, j))
    return np.array(ml, int).reshape(-1, 2), np.array(cl, int).reshape(-1, 2)


def patient_constraints(patient_ids: pd.Series | np.ndarray) -> np.ndarray:
    """Must-link pairs between x-rays of the same patient (each with the next one, in their order): background knowledge
    that needs no label. They are often but not always right: a patient's findings can change between visits."""
    pid = pd.Series(np.asarray(patient_ids))
    order = pid.sort_values(kind="stable").index.to_numpy()
    same = pid.to_numpy()[order[1:]] == pid.to_numpy()[order[:-1]]
    return np.column_stack([order[:-1][same], order[1:][same]])


def constraint_agreement(pairs: np.ndarray, findings: pd.Series | np.ndarray) -> float:
    """Share of must-link pairs whose two x-rays have exactly the same findings."""
    f = np.asarray(findings)
    return float(np.mean(f[pairs[:, 0]] == f[pairs[:, 1]])) if len(pairs) else float("nan")


def rca_transform(x: np.ndarray, must_link: np.ndarray, shrinkage: float = 0.1) -> np.ndarray:
    """(d, d) matrix W of Relevant Component Analysis [Bar-Hillel et al. 2003]: a distance learned from must-links that
    also applies to new points (x -> x @ W). The must-link graph's connected components are "chunklets" of points that
    should be alike; C is the covariance of the points around their own chunklet's mean (the variation the constraints
    say doesn't matter) and W = C^(-1/2), so directions that vary inside chunklets shrink and the others grow. C is
    shrunk towards (trace(C) / d) I by `shrinkage` (0..1), as with few constrained points it is singular."""
    from scipy.sparse.csgraph import connected_components

    x = np.asarray(x, dtype=np.float64)
    used = np.unique(np.asarray(must_link).ravel())
    graph = _pairs_matrix(np.searchsorted(used, must_link), len(used))
    _, comp = connected_components(graph, directed=False)
    xs = x[used]
    means = np.zeros((comp.max() + 1, x.shape[1]))
    np.add.at(means, comp, xs)
    means /= np.bincount(comp)[:, None]
    centred = xs - means[comp]
    c = centred.T @ centred / len(xs)
    c = (1 - shrinkage) * c + shrinkage * np.trace(c) / len(c) * np.eye(len(c))
    vals, vecs = np.linalg.eigh(c)
    return vecs @ np.diag(1 / np.sqrt(np.maximum(vals, 1e-12))) @ vecs.T


class PCKMeans:
    """K-means with soft pairwise constraints: minimizes
        sum_i ||x_i - mu_{l_i}||² / s  +  w_ml * #(violated must-links)  +  w_cl * #(violated cannot-links)
    over the cluster numbers l and the centres mu. `s` is the mean squared distance of a point to its nearest centre after
    plain k-means, so `w = 1` makes a violated constraint cost as much as an average point's distortion, whatever the
    space's scale. `w = 0` is plain k-means.

    Fitting alternates (as the lecture's EM for the HMRF): assign every point to the cluster of lowest cost given the
    other points' clusters (iterated conditional modes, here in `blocks` random blocks of points, each block at once),
    then move every centre to the mean of its points. Starts from plain k-means, so the constraints only move it.
    New points (no constraints) go to their nearest centre."""

    def __init__(self, k: int, w_ml: float = 1.0, w_cl: float = 1.0, max_iter: int = 50, blocks: int = 8, tol: float = 1e-3,
                 seed: int = 0):
        self.k, self.w_ml, self.w_cl, self.max_iter, self.blocks, self.tol, self.seed = k, w_ml, w_cl, max_iter, blocks, tol, seed

    def _d2(self, x: np.ndarray) -> np.ndarray:
        return np.maximum((x ** 2).sum(1)[:, None] + (self.centers_ ** 2).sum(1)[None] - 2 * x @ self.centers_.T, 0)

    def fit(self, x: np.ndarray, must_link: np.ndarray | None = None, cannot_link: np.ndarray | None = None,
            init: KMeans | None = None) -> "PCKMeans":
        """`init`: a plain k-means already fitted on the same `x` with `k` clusters, to start from (saves refitting it)."""
        x = np.asarray(x, dtype=np.float64)
        n = len(x)
        rng = np.random.default_rng(self.seed)
        km = init if init is not None else KMeans(self.k, n_init=4, random_state=self.seed).fit(x)
        self.centers_, labels = km.cluster_centers_.copy(), km.labels_.copy()
        self.scale_ = km.inertia_ / n
        ml = _pairs_matrix(np.zeros((0, 2)) if must_link is None else must_link, n)
        cl = _pairs_matrix(np.zeros((0, 2)) if cannot_link is None else cannot_link, n)
        ml_degree = np.asarray(ml.sum(axis=1)).ravel()
        self.history_ = []
        for it in range(self.max_iter):
            d = self._d2(x) / self.scale_  # (n, k) distortion
            changed = 0
            for block in np.array_split(rng.permutation(n), self.blocks):
                onehot = sp.csr_matrix((np.ones(n), (np.arange(n), labels)), shape=(n, self.k))
                same_ml = (ml[block] @ onehot).toarray()  # must-link partners in each cluster
                same_cl = (cl[block] @ onehot).toarray()  # cannot-link partners in each cluster
                cost = d[block] + self.w_ml * (ml_degree[block, None] - same_ml) + self.w_cl * same_cl
                new = cost.argmin(axis=1)
                changed += int((new != labels[block]).sum())
                labels[block] = new
            for c in range(self.k):  # M-step; an empty cluster restarts at the worst-placed point
                members = labels == c
                if members.any():
                    self.centers_[c] = x[members].mean(axis=0)
                else:
                    far = int(np.argmax(np.take_along_axis(d, labels[:, None], 1)))
                    self.centers_[c], labels[far] = x[far], c
            self.history_.append({"iteration": it + 1, "changed": changed, **self.objective(x, labels, ml, cl)})
            if changed <= self.tol * n:
                break
        self.labels_ = labels
        self.n_iter_ = it + 1
        return self

    def objective(self, x, labels, ml, cl) -> dict:
        """Distortion and violated constraints of a labelling (each pair counted once)."""
        d = np.take_along_axis(self._d2(x), labels[:, None], 1).sum() / self.scale_
        ml_coo, cl_coo = sp.triu(ml).tocoo(), sp.triu(cl).tocoo()
        v_ml = int((labels[ml_coo.row] != labels[ml_coo.col]).sum())
        v_cl = int((labels[cl_coo.row] == labels[cl_coo.col]).sum())
        return {"distortion": float(d), "violated must-links": v_ml, "violated cannot-links": v_cl,
                "must-links": int(ml_coo.nnz), "cannot-links": int(cl_coo.nnz)}

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._d2(np.asarray(x, dtype=np.float64)).argmin(axis=1)

# the baseline of cluster6+ notebooks: the model and data of cluster5_supervised_all_process.ipynb (DINO start, 512 px
# trimmed, patients aged 18-65, ViT-S/16 at 224), its embeddings cached once so every notebook reads the same numbers
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from embedding.data.xray import processed_path, raw_path
from embedding.mining.cluster import KMeansClassifier, kmeans_report, soft_report
from embedding.evaluation.plot import embed_cached
from embedding.evaluation.probe import FINDINGS, finding_matrix, per_finding_auc

CHECKPOINT = "checkpoints/supervised_all_process_dino/supervised_all_process_dino_best.pt"
SELF_SUPERVISED = "checkpoints/best.pt"
CACHE = Path("checkpoints/embeddings")
SPLITS = ("train", "val", "test")

# chosen on the validation x-rays in cluster5_supervised_all_process.ipynb (section 3b and "Soft assignment")
K_BASELINE = 50
SOFT_BASELINE = {  # k-means input: (n nearest clusters, temperature)
    "14 scores (fine-tuned)": (10, 1.0),
    "112 numbers (fine-tuned heads)": (10, 2.0),
    "384 numbers (fine-tuned)": (5, 0.5),
}


def baseline_split(data_dir: str, data_proc: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(training, validation, test) rows of the processed metadata: exactly the split of
    cluster5_supervised_all_process.ipynb (the patients of setup.ipynb, then only the x-rays aged 18-65 kept)."""
    if not (processed_path(data_proc) / "metadata.csv").exists():
        raise FileNotFoundError(f"{processed_path(data_proc)} isn't ready: run data.ipynb first, on this computer")
    if not raw_path(data_proc).exists():  # the labels: DATA_PROC/raw -> DATA_DIR/raw
        Path(data_proc, "raw").symlink_to(Path(data_dir, "raw").resolve(), target_is_directory=True)
    full = pd.read_csv(processed_path(data_dir) / "metadata.csv", dtype=str)
    kept = set(pd.read_csv(processed_path(data_proc) / "metadata.csv", dtype=str).image_id)

    # must be the same as in setup.ipynb, or the patients change
    VAL_FRAC, TRAIN_RESERVED = 0.10, 0.85
    train_all = full[full.split == "train"].sort_values("image_id")
    patient = train_all.image_id.str.split("_").str[0]
    in_val = patient > patient.iloc[round((1 - VAL_FRAC) * len(train_all)) - 1]
    in_reserved = patient <= patient.iloc[round(TRAIN_RESERVED * len(train_all)) - 1]
    train = train_all[in_reserved & train_all.image_id.isin(kept)]
    val = train_all[in_val & train_all.image_id.isin(kept)].sample(frac=1, random_state=0)
    test = full[(full.split == "test") & full.image_id.isin(kept)]
    return train, val, test


def encode_cached(cache_file: str | Path, checkpoint: str | Path, data_proc: str, image_ids) -> tuple:
    """`encode_disease(..., features=True)` of the fine-tuned model: (384 numbers, 112 numbers, 14 probabilities, metadata),
    saved to `cache_file` the first time and read from it while the x-rays and the checkpoint file are the same."""
    key = {"checkpoint": str(Path(checkpoint).resolve()), "modified": Path(checkpoint).stat().st_mtime,
           "image_ids": sorted(map(str, image_ids))}
    cache_file = Path(cache_file)
    if cache_file.exists():
        saved = pd.read_pickle(cache_file)
        if saved["key"] == key:
            return saved["out"]
    from embedding.training.disease_trainer import encode_disease, load_disease_model  # torch only when encoding

    model = load_disease_model(checkpoint)
    out = encode_disease(model, data_proc, image_ids, features=True)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"key": key, "out": out}, cache_file)
    return out


def _aligned(x: np.ndarray, meta: pd.DataFrame, order: pd.DataFrame) -> np.ndarray:
    """Rows of `x` (one per row of `meta`) put in the order of the image ids of `order`."""
    pos = pd.Series(np.arange(len(meta)), index=meta.image_id.to_numpy())
    return x[pos.loc[order.image_id.to_numpy()].to_numpy()]


def log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class Baseline:
    """Everything the cluster6+ notebooks start from, per split ("train", "val", "test"):
    - `meta[split]`: metadata with labels, one row per x-ray (`findings`, `finding`, `view`, `sex`, `age`, `patient_id`)
    - `p[split]`: the fine-tuned model's 14 probabilities; `y[split]`: the true (N, 14) 0/1 findings
    - `spaces[name][split]`: what k-means sees, as in the baseline: "14 scores (fine-tuned)" (standardized log-odds),
      "112 numbers (fine-tuned heads)" (standardized), "384 numbers (fine-tuned)" (L2-normalized), and
      "384 numbers (self-supervised)" (best.pt, never trained with labels)"""
    meta: dict = field(default_factory=dict)
    p: dict = field(default_factory=dict)
    y: dict = field(default_factory=dict)
    spaces: dict = field(default_factory=dict)

    def x(self, space: str, split: str) -> np.ndarray:
        return self.spaces[space][split]

    def score_auc(self) -> pd.DataFrame:
        """AUC of the fine-tuned 14 scores without k-means: about the ceiling of any clustering of them."""
        t = pd.DataFrame({f"{s} AUC": per_finding_auc(self.y[s], self.p[s]) for s in SPLITS}, index=FINDINGS)
        t.loc["mean of the 14"] = t.mean()
        return t


def load_baseline(data_dir: str, data_proc: str, checkpoint: str = CHECKPOINT, log=print) -> Baseline:
    """The baseline's x-rays and embeddings. The first call encodes the 60,602 training, 7,195 validation and 21,248 test
    x-rays with the fine-tuned model (a few minutes on the GPU) into `checkpoints/embeddings/supervised_all_process_dino_*.pkl`;
    later calls read those files (seconds)."""
    split = dict(zip(SPLITS, baseline_split(data_dir, data_proc)))
    b = Baseline()
    raw = {}
    for s, rows in split.items():
        f, z, p, m = encode_cached(CACHE / f"supervised_all_process_dino_{s}.pkl", checkpoint, data_proc, rows.image_id)
        x, mx = embed_cached(CACHE / f"best_age18_65_{s}.pkl", SELF_SUPERVISED, data_dir, ["train" if s != "test" else "test"],
                             image_ids=rows.image_id)
        m = m.reset_index(drop=True)
        m["age"] = pd.to_numeric(m.age, errors="coerce")
        b.meta[s], b.p[s], b.y[s] = m, p, finding_matrix(m.findings)
        raw[s] = {"f": f, "z": z, "lo": log_odds(p), "x": _aligned(x, mx, m)}
    scale_scores, scale_heads = StandardScaler().fit(raw["train"]["lo"]), StandardScaler().fit(raw["train"]["z"])
    b.spaces = {
        "384 numbers (self-supervised)": {s: raw[s]["x"] for s in SPLITS},
        "384 numbers (fine-tuned)": {s: raw[s]["f"] for s in SPLITS},
        "14 scores (fine-tuned)": {s: scale_scores.transform(raw[s]["lo"]) for s in SPLITS},
        "112 numbers (fine-tuned heads)": {s: scale_heads.transform(raw[s]["z"]) for s in SPLITS},
    }
    log(f"baseline ({checkpoint}): " + ", ".join(f"{s} {len(b.meta[s]):,}" for s in SPLITS) + " x-rays")
    return b


def baseline_reference(b: Baseline, spaces=("14 scores (fine-tuned)",), k: int = K_BASELINE, split: str = "test",
                       soft: bool = True) -> tuple[pd.DataFrame, dict]:
    """The baseline's own k-means rows on `split`: hard k-means with `k` clusters fitted and named on the training x-rays,
    and its soft assignment with the settings the baseline chose on validation (`SOFT_BASELINE`). Returns the table (one
    row per space and assignment, the `kmeans_report` metrics) and the fitted `KMeansClassifier`s by space."""
    rows, models = [], {}
    for space in spaces:
        _, hard, km = kmeans_report(b.x(space, "train"), b.meta["train"], b.x(space, split), b.meta[split], k)
        models[space] = km
        rows.append({"method": f"baseline k-means, k={k}, hard", "input": space, **hard})
        if soft and space in SOFT_BASELINE:
            n, t = SOFT_BASELINE[space]
            _, s = soft_report(km, b.x(space, split), b.meta["train"], b.meta[split], n, t)
            rows.append({"method": f"baseline k-means, k={k}, soft (n={n}, temperature={t:g})", "input": space, **s})
    return pd.DataFrame(rows), models

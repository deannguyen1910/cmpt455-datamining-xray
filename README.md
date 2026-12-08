# Chest x-ray clustering with ViT embeddings (CMPT 455)

## Setup

```
cd cmpt455-datamining-xray
pip install -r requirements.txt
echo "$(pwd)/data" > data_dir.txt   # where to save the data
```

- Needs a GPU and about 65 GB of disk.
- Run the notebooks from this folder (on Colab or Kaggle: `%cd cmpt455-datamining-xray` first).

## Run

1. `data.ipynb`: download, preprocess, split, remove outliers
2. `baseline_model.ipynb`
3. `best_model.ipynb`

| Test (21,248 x-rays) | Mean AUC | Balanced accuracy per finding | Accuracy (16 classes) | Balanced accuracy (16 classes) |
|---|---|---|---|---|
| Baseline | 0.777 | 68.6% | 48.6% | 8.8% |
| Best | 0.794 | 69.6% | 48.2% | 8.7% |

16 classes: the 14 findings, "No Finding" and "multiple". Always guessing "No Finding" gives 39.0% accuracy.

The trained models are in `checkpoints/`. To train again, uncomment the training cells.

## Other experiments (`experiments/`)

| Notebook | What | Test mean AUC |
|---|---|---|
| `cluster1` | Self-supervised ViT + k-means | 0.595* |
| `cluster1_DBSCAN` | Self-supervised ViT + DBSCAN | 0.543* |
| `cluster2` | Frozen ViT + 14 classifiers | 0.700* |
| `cluster3` | Frozen ViT + 14 small heads | 0.638* |
| `cluster4` | 14 small ViTs from scratch | 0.579* |
| `cluster5_supervised_all` | Fine-tuned ViT, 14 × 14 grid | 0.746* |
| `cluster5_supervised_all_grid28` | Fine-tuned ViT, 28 × 28 grid | 0.752* |
| `cluster6_gmm` | Gaussian mixture | 0.779 |
| `cluster7_association_rules` | Apriori and FP-growth | |
| `cluster8_optics_hierarchical` | OPTICS, hierarchical | 0.746 |
| `cluster9_semi_supervised` | PCKMeans, RCA | 0.750 |
| `cluster10_ensembles` | Ensembles of k-means | 0.778 |
| `cluster11_nmf` | NMF | 0.781 |
| `cluster12_bias_domain_shift` | Bias by sex, age and view | |
| `cluster13_outliers` | Outlier detection | |
| `cluster14_without_outliers` | Retrained without outliers | 0.778 |
| `cluster15_without_random` | Retrained without random x-rays | 0.784 |
| `cluster18_eva` | EVA vs LOF | 0.749 |
| `cluster19_knn` | k-NN classifier | 0.734 |
| `cluster20_age18_65_eva85` | EVA by age | 0.744 |

\* Old data (all ages, 256 px): not comparable with the others.

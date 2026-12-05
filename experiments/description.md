# Experiments

**Data:** NIH ChestX-ray14 (14 diseases + "No Finding"), split by patient:
- **training:** x-rays from the first 85% of patients (73,549); `train_subset` is a random 34,610 of them (`TRAIN_FRAC` 0.40)
- **validation:** the last 10% of patients (8,652 x-rays)
- **test:** NIH's official test split (25,596 x-rays); all results are reported on it

**Base model:** `checkpoints/best.pt` is a ViT-S/16 that starts from DINO (trained on ImageNet) and is then trained on the x-rays without labels (contrastive learning, `training.ipynb`).

In every notebook, k-means itself uses no labels: the labels only name the clusters afterwards, by the share of each disease in each cluster. "With labels" means the model learns from them.

**Results** (test split, k-means with k = 50):
- **mean AUC:** for each disease, how well the cluster scores rank the x-rays with it above those without (0.5 = chance, 1 = perfect), averaged over the 14
- **accuracy:** each x-ray gets one of 16 classes (14 diseases, "No Finding", "multiple"); always answering "No Finding" gets 38.5%
- **balanced accuracy:** the same 16 classes, the mean recall per class; chance is 6.25%
- **balanced accuracy per disease:** each disease as a yes/no question, averaged over the 14; chance is 50%
- **Infiltration only:** accuracy and balanced accuracy of has-it-or-not; always answering "no" gets 76.1% accuracy and 50% balanced accuracy

## `cluster1.ipynb`
```
X-ray ──▶ ViT (best.pt, or DINO) ──▶ 384 numbers ──▶ k-means
```
Data: 20,000 training x-rays, no labels

| mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|
| 0.595 | 40.6% | 6.9% | 57.2% |

## `cluster1_DBSCAN.ipynb`
```
X-ray ──▶ ViT (best.pt, or DINO) ──▶ 384 numbers ──▶ DBSCAN
```
Data: 20,000 training x-rays, no labels

| mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|
| 0.543 | not saved | not saved | not saved |

## `cluster2.ipynb` (design 1)
```
X-ray ──▶ ViT (best.pt, frozen) ──▶ 384 numbers ──▶ 14 classifiers ──▶ 14 scores ──▶ k-means
```
Data: the same 20,000 training x-rays, with labels

| mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|
| 0.700 | 45.1% | 8.0% | 64.8% |

## `cluster3.ipynb` (design 2)
```
X-ray ──▶ ViT (best.pt, frozen) ──▶ 384 numbers ──▶ 14 small heads ──▶ 14 x 8 = 112 numbers ──▶ k-means
```
Data: the same 20,000 training x-rays, with labels

| mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|
| 0.638 | 42.2% | 7.3% | 59.8% |

## `cluster4.ipynb` (design 3)
```
X-ray ──▶ 14 small ViTs (one per disease, from scratch) ──▶ 14 small heads ──▶ 14 x 8 = 112 numbers ──▶ k-means
```
Data: the same 20,000 training x-rays, with labels

| mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|
| 0.579 | 38.5% | 6.2% | 55.9% |

The small ViTs didn't learn (validation AUC 0.51–0.54).

## `cluster5_supervised.ipynb`
```
X-ray ──▶ ViT (from best.pt, fine-tuned) ──▶ 384 numbers ──▶ 14 heads ──▶ 14 scores ──▶ k-means
```
Data: 40,000 training x-rays, with labels (the ViT and the heads learn together)

| | mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|---|
| fine-tuned, 14 scores | 0.745 | 46.5% | 9.1% | 68.4% |
| self-supervised 384 numbers, same 40,000 x-rays | 0.613 | 41.1% | 7.0% | 58.8% |

## `cluster5_supervised_all.ipynb` (not run yet)
```
X-ray ──▶ ViT (from best.pt, fine-tuned) ──▶ 384 numbers ──▶ 14 heads ──▶ 14 scores ──▶ k-means
```
Data: all 73,549 training x-rays, with labels

No results yet.

## `cluster_infiltration_unsupervised.ipynb` (Infiltration only)
```
X-ray ──▶ ViT (new, trained from DINO without labels; or DINO) ──▶ 384 numbers ──▶ k-means
```
Data: 34,610 training x-rays, no labels

| ViT | AUC | accuracy | balanced accuracy |
|---|---|---|---|
| new self-supervised | 0.644 | 55.9% | 61.4% |
| DINO | 0.636 | 53.7% | 60.6% |

## `cluster_infiltration_supervised.ipynb` (Infiltration only)
```
X-ray ──▶ ViT (from best.pt, fine-tuned) ──▶ 384 numbers ──▶ 1 head ──▶ 8 numbers ──▶ k-means
```
Data: 34,610 training x-rays, with labels

| | AUC | accuracy | balanced accuracy |
|---|---|---|---|
| fine-tuned ViT | not finished | | |
| 1 logistic regression on the frozen best.pt 384 numbers | 0.683 | 65.0% | 64.3% |

The fine-tuning was stopped at epoch 3. The logistic regression's yes/no threshold was chosen on the validation set for the best balanced accuracy.

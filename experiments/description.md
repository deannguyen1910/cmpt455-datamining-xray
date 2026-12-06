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

## `cluster5_supervised_all.ipynb`
```
X-ray ──▶ ViT (from best.pt, fine-tuned) ──▶ 384 numbers ──▶ 14 heads ──▶ 14 scores ──▶ k-means
```
Data: all 73,549 training x-rays, with labels

| k-means on | mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|---|
| fine-tuned, 14 scores | 0.745 | 46.7% | 8.4% | 67.6% |
| fine-tuned, 384 numbers | 0.741 | 46.3% | 8.4% | 67.6% |
| fine-tuned, 14 x 8 = 112 numbers from the heads | 0.745 | 46.9% | 9.4% | 68.0% |
| design 1 (frozen best.pt + 14 classifiers), all labels | 0.720 | 45.3% | 8.0% | 65.5% |
| self-supervised 384 numbers | 0.616 | 41.7% | 7.1% | 58.3% |

Training was stopped during epoch 5; the best epoch was 3 (validation AUC 0.795). With all the labels instead of 20,000, the fine-tuned 14 scores go from 0.739 to 0.745 mean AUC, and design 1 from 0.709 to 0.720.

## `cluster5_supervised_all_grid28.ipynb`
```
X-ray ──▶ ViT-S/8 (from DINO, fine-tuned; 28 x 28 grid of 8-pixel patches) ──▶ 384 numbers ──▶ 14 heads ──▶ 14 scores ──▶ k-means
```
Data: all 73,549 training x-rays, with labels

| k-means on | mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|---|
| 28 x 28 grid, 14 scores | 0.752 | 47.1% | 8.6% | 68.3% |
| 28 x 28 grid, 384 numbers | 0.753 | 47.3% | 8.6% | 67.9% |
| 28 x 28 grid, 112 numbers from the heads | 0.754 | 47.0% | 8.6% | 68.4% |
| 14 x 14 grid (`cluster5_supervised_all`), 14 scores | 0.746 | 46.4% | 8.3% | 68.0% |

Training was stopped during epoch 3; the best epoch was 2 (validation AUC 0.802, against 0.795 for the 14 x 14 grid). Each epoch takes about 4 times as long (~690 s against ~170 s).

## `preprocess_512.ipynb` (new preprocessing)
```
raw x-ray (1024 x 1024) ──▶ trim the black border ──▶ contrast stretch ──▶ 512 x 512 ──▶ keep patients aged 18–65
```
A second copy of the data, next to the 256 x 256 one (which is unchanged):
- **trim:** rows and columns of almost pure black at the edges are cut off, from each edge inwards, at most 40% per side. About 25–35% of x-rays have some border, 10–14% more than 20 px. Bright labels in the border ("PORTABLE", "AP") stop the trim, so some black bands stay
- **512 x 512** instead of 256 x 256
- **ages 18–65:** 92,922 of the 112,120 x-rays (82.8% of train, 83.0% of test). NIH's ages: median 49, 16 x-rays above 100 (data-entry errors, up to 414)

All checks pass (same x-rays and splits, every file 512 x 512) except "less black than the 256 copy": a trimmed x-ray that is no longer square is padded with black back to a square, so the mean black share stays about the same (5.2% vs 5.1%); the worst x-ray drops from 30% to 24% black.

## `cluster5_supervised_all_process.ipynb` (on the new preprocessing)
```
X-ray (512, trimmed, 18–65) ──▶ ViT-S/16 at 224 (fine-tuned) ──▶ 384 numbers ──▶ 14 heads ──▶ 14 scores ──▶ k-means
```
Data: the same patients as every other notebook, keeping only the x-rays aged 18–65: 60,602 training, 7,195 validation, **21,248 test** x-rays. **These test numbers can't be compared with the sections above** (another test set); the table below tests every model on these same 21,248 x-rays. Always answering "No Finding" gets 38.9% accuracy on them.

Three models were trained on the new data:

| start | ViT input | best epoch | validation AUC | |
|---|---|---|---|---|
| DINO | 224 px | 8 (stopped during 12) | 0.801 | the main model |
| self-supervised `best.pt` | 224 px | 3 (stopped during 5) | 0.779 | |
| self-supervised `best.pt` | 448 px | none | | stopped during epoch 1 (~10 min per epoch) |

Same 21,248 test x-rays, k-means with k = 50 fitted on the same 60,602 training x-rays; the earlier models read the old 256 copy, as they were trained:

| model | k-means on | mean AUC | mean AUC, scores without k-means | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|---|---|---|
| self-supervised `best.pt` (no labels) | 384 numbers | 0.627 | | 41.8% | 7.1% | 59.2% |
| `supervised_all` (14 x 14, all ages, old data) | 14 scores | 0.744 | 0.784 | 47.5% | 9.3% | 67.6% |
| `supervised_all_grid28` (28 x 28, all ages, old data) | 14 scores | **0.752** | **0.793** | 47.5% | 8.7% | 68.1% |
| new data, from `best.pt` | 14 scores | 0.740 | 0.777 | 47.4% | 8.6% | 67.0% |
| new data, from `best.pt` | 384 numbers | 0.742 | 0.777 | 47.0% | 8.5% | 67.4% |
| new data, from `best.pt` | 112 numbers | 0.739 | 0.777 | 48.1% | 8.8% | 66.7% |
| **new data, from DINO** | 14 scores | 0.750 | 0.791 | **48.1%** | 8.8% | **69.0%** |
| new data, from DINO | 384 numbers | 0.741 | 0.791 | 47.2% | **10.0%** | 67.8% |
| new data, from DINO | 112 numbers | 0.748 | 0.791 | 47.9% | 8.7% | 68.5% |

- **The new preprocessing alone doesn't help:** started from `best.pt` and peaking at epoch 3 in both cases, the old data gives 0.744 / 0.784 and the new data 0.740 / 0.777 (with 13,000 fewer training x-rays)
- **Starting from DINO helps:** it keeps improving until epoch 8 (`best.pt` peaks at 3), and reaches the 28 x 28 grid model at a quarter of its cost (~140 s per epoch against ~690 s)
- The same model and k give 0.741 in one run of the notebook and 0.744 in another: differences under about 0.003 are noise
- The fine-tuned DINO scores reach 0.875 on the training x-rays against 0.791 on test: the model partly memorizes its training x-rays (Hernia: 0.987 vs 0.767)

### Number of clusters
k is chosen on the 7,195 validation x-rays (the smallest k within 0.002 of the best mean AUC), not on the test x-rays: **k = 50** (validation mean AUC 0.763 at k = 16, 0.764 at 32, 0.774 at 50, 0.764 at 75, 0.766 at 100, 0.762 at 200, 0.743 at 500; the curve is noisy).

All k on the test x-rays, DINO model, k-means on the 14 scores:

| k | 16 | 50 | 100 | 200 | 300 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|---|
| mean AUC | 0.739 | 0.750 | 0.751 | **0.752** | 0.750 | 0.746 | 0.735 | 0.710 |
| balanced accuracy per disease | 67.7% | 69.0% | **69.3%** | 69.1% | 69.1% | 69.0% | 68.4% | 67.2% |
| balanced accuracy (16 classes) | 8.4% | 8.8% | 9.1% | 9.7% | 10.2% | 10.8% | 11.1% | 11.9% |

Best at k = 50–200; beyond, each cluster is named by too few (partly memorized) training x-rays (about 30 at k = 2,000). The 16-class balanced accuracy keeps rising only because tiny clusters happen to be named after rare classes, which then get some recall by chance; the over-represented naming of the same metric peaks at k = 50–200 (25–28%) and falls at 2,000.

### Soft assignment
A test x-ray gets the weighted mean of its n nearest clusters' disease shares instead of its one cluster's (weight ∝ exp(-(d² - d²_nearest) / (temperature × s))). n and the temperature are chosen on the validation x-rays (by mean AUC); same clusters, k = 50, test x-rays:

| k-means on | assignment | mean AUC | accuracy | balanced accuracy per disease |
|---|---|---|---|---|
| 14 scores | hard | 0.750 | 47.8% | 69.0% |
| 14 scores | soft (n = 10, temperature 1) | **0.777** | **48.6%** | 68.7% |
| 112 numbers | hard | 0.748 | 47.9% | 68.5% |
| 112 numbers | soft (n = 10, temperature 2) | 0.775 | 47.6% | 67.9% |
| 384 numbers | hard | 0.741 | 47.6% | 67.8% |
| 384 numbers | soft (n = 5, temperature 0.5) | 0.773 | 47.9% | **68.8%** |

Soft assignment gains about 0.03 mean AUC on every input, closing two thirds of the gap to the scores without k-means (0.791). Balanced accuracy per disease doesn't move, because n was chosen for AUC; on the validation x-rays, n = 3 with temperature 0.5 keeps nearly all the AUC (0.787 vs 0.789) and raises balanced accuracy per disease (71.8% vs 71.1% hard).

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

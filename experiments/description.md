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

## Methods from the course (`cluster6`–`cluster16`), baseline `cluster5_supervised_all_process.ipynb`
Every notebook below starts from the same baseline: the DINO-start fine-tuned model of `cluster5_supervised_all_process.ipynb`, the same split (60,602 training, 7,195 validation, **21,248 test** x-rays aged 18–65) and its k-means (k = 50). Shared code:
- `src/embedding/model/baseline.py`: `load_baseline` encodes the x-rays once into `checkpoints/embeddings/supervised_all_process_dino_{train,val,test}.pkl` and builds the same k-means inputs; `baseline_reference` re-runs the baseline's k-means in every notebook
- `src/embedding/model/membership.py`: `membership_report` scores any clustering (hard labels or soft memberships) with exactly the metrics of `kmeans_report` (checked: identical numbers for k-means), plus the lecture's validation criteria (purity, entropy, Rand index, ARI, NMI, silhouette)

Settings (k, covariance type, temperature, rank, ...) are always chosen on the validation x-rays and the test x-rays are scored once. **Baseline on the test x-rays: mean AUC 0.750 hard, 0.777 soft; the 14 scores without clustering 0.791.** Differences under about 0.003 are noise (the same k-means gives 0.7495 in one notebook and 0.7501 in another); retraining the model moves the test mean AUC by up to about ±0.005 (`cluster14`, `cluster15`).

### Best model so far
**`cluster16_combination`: test mean AUC 0.794 against the baseline's 0.777, a gain of +0.018 (95% interval +0.014 to +0.022, bootstrap over test patients), better on all 14 findings.** It uses three fine-tuned models: the baseline's design, trained without the outliers, with seeds 0, 1 and 2. Their outputs are read two ways, by soft k-means on each model and by a Gaussian mixture on their averaged scores, and the two are combined with weights chosen on validation. **Simpler and almost as good:** the baseline's soft k-means on each of the three models, averaged (0.793). It also has the best 16-class accuracy of all (48.8%), which makes it the best all-round model.

The table is built from each notebook's test results (test x-rays, 21,248); a blank means the notebook didn't compute that number. `results/summary/best_models.csv` has the rows of `cluster5`–`cluster11` and `cluster16`. The 16-class columns:
- **accuracy:** the most common class of the x-ray's cluster(s); always answering "No Finding" gets 38.9%
- **balanced accuracy:** the same predictions, as the mean recall over the 16 classes; chance is 6.25%
- **over-represented:** balanced accuracy when each x-ray gets instead its most over-represented class (the class's share in its cluster(s) / its share among the training x-rays)

| model | notebook | mean AUC | accuracy | balanced accuracy | over-represented | balanced accuracy per disease |
|---|---|---|---|---|---|---|
| 3 fine-tuned models, their 14 scores averaged, without clustering (their ceiling, not a clustering) | `cluster16_combination` | 0.806 | | | | |
| **combination: Gaussian mixture + soft k-means per model, 3 models without outliers** | `cluster16_combination` | **0.794** | 48.2% | 8.7% | 29.8% | 69.5% |
| soft k-means (k = 50) on each of the 3 models, averaged | `cluster16_combination` | 0.793 | **48.8%** | 8.8% | 29.3% | 69.9% |
| NMF factors as weights (r = 24) on each of the 3 models, averaged | `cluster16_combination` | 0.793 | 39.0% | 6.25% | **30.2%** | 64.8% |
| fine-tuned 14 scores without clustering (one model, the baseline's ceiling, not a clustering) | `cluster5_supervised_all_process` | 0.791 | | | | |
| one model without outliers (lr 2e-4, seed 0) + k-means (k = 50), soft | `cluster16_combination` | 0.787 | 48.7% | 9.0% | 29.1% | 69.7% |
| baseline retrained without 5% random x-rays + k-means (k = 50), soft | `cluster15_without_random` | 0.784 | 48.2% | | | **70.1%** |
| NMF factors as weights, 112 head numbers (r = 24) | `cluster11_nmf` | 0.781 | 39.0% | 6.3% | 29.5% | 65.6% |
| NMF (r = 40) + k-means, soft, 112 head numbers | `cluster11_nmf` | 0.779 | 47.2% | 8.4% | 29.0% | 69.1% |
| Gaussian mixture, full covariance, k = 100, T = 4, 14 scores | `cluster6_gmm` | 0.779 | 47.3% | 8.4% | 29.5% | 68.3% |
| ensemble of 25 k-means, prediction averaging | `cluster10_ensembles` | 0.778 | | | | |
| baseline retrained without the 5% outliers + k-means (k = 50), soft | `cluster14_without_outliers` | 0.778 | 48.5% | | | 69.2% |
| **baseline: k-means (k = 50) on the 14 scores, soft** | `cluster5_supervised_all_process` | **0.777** | 48.6% | 8.8% | 26.8% | 68.7% |
| ensemble of 25 k-means, MCLA soft | `cluster10_ensembles` | 0.770 | 48.1% | | | 68.5% |
| PCKMeans, 20% of the labels as constraints, 14 scores | `cluster9_semi_supervised` | 0.750 | 48.0% | 9.4% | 25.7% | 68.7% |
| baseline: k-means (k = 50) on the 14 scores, hard | `cluster5_supervised_all_process` | 0.750 | 47.8% | 8.7% | 25.0% | 69.0% |
| k-means 1,000 + Ward, k = 50 | `cluster8_optics_hierarchical` | 0.747 | 47.9% | 8.7% | 24.3% | 68.4% |
| hierarchical, Ward, k = 200 | `cluster8_optics_hierarchical` | 0.746 | 47.6% | **9.6%** | 25.5% | 69.0% |
| self-supervised `best.pt` + RCA (5% of the labels) + k-means | `cluster9_semi_supervised` | 0.653 | 44.0% | 7.7% | 14.3% | 60.8% |
| self-supervised `best.pt` + k-means (no labels) | `cluster9_semi_supervised` | 0.627 | 41.5% | 7.0% | 13.7% | 59.4% |
| OPTICS, best DBSCAN cut | `cluster8_optics_hierarchical` | 0.604 | 40.1% | 6.7% | 9.5% | 58.7% |

What made `cluster16` better is **several models**, not a clustering method or the outlier removal:
- **averaging 3 models:** each model alone scores 0.795–0.800 without clustering; their average scores 0.806. Every readout gains with it: soft k-means scores 0.787 on one model and 0.793 on the 3 models, each clustered and then averaged
- **the combination adds little on top:** 0.794, against 0.793 for soft k-means per model alone. A plain average of the five readouts also gives 0.794, but with lower accuracy (46.5% against 48.2%)
- **the 16 classes barely move:**
  - **accuracy and balanced accuracy stay the same:** the combination gets 48.2% and 8.7%, the baseline 48.6% and 8.8%; every clustering of the fine-tuned models except NMF as weights stays within 47–49% and 8–10%
  - **only the over-represented naming gains,** from 26.8% to 29.8%; one model without outliers already reaches 29.1%
- **the outlier removal does nothing measurable** on its own (`cluster14`: +0.001, within noise). All 3 models are trained without the outliers, so its share can't be separated here
- **the lower learning rate may help a little, or be luck.** `cluster16` uses 2e-4, the baseline 3e-4. On the same x-rays, one model reaches 0.787 against `cluster14`'s 0.778. Without clustering, the three runs at 2e-4 reach 0.795–0.800 on test, against 0.791–0.795 for the three at 3e-4 (baseline, `cluster14`, `cluster15`). On validation there is no difference: 0.796–0.802 against 0.795–0.804

With one model, none of the methods of `cluster6`–`cluster11` beats the baseline beyond noise, although four score 0.001–0.004 higher:
- **within noise:** the same k-means gives 0.7495 in one notebook and 0.7501 in another
- **picked on the test x-rays:** each method's settings were chosen on validation, but choosing the best *method* by its test score would favour it
- **worse elsewhere:** NMF as weights almost always predicts "No Finding": its accuracy (39.0%) is the share of "No Finding" x-rays, and its balanced accuracy (6.3%) is chance. Its memberships are so spread out that every x-ray gets about the average class mix of the training x-rays. The Gaussian mixture has lower accuracy (47.3%) and balanced accuracy per disease (68.3%); the baseline has the best accuracy and is the simplest
- **the gain is soft assignment, not the method:** every soft reading (k-means, EM, MCLA, NMF weights, prediction averaging) reaches 0.770–0.781; every hard clustering of the fine-tuned outputs (k-means, EM, consensus, Ward) 0.746–0.752 (OPTICS and single linkage much lower)

Without fine-tuning the ViT, the best is the self-supervised embedding with a distance learned from 5% of the labels (RCA): 0.653, against 0.627 with no labels.

## `cluster6_gmm.ipynb` (EM / Gaussian mixture, lecture 03)
```
X-ray ──▶ fine-tuned ViT (baseline) ──▶ 14 scores / 112 numbers ──▶ Gaussian mixture (EM) ──▶ P(cluster | x) ──▶ named by the training x-rays
```
Grid on validation: covariance full / diag / spherical, k ∈ {16, 32, 50, 100}, memberships P(C | x)^(1/T) with T ∈ {1, 2, 4, 8}.

| k-means input | method | mean AUC | accuracy | balanced accuracy | balanced accuracy per disease |
|---|---|---|---|---|---|
| 14 scores | baseline k-means, hard | 0.750 | 47.8% | 8.7% | 69.0% |
| 14 scores | baseline k-means, soft (n = 10, T = 1) | 0.777 | 48.6% | 8.8% | 68.7% |
| 14 scores | GMM hard (diag, k = 50) | 0.749 | 48.3% | 8.8% | 68.1% |
| 14 scores | GMM soft, EM's own probabilities (spherical, k = 100, T = 1) | 0.771 | 48.4% | 9.5% | 69.3% |
| 14 scores | **GMM soft (full, k = 100, T = 4)** | **0.779** | 47.3% | 8.4% | 68.3% |
| 14 scores | GMM soft at the baseline's k = 50 (full, T = 4) | 0.773 | 46.9% | 8.3% | 67.4% |
| 112 numbers | baseline k-means, soft (n = 10, T = 2) | 0.775 | 47.6% | 8.5% | 68.0% |
| 112 numbers | GMM soft (diag, k = 100, T = 8) | 0.773 | 48.6% | 9.4% | 69.4% |

- **A tie with the baseline's soft k-means** (+0.002 on the 14 scores, −0.003 on the 112 numbers)
- EM's own probabilities are too sure (most test x-rays in one cluster); flattening them (T = 4) is what catches up: the baseline's ad hoc soft assignment was already close to a fitted mixture
- The BIC (no labels) picks full covariance with k = 50 (14 scores) and diag with k = 100 (112 numbers), close to the validation AUC's choice

## `cluster7_association_rules.ipynb` (Apriori / FP-growth, lecture 05)
Transactions: one per x-ray, items = its findings (or "No Finding"), `view=AP/PA`, `sex=M/F`, `age=18-35/36-50/51-65`, and in sections 6–8 its k-means cluster (`cluster=c`). Mined on the training x-rays, checked on the test x-rays. Apriori and FP-growth are written out (`src/embedding/model/rules.py`) and find exactly the same itemsets at every support (asserted).

| min support | frequent itemsets | closed | maximal | Apriori | FP-growth |
|---|---|---|---|---|---|
| 5% | 74 | 74 | 25 | 0.006 s | 0.13 s |
| 0.2% | 706 | 706 | 251 | 0.017 s | 0.13 s |
| 0.02% | 3,053 | 3,043 | 882 | 0.12 s | 0.14 s |
| 0.01% | 4,539 | 4,435 | 1,068 | 0.21 s | 0.15 s |

- **Apriori vs FP-growth:** Apriori (vectorized bit counting) is faster until 0.02% support; FP-growth's time stays flat and wins below it, as more and longer itemsets appear (the lecture's comparison)
- **Diseases that go together** (support ≥ 0.2%, by lift): Emphysema ⇒ Pneumothorax (lift 6.8, test 4.2), Consolidation + Effusion ⇒ Atelectasis (4.0, test 3.2), Cardiomegaly ⇒ Effusion (3.6, test 2.4). 51 rules, 92% still have lift > 1 on the test x-rays (correlation of training and test confidence 0.86)
- **Context ⇒ findings:** `view=AP` ⇒ Edema (lift 2.4, test 1.6), strongest for AP + female + 51–65 (3.0): the AP view is a confounder (see `cluster12`)
- **Clusters as items:** each cluster's strongest rule describes it, e.g. `cluster=14` ⇒ Emphysema (lift 20.9, test 6.2), `cluster=23` ⇒ Cardiomegaly (15.8, test 10.5), `cluster=4` ⇒ Mass (10.8, test 5.4). Lifts drop on the test x-rays: the model partly memorized its training x-rays
- **Co-occurrence kept by the clusters:** the pairwise lifts the clusters imply correlate with the true lifts at r = 0.77 (k = 16), 0.80 (k = 50) and 0.83 (k = 200) (log scale)
- **Rules as a classifier:** adding view, sex or age to the cluster's rules (`cluster=c + view=AP ⇒ finding`) does not beat the cluster alone on validation (0.7739 vs 0.7731 for the best context), so the test score stays the baseline's 0.750

## `cluster8_optics_hierarchical.ipynb` (OPTICS and hierarchical clustering, lecture 03)
```
X-ray ──▶ fine-tuned ViT (baseline) ──▶ 14 scores ──▶ OPTICS / agglomerative (15,000 training x-rays) ──▶ others join their nearest sampled x-ray
```
OPTICS with min_samples ∈ {10, 30, 100} (about 3 minutes each), cut as DBSCAN at ε = quantiles of the reachability, or with the ξ method; agglomerative with single, complete, average and Ward linkage, cut at k ∈ {16, 50, 100, 200}; and k-means into 1,000 small clusters followed by Ward on their centres (all training x-rays).

| method (chosen on validation) | mean AUC | accuracy | balanced accuracy | balanced accuracy per disease | silhouette |
|---|---|---|---|---|---|
| baseline k-means (k = 50), hard / soft | 0.750 / 0.777 | 48.1% / 48.6% | 8.8% / 8.8% | 69.0% / 68.6% | 0.108 |
| OPTICS, DBSCAN cut (min_samples 30, ε at the median reachability: 3 clusters + 50% noise) | 0.604 | 40.1% | 6.7% | 58.7% | 0.042 |
| OPTICS, ξ = 0.005 (min_samples 100: 4 clusters + 97% noise) | 0.537 | 40.1% | 7.1% | 53.2% | −0.184 |
| single linkage, k = 200 | 0.507 | 39.1% | 7.0% | 50.6% | −0.401 |
| complete linkage, k = 200 | 0.740 | 47.6% | **10.3%** | 68.4% | −0.015 |
| average linkage, k = 200 | 0.739 | 47.4% | 9.8% | 68.3% | −0.022 |
| Ward, k = 200 | 0.746 | 47.6% | 9.6% | 69.0% | −0.009 |
| Ward, k = 50 | 0.739 | 47.2% | 8.7% | 67.6% | 0.035 |
| k-means 1,000 + Ward, k = 50 | 0.747 | 47.9% | 8.7% | 68.4% | 0.056 |

- **No density clusters:** OPTICS finds no valleys. A DBSCAN cut gives one giant cluster plus noise (at the 90% quantile, 90% of the x-rays in one cluster), and ξ marks 97–99% of the x-rays as noise. The x-rays' disease scores form a continuum, not separate dense groups, which also explains DBSCAN's 0.543 in `cluster1_DBSCAN.ipynb`
- **Single linkage chains:** 99.9% of the x-rays end up in one cluster at every k (chance AUC)
- **Ward is k-means' criterion** and comes closest (0.746 at k = 200, 0.747 with 1,000 k-means clusters + Ward at k = 50), still not above the baseline. Complete linkage has the best 16-class balanced accuracy (10.3%): more small clusters named after rare classes
- Even the baseline's silhouette is 0.108 (lecture: > 0.5 = reasonable structure): no clustering of these x-rays has strong structure

## `cluster9_semi_supervised.ipynb` (semi-supervised clustering: must-link / cannot-link, lecture 03)
```
X-ray ──▶ self-supervised best.pt (384 numbers) or fine-tuned (14 scores) ──▶ PCKMeans with constraints, or RCA rescaling + k-means (k = 50)
```
Constraints from the labels of 1%, 5%, 20% or 100% of the training x-rays (each paired with 10 others: must-link = exactly the same findings, cannot-link = no finding in common), or from patients (consecutive x-rays of a patient must-linked, no label; only 47% of those pairs really have the same findings). **PCKMeans** (Basu et al. 2004): k-means + w × violated constraints, w chosen on validation. **RCA** (Bar-Hillel et al. 2003): a rescaling learned from the must-links (shrinks the directions that vary inside must-linked groups), then plain k-means; it also applies to new x-rays. Clusters named by all training x-rays (as everywhere) and also by the labelled ones only.

| input | constraints | PCKMeans | RCA + k-means | RCA, named by the labelled only |
|---|---|---|---|---|
| self-supervised 384 | none (plain k-means) | 0.627 | | |
| self-supervised 384 | labels 1% | 0.627 | 0.650 | 0.557 |
| self-supervised 384 | labels 5% | 0.627 | **0.653** | 0.606 |
| self-supervised 384 | labels 20% | 0.628 | 0.645 | 0.628 |
| self-supervised 384 | labels 100% | 0.623 | 0.650 | |
| self-supervised 384 | patients (no label) | 0.625 | | |
| fine-tuned 14 scores | none (plain k-means, the baseline) | 0.750 | | |
| fine-tuned 14 scores | labels 5% | 0.750 | 0.751 | 0.713 |
| fine-tuned 14 scores | labels 20% | 0.750 | 0.752 | 0.735 |
| fine-tuned 14 scores | labels 100% | 0.732 | 0.745 | |

(test mean AUC)

- **PCKMeans changes nothing on new x-rays:** with w ≥ 2 it satisfies almost every training constraint (violated must-links 98% → 2%), but it gets there by moving the constrained training x-rays between clusters; the centres barely move, so a test x-ray (nearest centre) gets the same cluster. With all labels it even hurts (0.732): the giant "No Finding" must-link group pulls clusters together
- **RCA helps the self-supervised embedding a little:** +0.018 to +0.025 mean AUC (0.627 → 0.645–0.653) from 1% of the labels on, but more labels don't add more: the must-links are mostly "No Finding" pairs, so the learned rescaling hardly changes. Still far below fine-tuning (0.750): constraints on 384 frozen numbers can't replace training the ViT with the labels
- **On the fine-tuned scores, constraints add nothing** (0.745–0.752): those labels are already in the model
- **Naming needs labels too:** with only the 1% labelled x-rays to name 50 clusters, the self-supervised clusters drop to 0.52–0.56; with 5% of labels the fine-tuned ones keep 0.713 of 0.750
- New test pairs with the same findings land in the same cluster only 2–3% of the time for every method, close to chance with 50 clusters (2%): the clusters don't group x-rays by their exact set of findings

## `cluster10_ensembles.ipynb` (cluster ensembles, lecture 03)
25 k-means components on the training x-rays: model-based (14 scores, k ∈ {25, 50, 100}, 3 starts), input-based (112 and 384 numbers), data-based (70% bagging), feature-based (8 of the 14 scores). Combined into 50 clusters by co-association + k-means (exact for the co-association distance, all x-rays), co-association + average linkage (10,000 x-rays), meta-clustering (MCLA, hard and soft), and prediction averaging.

| ensemble (test x-rays) | mean AUC |
|---|---|
| baseline k-means, hard / soft | 0.750 / 0.777 |
| single components (mean, model-based) | 0.749 |
| all 25, co-association + k-means | 0.750 |
| all 25, co-association + average linkage | 0.746 |
| all 25, MCLA hard / soft | 0.747 / 0.770 |
| all 25, prediction averaging | 0.778 |
| feature-based, prediction averaging | 0.778 |

| stability over 5 repeats (test mean AUC) | mean | std | ARI between repeats |
|---|---|---|---|
| one k-means, `n_init=1` | 0.750 | 0.0028 | 0.60 |
| one k-means, `n_init=4` (the baseline) | 0.752 | 0.0018 | 0.63 |
| model-based ensemble, co-association + k-means | 0.747 | 0.0018 | 0.57 |

- **No gain:** every consensus (hard) clustering scores like one k-means; only the soft readings (MCLA soft, prediction averaging) reach the baseline's soft k-means, and none beats it
- **Not more stable either:** the consensus varies as much between random starts as one k-means with 4 starts
- Diversity of the components (ARI within a group): feature-based 0.24, model-based 0.41, input-based 0.56, data-based 0.63

## `cluster11_nmf.ipynb` (non-negative matrix factorization, lecture 03)
NMF of the fine-tuned **14 probabilities** (r ∈ {2..10}) and of the **112 head numbers split into + and − parts** (224 columns, r ∈ {4..40}); approach 1 = k-means (k = 50) on the factors, approach 2 = each factor is a cluster (largest factor, or factors as soft weights); PCA of the same rank for comparison.

| input | method (rank chosen on validation) | mean AUC | accuracy | balanced accuracy per disease |
|---|---|---|---|---|
| 14 scores | baseline k-means, hard / soft | 0.750 / 0.777 | 47.8% / 48.6% | 69.0% / 68.7% |
| 14 probabilities | NMF + k-means, soft (r = 8) | 0.758 | 48.2% | 69.0% |
| 14 probabilities | NMF, largest factor (r = 8) | 0.682 | 38.9% | 64.6% |
| 14 probabilities | NMF factors as weights (r = 8) | 0.754 | 39.0% | 68.5% |
| 14 probabilities | PCA + k-means, soft (r = 4) | 0.755 | 48.5% | 68.7% |
| 224 head parts | NMF + k-means, soft (r = 40) | 0.779 | 47.2% | 69.1% |
| 224 head parts | **NMF factors as weights (r = 24)** | **0.781** | 39.0% | 65.6% |
| 224 head parts | PCA + k-means, soft (r = 14) | 0.777 | 47.5% | 69.0% |

- **About the baseline** at best (+0.004 mean AUC, within noise), and the factors-as-weights variant loses accuracy and balanced accuracy: it almost always predicts "No Finding" (accuracy 39.0%, the share of "No Finding"; 16-class balanced accuracy 6.3%, chance)
- **Readable topics** (14 probabilities, r = 6): Effusion + Consolidation, Mass + Nodule + Infiltration, Infiltration + Edema + Cardiomegaly, Atelectasis + Infiltration, Pleural thickening + Fibrosis, Pneumothorax + Emphysema. PCA of the same rank reconstructs slightly better (error 0.241 vs 0.265 at r = 6) but 43% of its basis entries are negative, so its components can't be read as parts
- Approach 2 with hard clusters is poor: r ≤ 40 clusters are too few

## `cluster12_bias_domain_shift.ipynb` (bias and domain shift, lectures 06 and 07)
The baseline per group of patients (sex, age band, view AP/PA), with 95% intervals from a bootstrap over test **patients**; what the embeddings encode; naming the clusters with one view's labels; a domain-adversarial network PA → AP.

**Re-run section 3 (per group) and the gaps:** the run below averaged each group's AUC over the findings present in that group, so groups were compared on different findings. The notebook now uses the same findings for every group (≥ 10 positive test x-rays in each: all but Hernia). In a 30-sample check of the fixed version, the AP − PA gaps stay, and the sex and age AUC gaps are within chance.

| test x-rays (baseline, k = 50) | AUC, scores | AUC, k-means hard | AUC, k-means soft | specificity | predicted / real findings |
|---|---|---|---|---|---|
| PA (9,387) | 0.797 | 0.755 | 0.780 | 65.7% | 0.87 |
| AP (11,861) | 0.757 | 0.714 | 0.742 | 59.6% | 0.92 |
| AP − PA (95% interval) | −0.039 (−0.061, −0.009) | −0.041 (−0.069, −0.019) | −0.038 (−0.059, −0.019) | −6.2% (−7.8, −4.3) | +0.044 (0.004, 0.080) |

- **The baseline is weaker on AP x-rays** (about −0.04 AUC, lower specificity, over-predicts disease). AP x-rays also have more disease (55% "No Finding" vs 63% for PA), so this may be harder cases rather than unfairness: the data can't separate the two
- **Every input encodes the view:** a logistic regression reads `view=AP` with test AUC 0.97 (14 scores) to 0.999 (self-supervised 384 numbers); the k-means clusters follow the view more than the findings (NMI with view 0.17–0.21, with the 16 classes 0.09–0.10 for the fine-tuned inputs). The self-supervised clusters follow sex most (NMI 0.19, findings 0.04)
- **Naming the clusters with PA labels only** costs the AP x-rays 0.039 (hard 0.714 → 0.675); naming within each view gives no gain (AP 0.711, PA 0.756)

Domain-adversarial network on the **self-supervised** 384 numbers (no AP label in them): labelled PA source, unlabelled AP target, 3 seeds each:

| | AP test AUC | PA test AUC | AP, k-means 50 named by PA | final domain accuracy | view readable (probe AUC) |
|---|---|---|---|---|---|
| no adaptation (λ = 0) | 0.690 | 0.731 | 0.639 | 0.85 | 0.92 |
| DANN λ = 0.1 | 0.661 | 0.720 | 0.620 | 0.59 | 0.92 |
| DANN λ = 0.3 | 0.629 | 0.698 | 0.597 | 0.56 | 0.89 |
| DANN λ = 1 | 0.613 | 0.669 | 0.592 | 0.56 | 0.89 |
| oracle: AP labels too | 0.734 | 0.746 | 0.618 | 0.80 | 0.99 |

- **Adaptation hurts:** the domain classifier is fooled (accuracy 0.85 → 0.56), but AP AUC falls 0.077 at λ = 1. The view carries real disease information (AP patients are sicker), so hiding it loses information; a new probe still reads the view (AUC 0.89), so the hiding is also incomplete
- Not comparable with the baseline's 0.714 / 0.742 on AP: the baseline's ViT was fine-tuned with all labels (AP included); this experiment never sees an AP label

## `cluster13_outliers.ipynb` (outlier detection)
```
X-ray ──▶ self-supervised 384 / fine-tuned 384 / fine-tuned 14 scores ──▶ k-NN distance (k = 20), LOF, distance to the centroid ──▶ the most unusual training x-rays
```
Three outlier scores in three embeddings, on the 60,602 training x-rays. The test x-rays are scored against the training x-rays. The code is in `src/embedding/model/outliers.py` (`OutlierScores`, k-NN on the GPU).

- **Two kinds of outliers.**
  - **Self-supervised embedding (no labels):** the top x-rays are bad images. Some are blank or noise exposures (e.g. `00007160_002`, `00012249_001`), others upside-down (`00007239_004`, `00006850_015`) or rotated. All of them look this way in the original NIH files.
  - **Fine-tuned 14 scores:** the top x-rays come from sick patients: 26% "No Finding" against 60% overall, and 1.4 findings per x-ray against 0.6.
- **The scores disagree:**
  - k-NN distance and distance to the centroid share 54–55% of their top 1% in each embedding; LOF shares only 5–40% with them.
  - The self-supervised outliers and the 14-score outliers share 2–5%.
- **Unusual images are often AP:** 52% of the top 1% by self-supervised k-NN distance are AP, against 35% of all training x-rays. They also have more black border and smaller original images.
- **Outlier test x-rays are harder for the baseline** (soft k-means, top 5% against the other 95% of test x-rays):
  - self-supervised k-NN distance: 0.748 against 0.777
  - fine-tuned 384 numbers, k-NN distance: 0.691 against 0.779

**Saved for retraining** in `results/cluster13_outliers/`:
- `train_without_outliers.csv`: the training x-rays without the top 5% by self-supervised k-NN distance (3,030 removed, 57,572 kept). 54% of the removed x-rays are AP and 42% are "No Finding" (60% of all). Each finding loses 6–12% of its training positives, Hernia 3%.
- `train_without_random.csv`: 3,030 random x-rays removed instead (seed 0). Each finding loses about 5% of its positives.

## `cluster14_without_outliers.ipynb` (the baseline retrained without the outliers)
```
X-ray (512, trimmed, 18–65; training without cluster13's 5% outliers) ──▶ ViT-S/16 (DINO start, fine-tuned, the baseline's settings) ──▶ 14 scores ──▶ k-means (k = 50)
```
Training uses 57,572 x-rays, `cluster13`'s `train_without_outliers.csv` (copied next to the x-rays); everything else is the baseline's. The best epoch was 11 and training stopped by patience after epoch 16. Validation AUC: 0.804 (baseline 0.801).

| test x-rays (21,248) | baseline | without outliers | difference (95% interval) |
|---|---|---|---|
| scores without k-means | 0.791 | 0.792 | +0.001 (−0.004, +0.006) |
| k-means, hard | 0.750 | 0.751 | +0.001 (−0.004, +0.006) |
| k-means, soft | 0.777 | 0.778 | +0.001 (−0.006, +0.008) |
| soft: accuracy / balanced accuracy per disease | 48.6% / 68.7% | 48.5% / 69.2% | |

- **No gain:** every difference is within noise.
- **Worse on unusual test x-rays.** On the top 5% test outliers, the scores without k-means drop from 0.773 to 0.758 (−0.015), against −0.002 on the other 95%. A model that never saw unusual x-rays reads them less well; soft k-means hides the drop (−0.001).

## `cluster15_without_random.ipynb` (control: 5% random x-rays removed)
The same as `cluster14`, but with 3,030 random training x-rays removed instead of the outliers (`train_without_random.csv`). It tests whether a change comes from *which* x-rays are removed, or only from having fewer x-rays and another training run. The best epoch was 10 and training stopped after epoch 15. Validation AUC: 0.795.

| test x-rays (21,248) | baseline | without random | difference (95% interval) | without outliers − without random (95% interval) |
|---|---|---|---|---|
| scores without k-means | 0.791 | 0.795 | +0.004 (−0.001, +0.009) | −0.003 (−0.007, +0.001) |
| k-means, hard | 0.750 | 0.751 | +0.001 (−0.004, +0.009) | 0.000 (−0.006, +0.006) |
| k-means, soft | 0.777 | 0.784 | +0.007 (+0.001, +0.013) | −0.006 (−0.012, −0.0002) |
| soft: accuracy / balanced accuracy per disease | 48.6% / 68.6% | 48.2% / 70.1% | | |

- **The random removal "wins" through Hernia:** Hernia rises by +0.077 (0.788 → 0.866, from 48 positive test x-rays). Without Hernia, the gain is +0.001.
- **Training noise:**
  - Removing 5% of the x-rays, outliers or random ones, moves the test mean AUC by up to about ±0.005.
  - Validation and test move apart: `cluster14` gains +0.003 on validation and +0.001 on test; `cluster15` loses 0.006 on validation and gains 0.004 on test.
  - Removing the outliers is no better than removing random x-rays.

## `cluster16_combination.ipynb` (the best of everything, combined): **the best model so far**
```
X-ray (512, trimmed, 18–65; training without the outliers) ──▶ 3 ViT-S/16 (DINO start, fine-tuned, seeds 0, 1, 2) ──▶ 3 x 14 scores ──▶ soft k-means per model + Gaussian mixture on their average ──▶ weighted average
```
**Stands on its own and follows the baseline's layout:**
- It finds the outliers itself, as `cluster13` does: the same 3,030 x-rays.
- It trains its own models in the baseline's layout. The settings are the baseline's except lr 2e-4: heads 2e-4 and ViT 2e-5, against the baseline's 3e-4 and 3e-5.
- Each new setting trains in its own folder, `checkpoints/combination_without_outliers_lr<lr>_seed<seed>_<hash>/`.
- The best epochs were 11, 10 and 8, each run stopped by patience. Each model takes about 35 minutes.

**Chosen on validation:**
- k = 32 for k-means on the averaged scores, read soft with n = 20 and T = 1
- the Gaussian mixture's T = 4
- the combination weights, by greedy ensemble selection (Caruana et al. 2004)

The test x-rays are scored once against the baseline, with a bootstrap over test patients.

The 16-class columns are those of "Best model so far": accuracy, balanced accuracy, and balanced accuracy with the over-represented class. Each member also gives every x-ray's shares of the 16 classes from the same clusters, and the combination averages them with its weights.

| test x-rays (21,248) | mean AUC | − baseline (95% interval) | accuracy | balanced accuracy | over-represented | balanced accuracy per disease |
|---|---|---|---|---|---|---|
| baseline: one model, k-means (k = 50), soft | 0.777 | | 48.6% | 8.8% | 26.7% | 68.5% |
| one model without outliers (seed 0), k-means (k = 50), soft | 0.787 | +0.010 (+0.004, +0.016) | 48.7% | 9.0% | 29.1% | 69.7% |
| 3 models, averaged scores: k-means (k = 32), soft | 0.788 | +0.011 (+0.007, +0.016) | 48.3% | 9.0% | 28.4% | 70.0% |
| 3 models, averaged scores: 25 k-means starts, averaged | 0.789 | +0.012 (+0.008, +0.017) | 48.4% | 8.8% | 28.4% | 69.9% |
| 3 models, averaged scores: Gaussian mixture (full, k = 100, T = 4) | 0.788 | +0.011 (+0.008, +0.016) | 47.3% | 8.5% | 29.8% | 68.7% |
| 3 models: NMF factors as weights (r = 24) on each, averaged | 0.793 | +0.016 (+0.011, +0.020) | 39.0% | 6.25% | **30.2%** | 64.8% |
| 3 models: k-means (k = 50), soft, on each, averaged | 0.793 | +0.016 (+0.012, +0.021) | **48.8%** | 8.8% | 29.3% | 69.9% |
| plain average of the 5 readouts above | 0.794 | | 46.5% | 8.1% | 29.7% | 69.5% |
| **combination** (Gaussian mixture 57%, soft k-means per model 43%) | **0.794** | **+0.018 (+0.014, +0.022)** | 48.2% | 8.7% | 29.8% | 69.5% |
| ceiling: the 3 models' scores averaged, no clustering | 0.806 | | | | | |

- **Better on every finding:** the gains range from +0.003 (Infiltration) to +0.047 (Hernia). Without Hernia, the mean goes from 0.776 to 0.791 (+0.015).
- **Several models are the gain.**
  - Each model alone scores 0.795–0.800 without clustering (validation 0.796–0.802); their average scores 0.806.
  - Clustering each model and then averaging (0.793) beats clustering their averaged scores (0.788).
- **The combination adds little.** The greedy selection keeps 2 of the 5 readouts. Its 0.794 equals a plain average of all five, and is +0.002 over the best single readout. Its weights do help the 16 classes: accuracy is 48.2%, against 46.5% for the plain average.
- **The 16 classes barely move.**
  - **Accuracy and balanced accuracy:** the combination gets 48.2% and 8.7%, the baseline 48.6% and 8.8%. Soft k-means per model is the most accurate, at 48.8%.
  - **Over-represented naming:** this is the only 16-class gain, from 26.7% to 28.4–30.2%. One model without outliers already reaches 29.1%.
  - **NMF:** almost always predicts "No Finding" (39.0%, the share of "No Finding" x-rays; balanced accuracy 6.25%, chance).
- The baseline row's k-means is refitted in every run of the notebook: 0.7771 in the first run, 0.7768 in this one, so the combination's gain reads +0.017 or +0.018.
- **Above the one-model ceiling:** 0.794 beats the baseline's scores without any clustering (0.791), but stays below the 3 models' own scores (0.806).
- **Not separated:** the outlier removal, which does nothing on its own (`cluster14`), and the lower learning rate (see "Best model so far").

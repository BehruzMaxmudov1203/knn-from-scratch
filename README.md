# K-Nearest Neighbors (KNN) from Scratch

A K-Nearest Neighbors classifier written with NumPy (no scikit-learn model code), evaluated on the
Breast Cancer Wisconsin (Diagnostic) dataset with a leakage-free protocol: hyperparameters are chosen
by cross-validation on the training set and the test set is used once. The selected model reaches
**94.69% test accuracy (107 of 113)**.

All numbers below are read from [`reports/metrics.json`](reports/metrics.json), which `python main.py`
writes.

## Results

| Model | 5-fold CV accuracy on the training set (mean ± std) | Test accuracy (n = 113) |
| :--- | :---: | :---: |
| Majority class ("benign") baseline | 0.6272 ± 0.0016 | 0.6283 |
| Reference configuration: k = 5, euclidean, uniform votes | 0.9670 ± 0.0184 | not evaluated |
| **Selected: k = 10, Minkowski (p = 3), uniform votes** | **0.9737 ± 0.0112** | **0.9469** |

Per-class recall of the selected model on the test set: malignant 0.9286 (39 of 42), benign 0.9577
(68 of 71).

Keys in `reports/metrics.json`: `baseline_majority_class`, `reference_configuration`,
`model_selection.selected`, `model_selection.cv_accuracy_mean` / `cv_accuracy_std`,
`test.accuracy`, `test.per_class_recall`, `test.confusion_matrix`.

The test accuracy is lower than the mean CV accuracy. With 113 test samples one prediction is worth
0.9 percentage points, so the two are within the expected variation, and the CV estimate of the best
of 160 candidates is itself optimistic.

<p align="center">
  <img src="reports/confusion_matrix.png" width="60%" alt="Confusion matrix of the selected model on the test set" />
</p>

### Model selection

Cross-validation accuracy against k for the selected metric and weighting (the band is ± 1 standard
deviation across folds), and the CV accuracy of every metric at the selected k:

<p align="center">
  <img src="reports/elbow_method.png" width="80%" alt="Training and cross-validation accuracy against k" />
</p>
<p align="center">
  <img src="reports/metrics_comparison.png" width="70%" alt="Mean CV accuracy of each distance metric at k = 10" />
</p>

At k = 10 the four metrics span 0.0154 in mean CV accuracy, and for the selected metric the values
of k from 5 to 12 span 0.0131. Both gaps are only slightly larger than the standard deviation of the
selected model's fold scores (0.0112), and k = 10 is a local peak, so several nearby configurations
would likely perform similarly on new data.

### Data overview

<p align="center">
  <img src="reports/data_distribution.png" width="55%" alt="Class distribution" />
</p>
<p align="center">
  <img src="reports/scatter_2d.png" width="65%" alt="The first two features coloured by class" />
</p>

### Changes to previously published results

Earlier versions of this README reported a best test accuracy of 96.46% (k = 8, and separately the
cosine metric). That figure came from choosing k and the metric by their test-set accuracy and from
standardising the test set with its own mean and standard deviation. Both problems are fixed (see the
evaluation protocol); the figure above is the accuracy of the configuration chosen without looking at
the test set.

## Quick start

```bash
git clone https://github.com/BehruzMaxmudov1203/knn-from-scratch.git
cd knn-from-scratch
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                     # writes reports/metrics.json and the plots in reports/
```

Options: `--dataset {breast_cancer,digits,iris,wine}`, `--output-dir DIR`, `--no-plots`, `--show`.
Python 3.11 or 3.12 is recommended (the CI matrix); the code uses features from Python 3.10.

Run the tests and the linter:

```bash
pip install -r requirements-dev.txt
pytest --cov
ruff check .
```

## Evaluation protocol

1. **Data**: Breast Cancer Wisconsin (Diagnostic), loaded with `sklearn.datasets.load_breast_cancer`
   (569 samples, 30 features, 212 malignant and 357 benign).
2. **Split**: one random 80/20 train/test split (`random_state=42`; 456 training and 113 test
   samples), made before any preprocessing. The split is not stratified; the test set has 42
   malignant and 71 benign samples.
3. **Preprocessing**: z-score standardisation. The mean and standard deviation are learned from the
   training data only (`utils.helpers.StandardScaler`); during cross-validation the scaler is refitted
   on the training part of every fold.
4. **Model selection**: grid search over k = 1 to 20, four metrics (euclidean, manhattan,
   Minkowski with p = 3, cosine) and two vote weightings (uniform, inverse distance), 160 candidates
   in total, scored by stratified 5-fold cross-validation on the training set
   (`models.train.select_hyperparameters`). Ties are broken by grid order.
5. **Final evaluation**: the selected configuration is refitted on the whole training set and
   evaluated once on the test set. A majority-class baseline is reported for comparison.

## How the classifier works and how it is verified

`models/knn.py` stores the training data in `fit`. For prediction it computes the distance matrix
between a block of query points and all training points with vectorised NumPy (matrix products for
euclidean and cosine distance, broadcasting for manhattan and Minkowski), keeps temporary arrays under
64 MB by processing the queries in blocks, selects the k nearest neighbours with `np.argpartition`,
and takes a uniform or distance-weighted vote. Vote ties go to the smallest class label.
`predict_proba` returns the normalised votes. Invalid parameters and inputs raise `ValueError`, and
calling a prediction method before `fit` raises `RuntimeError`.

The test suite (`tests/`) checks:

- **Parity with scikit-learn**: on the Breast Cancer, Iris and Wine datasets, predictions equal those
  of `sklearn.neighbors.KNeighborsClassifier` for every metric and weighting with k in {1, 5, 8, 15};
  probabilities (k = 7) and neighbour distances (k = 6) match as well.
- **Parity with the original implementation**: predictions equal those of the original loop-based
  version (`tests/reference_loop_knn.py`).
- **No leakage**: the scaler's statistics come from the training rows only, and the model-selection
  function never receives test data.
- **Reproducibility** and **input validation** (contract tests), plus an end-to-end run of `main.py`.

Prediction time of the original loop-based version against the vectorised version (k = 5, one run of
the old version and the median of five runs of the new one, measured once during the revision; no
benchmark script is committed, so the numbers are indicative only):

| Dataset (training × test samples) | Metric | Loop version | Vectorised |
| :--- | :--- | ---: | ---: |
| Breast Cancer (456 × 113) | euclidean | 0.406 s | 0.0023 s |
| Breast Cancer (456 × 113) | manhattan | 0.323 s | 0.0163 s |
| Digits (1438 × 359) | euclidean | 3.963 s | 0.0176 s |
| Digits (1438 × 359) | manhattan | 3.423 s | 0.3094 s |

## Project structure

```text
knn-from-scratch/
├── models/
│   ├── knn.py              # KNN classifier (NumPy)
│   └── train.py            # cross-validation, model selection, final evaluation
├── utils/
│   ├── data_loader.py      # scikit-learn dataset loaders
│   └── helpers.py          # train/test split, StandardScaler, confusion matrix
├── visualization/
│   └── plotter.py          # plotting functions (return matplotlib figures)
├── reports/                # metrics.json and plots written by main.py
├── tests/                  # pytest suite
├── config.py               # dataset, split and hyperparameter grid
├── main.py                 # command-line entry point
├── requirements.txt        # runtime dependencies
└── requirements-dev.txt    # test and lint tools
```

## Limitations

- A single 113-sample test set gives a coarse estimate: one misclassification changes the accuracy
  by 0.9 percentage points. Nested cross-validation would give a less noisy estimate of the whole
  procedure.
- The train/test split is random rather than stratified.
- Accuracy is the only selection criterion. For a diagnostic task the cost of a missed malignant case
  is higher than that of a false alarm, so recall on the malignant class would matter more in
  practice. This project is a learning exercise, not a medical tool.
- Prediction stores the whole training set and compares every query with every training point
  (brute force); it does not use tree-based indexes.

## Data

The datasets are loaded at run time from the copies bundled with scikit-learn; none are stored in
this repository.

## Authorship and AI assistance

The December 2026 revision (leakage-free scaling and cross-validated model selection, vectorised KNN,
input validation, tests, CI and this README) was implemented with an AI coding assistant (Claude);
the commits carry a `Co-Authored-By` trailer.

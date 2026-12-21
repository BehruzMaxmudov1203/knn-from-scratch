"""Train, select and evaluate the from-scratch KNN classifier.

Evaluation protocol
-------------------
1. Split the data once into training and test sets.
2. Choose k, the distance metric and the vote weighting with stratified
   5-fold cross-validation on the training set only (the scaler is refitted
   inside every fold).
3. Fit the selected configuration on the whole training set (scaler fitted on
   the training set) and evaluate it once on the test set.
4. Write every reported number to ``reports/metrics.json``.
"""

import argparse
import json
import logging
import os

import matplotlib.pyplot as plt
import numpy as np

import config
from models.train import (
    cross_validate_knn,
    k_curve,
    majority_class_baseline,
    metric_comparison,
    select_hyperparameters,
    train_and_evaluate,
)
from utils.data_loader import get_dataset
from utils.helpers import StandardScaler, train_test_split_custom
from visualization.plotter import (
    plot_confusion_matrix,
    plot_data_distribution,
    plot_elbow_method,
    plot_metrics_comparison,
    plot_scatter_2d,
)

DATASET_CHOICES = ('breast_cancer', 'digits', 'iris', 'wine')


def _round(value, ndigits=6):
    return round(float(value), ndigits)


def build_metrics_report(dataset_info, split_info, selection, reference_cv, baseline, results,
                         class_names):
    """Collect every reported number in a JSON-serialisable dictionary."""
    best = selection['best_params']
    return {
        'dataset': dataset_info,
        'split': split_info,
        'preprocessing': (
            'z-score standardisation; statistics fitted on the training set '
            '(on the training part of each fold during cross-validation)'
            if config.USE_STANDARDIZATION else 'none'
        ),
        'model_selection': {
            'cv': selection['cv'],
            'scoring': 'accuracy',
            'grid': {
                'k': [int(k) for k in config.K_RANGE],
                'metric': list(config.METRICS),
                'weights': list(config.WEIGHTS_OPTIONS),
            },
            'n_candidates': len(selection['results']),
            'tie_break': 'first in grid order (metric, weights, then smaller k)',
            'selected': best,
            'cv_accuracy_mean': _round(selection['best_cv_mean']),
            'cv_accuracy_std': _round(selection['best_cv_std']),
            'results': [
                {
                    'k': r['k'], 'metric': r['metric'], 'weights': r['weights'],
                    'cv_accuracy_mean': _round(r['cv_mean']),
                    'cv_accuracy_std': _round(r['cv_std']),
                }
                for r in selection['results']
            ],
        },
        'reference_configuration': {
            'k': config.K, 'metric': config.METRIC, 'weights': config.WEIGHTS,
            'cv_accuracy_mean': _round(reference_cv.mean()),
            'cv_accuracy_std': _round(reference_cv.std()),
        },
        'baseline_majority_class': {
            'majority_class': str(class_names[baseline['majority_class']]),
            'cv_accuracy_mean': _round(baseline['cv_mean']),
            'cv_accuracy_std': _round(baseline['cv_std']),
            'test_accuracy': _round(baseline['test_accuracy']),
        },
        'test': {
            'model': best,
            'n_test': split_info['n_test'],
            'accuracy': _round(results['accuracy']),
            'n_correct': int(np.sum(results['y_pred'] == results['y_true'])),
            'per_class_recall': {
                name: _round(acc) for name, acc in results['per_class_accuracy'].items()
            },
            'confusion_matrix': {
                'labels': [str(c) for c in class_names],
                'rows_true_columns_predicted': results['confusion_matrix'].tolist(),
            },
        },
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument('--dataset', choices=DATASET_CHOICES, default=config.DATASET_NAME,
                        help=f"dataset to use (default: {config.DATASET_NAME})")
    parser.add_argument('--output-dir', default=config.REPORTS_DIR,
                        help="directory for metrics.json and plots "
                             f"(default: {config.REPORTS_DIR})")
    parser.add_argument('--no-plots', action='store_true', help='skip plotting')
    parser.add_argument('--show', action='store_true', help='display the plots in a window')
    return parser.parse_args(argv)


def main(argv=None):
    """Run the full pipeline and return the metrics report."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='   %(message)s')
    dataset_name = args.dataset
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print(f"KNN FROM SCRATCH - {dataset_name.upper()} DATASET")
    print("=" * 60)

    # 1. Load data
    print(f"\n1. Loading data ({dataset_name})...")
    X, y, class_names = get_dataset(dataset_name)
    class_names = [str(c) for c in class_names]
    print(f"   Features: {X.shape[1]}")
    print(f"   Samples:  {X.shape[0]}")
    print(f"   Classes:  {class_names}")

    print("\n   Class distribution:")
    _, counts = np.unique(y, return_counts=True)
    for name, count in zip(class_names, counts, strict=True):
        print(f"      {name}: {count}")

    # 2. Train/test split (the test set is set aside until step 6)
    print(f"\n2. Train/test split (test size: {config.TEST_SIZE})...")
    X_train, X_test, y_train, y_test = train_test_split_custom(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    print(f"   Train: {len(X_train)}")
    print(f"   Test:  {len(X_test)}")

    # 3. Model selection on the training set only
    print(f"\n3. Model selection: stratified {config.CV_FOLDS}-fold CV on the training set...")
    selection = select_hyperparameters(
        X_train, y_train,
        k_values=config.K_RANGE,
        metrics=config.METRICS,
        weights_options=config.WEIGHTS_OPTIONS,
        n_splits=config.CV_FOLDS,
        random_state=config.RANDOM_STATE,
        scale=config.USE_STANDARDIZATION,
    )
    best = selection['best_params']
    print(f"   Candidates evaluated: {len(selection['results'])}")
    print(f"   Selected: k={best['k']}, metric='{best['metric']}', weights='{best['weights']}'")
    print(f"   CV accuracy: {selection['best_cv_mean']:.4f} "
          f"(+/- {selection['best_cv_std']:.4f})")

    reference_cv = cross_validate_knn(
        X_train, y_train, k=config.K, metric=config.METRIC, weights=config.WEIGHTS,
        cv=config.CV_FOLDS, random_state=config.RANDOM_STATE, scale=config.USE_STANDARDIZATION,
    )
    print(f"   Reference configuration (k={config.K}, metric='{config.METRIC}', "
          f"weights='{config.WEIGHTS}'): CV accuracy {reference_cv.mean():.4f} "
          f"(+/- {reference_cv.std():.4f})")

    # 4. Preprocessing fitted on the full training set
    print("\n4. Standardisation (fitted on the training set only)...")
    if config.USE_STANDARDIZATION:
        scaler = StandardScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print("   Standardised with training-set mean and standard deviation.")
    else:
        X_train_scaled, X_test_scaled = X_train, X_test
        print("   Not standardised (raw features).")

    # 5. Diagnostics from cross-validation (no test data involved)
    curve = k_curve(selection, X_train_scaled, y_train, best['metric'], best['weights'])
    metrics_results = metric_comparison(selection, best['k'], best['weights'])
    print(f"\n5. CV accuracy by metric (k={best['k']}, weights='{best['weights']}'):")
    for metric, acc in metrics_results.items():
        print(f"   {metric:12s}: {acc:.4f}")

    # 6. Final evaluation: the test set is used once
    print("\n6. Final evaluation on the held-out test set (used once)...")
    results = train_and_evaluate(
        X_train_scaled, X_test_scaled, y_train, y_test, class_names,
        k=best['k'], metric=best['metric'], weights=best['weights'],
    )
    results['y_true'] = y_test
    baseline = majority_class_baseline(
        y_train, y_test, n_splits=config.CV_FOLDS, random_state=config.RANDOM_STATE
    )
    print(f"   Test accuracy: {results['accuracy']:.4f} "
          f"({int(np.sum(results['y_pred'] == y_test))}/{len(y_test)})")
    print(f"   Majority-class baseline test accuracy: {baseline['test_accuracy']:.4f}")
    print("\n   Per-class recall:")
    for name, acc in results['per_class_accuracy'].items():
        print(f"      {name}: {acc:.4f}")

    cm = results['confusion_matrix']
    print("\n   Confusion matrix (rows: true, columns: predicted):")
    width = max(len(n) for n in class_names)
    print(" " * (width + 5) + "  ".join(class_names))
    for i, name in enumerate(class_names):
        print(f"   {name:{width}s}: " + "  ".join(str(v) for v in cm[i]))

    # 7. Metrics file
    dataset_info = {
        'name': dataset_name,
        'source': 'scikit-learn bundled dataset (sklearn.datasets)',
        'n_samples': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'class_counts': {name: int(c) for name, c in zip(class_names, counts, strict=True)},
    }
    split_info = {
        'method': 'random permutation (not stratified)',
        'test_size': config.TEST_SIZE,
        'random_state': config.RANDOM_STATE,
        'n_train': int(len(X_train)),
        'n_test': int(len(X_test)),
    }
    report = build_metrics_report(dataset_info, split_info, selection, reference_cv,
                                  baseline, results, class_names)
    metrics_path = os.path.join(output_dir, config.METRICS_FILE)
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(f"\n7. Metrics written to {metrics_path}")

    # 8. Plots
    if args.no_plots:
        print("\n8. Plotting skipped (--no-plots).")
    else:
        print(f"\n8. Plotting to {output_dir}/ ...")
        name = dataset_name.upper()

        def out(filename):
            return os.path.join(output_dir, filename)

        figures = [
            plot_data_distribution(y, class_names, title=f'{name} - Class distribution',
                                   save_path=out('data_distribution.png')),
            plot_scatter_2d(X, y, class_names, title=f'{name} - First two features',
                            feature1=0, feature2=1, save_path=out('scatter_2d.png')),
            plot_elbow_method(curve,
                              title=f"Accuracy vs k ({best['metric']}, {best['weights']}) - {name}",
                              save_path=out('elbow_method.png')),
            plot_confusion_matrix(cm, class_names, title=f'Confusion matrix (test set) - {name}',
                                  save_path=out('confusion_matrix.png')),
            plot_metrics_comparison(
                metrics_results, title=f"CV accuracy by metric (k={best['k']}) - {name}",
                ylabel='Mean CV accuracy (training set)', save_path=out('metrics_comparison.png')),
        ]
        if args.show:
            plt.show()
        for fig in figures:
            plt.close(fig)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"   Selected k:            {best['k']}")
    print(f"   Selected metric:       {best['metric']}")
    print(f"   Selected weights:      {best['weights']}")
    print(f"   CV accuracy (train):   {selection['best_cv_mean']:.4f} "
          f"+/- {selection['best_cv_std']:.4f}")
    print(f"   Test accuracy:         {results['accuracy']:.4f}")
    print(f"   Fit time:              {results['fit_time']:.4f} s")
    print(f"   Prediction time:       {results['predict_time']:.4f} s")
    return report


if __name__ == "__main__":
    main()

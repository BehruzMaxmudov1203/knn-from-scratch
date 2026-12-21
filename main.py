import numpy as np
import config
from utils.data_loader import get_dataset
from utils.helpers import train_test_split_custom, StandardScaler
from models.train import train_and_evaluate, compare_metrics, find_best_k
from visualization.plotter import (
    plot_elbow_method,
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_data_distribution,
    plot_scatter_2d
)


def main():
    """Asosiy funksiya"""

    print("=" * 60)
    print("KNN ALGORITMI - BREAST CANCER DATASET")
    print("=" * 60)

    # 1. Ma'lumotlarni yuklash
    print(f"\n1. Ma'lumotlarni yuklash ({config.DATASET_NAME})...")
    X, y, class_names = get_dataset(config.DATASET_NAME)
    print(f"   Xususiyatlar: {X.shape[1]} ta")
    print(f"   Ma'lumotlar: {X.shape[0]} ta")
    print(f"   Klasslar: {class_names}")

    # 1.1 Klasslar taqsimoti
    print("\nKlasslar taqsimoti:")
    unique, counts = np.unique(y, return_counts=True)
    for name, count in zip(class_names, counts):
        print(f"   {name}: {count} ta")

    # 2. Train/test bo'lish
    print(f"\n2. Train/test bo'lish (Test size: {config.TEST_SIZE})...")
    X_train, X_test, y_train, y_test = train_test_split_custom(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    print(f"   Train: {len(X_train)} ta")
    print(f"   Test: {len(X_test)} ta")

    # 3. Normalizatsiya
    print("\n3. Normalizatsiya...")
    if config.USE_STANDARDIZATION:
        # Statistics come from the training set only; the test set is
        # transformed with them (no test-set information leaks into scaling).
        scaler = StandardScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print("   Normalizatsiya qilindi (Standardization)!")
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test
        print("   Normalizatsiya qilinmadi (Raw features used)!")

    # 4. KNN ni o'qitish
    print(f"\n4. KNN ni o'qitish (K={config.K}, metric='{config.METRIC}')...")
    results = train_and_evaluate(
        X_train_scaled, X_test_scaled,
        y_train, y_test,
        class_names,
        k=config.K, metric=config.METRIC, weights=config.WEIGHTS
    )

    print(f"\n   Test accuracy: {results['accuracy']:.4f}")
    print("\n   Har bir klass uchun aniqlik:")
    for name, acc in results['per_class_accuracy'].items():
        print(f"      {name}: {acc:.4f}")

    # 5. Confusion Matrix
    print("\n5. Confusion Matrix:")
    cm = results['confusion_matrix']
    print("         Predicted")
    print("         " + "  ".join(class_names))
    for i, name in enumerate(class_names):
        row = f"{name:8s}: " + "  ".join([str(cm[i][j]) for j in range(len(class_names))])
        print(row)

    # 6. Metriclarni solishtirish
    print(f"\n6. Turli metriclarni solishtirish ({config.METRICS})...")
    metrics_results, best_metric = compare_metrics(
        X_train_scaled, X_test_scaled, y_train, y_test, metrics=config.METRICS
    )
    for metric, acc in metrics_results.items():
        print(f"   {metric:12s}: {acc:.4f}")
    print(f"\n   Eng yaxshi metric: {best_metric}")

    # 7. K ni tanlash
    print("\n7. K ni tanlash (Elbow Method)...")
    k_results = find_best_k(
        X_train_scaled, X_test_scaled, y_train, y_test, k_range=config.K_RANGE
    )
    print(f"   Eng yaxshi K: {k_results['best_k']}")
    print(f"   Eng yaxshi accuracy: {k_results['best_acc']:.4f}")

    # 8. Grafiklar
    print("\n8. Grafiklar chizish...")

    # Klasslar taqsimoti
    plot_data_distribution(y, class_names, title=f'{config.DATASET_NAME.upper()} - Klasslar taqsimoti')

    # 2D scatter plot (birinchi 2 xususiyat)
    plot_scatter_2d(X, y, class_names,
                    title=f'{config.DATASET_NAME.upper()} - 2D Vizualizatsiya',
                    feature1=0, feature2=1)

    # Elbow method grafigi
    plot_elbow_method(k_results, title=f'K qiymatiga bog\'liqlik - {config.DATASET_NAME.upper()}')

    # Confusion matrix
    plot_confusion_matrix(cm, class_names, title=f'Confusion Matrix - {config.DATASET_NAME.upper()}')

    # Metriclar solishtiruvi
    plot_metrics_comparison(metrics_results, title=f'Metriclar solishtiruvi - {config.DATASET_NAME.upper()}')

    # 9. Xulosa
    print("\n" + "=" * 60)
    print("XULOSA")
    print("=" * 60)
    print(f"""
{config.DATASET_NAME.upper()} DATASET NATIJALARI:
   - Eng yaxshi K: {k_results['best_k']}
   - Eng yaxshi metric: {best_metric}
   - Test accuracy: {k_results['best_acc']:.4f}
   - O'qitish vaqti: {results['fit_time']:.4f} sekund
   - Bashorat vaqti: {results['predict_time']:.4f} sekund

MA'LUMOT:
   - {X.shape[0]} ta ma'lumot
   - {X.shape[1]} ta xususiyat
   - {len(class_names)} ta klass: {class_names}

XULOSA:
   - KNN bu datasetda yaxshi ishladi
   - Eng yaxshi metric: {best_metric}
   - K={k_results['best_k']} optimal qiymat
""")


if __name__ == "__main__":
    main()

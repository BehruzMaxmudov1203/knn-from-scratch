import matplotlib.pyplot as plt
import numpy as np
import os

# Create reports directory if it doesn't exist
os.makedirs('reports', exist_ok=True)


def plot_elbow_method(k_results, title='K qiymatiga bog\'liqlik'):
    """
    Elbow method grafigi
    """
    plt.figure(figsize=(10, 6))
    plt.plot(k_results['k_values'], k_results['train_accs'],
             'bo-', label='Train', linewidth=2, markersize=8)
    if 'cv_means' in k_results:
        plt.plot(k_results['k_values'], k_results['cv_means'],
                 'ro-', label='Cross-validation (mean)', linewidth=2, markersize=8)
    else:
        plt.plot(k_results['k_values'], k_results['test_accs'],
                 'ro-', label='Test', linewidth=2, markersize=8)

    plt.xlabel('K qiymati', fontsize=12)
    plt.ylabel('Aniqlik', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.axvline(x=k_results['best_k'], color='green', linestyle='--',
                alpha=0.7, label=f"Eng yaxshi K={k_results['best_k']}")
    plt.legend()
    plt.tight_layout()
    plt.savefig('reports/elbow_method.png', dpi=300)
    plt.show()
    plt.close()


def plot_confusion_matrix(cm, class_names, title='Confusion Matrix'):
    """
    Confusion matrix grafigi (matplotlib bilan)
    """
    plt.figure(figsize=(8, 6))

    # Heatmap ni qo'lda chizamiz
    im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im)

    # Qiymatlarni yozamiz
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.xticks(np.arange(len(class_names)), class_names)
    plt.yticks(np.arange(len(class_names)), class_names)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig('reports/confusion_matrix.png', dpi=300)
    plt.show()
    plt.close()


def plot_metrics_comparison(results, title='Metriclar solishtiruvi'):
    """
    Turli metriclarni solishtirish grafigi
    """
    plt.figure(figsize=(10, 6))
    metrics = list(results.keys())
    scores = list(results.values())

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFE66D']
    bars = plt.bar(metrics, scores, color=colors[:len(metrics)])

    plt.ylabel('Accuracy', fontsize=12)
    plt.title(title, fontsize=14)
    plt.ylim(0.5, 1.0)
    plt.grid(axis='y', alpha=0.3)

    # Qiymatlarni ustiga yozish
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig('reports/metrics_comparison.png', dpi=300)
    plt.show()
    plt.close()


def plot_feature_importance(X, y, feature_names=None, title='Feature Importance'):
    """
    Xususiyatlarning ahamiyati (korrelyatsiya asosida)
    """
    # Oddiy correlation analysis
    correlations = []
    for i in range(X.shape[1]):
        corr = np.corrcoef(X[:, i], y)[0, 1]
        correlations.append(abs(corr))

    plt.figure(figsize=(12, 6))
    indices = np.argsort(correlations)[::-1]
    sorted_corr = [correlations[i] for i in indices]

    if feature_names is None:
        feature_names = [f'Feature {i}' for i in range(X.shape[1])]
    sorted_names = [feature_names[i] for i in indices]

    plt.bar(range(X.shape[1]), sorted_corr, color='steelblue')
    plt.xticks(range(X.shape[1]), sorted_names, rotation=45, ha='right', fontsize=9)
    plt.xlabel('Xususiyatlar', fontsize=12)
    plt.ylabel('Korrelyatsiya koeffitsienti', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/feature_importance.png', dpi=300)
    plt.show()
    plt.close()


def plot_data_distribution(y, class_names, title='Klasslar taqsimoti'):
    """
    Klasslar taqsimoti grafigi
    """
    plt.figure(figsize=(8, 6))

    unique, counts = np.unique(y, return_counts=True)
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFE66D']

    bars = plt.bar(class_names, counts, color=colors[:len(class_names)])
    plt.xlabel('Klasslar', fontsize=12)
    plt.ylabel('Ma\'lumotlar soni', fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(axis='y', alpha=0.3)

    # Qiymatlarni ustiga yozish
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
                 f'{int(height)}', ha='center', va='bottom', fontsize=11)

    plt.tight_layout()
    plt.savefig('reports/data_distribution.png', dpi=300)
    plt.show()
    plt.close()


def plot_scatter_2d(X, y, class_names, title='2D Vizualizatsiya', feature1=0, feature2=1):
    """
    2D scatter plot (birinchi 2 xususiyat)
    """
    plt.figure(figsize=(10, 8))

    colors = ['red', 'blue', 'green', 'orange', 'purple']
    markers = ['o', 's', '^', 'D', 'v']

    unique_classes = np.unique(y)
    for i, cls in enumerate(unique_classes):
        mask = (y == cls)
        plt.scatter(X[mask, feature1], X[mask, feature2],
                    c=colors[i % len(colors)],
                    label=class_names[i] if i < len(class_names) else f'Class {cls}',
                    alpha=0.7, s=50, marker=markers[i % len(markers)])

    plt.xlabel(f'Xususiyat {feature1 + 1}', fontsize=12)
    plt.ylabel(f'Xususiyat {feature2 + 1}', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/scatter_2d.png', dpi=300)
    plt.show()
    plt.close()


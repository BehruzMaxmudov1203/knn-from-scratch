import numpy as np
import time
from models.knn import KNN
from utils.helpers import confusion_matrix, accuracy_per_class


def train_and_evaluate(X_train, X_test, y_train, y_test, class_names, k=5, metric='euclidean', weights='uniform'):
    """
    KNN ni o'qitish va baholash
    """
    # KNN yaratish
    knn = KNN(k=k, metric=metric, weights=weights)

    # O'qitish vaqtini o'lchash
    start_time = time.time()
    knn.fit(X_train, y_train)
    fit_time = time.time() - start_time

    # Bashorat qilish
    start_time = time.time()
    y_pred = knn.predict(X_test)
    predict_time = time.time() - start_time

    # Baholash
    accuracy = knn.score(X_test, y_test)
    cm, classes = confusion_matrix(y_test, y_pred)
    per_class_acc = accuracy_per_class(y_test, y_pred, class_names)

    return {
        'model': knn,
        'y_pred': y_pred,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'per_class_accuracy': per_class_acc,
        'fit_time': fit_time,
        'predict_time': predict_time,
        'classes': classes
    }


def compare_metrics(X_train, X_test, y_train, y_test, metrics=['euclidean', 'manhattan', 'minkowski', 'cosine']):
    """
    Turli metriclarni solishtirish
    """
    results = {}
    for metric in metrics:
        knn = KNN(k=5, metric=metric)
        knn.fit(X_train, y_train)
        acc = knn.score(X_test, y_test)
        results[metric] = acc

    best_metric = max(results, key=results.get)
    return results, best_metric


def find_best_k(X_train, X_test, y_train, y_test, k_range=range(1, 21)):
    """
    Eng yaxshi K ni topish (Elbow Method)
    """
    train_accs = []
    test_accs = []

    for k in k_range:
        knn = KNN(k=k, metric='euclidean')
        knn.fit(X_train, y_train)

        train_acc = knn.score(X_train, y_train)
        test_acc = knn.score(X_test, y_test)

        train_accs.append(train_acc)
        test_accs.append(test_acc)

    best_k = k_range[np.argmax(test_accs)]
    best_acc = max(test_accs)

    return {
        'k_values': list(k_range),
        'train_accs': train_accs,
        'test_accs': test_accs,
        'best_k': best_k,
        'best_acc': best_acc
    }

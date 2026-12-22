"""Loaders for the scikit-learn bundled datasets used in the experiments."""


def load_iris_data():
    """Load the Iris dataset."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    return iris.data, iris.target, iris.target_names


def load_wine_data():
    """Load the Wine dataset."""
    from sklearn.datasets import load_wine
    wine = load_wine()
    return wine.data, wine.target, wine.target_names


def load_breast_cancer_data():
    """Load the Breast Cancer Wisconsin (Diagnostic) dataset."""
    from sklearn.datasets import load_breast_cancer
    cancer = load_breast_cancer()
    return cancer.data, cancer.target, cancer.target_names


def load_digits_data():
    """Load the Digits dataset (8x8 images, 64 features)."""
    from sklearn.datasets import load_digits
    digits = load_digits()
    return digits.data, digits.target, digits.target_names


def get_dataset(name='breast_cancer'):
    """Load a dataset by name.

    Options: 'iris', 'wine', 'breast_cancer', 'digits'.

    Returns
    -------
    X, y, class_names
    """
    datasets = {
        'iris': load_iris_data,
        'wine': load_wine_data,
        'breast_cancer': load_breast_cancer_data,
        'digits': load_digits_data
    }

    if name in datasets:
        return datasets[name]()
    raise ValueError(f"Unknown dataset '{name}'. Available: {list(datasets.keys())}")

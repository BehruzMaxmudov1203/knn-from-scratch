import numpy as np


def load_iris_data():
    """Iris dataset ni yuklash"""
    from sklearn.datasets import load_iris
    iris = load_iris()
    return iris.data, iris.target, iris.target_names


def load_wine_data():
    """Wine dataset ni yuklash"""
    from sklearn.datasets import load_wine
    wine = load_wine()
    return wine.data, wine.target, wine.target_names


def load_breast_cancer_data():
    """Breast Cancer dataset ni yuklash"""
    from sklearn.datasets import load_breast_cancer
    cancer = load_breast_cancer()
    return cancer.data, cancer.target, cancer.target_names


def load_digits_data():
    """Digits dataset ni yuklash"""
    from sklearn.datasets import load_digits
    digits = load_digits()
    return digits.data, digits.target, digits.target_names


def get_dataset(name='breast_cancer'):
    """
    Dataset ni nomi bo'yicha yuklash

    Options: 'iris', 'wine', 'breast_cancer', 'digits'
    """
    datasets = {
        'iris': load_iris_data,
        'wine': load_wine_data,
        'breast_cancer': load_breast_cancer_data,
        'digits': load_digits_data
    }

    if name in datasets:
        return datasets[name]()
    else:
        raise ValueError(f"Dataset '{name}' topilmadi. Mavjud: {list(datasets.keys())}")

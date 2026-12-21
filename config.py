"""Experiment configuration for main.py."""

# Dataset: 'iris', 'wine', 'breast_cancer' or 'digits'
DATASET_NAME = 'breast_cancer'
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Reference KNN configuration (reported with cross-validation for comparison)
K = 5
METRIC = 'euclidean'
WEIGHTS = 'uniform'

# Hyperparameter grid searched with cross-validation on the training set
K_RANGE = range(1, 21)
METRICS = ['euclidean', 'manhattan', 'minkowski', 'cosine']
WEIGHTS_OPTIONS = ['uniform', 'distance']
CV_FOLDS = 5

# Standardise features (scaler statistics come from training data only)
USE_STANDARDIZATION = True

# Output locations
REPORTS_DIR = 'reports'
METRICS_FILE = 'metrics.json'

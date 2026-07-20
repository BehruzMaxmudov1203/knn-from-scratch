# Dataset sozlamalari
DATASET_NAME = 'breast_cancer'  # 'iris', 'wine', 'breast_cancer', 'digits'
TEST_SIZE = 0.2
RANDOM_STATE = 42

# KNN sozlamalari
K = 5
METRIC = 'euclidean'
WEIGHTS = 'uniform'

# K ni tanlash
K_RANGE = range(1, 21)

# Metriclar
METRICS = ['euclidean', 'manhattan', 'minkowski', 'cosine']

# Normalizatsiya
USE_STANDARDIZATION = True

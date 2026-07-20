# 🩺 K-Nearest Neighbors (KNN) from Scratch in Python

[![Python Version](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Libraries](https://img.shields.io/badge/dependencies-numpy%20%7C%20matplotlib%20%7C%20scikit--learn-green.svg)](#)

This project features a clean, modular implementation of the **K-Nearest Neighbors (KNN)** classification algorithm from scratch in Python (without using scikit-learn's models). The codebase is structured into clear packages, trained on classic datasets (such as Breast Cancer), and analyzed using various distance metrics and neighbor parameters ($K$).

---

## 📁 Project Structure

The project is structured logically into dedicated modules and packages to ensure maintainability and extension:

```text
KNN/
├── models/                   # Model and training modules
│   ├── __init__.py           # Package init exposing key APIs
│   ├── knn.py                # Custom KNN classifier class from scratch
│   └── train.py              # Model training, evaluations, and tuning
├── utils/                    # Helper utilities
│   ├── __init__.py           
│   ├── data_loader.py        # Dataset loaders for standard sklearn datasets
│   └── helpers.py            # Train-test split, normalization, and custom metric helpers
├── visualization/            # Plotting and charting package
│   ├── __init__.py           
│   └── plotter.py            # Custom matplotlib visualizations
├── reports/                  # Generated high-resolution visualization plots
│   ├── data_distribution.png
│   ├── scatter_2d.png
│   ├── elbow_method.png
│   ├── metrics_comparison.png
│   └── confusion_matrix.png
├── config.py                 # Project configurations and hyperparameters
├── main.py                   # Main entry point to run the project
├── requirements.txt          # Third-party libraries list
└── .gitignore                # Files excluded from git tracking
```

---

## 🚀 Getting Started

### 1. Clone the repository and create a virtual environment:
```bash
git clone https://github.com/BehruzMaxmudov1203/knn-from-scratch.git
cd knn-from-scratch
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On macOS/Linux
```

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Run the application:
```bash
python main.py
```

---

## 📊 Results & Visualizations

Evaluating the custom KNN model on the Breast Cancer dataset produced the following analytical plots:

### 1. Class Distribution
Shows the ratio of malignant vs. benign cases in the dataset.
<p align="center">
  <img src="reports/data_distribution.png" width="70%" alt="Class Distribution" />
</p>

### 2. 2D Feature Scatter Plot
A 2D projection using the first two features to show class separation.
<p align="center">
  <img src="reports/scatter_2d.png" width="80%" alt="2D Scatter Plot" />
</p>

### 3. Hyperparameter Tuning (Elbow Method)
Model accuracy as a function of neighbor count ($K$). The highest test accuracy was achieved at **$K = 8$** ($96.46\%$).
<p align="center">
  <img src="reports/elbow_method.png" width="80%" alt="Elbow Method" />
</p>

### 4. Distance Metrics Comparison
Impact of different distance functions on accuracy:
- Euclidean
- Manhattan
- Minkowski ($p=3$)
- Cosine (Highest accuracy: $96.46\%$)
<p align="center">
  <img src="reports/metrics_comparison.png" width="80%" alt="Metrics Comparison" />
</p>

### 5. Confusion Matrix
Detailed counts of true vs. predicted classes ($K=5$ and Euclidean distance):
<p align="center">
  <img src="reports/confusion_matrix.png" width="70%" alt="Confusion Matrix" />
</p>

---

## 📝 Performance Summary

The performance of our custom KNN algorithm on the Breast Cancer dataset:

| Parameter / Metric | Value |
| :--- | :--- |
| **Optimal Neighbors (K)** | `K = 8` |
| **Best Distance Metric** | `Cosine distance` |
| **Maximum Test Accuracy** | **`96.46%`** |
| **Training Time** | `< 0.0001 seconds` (lazy learner save) |
| **Prediction Time** | `~0.18 seconds` |

This algorithm runs with identical accuracy compared to standard library models while maintaining zero external package dependency for modeling logic.

---

## 🛡 License

This project is licensed under the [MIT](LICENSE) License.

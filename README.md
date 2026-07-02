# Label Noise IDS

A machine learning framework for evaluating the impact of label noise on network intrusion detection systems (IDS).

## Overview

This project investigates how noisy labels affect the performance of intrusion detection models. Symmetric and asymmetric label noise are introduced at different levels, and the robustness of Logistic Regression and Random Forest classifiers is evaluated.

## Features

- Symmetric and asymmetric label noise simulation
- Logistic Regression and Random Forest classifiers
- Performance evaluation using:
  - Accuracy
  - Precision
  - Recall
  - Macro F1-score
- Comparison of model robustness under different noise levels

## Dataset

The experiments use the **Payload Network Traffic Dataset**, consisting of **79,881 samples**. After preprocessing and one-hot encoding, the dataset contains **1,505 numerical features**.


## Installation

```bash
git clone https://github.com/<your-username>/label-noise-ids.git
cd label-noise-ids
pip install -r requirements.txt
```

## Running the Experiments

```bash
python experiments/run_experiments.py
```

The experiment generates performance results for multiple label noise levels and saves them in the `results/` directory.

## Results

The framework evaluates model performance under noise levels ranging from **0% to 40%** using:

- Accuracy
- Precision
- Recall
- Macro F1-score

The generated results can be used to create performance tables and comparison plots for research analysis.

## Technologies

- Python
- Scikit-learn
- Pandas
- NumPy
- Matplotlib

## Authors

- Sitti Jaivardhan
- Thirumurugan A

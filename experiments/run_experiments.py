# =====================================================
# IMPORT LIBRARIES
# =====================================================

import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from models.classical import get_logistic, get_random_forest
from noise.symmetric import symmetric_noise
from noise.asymmetric import asymmetric_noise

# =====================================================
# CONFIGURATION
# =====================================================

# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "Payload_data_UNSW.csv")

LABEL_COLUMN = "label"

NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4]

# Create results directory properly
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SYMMETRIC_RESULT_PATH = os.path.join(RESULTS_DIR, "symmetric_results.csv")
ASYMMETRIC_RESULT_PATH = os.path.join(RESULTS_DIR, "asymmetric_results.csv")
# =====================================================
# LOAD DATASET
# =====================================================

print("Loading dataset...")

data = pd.read_csv(DATA_PATH)

print("Dataset shape:", data.shape)

# Separate features and label
y = data[LABEL_COLUMN]
X = data.drop(LABEL_COLUMN, axis=1)

# Convert categorical columns to numeric
X = pd.get_dummies(X)

# Encode labels to integers
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Normalize features
scaler = MinMaxScaler()
X = scaler.fit_transform(X)


# =====================================================
# TRAIN / TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

num_classes = len(np.unique(y))

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))


# =====================================================
# DEFINE MODELS
# =====================================================

models = {
    "Logistic Regression": get_logistic(),
    "Random Forest": get_random_forest()
}


# =====================================================
# SYMMETRIC NOISE EXPERIMENT
# =====================================================

print("\n===== SYMMETRIC NOISE EXPERIMENT =====")

symmetric_results = []

for noise in NOISE_LEVELS:

    print(f"\nNoise Level: {int(noise*100)}%")

    # Apply symmetric noise
    y_train_noisy = symmetric_noise(
        y_train,
        noise,
        num_classes
    )

    for model_name, model in models.items():

        # Train model
        model.fit(X_train, y_train_noisy)

        # Predict
        preds = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, preds)

        precision = precision_score(
            y_test,
            preds,
            average="macro"
        )

        recall = recall_score(
            y_test,
            preds,
            average="macro"
        )

        f1 = f1_score(
            y_test,
            preds,
            average="macro"
        )

        # Print results
        print(
            f"{model_name} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"Macro F1: {f1:.4f}"
        )

        # Store results
        symmetric_results.append({
            "model": model_name,
            "noise_rate": noise,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1
        })


# Save symmetric results
pd.DataFrame(symmetric_results).to_csv(
    SYMMETRIC_RESULT_PATH,
    index=False
)

print("\nSymmetric results saved to:", SYMMETRIC_RESULT_PATH)


# =====================================================
# ASYMMETRIC NOISE EXPERIMENT
# =====================================================

print("\n===== ASYMMETRIC NOISE EXPERIMENT =====")

asymmetric_results = []

# Create transition map (class i → class i+1)
transition_map = {
    i: (i + 1) % num_classes
    for i in range(num_classes)
}

for noise in NOISE_LEVELS:

    print(f"\nNoise Level: {int(noise*100)}%")

    # Apply asymmetric noise
    y_train_noisy = asymmetric_noise(
        y_train,
        noise,
        transition_map
    )

    for model_name, model in models.items():

        # Train model
        model.fit(X_train, y_train_noisy)

        # Predict
        preds = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, preds)

        precision = precision_score(
            y_test,
            preds,
            average="macro"
        )

        recall = recall_score(
            y_test,
            preds,
            average="macro"
        )

        f1 = f1_score(
            y_test,
            preds,
            average="macro"
        )

        # Print results
        print(
            f"{model_name} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"Macro F1: {f1:.4f}"
        )

        # Store results
        asymmetric_results.append({
            "model": model_name,
            "noise_rate": noise,
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1
        })


# Save asymmetric results
pd.DataFrame(asymmetric_results).to_csv(
    ASYMMETRIC_RESULT_PATH,
    index=False
)

print("\nAsymmetric results saved to:", ASYMMETRIC_RESULT_PATH)


# =====================================================
# COMPLETE
# =====================================================

print("\nAll experiments completed successfully.")
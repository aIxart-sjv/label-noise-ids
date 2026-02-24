# ============================================================
# CONFUSION MATRIX GENERATION SCRIPT
# Works with your label-noise-ids project structure
# ============================================================

import sys
import os

# ============================================================
# ADD PROJECT ROOT TO PYTHON PATH
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.insert(0, PROJECT_ROOT)


# ============================================================
# IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from noise.symmetric import symmetric_noise


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "Payload_data_UNSW.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "plots"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_COLUMN = "label"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")

data = pd.read_csv(DATA_PATH)

print("Dataset loaded.")
print("Shape:", data.shape)


# ============================================================
# PREPROCESS DATA
# ============================================================

y = data[LABEL_COLUMN]

X = data.drop(LABEL_COLUMN, axis=1)

# Convert categorical to numeric
X = pd.get_dummies(X)

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Normalize features
scaler = MinMaxScaler()
X = scaler.fit_transform(X)


# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

num_classes = len(np.unique(y))


# ============================================================
# GENERATE CONFUSION MATRICES
# ============================================================

print("\nGenerating confusion matrices...")

noise_levels = [0.0, 0.4]

for noise in noise_levels:

    print(f"\nProcessing noise level: {int(noise*100)}%")

    # Apply symmetric noise
    y_train_noisy = symmetric_noise(
        y_train,
        noise,
        num_classes
    )

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train_noisy)

    # Predict
    predictions = model.predict(X_test)

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    # Plot
    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        cmap="Blues",
        linewidths=0.5
    )

    plt.title(
        f"Confusion Matrix (Noise Level: {int(noise*100)}%)"
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # Save file
    filename = f"confusion_matrix_{int(noise*100)}.png"

    save_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


# ============================================================
# COMPLETE
# ============================================================

print("\nAll confusion matrices generated successfully.")
print("Location:", OUTPUT_DIR)
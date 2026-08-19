from pathlib import Path

import numpy as np
import pandas as pd


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =========================
# CONFIG
# =========================

FEATURES = [
    "age",
    "monthly_income",
    "loan_amount",
    "existing_debt",
    "late_payments",
    "employment_years",
]

THRESHOLD = 0.5

MODEL_PATH = PROJECT_ROOT / "data" / "model.npz"
TEST_PATH = PROJECT_ROOT / "data/split/test.csv"


# =========================
# FUNCTIONS
# =========================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# =========================
# LOAD MODEL
# =========================

model = np.load(MODEL_PATH)

weights = model["weights"]
bias = float(model["bias"])

mean = model["mean"]
std = model["std"]


# =========================
# LOAD TEST
# =========================

test = pd.read_csv(TEST_PATH)

X_test = test[FEATURES].to_numpy()
y_test = test["repaid"].to_numpy()


# =========================
# STANDARDIZATION
# =========================

X_test = (X_test - mean) / std


# =========================
# PREDICTION
# =========================

z = X_test @ weights + bias

probabilities = sigmoid(z)


# Probability → Class

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# =========================
# RESULT
# =========================

print(f"Test клиентов: {len(X_test)}")
print(f"Threshold: {THRESHOLD}")

print("\nПервые 10 предсказаний:")

for i in range(10):
    print(
        f"Probability: {probabilities[i]:.4f}"
        f" | Prediction: {predictions[i]}"
        f" | Target: {y_test[i]}"
    )
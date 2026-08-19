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
TEST_PATH = PROJECT_ROOT / "data/external/realistic_test_20000.csv"


# =========================
# FUNCTIONS
# =========================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def binary_cross_entropy(predictions, targets):
    epsilon = 1e-15

    predictions = np.clip(
        predictions,
        epsilon,
        1 - epsilon,
    )

    return -(
        targets * np.log(predictions)
        + (1 - targets) * np.log(1 - predictions)
    )


# =========================
# LOAD MODEL
# =========================

model = np.load(MODEL_PATH)

weights = model["weights"]
bias = float(model["bias"])

# ВАЖНО:
# используем mean/std старого TRAIN,
# сохранённые вместе с моделью
mean = model["mean"]
std = model["std"]


# =========================
# LOAD EXTERNAL TEST
# =========================

test = pd.read_csv(TEST_PATH)

X_test = test[FEATURES].to_numpy()
y_test = test["repaid"].to_numpy()


print("=========================")
print("EXTERNAL TEST")
print("=========================")

print(f"\nКлиентов: {len(test)}")


# =========================
# STANDARDIZATION
# =========================

# Никаких новых mean/std!
# Используем параметры TRAIN.
X_test = (
    X_test - mean
) / std


# =========================
# FORWARD PASS
# =========================

z = X_test @ weights + bias

probabilities = sigmoid(z)


# =========================
# TEST LOSS
# =========================

test_loss = binary_cross_entropy(
    probabilities,
    y_test,
).mean()


# =========================
# PROBABILITY -> CLASS
# =========================

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# =========================
# CONFUSION MATRIX
# =========================

tp = np.sum(
    (predictions == 1)
    & (y_test == 1)
)

tn = np.sum(
    (predictions == 0)
    & (y_test == 0)
)

fp = np.sum(
    (predictions == 1)
    & (y_test == 0)
)

fn = np.sum(
    (predictions == 0)
    & (y_test == 1)
)


# =========================
# METRICS
# =========================

accuracy = (
    (tp + tn)
    / len(y_test)
)

precision = (
    tp / (tp + fp)
    if (tp + fp) > 0
    else 0
)

recall = (
    tp / (tp + fn)
    if (tp + fn) > 0
    else 0
)

f1 = (
    2 * precision * recall
    / (precision + recall)
    if (precision + recall) > 0
    else 0
)


# =========================
# RESULTS
# =========================

print(f"Threshold: {THRESHOLD}")

print(f"\nTest Loss: {test_loss:.4f}")


print("\nConfusion Matrix:")

print(f"TP: {tp}")
print(f"TN: {tn}")
print(f"FP: {fp}")
print(f"FN: {fn}")


print("\nМетрики:")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")


# =========================
# FIRST 10 PREDICTIONS
# =========================

print("\nПервые 10 предсказаний:")

for i in range(min(10, len(test))):

    print(
        f"Probability: {probabilities[i]:.4f}"
        f" | Prediction: {predictions[i]}"
        f" | Target: {y_test[i]}"
    )
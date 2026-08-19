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


# =========================
# LOAD MODEL
# =========================

model = np.load(MODEL_PATH)

weights = model["weights"]
bias = float(model["bias"])

mean = model["mean"]
std = model["std"]


# =========================
# LOAD EXTERNAL TEST
# =========================

test = pd.read_csv(TEST_PATH)

X_test = test[FEATURES].to_numpy()
y_test = test["repaid"].to_numpy()


# =========================
# STANDARDIZATION
# =========================

X_test_scaled = (
    X_test - mean
) / std


# =========================
# PREDICTION
# =========================

z = X_test_scaled @ weights + bias

probabilities = sigmoid(z)

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# Добавляем результаты модели
# к исходным данным клиентов
result = test.copy()

result["probability"] = probabilities
result["prediction"] = predictions


# =========================
# ERRORS
# =========================

# False Positive:
# модель сказала 1,
# но реально 0
fp = result[
    (result["prediction"] == 1)
    & (result["repaid"] == 0)
]


# False Negative:
# модель сказала 0,
# но реально 1
fn = result[
    (result["prediction"] == 0)
    & (result["repaid"] == 1)
]


# =========================
# RESULT
# =========================

print("=========================")
print("ERROR ANALYSIS")
print("=========================")

print(f"\nВсего клиентов: {len(result)}")
print(f"False Positive: {len(fp)}")
print(f"False Negative: {len(fn)}")


# =========================
# FALSE POSITIVE
# =========================

print("\n=========================")
print("FALSE POSITIVE")
print("=========================")

print(
    fp[FEATURES]
    .mean()
    .round(2)
)


# =========================
# FALSE NEGATIVE
# =========================

print("\n=========================")
print("FALSE NEGATIVE")
print("=========================")

print(
    fn[FEATURES]
    .mean()
    .round(2)
)


# =========================
# CORRECT PREDICTIONS
# =========================

correct = result[
    result["prediction"]
    == result["repaid"]
]

print("\n=========================")
print("CORRECT")
print("=========================")

print(
    correct[FEATURES]
    .mean()
    .round(2)
)


# =========================
# EXAMPLES
# =========================

print("\n=========================")
print("ПРИМЕРЫ FALSE POSITIVE")
print("=========================")

print(
    fp[
        FEATURES
        + ["probability", "repaid"]
    ]
    .head(5)
    .round(4)
)


print("\n=========================")
print("ПРИМЕРЫ FALSE NEGATIVE")
print("=========================")

print(
    fn[
        FEATURES
        + ["probability", "repaid"]
    ]
    .head(5)
    .round(4)
)
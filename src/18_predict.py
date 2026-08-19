from pathlib import Path

import numpy as np


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =========================
# CONFIG
# =========================

THRESHOLD = 0.5

MODEL_PATH = PROJECT_ROOT / "data" / "model_external.npz"


# =========================
# FUNCTIONS
# =========================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# =========================
# NEW CLIENT
# =========================

# Совершенно новый клиент
age = 35
monthly_income = 650_000
loan_amount = 2_500_000
existing_debt = 500_000
late_payments = 1
employment_years = 8


# =========================
# FEATURE ENGINEERING
# =========================

loan_to_income = (
    loan_amount / monthly_income
)

debt_to_income = (
    existing_debt / monthly_income
)

total_debt_to_income = (
    (loan_amount + existing_debt)
    / monthly_income
)


# Все 9 признаков
client = np.array([
    age,
    monthly_income,
    loan_amount,
    existing_debt,
    late_payments,
    employment_years,
    loan_to_income,
    debt_to_income,
    total_debt_to_income,
])


# =========================
# LOAD MODEL
# =========================

model = np.load(MODEL_PATH)

weights = model["weights"]
bias = float(model["bias"])

mean = model["mean"]
std = model["std"]


# =========================
# STANDARDIZATION
# =========================

client_scaled = (
    client - mean
) / std


# =========================
# FORWARD PASS
# =========================

z = client_scaled @ weights + bias

probability = sigmoid(z)


# =========================
# CLASSIFICATION
# =========================

prediction = int(
    probability >= THRESHOLD
)


# =========================
# RESULT
# =========================

print("=========================")
print("CREDIT MODEL PREDICTION")
print("=========================")

print("\nКлиент:")
print(f"Возраст:             {age}")
print(f"Доход:               {monthly_income:,} KZT")
print(f"Кредит:              {loan_amount:,} KZT")
print(f"Текущий долг:        {existing_debt:,} KZT")
print(f"Просрочки:           {late_payments}")
print(f"Стаж:                {employment_years} лет")

print("\nСозданные признаки:")
print(f"loan_to_income:       {loan_to_income:.2f}")
print(f"debt_to_income:       {debt_to_income:.2f}")
print(f"total_debt_to_income: {total_debt_to_income:.2f}")

print("\nРезультат модели:")
print(f"Probability repaid=1: {probability:.2%}")
print(f"Threshold:            {THRESHOLD}")
print(f"Prediction:           {prediction}")

if prediction == 1:
    print("Модель прогнозирует: кредит будет возвращён")
else:
    print("Модель прогнозирует: кредит не будет возвращён")
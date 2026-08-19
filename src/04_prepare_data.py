from pathlib import Path

import pandas as pd


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]


FEATURES = [
    "age",
    "monthly_income",
    "loan_amount",
    "existing_debt",
    "late_payments",
    "employment_years",
]

TARGET = "repaid"


train = pd.read_csv(PROJECT_ROOT / "data/split/train.csv")
validation = pd.read_csv(PROJECT_ROOT / "data/split/validation.csv")
test = pd.read_csv(PROJECT_ROOT / "data/split/test.csv")


# X и y
X_train = train[FEATURES]
y_train = train[TARGET]

X_val = validation[FEATURES]
y_val = validation[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]


# Среднее и стандартное отклонение считаем ТОЛЬКО на Train
mean = X_train.mean()
std = X_train.std()


# Масштабируем все три выборки
X_train_scaled = (X_train - mean) / std
X_val_scaled = (X_val - mean) / std
X_test_scaled = (X_test - mean) / std


print("ДО:")
print(X_train.head())

print("\nСРЕДНЕЕ TRAIN:")
print(mean)

print("\nSTD TRAIN:")
print(std)

print("\nПОСЛЕ:")
print(X_train_scaled.head())
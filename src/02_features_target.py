from pathlib import Path

import pandas as pd


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]


df = pd.read_csv(PROJECT_ROOT / "data/raw/clients.csv")

FEATURES = [
    "age",
    "monthly_income",
    "loan_amount",
    "existing_debt",
    "late_payments",
    "employment_years",
]

TARGET = "repaid"


X = df[FEATURES]
y = df[TARGET]


print("DATASET:")
print(df.shape)

print("\nX:")
print(X.shape)
print(X.head())

print("\ny:")
print(y.shape)
print(y.head())
from pathlib import Path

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

TRAIN_PATH = PROJECT_ROOT / "data/split/train.csv"
EXTERNAL_TEST_PATH = PROJECT_ROOT / "data/external/realistic_test_20000.csv"


# =========================
# LOAD DATA
# =========================

train = pd.read_csv(TRAIN_PATH)
external = pd.read_csv(EXTERNAL_TEST_PATH)


# =========================
# BASIC INFO
# =========================

print("=========================")
print("DATA DRIFT CHECK")
print("=========================")

print(f"\nTrain клиентов:    {len(train)}")
print(f"External клиентов: {len(external)}")


# =========================
# FEATURES
# =========================

print("\n=========================")
print("СРАВНЕНИЕ ПРИЗНАКОВ")
print("=========================")


for feature in FEATURES:

    train_column = train[feature]
    external_column = external[feature]

    print(f"\n--- {feature} ---")

    print(
        f"{'':10s}"
        f"{'TRAIN':>15s}"
        f"{'EXTERNAL':>15s}"
    )

    print(
        f"{'mean':10s}"
        f"{train_column.mean():15.2f}"
        f"{external_column.mean():15.2f}"
    )

    print(
        f"{'std':10s}"
        f"{train_column.std():15.2f}"
        f"{external_column.std():15.2f}"
    )

    print(
        f"{'min':10s}"
        f"{train_column.min():15.2f}"
        f"{external_column.min():15.2f}"
    )

    print(
        f"{'median':10s}"
        f"{train_column.median():15.2f}"
        f"{external_column.median():15.2f}"
    )

    print(
        f"{'max':10s}"
        f"{train_column.max():15.2f}"
        f"{external_column.max():15.2f}"
    )


# =========================
# TARGET
# =========================

print("\n=========================")
print("TARGET: repaid")
print("=========================")


train_repaid_rate = train["repaid"].mean()
external_repaid_rate = external["repaid"].mean()


print(
    f"\nTRAIN:"
    f"\nrepaid = 1: {train_repaid_rate:.2%}"
    f"\nrepaid = 0: {1 - train_repaid_rate:.2%}"
)

print(
    f"\nEXTERNAL:"
    f"\nrepaid = 1: {external_repaid_rate:.2%}"
    f"\nrepaid = 0: {1 - external_repaid_rate:.2%}"
)
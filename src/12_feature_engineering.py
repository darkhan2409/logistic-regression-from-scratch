from pathlib import Path

import pandas as pd


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =========================
# CONFIG
# =========================

FILES = {
    "train": PROJECT_ROOT / "data/split/train.csv",
    "validation": PROJECT_ROOT / "data/split/validation.csv",
    "test": PROJECT_ROOT / "data/split/test.csv",
    "external": PROJECT_ROOT / "data/external/realistic_test_20000.csv",
}

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
FEATURES_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# FEATURE ENGINEERING
# =========================

def add_features(df):

    result = df.copy()

    result["loan_to_income"] = (
        result["loan_amount"]
        / result["monthly_income"]
    )

    result["debt_to_income"] = (
        result["existing_debt"]
        / result["monthly_income"]
    )

    result["total_debt_to_income"] = (
        (
            result["loan_amount"]
            + result["existing_debt"]
        )
        / result["monthly_income"]
    )

    return result


# =========================
# PROCESS FILES
# =========================

for name, path in FILES.items():

    df = pd.read_csv(path)

    df = add_features(df)

    output_path = (
        FEATURES_DIR / f"{name}.csv"
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print(
        f"{name:10s}"
        f" -> {output_path}"
        f" | {len(df)} клиентов"
    )


print("\nFeature Engineering закончен.")
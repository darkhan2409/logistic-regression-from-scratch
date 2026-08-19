from pathlib import Path

import pandas as pd


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =========================
# CONFIG
# =========================

INPUT_PATH = PROJECT_ROOT / "data/features/external.csv"

EXTERNAL_SPLIT_DIR = PROJECT_ROOT / "data" / "external_split"
EXTERNAL_SPLIT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = EXTERNAL_SPLIT_DIR / "train.csv"
VAL_PATH = EXTERNAL_SPLIT_DIR / "validation.csv"
TEST_PATH = EXTERNAL_SPLIT_DIR / "test.csv"

RANDOM_SEED = 42


# =========================
# LOAD DATA
# =========================

data = pd.read_csv(INPUT_PATH)

print(f"Всего клиентов: {len(data)}")


# =========================
# SHUFFLE
# =========================

# Перемешиваем клиентов,
# чтобы порядок строк не влиял на split
data = data.sample(
    frac=1,
    random_state=RANDOM_SEED,
).reset_index(drop=True)


# =========================
# SPLIT
# =========================

train_end = int(len(data) * 0.70)
val_end = int(len(data) * 0.85)


train = data.iloc[:train_end]
validation = data.iloc[train_end:val_end]
test = data.iloc[val_end:]


# =========================
# SAVE
# =========================

train.to_csv(
    TRAIN_PATH,
    index=False,
)

validation.to_csv(
    VAL_PATH,
    index=False,
)

test.to_csv(
    TEST_PATH,
    index=False,
)


# =========================
# RESULT
# =========================

print("\nSplit закончен:")

print(
    f"Train:      {len(train)} клиентов"
)

print(
    f"Validation: {len(validation)} клиентов"
)

print(
    f"Test:       {len(test)} клиентов"
)

print("\nTarget distribution:")

print(
    f"Train repaid=1: "
    f"{train['repaid'].mean():.2%}"
)

print(
    f"Val repaid=1:   "
    f"{validation['repaid'].mean():.2%}"
)

print(
    f"Test repaid=1:  "
    f"{test['repaid'].mean():.2%}"
)
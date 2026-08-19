from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = PROJECT_ROOT / "data" / "split"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(PROJECT_ROOT / "data/raw/clients.csv")


# Сначала отделяем Test — 15%
train_val, test = train_test_split(
    df,
    test_size=0.15,
    random_state=42,
    stratify=df["repaid"],
)


# Осталось 85%.
# Из них выделяем Validation так,
# чтобы от исходного Dataset получилось примерно 15%.
validation_share = 0.15 / 0.85

train, validation = train_test_split(
    train_val,
    test_size=validation_share,
    random_state=42,
    stratify=train_val["repaid"],
)


train.to_csv(SPLIT_DIR / "train.csv", index=False)
validation.to_csv(SPLIT_DIR / "validation.csv", index=False)
test.to_csv(SPLIT_DIR / "test.csv", index=False)


print("ALL:       ", len(df))
print("TRAIN:     ", len(train))
print("VALIDATION:", len(validation))
print("TEST:      ", len(test))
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
    "loan_to_income",
    "debt_to_income",
    "total_debt_to_income",
]

TRAIN_PATH = PROJECT_ROOT / "data/external_split/train.csv"
VAL_PATH = PROJECT_ROOT / "data/external_split/validation.csv"

MODEL_PATH = PROJECT_ROOT / "data" / "model_external.npz"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 100
LEARNING_RATE = 0.1
EPOCHS = 1000
PATIENCE = 5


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
# LOAD DATA
# =========================

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VAL_PATH)

X_train_df = train[FEATURES]
y_train = train["repaid"].to_numpy()

X_val_df = validation[FEATURES]
y_val = validation["repaid"].to_numpy()


# =========================
# STANDARDIZATION
# =========================

# Считаем только по новому Train
mean = X_train_df.mean()
std = X_train_df.std()

X_train = (
    (X_train_df - mean) / std
).to_numpy()

X_val = (
    (X_val_df - mean) / std
).to_numpy()


# =========================
# MODEL
# =========================

weights = np.zeros(len(FEATURES))
bias = 0.0


# =========================
# EARLY STOPPING
# =========================

best_val_loss = float("inf")

best_weights = weights.copy()
best_bias = bias
best_epoch = 0

epochs_without_improvement = 0


# =========================
# TRAINING
# =========================

for epoch in range(EPOCHS):

    total_loss = 0.0
    total_objects = 0

    # -------------------------
    # TRAIN BATCHES
    # -------------------------

    for start in range(
        0,
        len(X_train),
        BATCH_SIZE,
    ):

        end = start + BATCH_SIZE

        X_batch = X_train[start:end]
        y_batch = y_train[start:end]

        batch_size = len(X_batch)


        # 1. Forward Pass

        z = X_batch @ weights + bias

        probabilities = sigmoid(z)


        # 2. Loss

        loss = binary_cross_entropy(
            probabilities,
            y_batch,
        ).mean()

        total_loss += loss * batch_size
        total_objects += batch_size


        # 3. Gradients

        dw = (
            X_batch.T
            @ (probabilities - y_batch)
            / batch_size
        )

        db = np.mean(
            probabilities - y_batch
        )


        # 4. Gradient Descent

        weights = (
            weights
            - LEARNING_RATE * dw
        )

        bias = (
            bias
            - LEARNING_RATE * db
        )


    # =========================
    # TRAIN LOSS
    # =========================

    mean_train_loss = (
        total_loss / total_objects
    )


    # =========================
    # VALIDATION
    # =========================

    z_val = X_val @ weights + bias

    val_probabilities = sigmoid(z_val)

    val_loss = binary_cross_entropy(
        val_probabilities,
        y_val,
    ).mean()


    # =========================
    # RESULT
    # =========================

    print(
        f"Epoch {epoch + 1:4d}/{EPOCHS}"
        f" | Train Loss: {mean_train_loss:.4f}"
        f" | Val Loss: {val_loss:.4f}"
    )


    # =========================
    # EARLY STOPPING
    # =========================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_weights = weights.copy()
        best_bias = bias
        best_epoch = epoch + 1

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

        print(
            f"  Нет улучшения: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly Stopping!")
            break


# =========================
# RESTORE BEST MODEL
# =========================

weights = best_weights
bias = best_bias


# =========================
# RESULT
# =========================

print("\n=========================")
print("ЛУЧШАЯ EXTERNAL МОДЕЛЬ")
print("=========================")

print(f"\nЛучшая эпоха: {best_epoch}")
print(f"Лучший Val Loss: {best_val_loss:.4f}")

print("\nЛучшие веса:")

for feature, weight in zip(
    FEATURES,
    weights,
):
    print(
        f"{feature:25s} = {weight:.4f}"
    )

print(f"\nBias = {bias:.4f}")


# =========================
# SAVE MODEL
# =========================

np.savez(
    MODEL_PATH,
    weights=weights,
    bias=bias,
    mean=mean.to_numpy(),
    std=std.to_numpy(),
)

print("\nМодель сохранена:")
print(MODEL_PATH)
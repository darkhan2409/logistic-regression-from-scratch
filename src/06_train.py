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

BATCH_SIZE = 100
LEARNING_RATE = 0.1

# Максимальное количество эпох
EPOCHS = 1000

# Early Stopping
PATIENCE = 5

TRAIN_PATH = PROJECT_ROOT / "data/split/train.csv"
VALIDATION_PATH = PROJECT_ROOT / "data/split/validation.csv"

MODEL_PATH = PROJECT_ROOT / "data" / "model.npz"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# =========================
# FUNCTIONS
# =========================

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def binary_cross_entropy(predictions, targets):
    epsilon = 1e-15

    # Защита от log(0)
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
# DATA
# =========================

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)


# Train
X_train_df = train[FEATURES]
y_train = train["repaid"].to_numpy()


# Validation
X_val_df = validation[FEATURES]
y_val = validation["repaid"].to_numpy()


# =========================
# STANDARDIZATION
# =========================

# mean/std считаем ТОЛЬКО по Train
mean = X_train_df.mean()
std = X_train_df.std()


# Стандартизируем Train
X_train = (
    (X_train_df - mean) / std
).to_numpy()


# Validation стандартизируем
# используя mean/std от Train
X_val = (
    (X_val_df - mean) / std
).to_numpy()


# =========================
# MODEL
# =========================

# Начальные параметры модели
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


    # =========================
    # TRAIN
    # =========================

    for start in range(
        0,
        len(X_train),
        BATCH_SIZE,
    ):

        end = start + BATCH_SIZE

        X_batch = X_train[start:end]
        y_batch = y_train[start:end]

        batch_size = len(X_batch)


        # -------------------------
        # 1. Forward Pass
        # -------------------------

        z = X_batch @ weights + bias

        probabilities = sigmoid(z)


        # -------------------------
        # 2. Loss
        # -------------------------

        loss = binary_cross_entropy(
            probabilities,
            y_batch,
        ).mean()

        total_loss += loss * batch_size
        total_objects += batch_size


        # -------------------------
        # 3. Gradients
        # -------------------------

        # ∂Loss/∂w
        dw = (
            X_batch.T
            @ (probabilities - y_batch)
            / batch_size
        )

        # ∂Loss/∂b
        db = np.mean(
            probabilities - y_batch
        )


        # -------------------------
        # 4. Gradient Descent
        # -------------------------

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

    # Только Forward Pass
    z_val = X_val @ weights + bias

    val_probabilities = sigmoid(z_val)


    # Validation Loss
    val_loss = binary_cross_entropy(
        val_probabilities,
        y_val,
    ).mean()


    # =========================
    # EPOCH RESULT
    # =========================

    print(
        f"Epoch {epoch + 1:4d}/{EPOCHS}"
        f" | Train Loss: {mean_train_loss:.4f}"
        f" | Val Loss: {val_loss:.4f}"
    )


    # =========================
    # EARLY STOPPING CHECK
    # =========================

    if val_loss < best_val_loss:

        # Новый лучший Validation Loss
        best_val_loss = val_loss

        # Сохраняем лучшие параметры
        best_weights = weights.copy()
        best_bias = bias

        best_epoch = epoch + 1

        # Сбрасываем patience
        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

        print(
            "  Нет улучшения:"
            f" {epochs_without_improvement}/{PATIENCE}"
        )

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly Stopping!")
            break


# =========================
# RESTORE BEST MODEL
# =========================

# Возвращаем лучшие параметры
# по Validation
weights = best_weights
bias = best_bias


# =========================
# TRAINING RESULT
# =========================

print("\n=========================")
print("ЛУЧШАЯ МОДЕЛЬ")
print("=========================")

print(f"\nЛучшая эпоха: {best_epoch}")
print(f"Лучший Val Loss: {best_val_loss:.4f}")

print("\nЛучшие веса:")

for feature, weight in zip(FEATURES, weights):
    print(
        f"{feature:20s} = {weight:.4f}"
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
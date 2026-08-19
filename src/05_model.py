from pathlib import Path

import numpy as np


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]


NUM_FEATURES = 6

# Начальные параметры модели
weights = np.zeros(NUM_FEATURES)
bias = 0.0


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_probability(X):
    z = X @ weights + bias
    return sigmoid(z)


print("Веса:")
print(weights)

print("\nBias:")
print(bias)




import pandas as pd


FEATURES = [
    "age",
    "monthly_income",
    "loan_amount",
    "existing_debt",
    "late_payments",
    "employment_years",
]


# Загружаем Train
train = pd.read_csv(PROJECT_ROOT / "data/split/train.csv")

X_train = train[FEATURES]
y_train = train["repaid"]


# Считаем mean/std только по Train
mean = X_train.mean()
std = X_train.std()

X_train_scaled = (X_train - mean) / std


# Берём 32 клиента
batch_size = 32

X_batch = X_train_scaled.iloc[:batch_size].to_numpy()
y_batch = y_train.iloc[:batch_size].to_numpy()

    
# Forward Pass
probabilities = predict_probability(X_batch)


print("\nX Batch:")
print(X_batch)

print("\nTargets Batch:")
print(y_batch)

print("\nPredictions Batch:")
print(probabilities)


def binary_cross_entropy(prediction, target):
    epsilon = 1e-15

    prediction = np.clip(
        prediction,
        epsilon,
        1 - epsilon,
    )

    loss = -(
        target * np.log(prediction)
        + (1 - target) * np.log(1 - prediction)
    )

    return loss



loss = binary_cross_entropy(probabilities, y_batch).mean()
print(f"\nСредний Loss Batch: {loss:.4f}")

# Градиенты Batch
dw = X_batch.T @ (probabilities - y_batch) / batch_size
db = np.mean(probabilities - y_batch)

print("\nСредние градиенты весов Batch:")
print(dw)

print("\nСредний градиент bias Batch:")
print(db)


# Gradient Descent

learning_rate = 0.1

weights = weights - learning_rate * dw
bias = bias - learning_rate * db

print("\nНовые веса:")
print(weights)

print("\nНовый bias:")
print(bias)
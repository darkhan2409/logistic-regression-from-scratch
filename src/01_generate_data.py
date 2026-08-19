import csv
import random
from pathlib import Path


# Все пути считаем от корня проекта,
# чтобы скрипт запускался из любой директории
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

CLIENTS_PATH = RAW_DIR / "clients.csv"
PREVIEW_PATH = RAW_DIR / "clients_preview.md"


random.seed(42)

NUM_CLIENTS = 50000

with open(CLIENTS_PATH, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "client_id",
        "age",
        "monthly_income",
        "loan_amount",
        "existing_debt",
        "late_payments",
        "employment_years",
        "repaid",
    ])

    for client_id in range(1, NUM_CLIENTS + 1):
        age = random.randint(20, 65)
        monthly_income = random.randint(150_000, 1_500_000)
        loan_amount = random.randint(200_000, 5_000_000)
        existing_debt = random.randint(0, 2_000_000)
        late_payments = random.randint(0, 8)
        employment_years = random.randint(0, 25)

        # Условная скрытая закономерность в исторических данных
        risk_score = (
            monthly_income / 300_000
            - loan_amount / 1_500_000
            - existing_debt / 1_000_000
            - late_payments * 0.5
            + employment_years * 0.1
        )

        repaid = 1 if risk_score > 0 else 0

        writer.writerow([
            client_id,
            age,
            monthly_income,
            loan_amount,
            existing_debt,
            late_payments,
            employment_years,
            repaid,
        ])

print(f"Создано клиентов: {NUM_CLIENTS}")
print(f"Файл: {CLIENTS_PATH}")


with open(CLIENTS_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    preview_rows = []

    for i, row in enumerate(reader):
        if i >= 100:
            break
        preview_rows.append(row)


with open(PREVIEW_PATH, "w", encoding="utf-8") as file:
    file.write("# Исторические данные клиентов\n\n")
    file.write(f"Всего объектов: {NUM_CLIENTS} клиентов\n\n")

    file.write("## Поля\n\n")
    file.write("- `client_id` — ID клиента\n")
    file.write("- `age` — возраст\n")
    file.write("- `monthly_income` — месячный доход\n")
    file.write("- `loan_amount` — сумма кредита\n")
    file.write("- `existing_debt` — текущий долг\n")
    file.write("- `late_payments` — количество просрочек\n")
    file.write("- `employment_years` — стаж работы\n")
    file.write("- `repaid` — target: 1 = вернул кредит, 0 = не вернул\n\n")

    file.write("## Первые 100 объектов\n\n")

    headers = preview_rows[0].keys()

    file.write("| " + " | ".join(headers) + " |\n")
    file.write("| " + " | ".join(["---"] * len(headers)) + " |\n")

    for row in preview_rows:
        file.write("| " + " | ".join(row.values()) + " |\n")

print(f"Файл для просмотра: {PREVIEW_PATH}")
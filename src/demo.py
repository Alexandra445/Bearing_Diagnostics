import joblib
import pandas as pd

bundle = joblib.load("models/random_forest.joblib")

model = bundle["model"]
feature_columns = bundle["feature_columns"]

df = pd.read_csv("results/cwru_features.csv")
test_results = pd.read_csv("results/model_predictions.csv")

test_record = test_results[
    test_results["model"] == "Random Forest"
].iloc[0]

record_id = test_record["record_id"]

record_data = df[
    df["record_id"] == record_id
]

if record_data.empty:
    raise ValueError("Исходная запись не найдена")

features = record_data[feature_columns].mean().to_frame().T

prediction = model.predict(features)[0]
actual = record_data["state"].iloc[0]

print("Исходная запись:", record_id)
print("Настоящее состояние:", actual)
print("Диагноз модели:", prediction)

print("\nПроверка некорректного входа:")

try:
    bad_features = features.drop(
        columns=["mean"]
    )

    model.predict(bad_features)

except Exception as error:
    print("Ошибка обработана:", error)

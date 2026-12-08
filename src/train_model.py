from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


df = pd.read_csv("results/cwru_features.csv")

metadata_columns = [
    "record_id",
    "file_id",
    "window_id",
    "state",
    "fault_diameter_in",
    "load_hp",
    "rpm",
    "rpm_source"
]

feature_columns = [
    column for column in df.columns
    if column not in metadata_columns
]

record_columns = [
    "record_id",
    "file_id",
    "state",
    "fault_diameter_in",
    "load_hp"
]

records = (
    df.groupby(record_columns)[feature_columns]
    .mean()
    .reset_index()
)

folds = {
    0.007: 97,
    0.014: 98,
    0.021: 99
}

labels = ["inner", "normal", "outer", "roller"]

all_predictions = []
fold_metrics = []

for diameter, normal_file in folds.items():

    print(f"\n========== ДЕФЕКТ {diameter} ==========")

    test_mask = (
        (
            (records["state"] != "normal")
            & (records["fault_diameter_in"].round(3) == diameter)
        )
        |
        (
            (records["state"] == "normal")
            & (records["file_id"] == normal_file)
        )
    )

    train_df = records[~test_mask].copy()
    test_df = records[test_mask].copy()

    X_train = train_df[feature_columns]
    y_train = train_df["state"]

    X_test = test_df[feature_columns]
    y_test = test_df["state"]

    print("Обучающих записей:", len(train_df))
    print("Тестовых записей:", len(test_df))

    models = {
        "Базовая модель": DummyClassifier(
            strategy="most_frequent"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )
    }

    for name, model in models.items():

        model.fit(X_train, y_train)

        # Сохраняем модель для честного демо на фолде 0.014
        if name == "Random Forest" and diameter == 0.014:
            Path("models").mkdir(
                parents=True,
                exist_ok=True
            )

            joblib.dump(
                {
                    "model": model,
                    "feature_columns": feature_columns
                },
                "models/random_forest_holdout_0.014.joblib"
            )

            print("Holdout-модель сохранена.")

        predicted = model.predict(X_test)

        accuracy = accuracy_score(y_test, predicted)

        f1 = f1_score(
            y_test,
            predicted,
            average="macro",
            zero_division=0
        )

        print(f"\n{name}")
        print("Accuracy:", round(accuracy, 4))
        print("F1 macro:", round(f1, 4))

        if name == "Random Forest":
            fold_metrics.append({
                "fault_diameter_in": diameter,
                "accuracy": accuracy,
                "f1_macro": f1
            })

            print("\nОтчёт классификации:")
            print(
                classification_report(
                    y_test,
                    predicted,
                    labels=labels,
                    zero_division=0
                )
            )

        result = test_df[
            ["record_id", "file_id"]
        ].copy()

        result["fault_diameter_test"] = diameter
        result["true_state"] = y_test.values
        result["predicted_state"] = predicted
        result["model"] = name

        all_predictions.append(result)


metrics_df = pd.DataFrame(fold_metrics)

print("\n========== ИТОГОВЫЕ РЕЗУЛЬТАТЫ ==========")

print(metrics_df.to_string(index=False))

print(
    "\nСредняя Accuracy:",
    round(metrics_df["accuracy"].mean(), 4)
)

print(
    "Стандартное отклонение Accuracy:",
    round(metrics_df["accuracy"].std(), 4)
)

print(
    "Средний F1 macro:",
    round(metrics_df["f1_macro"].mean(), 4)
)

print(
    "Стандартное отклонение F1:",
    round(metrics_df["f1_macro"].std(), 4)
)


predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

Path("results").mkdir(
    parents=True,
    exist_ok=True
)

Path("results/plots").mkdir(
    parents=True,
    exist_ok=True
)

predictions_df.to_csv(
    "results/model_predictions.csv",
    index=False
)

metrics_df.to_csv(
    "results/fold_metrics.csv",
    index=False
)


rf_predictions = predictions_df[
    predictions_df["model"] == "Random Forest"
]

matrix = confusion_matrix(
    rf_predictions["true_state"],
    rf_predictions["predicted_state"],
    labels=labels
)

print("\nОбщая матрица ошибок:")
print(
    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )
)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=labels
)

display.plot(cmap="Blues", values_format="d")
plt.title("Random Forest: три проверки")
plt.tight_layout()

plt.savefig(
    "results/plots/random_forest_confusion_matrix.png",
    dpi=300
)

plt.close()


final_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

final_model.fit(
    records[feature_columns],
    records["state"]
)

Path("models").mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    {
        "model": final_model,
        "feature_columns": feature_columns
    },
    "models/random_forest.joblib"
)

print("\nИтоговая модель обучена на всех 40 записях.")
print("Модель сохранена.")
print("Результаты и графики сохранены.")
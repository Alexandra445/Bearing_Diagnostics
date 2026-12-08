from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.io import loadmat

from input_validation import (
    diagnose_signal,
    validate_feature_table
)

from prepare_cwru import (
    DATA_ROOT,
    FEATURE_NAMES,
    segment_signal,
    extract_features
)


MODEL_PATH = Path("models/random_forest_holdout_0.014.joblib")
METADATA_PATH = Path("results/cwru_metadata.csv")

DEMO_RECORDS = [169, 197]


def load_model():
    """Загружает holdout-модель и список признаков."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    return bundle["model"], bundle["feature_columns"]


def diagnose_record(file_id, metadata, model, feature_columns):
    """Загружает исходный сигнал и определяет состояние подшипника."""

    record = metadata[metadata["file_id"] == file_id]

    if len(record) != 1:
        raise ValueError(
            f"Для файла {file_id} не найдена уникальная запись в метаданных."
        )

    record = record.iloc[0]

    file_path = (
        DATA_ROOT
        / record["state"]
        / f"{file_id}.mat"
    )

    variable_name = f"X{file_id:03d}_DE_time"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Файл сигнала не найден: {file_path}"
        )

    data = loadmat(
        file_path,
        variable_names=[variable_name]
    )

    if variable_name not in data:
        raise ValueError(
            f"В файле отсутствует переменная {variable_name}."
        )

    raw_signal = data[variable_name]

    signal, fs = diagnose_signal(
        raw_signal,
        int(record["sampling_rate_hz"])
    )

    windows = segment_signal(signal)

    window_features = np.vstack([
        extract_features(window, fs)
        for window in windows
    ])

    feature_table = pd.DataFrame(
        [window_features.mean(axis=0)],
        columns=FEATURE_NAMES
    )

    validate_feature_table(
        feature_table,
        feature_columns
    )

    feature_table = feature_table[feature_columns]

    prediction = model.predict(feature_table)[0]

    actual = record["state"]

    print(f"\nЗапись: CWRU_{file_id}")
    print("Количество окон:", len(windows))
    print("Настоящее состояние:", actual)
    print("Диагноз модели:", prediction)

    if prediction == actual:
        print("Результат: распознано верно.")
    else:
        print("Результат: ошибка классификации.")

    return prediction, actual


def demonstrate_invalid_inputs(feature_columns):
    """Проверяет реакцию программы на некорректные данные."""

    print("\n========== ПРОВЕРКА НЕКОРРЕКТНЫХ ДАННЫХ ==========")

    print("\n1. Слишком короткий сигнал:")

    try:
        diagnose_signal(
            np.zeros(100),
            12000
        )
    except ValueError as error:
        print("Ошибка обработана:", error)

    print("\n2. Сигнал с NaN:")

    try:
        bad_signal = np.zeros(4800)
        bad_signal[0] = np.nan

        diagnose_signal(
            bad_signal,
            12000
        )
    except ValueError as error:
        print("Ошибка обработана:", error)

    print("\n3. Таблица с отсутствующим признаком:")

    try:
        bad_features = pd.DataFrame(
            np.zeros((1, len(feature_columns))),
            columns=feature_columns
        )

        missing_column = feature_columns[0]

        bad_features = bad_features.drop(
            columns=[missing_column]
        )

        validate_feature_table(
            bad_features,
            feature_columns
        )

    except ValueError as error:
        print("Ошибка обработана:", error)


def main():
    print("========== ДЕМОНСТРАЦИЯ ДИАГНОСТИКИ ==========")

    model, feature_columns = load_model()

    metadata = pd.read_csv(METADATA_PATH)

    for file_id in DEMO_RECORDS:
        diagnose_record(
            file_id,
            metadata,
            model,
            feature_columns
        )

    demonstrate_invalid_inputs(feature_columns)


if __name__ == "__main__":
    main()
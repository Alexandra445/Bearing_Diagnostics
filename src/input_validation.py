import numpy as np
import pandas as pd
from scipy.signal import decimate


def diagnose_signal(signal, fs):
    """Проверяет вибросигнал и приводит его к частоте 12000 Гц."""

    try:
        signal = np.asarray(signal).squeeze()
    except (TypeError, ValueError):
        raise ValueError(
            "Не удалось преобразовать сигнал в массив."
        )

    if signal.ndim != 1:
        raise ValueError(
            "Сигнал должен быть одномерным."
        )

    if not np.issubdtype(signal.dtype, np.number):
        raise ValueError(
            "Сигнал должен содержать только числовые значения."
        )

    if np.iscomplexobj(signal):
        raise ValueError(
            "Сигнал должен содержать действительные числа."
        )

    if fs not in (12000, 48000):
        raise ValueError(
            "Недопустимая частота дискретизации. "
            "Допустимые значения: 12000 или 48000 Гц."
        )

    signal = signal.astype(np.float64, copy=False)

    if not np.all(np.isfinite(signal)):
        raise ValueError(
            "Сигнал содержит NaN или бесконечные значения."
        )

    required_samples = 4800 if fs == 12000 else 19200

    if len(signal) < required_samples:
        raise ValueError(
            f"Сигнал слишком короткий: {len(signal)} отсчётов. "
            f"Требуется не менее {required_samples} "
            f"отсчётов при частоте {fs} Гц."
        )

    if fs == 48000:
        signal = decimate(signal, 4)

    return signal, 12000


def validate_feature_table(features, feature_columns):
    """Проверяет наличие всех необходимых столбцов признаков."""

    if not isinstance(features, pd.DataFrame):
        raise ValueError(
            "Признаки должны быть представлены таблицей pandas DataFrame."
        )

    missing_columns = [
        column for column in feature_columns
        if column not in features.columns
    ]

    if missing_columns:
        raise ValueError(
            "В таблице отсутствуют столбцы: "
            + ", ".join(missing_columns)
        )
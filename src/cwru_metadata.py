
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

DATA_ROOT = Path("data/raw/cwru")

RPM_BY_LOAD = {
    0: 1797,
    1: 1772,
    2: 1750,
    3: 1730
}

FILE_INFO = {}

normal_files = [97, 98, 99, 100]

for load, file_id in enumerate(normal_files):
    FILE_INFO[file_id] = {
        "state": "normal",
        "fault_diameter_in": 0.0,
        "load_hp": load
    }

fault_files = {
    "inner": {
        0.007: [105, 106, 107, 108],
        0.014: [169, 170, 171, 172],
        0.021: [209, 210, 211, 212]
    },

    "roller": {
        0.007: [118, 119, 120, 121],
        0.014: [185, 186, 187, 188],
        0.021: [222, 223, 224, 225]
    },

    "outer": {
        0.007: [130, 131, 132, 133],
        0.014: [197, 198, 199, 200],
        0.021: [234, 235, 236, 237]
    }
}

for state, diameters in fault_files.items():
    for diameter, file_ids in diameters.items():
        for load, file_id in enumerate(file_ids):
            FILE_INFO[file_id] = {
                "state": state,
                "fault_diameter_in": diameter,
                "load_hp": load
            }

rows = []

for path in sorted(DATA_ROOT.rglob("*.mat")):
    file_id = int(path.stem)

    if file_id not in FILE_INFO:
        print(f"Неизвестный файл: {path.name}")
        continue

    info = FILE_INFO[file_id]

    variable_name = f"X{file_id:03d}_DE_time"
    rpm_name = f"X{file_id:03d}RPM"

    try:
        data = loadmat(path)

        signal = np.asarray(
            data[variable_name],
            dtype=float
        ).squeeze()

        if rpm_name in data:
            rpm = float(np.asarray(data[rpm_name]).squeeze())
            rpm_source = "MAT-файл"
        else:
            rpm = RPM_BY_LOAD[info["load_hp"]]
            rpm_source = "Приблизительное значение CWRU"

        if signal.ndim != 1 or not np.isfinite(signal).all():
            raise ValueError("Некорректный вибрационный сигнал")

        if not np.isfinite(rpm):
            raise ValueError("Некорректное значение RPM")

        if path.parent.name != info["state"]:
            raise ValueError("Неверная папка для состояния")

        sampling_rate = (
            48_000 if info["state"] == "normal" else 12_000
        )

        rows.append({
            "record_id": f"CWRU_{file_id}",
            "file_id": file_id,
            "state": info["state"],
            "fault_diameter_in": info["fault_diameter_in"],
            "load_hp": info["load_hp"],
            "rpm": rpm,
            "rpm_source": rpm_source,
            "sampling_rate_hz": sampling_rate,
            "n_samples": len(signal),
            "duration_s": len(signal) / sampling_rate,
            "channel": "DE"
        })
        
    except Exception as error:
        print(f"Ошибка {path.name}: {error}")

df = pd.DataFrame(rows)

df = df.sort_values("file_id")

Path("results").mkdir(parents=True, exist_ok=True)

df.to_csv(
    "results/cwru_metadata.csv",
    index=False
)

print("\nКаталог измерений создан!")
print("Размер таблицы:", df.shape)

print("\nКоличество записей каждого состояния:")
print(df["state"].value_counts())

print("\nИсточники значений RPM:")
print(df["rpm_source"].value_counts())

print("\nПервые пять записей:")
print(df.head())

print("\nОбщая длительность измерений:")
print(round(df["duration_s"].sum(), 2), "секунд")

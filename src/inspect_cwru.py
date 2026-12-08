from pathlib import Path
import numpy as np
from scipy.io import loadmat

DATA_ROOT = Path("data/raw/cwru")

files = sorted(DATA_ROOT.rglob("*.mat"))

print("Найдено MAT-файлов:", len(files))
print()

if not files:
    raise FileNotFoundError("Файлы CWRU не найдены")

valid = 0
errors = 0

for path in files:
    try:
        data = loadmat(path)

        variable_names = [
            name for name in data
            if not name.startswith("__")
        ]

        signal_name = f"X{path.stem.zfill(3)}_DE_time"

        if signal_name not in data:
            print(f"ОШИБКА: {path.name}")
            print("Найдены переменные:", variable_names)
            errors += 1
            continue

        signal = np.asarray(data[signal_name]).squeeze()

        if signal.ndim != 1:
            print(f"ОШИБКА: {path.name} — сигнал не одномерный")
            errors += 1
            continue

        if not np.isfinite(signal).all():
            print(f"ОШИБКА: {path.name} — некорректные значения")
            errors += 1
            continue

        valid += 1

        print(
            f"OK | {path.parent.name:6} | "
            f"{path.name:7} | "
            f"{signal_name} | "
            f"{len(signal)} отсчётов"
        )

        if path.name in ["97.mat", "105.mat", "118.mat", "130.mat"]:
            print("  Переменные внутри файла:", variable_names)

    except Exception as error:
        print(f"ОШИБКА: {path.name} — {error}")
        errors += 1

print("\nПроверка завершена!")
print("Всего файлов:", len(files))
print("Успешно проверено:", valid)
print("Ошибок:", errors)

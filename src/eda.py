
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path("results/features.csv")

df = pd.read_csv(DATA_PATH)

print("Размер таблицы:")
print(df.shape)

print("\nПервые пять строк:")
print(df.head())

print("\nИнформация о таблице:")
print(df.info())

print("\nКоличество пропущенных значений:")
print(df.isnull().sum().sum())

print("\nКоличество бесконечных значений:")
print(np.isinf(df.select_dtypes(include=np.number)).sum().sum())

print("\nКоличество объектов каждого класса:")
print(df["state"].value_counts())

print("\nСтатистика признаков:")
print(df.drop(columns="state").describe().T)

Path("results/plots").mkdir(parents=True, exist_ok=True)

selected_features = [
    "rms",
    "kurtosis",
    "spectral_centroid",
    "envelope_kurtosis"
]

for feature in selected_features:
    plt.figure(figsize=(10, 5))

    df.boxplot(
        column=feature,
        by="state"
    )

    plt.title(f"Распределение признака: {feature}")
    plt.suptitle("")
    plt.xlabel("Состояние подшипника")
    plt.ylabel("Значение признака")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"results/plots/{feature}_boxplot.png")
    plt.show()

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/cwru_features.csv")

print("Размер таблицы:", df.shape)

print("\nКоличество исходных записей:")
print(df.groupby("state")["record_id"].nunique())

print("\nПропущенные значения:")
print(df.isnull().sum().sum())

print("\nБесконечные значения:")
print(
    np.isinf(
        df.select_dtypes(include=np.number)
    ).sum().sum()
)

print("\nКоличество окон по классам:")
print(df["state"].value_counts())

print("\nСредние значения признаков по классам:")
print(
    df.groupby("state")[
        ["rms", "kurtosis", "spectral_centroid",
         "envelope_kurtosis"]
    ].mean().round(4)
)

Path("results/plots").mkdir(
    parents=True,
    exist_ok=True
)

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
    plt.savefig(
        f"results/plots/cwru_{feature}.png"
    )
    plt.close()

print("\nГрафики сохранены!")

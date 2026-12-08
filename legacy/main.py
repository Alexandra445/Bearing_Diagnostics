
from pathlib import Path
from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from scipy.stats import skew, kurtosis
import pandas as pd

DATA_PATH = Path("data/raw/Bearing.mat")
data = loadmat(DATA_PATH)

normal = data["normal"].ravel()
roller = data["roller"].ravel()
inner = data["inner"].ravel()
outer = data["outer"].ravel()

signals = {
    "normal": normal,
    "roller": roller,
    "inner": inner,
    "outer": outer
}

print("Данные успешно загружены!")
print()

for name, signal in signals.items():
    print(f"{name}:")
    print(f"  Количество отсчётов: {len(signal)}")
    print(f"  Минимум: {signal.min():.4f}")
    print(f"  Максимум: {signal.max():.4f}")
    print(f"  Среднее: {signal.mean():.4f}")
    print()

FS = 10_000
N = 1000

fig, axes = plt.subplots(4, 1, figsize=(12, 10))

for ax, (name, signal) in zip(axes, signals.items()):
    time = np.arange(N) / FS
    ax.plot(time, signal[:N])
    ax.set_title(f"Состояние подшипника: {name}")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Амплитуда")
    ax.grid(True)

plt.tight_layout()

Path("results/plots").mkdir(parents=True, exist_ok=True)
plt.savefig("results/plots/signals_comparison.png")
plt.show()

WINDOW_SIZE = 4000
OVERLAP = 0.75

def segment_signal(signal, length=WINDOW_SIZE, overlap=OVERLAP):
    step = int(length * (1 - overlap))

    windows = np.stack([
        signal[start:start + length]
        for start in range(0, len(signal) - length + 1, step)
    ])

    return windows


print("Разделение сигналов на окна:")

for name, signal in signals.items():
    windows = segment_signal(signal)
    print(
        f"{name}: {windows.shape[0]} окон, "
        f"размер каждого: {windows.shape[1]}"
    )

FEATURE_NAMES = [
    "mean", "median", "rms", "std", "variance",
    "maximum", "minimum", "range", "skewness", "kurtosis",
    "crest_ratio", "impulse_ratio", "shape_ratio", "time_energy",
    "spectral_max", "dominant_frequency", "spectral_centroid",
    "spectral_width", "spectral_entropy", "spectral_flatness",
    "mean_frequency", "median_frequency", "rolloff_85",
    "spectral_energy", "spectral_std", "spectral_skewness",
    "spectral_kurtosis",
    *[f"band_{low}_{low + 500}" for low in range(0, 5000, 500)],
    "envelope_spectral_max", "envelope_frequency",
    "envelope_spectral_energy", "envelope_entropy",
    "envelope_centroid", "envelope_mean", "envelope_std",
    "envelope_max", "envelope_kurtosis", "zero_crossing_rate",
    "high_mid_low_ratio", "envelope_energy_ratio",
    "absolute_crest_ratio", "fraction_below_q25",
    "small_to_large_amplitude", "small_to_large_energy",
    "q75_to_q25"
]


def extract_features(signal, fs=10_000):
    x = np.asarray(signal, dtype=float)
    centered = x - x.mean()
    absolute = np.abs(centered)

    rms = np.sqrt(np.mean(centered ** 2))
    abs_mean = absolute.mean()
    eps = 1e-10

    time_features = [
        x.mean(), np.median(x), rms, centered.std(ddof=1),
        centered.var(ddof=1), x.max(), x.min(), np.ptp(x),
        skew(centered), kurtosis(centered),
        x.max() / (rms + eps),
        x.max() / (abs_mean + eps),
        rms / (abs_mean + eps),
        np.sum(centered ** 2)
    ]

    amplitude = np.abs(np.fft.rfft(centered))[:-1]
    frequency = np.fft.rfftfreq(len(x), d=1 / fs)[:-1]

    weights = amplitude / (amplitude.sum() + eps)
    cumulative = np.cumsum(weights)
    centroid = np.sum(frequency * weights)
    positive = weights[weights > 0]

    flatness = (
        np.exp(np.mean(np.log(positive))) / (weights.mean() + eps)
    )

    spectral_features = [
        amplitude.max(),
        frequency[np.argmax(amplitude)],
        centroid,
        np.sqrt(np.sum((frequency - centroid) ** 2 * weights)),
        -np.sum(positive * np.log(positive)),
        flatness,
        centroid,
        frequency[min(np.searchsorted(cumulative, 0.5), len(frequency) - 1)],
        frequency[min(np.searchsorted(cumulative, 0.85), len(frequency) - 1)],
        np.sum(amplitude ** 2),
        amplitude.std(ddof=1),
        skew(amplitude),
        kurtosis(amplitude)
    ]

    band_energy = np.array([
        np.sum(
            amplitude[
                (frequency >= low) & (frequency < low + 500)
            ] ** 2
        )
        for low in range(0, 5000, 500)
    ])

    envelope = np.abs(hilbert(centered))

    env_amplitude = np.abs(
        np.fft.rfft(envelope - envelope.mean())
    )[:-1]

    env_weights = env_amplitude / (env_amplitude.sum() + eps)
    env_positive = env_weights[env_weights > 0]

    envelope_features = [
        env_amplitude.max(),
        frequency[np.argmax(env_amplitude)],
        np.sum(env_amplitude ** 2),
        -np.sum(env_positive * np.log(env_positive)),
        np.sum(frequency * env_weights)
    ]

    q25, _, q75 = np.quantile(absolute, [0.25, 0.5, 0.75])

    small = absolute[absolute < q25]
    large = absolute[absolute > q75]

    high_energy = band_energy[7:].sum()
    mid_energy = band_energy[3:7].sum()
    low_energy = band_energy[:3].sum()

    extra = [
        envelope.mean(),
        envelope.std(ddof=1),
        envelope.max(),
        kurtosis(envelope),
        np.count_nonzero(np.diff(np.sign(centered))) / len(x),
        (high_energy + mid_energy) / (low_energy + eps),
        np.sum(env_amplitude ** 2) / (np.sum(amplitude ** 2) + eps),
        absolute.max() / (rms + eps),
        len(small) / len(x),
        small.mean() / (large.mean() + eps),
        np.sum(small ** 2) / (np.sum(large ** 2) + eps),
        q75 / (q25 + eps)
    ]

    result = np.asarray(
        time_features
        + spectral_features
        + band_energy.tolist()
        + envelope_features
        + extra,
        dtype=float
    )

    assert len(result) == len(FEATURE_NAMES) == 54

    return result


rows = []

for name, signal in signals.items():
    windows = segment_signal(signal)

    for window in windows:
        features = extract_features(window, FS)

        row = dict(zip(FEATURE_NAMES, features))
        row["state"] = name

        rows.append(row)

features_df = pd.DataFrame(rows)

Path("results").mkdir(parents=True, exist_ok=True)

features_df.to_csv(
    "results/features.csv",
    index=False
)

print("\nТаблица признаков создана!")
print("Размер таблицы:", features_df.shape)

print("\nПервые пять строк:")
print(features_df.head())

print("\nКоличество окон каждого состояния:")
print(features_df["state"].value_counts())

print("\nЕсть ли пропущенные значения:")
print(features_df.isnull().sum().sum())

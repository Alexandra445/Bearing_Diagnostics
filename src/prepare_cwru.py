from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import hilbert, decimate
from scipy.stats import skew, kurtosis


DATA_ROOT = Path("data/raw/cwru")
METADATA_PATH = Path("results/cwru_metadata.csv")

FS = 12_000
WINDOW_SIZE = 4_800
OVERLAP = 0.75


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


def prepare_signal(signal, source_fs):
    x = np.asarray(signal, dtype=float).squeeze()

    if source_fs == 48_000:
        x = decimate(x, 4)
    elif source_fs != FS:
        raise ValueError(
            f"Неизвестная частота дискретизации: {source_fs}"
        )

    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Некорректный вибрационный сигнал")

    return x


def segment_signal(signal):
    step = int(WINDOW_SIZE * (1 - OVERLAP))

    windows = np.stack([
        signal[start:start + WINDOW_SIZE]
        for start in range(
            0,
            len(signal) - WINDOW_SIZE + 1,
            step
        )
    ])

    return windows


def extract_features(signal, fs=FS):
    x = np.asarray(signal, dtype=float)
    centered = x - x.mean()
    absolute = np.abs(centered)

    rms = np.sqrt(np.mean(centered ** 2))
    abs_mean = absolute.mean()
    eps = 1e-10

    time_features = [
        x.mean(), np.median(x), rms,
        centered.std(ddof=1),
        centered.var(ddof=1),
        x.max(), x.min(), np.ptp(x),
        skew(centered), kurtosis(centered),
        x.max() / (rms + eps),
        x.max() / (abs_mean + eps),
        rms / (abs_mean + eps),
        np.sum(centered ** 2)
    ]

    amplitude = np.abs(np.fft.rfft(centered))[:-1]
    frequency = np.fft.rfftfreq(
        len(x), d=1 / fs
    )[:-1]

    weights = amplitude / (amplitude.sum() + eps)
    cumulative = np.cumsum(weights)
    centroid = np.sum(frequency * weights)
    positive = weights[weights > 0]

    flatness = (
        np.exp(np.mean(np.log(positive)))
        / (weights.mean() + eps)
    )

    spectral_features = [
        amplitude.max(),
        frequency[np.argmax(amplitude)],
        centroid,
        np.sqrt(
            np.sum((frequency - centroid) ** 2 * weights)
        ),
        -np.sum(positive * np.log(positive)),
        flatness,
        centroid,
        frequency[
            min(np.searchsorted(cumulative, 0.5), len(frequency) - 1)
        ],
        frequency[
            min(np.searchsorted(cumulative, 0.85), len(frequency) - 1)
        ],
        np.sum(amplitude ** 2),
        amplitude.std(ddof=1),
        skew(amplitude),
        kurtosis(amplitude)
    ]

    band_energy = np.array([
        np.sum(
            amplitude[
                (frequency >= low)
                & (frequency < low + 500)
            ] ** 2
        )
        for low in range(0, 5000, 500)
    ])

    envelope = np.abs(hilbert(centered))

    env_amplitude = np.abs(
        np.fft.rfft(envelope - envelope.mean())
    )[:-1]

    env_weights = (
        env_amplitude / (env_amplitude.sum() + eps)
    )

    env_positive = env_weights[env_weights > 0]

    envelope_features = [
        env_amplitude.max(),
        frequency[np.argmax(env_amplitude)],
        np.sum(env_amplitude ** 2),
        -np.sum(env_positive * np.log(env_positive)),
        np.sum(frequency * env_weights)
    ]

    q25, _, q75 = np.quantile(
        absolute, [0.25, 0.5, 0.75]
    )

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
        np.count_nonzero(
            np.diff(np.sign(centered))
        ) / len(x),
        (high_energy + mid_energy) / (low_energy + eps),
        np.sum(env_amplitude ** 2) / (
            np.sum(amplitude ** 2) + eps
        ),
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


def process_record(record):
    file_path = (
        DATA_ROOT
        / record.state
        / f"{record.file_id}.mat"
    )

    variable_name = f"X{record.file_id:03d}_DE_time"

    data = loadmat(
        file_path,
        variable_names=[variable_name]
    )

    signal = prepare_signal(
        data[variable_name],
        int(record.sampling_rate_hz)
    )

    windows = segment_signal(signal)

    rows = []

    for window_id, window in enumerate(windows):
        features = extract_features(window, FS)

        if not np.isfinite(features).all():
            raise ValueError(
                f"Некорректные признаки: {file_path}, "
                f"окно {window_id}"
            )

        row = dict(zip(FEATURE_NAMES, features))

        row.update({
            "record_id": record.record_id,
            "file_id": record.file_id,
            "window_id": window_id,
            "state": record.state,
            "fault_diameter_in": record.fault_diameter_in,
            "load_hp": record.load_hp,
            "rpm": record.rpm,
            "rpm_source": record.rpm_source
        })

        rows.append(row)

    return rows, len(windows)


def build_features_table(metadata):
    rows = []

    print("Начинаем обработку CWRU...")
    print()

    for record in metadata.itertuples(index=False):
        record_rows, window_count = process_record(record)

        rows.extend(record_rows)

        print(
            f"Обработан файл {record.file_id}.mat: "
            f"{window_count} окон"
        )

    return pd.DataFrame(rows)


def main():
    metadata = pd.read_csv(METADATA_PATH)

    features_df = build_features_table(metadata)

    Path("results").mkdir(parents=True, exist_ok=True)

    features_df.to_csv(
        "results/cwru_features.csv",
        index=False
    )

    print("\nОбработка завершена!")
    print("Размер таблицы:", features_df.shape)

    print("\nКоличество окон каждого состояния:")
    print(features_df["state"].value_counts())

    print("\nКоличество независимых записей:")
    print(
        features_df.groupby("state")["record_id"].nunique()
    )

    print("\nКоличество пропущенных значений:")
    print(features_df.isnull().sum().sum())

    print("\nКоличество бесконечных значений:")
    print(
        np.isinf(
            features_df.select_dtypes(include=np.number)
        ).sum().sum()
    )


if __name__ == "__main__":
    main()

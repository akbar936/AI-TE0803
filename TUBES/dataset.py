from pathlib import Path
import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_FILE = DATA_DIR / "daily_energy.csv"

LAGS = [1, 2, 3, 7, 14, 30]


def download_and_prepare(force_download=False):
    """
    Mengambil UCI dataset ID 235, membersihkan data, lalu membuat
    konsumsi energi harian (estimasi kWh/hari).

    Global_active_power memiliki satuan kW dan direkam setiap menit.
    Energi harian dihitung sebagai daya rata-rata harian x 24 jam.
    Hari dengan kurang dari 1000 sampel menit tidak digunakan.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CACHE_FILE.exists() and not force_download:
        print(f"Membaca cache: {CACHE_FILE}")
        daily_energy = pd.read_csv(
            CACHE_FILE, parse_dates=["date"], index_col="date"
        )["energy_kwh"]
        daily_energy.index.name = "date"
        return daily_energy

    print("Mengunduh dataset UCI ID 235 ...")
    dataset = fetch_ucirepo(id=235)

    # Pada dataset UCI ini seluruh kolom pengukuran biasanya berada
    # di features. Jika targets tersedia, gabungkan juga.
    df = dataset.data.features.copy()
    targets = dataset.data.targets
    if targets is not None and not targets.empty:
        for col in targets.columns:
            if col not in df.columns:
                df[col] = targets[col]

    required = ["Date", "Time", "Global_active_power"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {missing}. "
            f"Kolom yang tersedia: {list(df.columns)}"
        )

    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        dayfirst=True,
        errors="coerce"
    )
    df["Global_active_power"] = pd.to_numeric(
        df["Global_active_power"], errors="coerce"
    )

    df = df.dropna(subset=["datetime", "Global_active_power"])
    df = df.sort_values("datetime").set_index("datetime")

    # Nilai daya yang tidak valid dibuang.
    df = df[df["Global_active_power"] >= 0]

    # Hitung rata-rata daya per hari. Dataset direkam per menit;
    # minimal 1000 sampel/hari digunakan untuk menghindari hari
    # dengan cakupan pengukuran yang terlalu sedikit.
    grouped = df["Global_active_power"].resample("D")
    daily_mean = grouped.mean()
    daily_count = grouped.count()
    daily_mean = daily_mean[daily_count >= 1000]

    daily_energy = (daily_mean * 24.0).dropna()
    daily_energy.name = "energy_kwh"
    daily_energy.index.name = "date"

    if len(daily_energy) <= max(LAGS) + 30:
        raise ValueError("Data harian terlalu sedikit untuk membuat fitur lag.")

    daily_energy.to_frame().to_csv(CACHE_FILE)
    print(f"Data harian tersimpan: {CACHE_FILE}")
    return daily_energy


def load_dataset(force_download=False):
    """
    Menghasilkan dictionary:
      X_train, X_val, X_test, y_train, y_val, y_test,
      X_train_full, y_train_full, energy

    Pembagian dilakukan berurutan berdasarkan waktu, bukan shuffle.
    """
    energy = download_and_prepare(force_download=force_download)

    data = energy.to_frame()
    for lag in LAGS:
        data[f"lag_{lag}"] = data["energy_kwh"].shift(lag)

    data["day_of_week"] = data.index.dayofweek
    data["month"] = data.index.month
    data = data.dropna()

    X = data.drop(columns=["energy_kwh"])
    y = data["energy_kwh"]

    n = len(data)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X_train, X_val, X_test = (
        X.iloc[:train_end],
        X.iloc[train_end:val_end],
        X.iloc[val_end:]
    )
    y_train, y_val, y_test = (
        y.iloc[:train_end],
        y.iloc[train_end:val_end],
        y.iloc[val_end:]
    )

    # Setelah pemilihan parameter selesai, train + validation
    # digunakan untuk melatih model final sebelum pengujian.
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "X_train_full": X_train_full,
        "y_train_full": y_train_full,
        "energy": energy,
    }


if __name__ == "__main__":
    dataset_parts = load_dataset()
    for key in [
        "X_train", "X_val", "X_test",
        "y_train", "y_val", "y_test"
    ]:
        print(f"{key}: {dataset_parts[key].shape}")
    print("\nContoh fitur training:")
    print(dataset_parts["X_train"].head())

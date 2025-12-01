# src/data_fetch/fetch_risk_free.py

import numpy as np
import pandas as pd
from typing import Optional, Tuple
from config import DATA_DIR, START_DATE, END_DATE

TUİK_CPI_FILE = DATA_DIR / "tuik_cpi_monthly.csv"


def load_tuik_cpi_monthly(path: Optional[str] = None) -> pd.DataFrame:
    """
    TÜİK aylık enflasyon verisini okur.
    Format:
        Tarih;TÜFE (Yıllık % Değişim);TÜFE (Aylık % Değişim)
        09-2025;33.29;3.23
    """
    path = path or TUİK_CPI_FILE
    print(f"[INFO] TÜİK CPI monthly reading from: {path}")

    df = pd.read_csv(path, sep=";")

    df = df.rename(
        columns={
            "Tarih": "date_str",
            "TÜFE (Yıllık % Değişim)": "cpi_yoy_pct",
            "TÜFE (Aylık % Değişim)": "cpi_mom_pct",
        }
    )

    # "09-2025" → 2025-09-01
    df["date"] = pd.to_datetime(df["date_str"], format="%m-%Y")

    # yüzde → oran
    df["cpi_yoy"] = df["cpi_yoy_pct"] / 100.0
    df["cpi_mom"] = df["cpi_mom_pct"] / 100.0

    df = df[["date", "cpi_yoy", "cpi_mom"]].sort_values("date").reset_index(drop=True)

    print("[DEBUG] Monthly CPI head:")
    print(df.head())

    return df


def build_daily_risk_free_from_cpi(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aylık TÜFE verisinden:
      - daily risk-free (risk_free_raw.csv)
      - monthly inflation (inflation_raw.csv)
    üretir.
    """

    start_date = start_date or START_DATE
    end_date = end_date or END_DATE

    # 1) Aylık veriyi oku
    monthly = load_tuik_cpi_monthly()

    mask = (monthly["date"] >= pd.to_datetime(start_date)) & (
        monthly["date"] <= pd.to_datetime(end_date)
    )
    monthly = monthly.loc[mask].copy()

    if monthly.empty:
        raise ValueError("Belirtilen tarih aralığında aylık CPI verisi bulunamadı.")

    # 2) Günlük tarih aralığı oluştur
    daily_dates = pd.date_range(start=start_date, end=end_date, freq="D")
    daily = pd.DataFrame({"date": daily_dates})

    # 3) Günlüğe genişlet (forward-fill)
    daily = daily.merge(monthly, on="date", how="left").sort_values("date")
    daily[["cpi_yoy", "cpi_mom"]] = daily[["cpi_yoy", "cpi_mom"]].ffill()

    # 4) Günlük risk-free hesapla
    # rf_t ≈ log(1 + monthly_cpi_mom) / 30
    daily["rf"] = np.log1p(daily["cpi_mom"]) / 30.0

    daily = daily[["date", "rf", "cpi_yoy", "cpi_mom"]]

    print("[DEBUG] Daily rf head:")
    print(daily.head())

    # 5) Kaydet
    rf_path = DATA_DIR / "risk_free_raw.csv"
    daily.to_csv(rf_path, index=False, float_format="%.8f")
    print(f"[OK] risk_free_raw.csv yazıldı: {rf_path}")

    infl_path = DATA_DIR / "inflation_raw.csv"
    monthly.to_csv(infl_path, index=False, float_format="%.4f")
    print(f"[OK] inflation_raw.csv yazıldı: {infl_path}")

    return daily, monthly


def main():
    print("==== TÜİK CPI → risk-free üretimi ====")
    build_daily_risk_free_from_cpi()
    print("==== BİTTİ ====")


if __name__ == "__main__":
    main()

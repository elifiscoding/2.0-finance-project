import pandas as pd
from datetime import datetime

def load_and_expand_cpi(cpi_path, start_date="2020-01-01", end_date="2025-12-31"):
    """
    TÜFE aylık verisini (MM-YYYY formatlı) parse eder, 
    yüzde değerleri normalize eder ve günlük seriye genişletir.
    """

    # 1) CSV'yi oku
    df = pd.read_csv(cpi_path, sep=";")

    # 2) Tarihi doğru parse et (ÜSTEME ÇÖZÜM)
    df["date"] = pd.to_datetime(df["Tarih"], format="%m-%Y")

    # 3) Değerleri normalize et (yüzde → oran)
    df["cpi_yoy"] = df["TÜFE (Yıllık % Değişim)"] / 100
    df["cpi_mom"] = df["TÜFE (Aylık % Değişim)"] / 100

    # 4) Tarihe göre sırala
    df = df.sort_values("date")

    # 5) Günlük date-range oluştur
    daily = pd.DataFrame({"date": pd.date_range(start_date, end_date)})

    # 6) Merge + forward-fill
    daily = daily.merge(df[["date", "cpi_yoy", "cpi_mom"]], on="date", how="left")
    daily = daily.ffill()

    return daily

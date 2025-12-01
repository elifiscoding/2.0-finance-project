# src/data_fetch/fetch_inflation.py
import pandas as pd
from config import START_DATE, END_DATE, DATA_DIR

def fetch_inflation_monthly(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Aylık enflasyon (CPI) serisi.
    Şimdilik placeholder: her ay için %40 yıllık enflasyon varsayımı.
    Gerçekte TÜİK verisiyle değiştirilebilir.
    Çıktı kolonları: date (ay başı), inflation_annual
    """
    dates = pd.date_range(start=start_date, end=end_date, freq="MS")  # Month Start
    df = pd.DataFrame({
        "date": dates,
        "inflation_annual": 0.40  # 40% yıllık - placeholder
    })
    return df

def fetch_and_save_inflation() -> pd.DataFrame:
    df = fetch_inflation_monthly(START_DATE, END_DATE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    out_path = DATA_DIR / "inflation_raw.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] Enflasyon (CPI) verisi kaydedildi: {out_path}")
    return df

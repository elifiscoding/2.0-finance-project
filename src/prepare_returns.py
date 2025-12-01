# src/prepare_returns.py

import pandas as pd
import numpy as np
from config import DATA_DIR


def normalize_date(series):
    """
    Her türlü datetime (tz'li / tz'siz / string) serisini
    tz'siz YYYY-MM-DD datetime64[ns] formatına çevirir.
    """
    s = pd.to_datetime(series)
    # tz'yi yok sayıp sadece yerel tarihi alıyoruz
    return pd.to_datetime(s.dt.date)


def compute_log_returns(df, price_col="close", group_col="ticker"):
    """
    Hisseler için log getiri (ri) hesaplar.
    Beklenen kolonlar: date, ticker, close
    """
    print("[STEP] compute_log_returns()")

    # Ticker ve fiyatı olmayan satırları at
    df = df.dropna(subset=[group_col, price_col]).copy()
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df[df[price_col] > 0].copy()

    # Tarihleri normalize et (tz'siz)
    df["date"] = normalize_date(df["date"])

    df = df.sort_values([group_col, "date"])
    df["log_price"] = np.log(df[price_col])
    df["ri"] = df.groupby(group_col)["log_price"].diff()

    print("[DEBUG] compute_log_returns() örnek:")
    print(df[[group_col, "date", price_col, "ri"]].head())

    return df


def merge_market(df):
    """
    BIST (market_raw.csv) verisini panelle birleştirir.
    rm = log(close) farkı
    """
    mkt_path = DATA_DIR / "market_raw.csv"
    print(f"[STEP] merge_market() → {mkt_path}")

    mkt = pd.read_csv(mkt_path, parse_dates=["date"])

    # Tarihleri normalize et
    mkt["date"] = normalize_date(mkt["date"])
    df["date"] = normalize_date(df["date"])

    mkt["close"] = pd.to_numeric(mkt["close"], errors="coerce")
    mkt = mkt.dropna(subset=["date", "close"]).sort_values("date")

    mkt["log_close"] = np.log(mkt["close"])
    mkt["rm"] = mkt["log_close"].diff()

    print("[DEBUG] market_raw head:")
    print(mkt[["date", "close", "rm"]].head())

    df = df.merge(mkt[["date", "rm"]], on="date", how="left")
    print("[DEBUG] merge_market() sonrası örnek:")
    print(df[["date", "ticker", "ri", "rm"]].head())

    return df


def merge_rf(df):
    """
    Günlük risk-free (rf) serisini panelle birleştirir.
    """
    rf_path = DATA_DIR / "risk_free_raw.csv"
    print(f"[STEP] merge_rf() → {rf_path}")

    rf = pd.read_csv(rf_path, parse_dates=["date"])

    rf["date"] = normalize_date(rf["date"])
    df["date"] = normalize_date(df["date"])

    print("[DEBUG] risk_free_raw head:")
    print(rf.head())

    df = df.merge(rf[["date", "rf"]], on="date", how="left")

    print("[DEBUG] merge_rf() sonrası örnek:")
    print(df[["date", "ticker", "ri", "rf"]].head())

    return df


def merge_companies(df):
    """
    Şirket kategorisi (GREEN/BROWN) bilgisini panele ekler.
    """
    comp_path = DATA_DIR / "energy_companies.csv"
    print(f"[STEP] merge_companies() → {comp_path}")

    comps = pd.read_csv(comp_path)

    print("[DEBUG] energy_companies head:")
    print(comps.head())

    df = df.merge(comps[["ticker", "category"]], on="ticker", how="left")

    print("[DEBUG] merge_companies() sonrası örnek (benzersiz ticker-category):")
    print(df[["ticker", "category"]].drop_duplicates().head())

    return df


def merge_aqi(df):
    """
    AQI (aqi_prepared.csv) verisini panele ekler.
    Kolonlar: aqi, aqi_ma7, delta_aqi, delta_aqi_ma7
    """
    aqi_path = DATA_DIR / "aqi_prepared.csv"
    print(f"[STEP] merge_aqi() → {aqi_path}")

    aqi = pd.read_csv(aqi_path, parse_dates=["date"])

    aqi["date"] = normalize_date(aqi["date"])
    df["date"] = normalize_date(df["date"])

    keep_cols = ["date", "aqi", "aqi_ma7", "delta_aqi", "delta_aqi_ma7"]
    df = df.merge(aqi[keep_cols], on="date", how="left")

    print("[DEBUG] merge_aqi() sonrası örnek:")
    print(df[["date", "aqi", "aqi_ma7", "delta_aqi", "delta_aqi_ma7"]].head())

    return df


def build_returns_panel():
    """
    Tüm girdileri kullanarak:
      - ri (hisse log getirisi)
      - rm (piyasa log getirisi)
      - rf (risk-free)
      - category (GREEN/BROWN)
      - AQI ve MA7
      - excess_rf, excess_mkt
    hesaplar ve returns_panel_with_aqi.csv'yi oluşturur.
    """
    stocks_path = DATA_DIR / "stocks_raw.csv"
    print(f"[INFO] Loading stocks: {stocks_path}")

    stocks = pd.read_csv(stocks_path, parse_dates=["date"])
    print("[DEBUG] stocks_raw head:")
    print(stocks.head())

    # 1) Hisse getirileri
    stocks = compute_log_returns(stocks, price_col="close", group_col="ticker")

    # 2) Piyasa getirisi
    panel = merge_market(stocks)

    # 3) Risk-free
    panel = merge_rf(panel)

    # 4) Şirket kategorisi
    panel = merge_companies(panel)

    # 5) AQI
    panel = merge_aqi(panel)

    # 6) Excess returns
    print("[STEP] Excess returns hesaplanıyor...")
    panel["excess_rf"] = panel["ri"] - panel["rf"]
    panel["excess_mkt"] = panel["rm"]

    out_path = DATA_DIR / "returns_panel_with_aqi.csv"
    panel.to_csv(out_path, index=False)

    print(f"[OK] Returns panel saved → {out_path}")
    print("==== Örnek satırlar ====")
    print(panel[["date", "ticker", "category", "ri", "rm", "rf", "excess_rf", "excess_mkt"]].head())

    return panel


if __name__ == "__main__":
    print("==== GETİRİ PANELİ OLUŞTURMA BAŞLADI ====")
    build_returns_panel()
    print("==== GETİRİ PANELİ OLUŞTURMA BİTTİ ====")

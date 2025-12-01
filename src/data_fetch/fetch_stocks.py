# src/data_fetch/fetch_stocks.py

import pandas as pd
import yfinance as yf
from config import DATA_DIR, START_DATE, END_DATE

ENERGY_COMPANIES_FILE = DATA_DIR / "energy_companies.csv"
OUTPUT_FILE = DATA_DIR / "stocks_raw.csv"


def fetch_single_stock(yfin_ticker: str, ticker: str) -> pd.DataFrame:
    """
    Tek bir BIST hissesinin tarihsel fiyatını long formatta getirir.
    Çıktı: date, ticker, close
    """
    print(f"→ {yfin_ticker} indiriliyor ({START_DATE} → {END_DATE}) ...")

    t = yf.Ticker(yfin_ticker)
    data = t.history(start=START_DATE, end=END_DATE, auto_adjust=False)

    if data.empty:
        print(f"  ! UYARI: {yfin_ticker} için veri gelmedi.")
        return pd.DataFrame(columns=["date", "ticker", "close"])

    # history() tek ticker için tek seviye kolon döndürür
    df = data.reset_index()

    # Tarih & fiyat kolonlarını ayır
    if "Date" not in df.columns:
        raise ValueError(f"{yfin_ticker} için 'Date' kolonu bulunamadı. Kolonlar: {df.columns.tolist()}")

    if "Close" not in df.columns:
        raise ValueError(f"{yfin_ticker} için 'Close' kolonu bulunamadı. Kolonlar: {df.columns.tolist()}")

    df = df[["Date", "Close"]].copy()
    df = df.rename(columns={"Date": "date", "Close": "close"})

    df["ticker"] = ticker
    df = df[["date", "ticker", "close"]]

    print("  [DEBUG] Örnek satır:")
    print(df.head(1))

    return df


def fetch_all_energy_stock_prices():
    """
    energy_companies.csv'deki tüm şirketler için tarihsel fiyatları indirir,
    long formatta tek bir CSV'ye yazar: stocks_raw.csv
    """
    print(f"[INFO] Şirket listesi okunuyor: {ENERGY_COMPANIES_FILE}")
    comps = pd.read_csv(ENERGY_COMPANIES_FILE)

    if not {"ticker", "yfin_ticker"}.issubset(comps.columns):
        raise ValueError("energy_companies.csv içinde 'ticker' ve 'yfin_ticker' kolonları yok.")

    all_list = []

    for _, row in comps.iterrows():
        ticker = row["ticker"]
        yfin_ticker = row["yfin_ticker"]

        df_ticker = fetch_single_stock(yfin_ticker, ticker)
        if not df_ticker.empty:
            all_list.append(df_ticker)

    if not all_list:
        raise ValueError("Hiçbir şirket için fiyat verisi çekilemedi.")

    all_df = pd.concat(all_list, ignore_index=True)
    all_df = all_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(OUTPUT_FILE, index=False)

    print(f"[OK] Tüm hisse fiyatları LONG formatta kaydedildi: {OUTPUT_FILE}")
    print(all_df.head())

    return all_df


if __name__ == "__main__":
    fetch_all_energy_stock_prices()

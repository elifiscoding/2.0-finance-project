# src/data_fetch/fetch_bist100.py

import pandas as pd
import yfinance as yf
from config import DATA_DIR, START_DATE, END_DATE

OUTPUT_FILE = DATA_DIR / "market_raw.csv"


def fetch_bist100_index(start_date: str, end_date: str) -> pd.DataFrame:
    """
    BIST100 benzeri endeksi Yahoo Finance üzerinden çeker.
    Önce ^XU100, boş gelirse XU100.IS dener.
    Çıktı: date, close, index_name, ticker
    """
    candidates = ["^XU100", "XU100.IS"]
    last_error = None

    for ticker in candidates:
        print(f"→ {ticker} (BIST100) indiriliyor ({start_date} → {end_date}) ...")

        t = yf.Ticker(ticker)
        data = t.history(start=start_date, end=end_date, auto_adjust=False)

        if data.empty:
            print(f"  ! {ticker} için veri gelmedi, diğer tickera geçiliyor.")
            last_error = f"{ticker} boş veri döndürdü."
            continue

        df = data.reset_index()

        if "Date" not in df.columns or "Close" not in df.columns:
            raise ValueError(f"{ticker} için beklenen kolonlar yok. Kolonlar: {df.columns.tolist()}")

        df = df[["Date", "Close"]].copy()
        df = df.rename(columns={"Date": "date", "Close": "close"})

        df["index_name"] = "BIST100_like"
        df["ticker"] = ticker

        df = df[["date", "close", "index_name", "ticker"]]
        df = df.sort_values("date").reset_index(drop=True)

        print(f"[OK] {ticker} için BIST benzeri veri bulundu.")
        print(df.head())
        return df

    raise ValueError(f"BIST100 verisi hiç bir ticker ile alınamadı. Son hata: {last_error}")


def fetch_and_save_bist100():
    df = fetch_bist100_index(START_DATE, END_DATE)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"[OK] Market verisi kaydedildi: {OUTPUT_FILE}")
    return df


if __name__ == "__main__":
    fetch_and_save_bist100()

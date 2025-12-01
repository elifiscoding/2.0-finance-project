# src/fix_stocks_raw.py

import pandas as pd
from config import DATA_DIR

def fix_stocks_raw():
    path = DATA_DIR / "stocks_raw.csv"
    print("[INFO] Loading raw:", path)

    df = pd.read_csv(path, low_memory=False)

    # İlk satır header çöp → çöpe at
    df = df.drop(index=0)

    # Geniş format → uzun format
    # Her kolon bir ticker fiyatı içeriyor
    date_col = "date"
    id_vars = [date_col]

    value_vars = [col for col in df.columns if col not in id_vars]

    tidy = df.melt(id_vars=[date_col], var_name="ticker", value_name="close")

    # Ticker header'ında gerçek ticker yok, "close", "close.1" vs. olabilir
    # Yfin tickerlarını şirket CSV'sinden eşleyelim
    comp_path = DATA_DIR / "energy_companies.csv"
    comp = pd.read_csv(comp_path)

    yfin_map = dict(zip(comp["yfin_ticker"], comp["ticker"]))

    # değiştir
    tidy["ticker"] = tidy["ticker"].replace(yfin_map)

    tidy["date"] = pd.to_datetime(tidy["date"])
    tidy["close"] = pd.to_numeric(tidy["close"], errors="coerce")

    tidy = tidy.dropna(subset=["date", "ticker", "close"])

    out = DATA_DIR / "stocks_fixed.csv"
    tidy.to_csv(out, index=False)
    print("[OK] Fixed stocks saved:", out)

if __name__ == "__main__":
    fix_stocks_raw()

# src/explore_market_fixed.py

import pandas as pd
import plotly.express as px
from config import DATA_DIR

def main():
    market_path = DATA_DIR / "market_raw.csv"

    print(f"[INFO] Reading: {market_path}")

    df = pd.read_csv(market_path)

    # --- TEMİZLEME ADIMLARI ---

    # 1) Baştaki bozuk satırı at
    df = df[df["date"].notna()]

    # 2) Tarihi parse et
    df["date"] = pd.to_datetime(df["date"])

    # 3) Close sütununu numerik yap
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    # 4) Bozuk değerleri at
    df = df.dropna(subset=["close"])

    print(df.head())

    # --- GRAFİK ---
    fig = px.line(
        df,
        x="date",
        y="close",
        color="ticker",
        title="Market Index Time Series (BIST100 / XU100.IS)",
        template="plotly_dark"
    )

    fig.update_layout(
        xaxis_title="Tarih",
        yaxis_title="Fiyat",
        legend_title_text="Ticker",
        hovermode="x unified"
    )

    fig.show()


if __name__ == "__main__":
    main()

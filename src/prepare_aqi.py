# src/prepare_aqi.py

import pandas as pd
from config import DATA_DIR


def build_aqi_with_ma():
    aqi_path = DATA_DIR / "aqi_index.csv"
    out_path = DATA_DIR / "aqi_prepared.csv"

    df = pd.read_csv(aqi_path)

    df = df.rename(columns={
        "Tarih": "date",
        "GuidelineIndex": "aqi"
    })

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["aqi_ma7"] = df["aqi"].rolling(7, min_periods=1).mean()

    df["delta_aqi"] = df["aqi"].diff()
    df["delta_aqi_ma7"] = df["aqi_ma7"].diff()

    print("[INFO] AQI prepared sample:")
    print(df.head())

    df.to_csv(out_path, index=False)
    print(f"[OK] Saved prepared AQI → {out_path}")

    return df


if __name__ == "__main__":
    build_aqi_with_ma()

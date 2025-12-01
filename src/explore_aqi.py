# src/explore_aqi.py

import pandas as pd
import plotly.express as px
from config import DATA_DIR


def load_aqi():
    aqi_path = DATA_DIR / "aqi_index.csv"
    print(f"[INFO] Reading AQI data from: {aqi_path}")

    df = pd.read_csv(aqi_path)

    # Kolonları sadeleştir
    df = df.rename(columns={
        "Tarih": "date",
        "GuidelineIndex": "aqi"
    })

    # Tarih parse
    df["date"] = pd.to_datetime(df["date"])

    # Tarihe göre sırala
    df = df.sort_values("date").reset_index(drop=True)

    # Günlük değişim
    df["delta_aqi"] = df["aqi"].diff()

    print("[DEBUG] AQI head:")
    print(df.head())
    print("[DEBUG] AQI tail:")
    print(df.tail())
    print(f"[DEBUG] Rows: {len(df)}  |  Date range: {df['date'].min()} → {df['date'].max()}")

    return df


def plot_aqi_level(df: pd.DataFrame):
    """Zaman içinde AQI seviyesini çizer."""
    fig = px.line(
        df,
        x="date",
        y="aqi",
        title="Günlük AQI Seviyesi (GuidelineIndex)",
        labels={"date": "Tarih", "aqi": "AQI (GuidelineIndex)"},
        template="plotly_white",
    )
    fig.update_traces(mode="lines+markers")
    fig.update_layout(hovermode="x unified")
    fig.show()


def plot_delta_aqi(df: pd.DataFrame):
    """Günlük AQI değişimlerini çizer."""
    fig = px.line(
        df,
        x="date",
        y="delta_aqi",
        title="Günlük AQI Değişimi (ΔAQI)",
        labels={"date": "Tarih", "delta_aqi": "ΔAQI"},
        template="plotly_white",
    )
    fig.update_traces(mode="lines+markers")
    fig.update_layout(hovermode="x unified")
    fig.show()


def plot_delta_aqi_hist(df: pd.DataFrame):
    """ΔAQI dağılımı (AQI ne kadar oynak?)."""
    fig = px.histogram(
        df,
        x="delta_aqi",
        nbins=40,
        title="ΔAQI Dağılımı",
        labels={"delta_aqi": "ΔAQI"},
        template="plotly_white",
    )
    fig.show()


def main():
    df = load_aqi()
    plot_aqi_level(df)
    plot_delta_aqi(df)
    plot_delta_aqi_hist(df)


if __name__ == "__main__":
    main()

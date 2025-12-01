import pandas as pd
import plotly.graph_objects as go
from config import DATA_DIR


def normalize_date(series):
    s = pd.to_datetime(series)
    return pd.to_datetime(s.dt.date)


def zscore(s):
    return (s - s.mean()) / s.std()


def main():
    panel_path = DATA_DIR / "returns_panel_with_aqi.csv"
    print(f"[INFO] Loading panel: {panel_path}")

    df = pd.read_csv(panel_path, parse_dates=["date"])
    df["date"] = normalize_date(df["date"])

    # Return kolonu seçimi
    ret_col = "excess_rf" if "excess_rf" in df.columns else "ri"
    print(f"[INFO] Using return column: {ret_col}")

    # AQI kolon seçimi
    aqi_col = "aqi_ma7" if "aqi_ma7" in df.columns else "aqi"
    print(f"[INFO] Using AQI column: {aqi_col}")

    df = df.dropna(subset=[ret_col, "category", aqi_col])

    # Günlük GREEN & BROWN ortalama getiri
    grp = (
        df.groupby(["date", "category"])[ret_col]
        .mean()
        .reset_index()
        .pivot(index="date", columns="category", values=ret_col)
        .rename(columns={"GREEN": "green_ret", "BROWN": "brown_ret"})
    )

    # AQI zaman serisi
    aqi_ts = (
        df[["date", aqi_col]]
        .drop_duplicates(subset=["date"])
        .set_index("date")
        .sort_index()
        .rename(columns={aqi_col: "aqi"})
    )

    # Hepsini birleştir
    combined = grp.join(aqi_ts, how="inner").dropna()
    print("[DEBUG] Combined head:")
    print(combined.head())

    # === NORMALIZATION ===
    combined["green_norm"] = zscore(combined["green_ret"])
    combined["brown_norm"] = zscore(combined["brown_ret"])
    combined["aqi_norm"] = zscore(combined["aqi"])

    # === SMOOTHING === (14 gün)
    combined["green_smooth"] = combined["green_norm"].rolling(14).mean()
    combined["brown_smooth"] = combined["brown_norm"].rolling(14).mean()
    combined["aqi_smooth"] = combined["aqi_norm"].rolling(14).mean()

    combined = combined.dropna()

    # === GRAFİK ===
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=combined.index, y=combined["green_smooth"],
        name="GREEN (normalized + smoothed)",
        mode="lines", line=dict(color="green", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=combined.index, y=combined["brown_smooth"],
        name="BROWN (normalized + smoothed)",
        mode="lines", line=dict(color="brown", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=combined.index, y=combined["aqi_smooth"],
        name="AQI (normalized + smoothed)",
        mode="lines", line=dict(color="red", width=2, dash="dot")
    ))

    fig.update_layout(
        title="Normalized & Smoothed GREEN / BROWN Ortalama Getiri vs AQI",
        xaxis=dict(title="Tarih"),
        yaxis=dict(title="Normalized Scale (Z-score)"),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=600
    )

    fig.show()


if __name__ == "__main__":
    main()

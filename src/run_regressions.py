# src/run_regressions.py

import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.express as px

from config import DATA_DIR


def load_panel():
    panel_path = DATA_DIR / "returns_panel_with_aqi.csv"
    print(f"[INFO] Loading panel: {panel_path}")

    df = pd.read_csv(panel_path, parse_dates=["date"])
    print("[DEBUG] Panel head:")
    print(df.head())

    # Temel filtreler: ri / rm / rf NaN olanları at
    df = df.dropna(subset=["ri", "rm", "rf"])
    print(f"[INFO] Sonrada kalan gözlem sayısı: {len(df)}")

    # AQI kolonlarının varlığını kontrol et
    required_cols = ["aqi", "aqi_ma7", "delta_aqi", "delta_aqi_ma7", "category"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar var: {missing}")

    # Brown dummy
    df["is_brown"] = (df["category"] == "BROWN").astype(int)

    print("[DEBUG] Category dağılımı:")
    print(df["category"].value_counts())

    return df


def run_ols(y, X, title):
    X = sm.add_constant(X)
    print(f"\n=== {title} ===")
    model = sm.OLS(y, X, missing="drop").fit()
    print(model.summary())
    return model


def run_models(df):
    models = {}

    # Hedef değişken: excess_rf = ri - rf (prepare_returns içinde böyle hesaplandı)
    if "excess_rf" not in df.columns:
        df["excess_rf"] = df["ri"] - df["rf"]
    if "excess_mkt" not in df.columns:
        df["excess_mkt"] = df["rm"]

    y = df["excess_rf"]

    # MODEL 1: CAPM + delta_aqi
    X1 = df[["excess_mkt", "delta_aqi"]]
    models["M1"] = run_ols(y, X1, "MODEL 1: excess_rf ~ excess_mkt + delta_aqi")

    # MODEL 2: delta_aqi + interaction (AQI × BROWN)
    df["aqi_interaction"] = df["delta_aqi"] * df["is_brown"]
    X2 = df[["excess_mkt", "delta_aqi", "aqi_interaction"]]
    models["M2"] = run_ols(
        y, X2,
        "MODEL 2: excess_rf ~ excess_mkt + delta_aqi + delta_aqi×BROWN"
    )

    # MODEL 3: CAPM + delta_aqi_ma7 (7 günlük hareketli ort.)
    X3 = df[["excess_mkt", "delta_aqi_ma7"]]
    models["M3"] = run_ols(
        y, X3,
        "MODEL 3: excess_rf ~ excess_mkt + delta_aqi_ma7"
    )

    # MODEL 4: delta_aqi_ma7 + interaction (MA7 × BROWN)
    df["aqi_ma7_interaction"] = df["delta_aqi_ma7"] * df["is_brown"]
    X4 = df[["excess_mkt", "delta_aqi_ma7", "aqi_ma7_interaction"]]
    models["M4"] = run_ols(
        y, X4,
        "MODEL 4: excess_rf ~ excess_mkt + delta_aqi_ma7 + delta_aqi_ma7×BROWN"
    )

    return models


def visualize_aqi(df):
    """
    7 günlük ortalama AQI zaman serisi (genel seviye nasıl gidiyor?)
    """
    df_aqi = (
        df[["date", "aqi_ma7"]]
        .dropna()
        .drop_duplicates(subset=["date"])
        .sort_values("date")
    )

    fig = px.line(
        df_aqi,
        x="date",
        y="aqi_ma7",
        title="7 Günlük Hareketli Ortalama AQI (Türkiye)",
        labels={"date": "Tarih", "aqi_ma7": "AQI (MA7)"},
        template="plotly_white",
    )
    fig.show()


def visualize_interaction(df):
    """
    AQI değişimlerine brown vs green şirketlerin ortalama tepki farkı
    (sadece görsel sezgi için basit bir scatter + trend)
    """
    # Delta_aqi_ma7 ile excess_rf ilişkisini, kategori bazında görelim
    plot_df = df.dropna(subset=["delta_aqi_ma7", "excess_rf"]).copy()

    fig = px.scatter(
        plot_df,
        x="delta_aqi_ma7",
        y="excess_rf",
        color="category",
        trendline="ols",
        title="excess_rf ~ delta_aqi_ma7 (GREEN vs BROWN)",
        labels={
            "delta_aqi_ma7": "AQI Değişimi (MA7, Δ)",
            "excess_rf": "Hisse Fazla Getirisi (ri - rf)",
            "category": "Kategori",
        },
        template="plotly_white",
        opacity=0.4,
    )
    fig.show()


def visualize_model4_coefs(model4):
    """
    Model 4'ün katsayılarını bar chart ile gösterelim.
    Özellikle 'delta_aqi_ma7' ve 'aqi_ma7_interaction' önemli.
    """
    coefs = model4.params
    coef_df = coefs.reset_index()
    coef_df.columns = ["param", "value"]

    fig = px.bar(
        coef_df,
        x="param",
        y="value",
        title="MODEL 4 Katsayıları",
        labels={"param": "Parametre", "value": "Değer"},
        template="plotly_white",
    )
    fig.show()


def main():
    df = load_panel()

    # Modelleri çalıştır
    models = run_models(df)

    # Birkaç görsel
    visualize_aqi(df)
    visualize_interaction(df)
    visualize_model4_coefs(models["M4"])


if __name__ == "__main__":
    print("==== REGRESYON ANALİZİ BAŞLADI ====")
    main()
    print("==== REGRESYON ANALİZİ BİTTİ ====")

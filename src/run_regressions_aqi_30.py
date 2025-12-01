# src/run_regressions_aqi_ma30.py

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import plotly.express as px

from config import DATA_DIR


def normalize_date(series):
    """
    Her türlü datetime (tz'li / tz'siz / string) serisini
    tz'siz YYYY-MM-DD datetime64[ns] formatına çevirir.
    """
    s = pd.to_datetime(series)
    return pd.to_datetime(s.dt.date)


def load_panel():
    panel_path = DATA_DIR / "returns_panel_with_aqi.csv"
    print(f"[INFO] Loading panel: {panel_path}")

    df = pd.read_csv(panel_path, parse_dates=["date"])
    df["date"] = normalize_date(df["date"])

    print("[DEBUG] Panel head:")
    print(df.head())

    # Temel filtreler: ri / rm / rf / aqi NaN olmayanlar
    df = df.dropna(subset=["ri", "rm", "rf", "aqi", "category"])
    print(f"[INFO] Temizlendikten sonra gözlem sayısı: {len(df)}")

    # Brown dummy
    df["is_brown"] = (df["category"] == "BROWN").astype(int)

    print("[DEBUG] Category dağılımı:")
    print(df["category"].value_counts())

    return df


def add_aqi_ma30(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tarih bazında 30 günlük AQI hareketli ortalaması (aqi_ma30)
    ve bunun farkı (delta_aqi_ma30) hesaplanır, panele merge edilir.
    """
    print("[STEP] AQI MA30 hesaplanıyor...")

    # Her tarihte tek bir AQI değeri bırakalım
    aqi_ts = (
        df[["date", "aqi"]]
        .dropna()
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    # 30 günlük hareketli ortalama
    aqi_ts["aqi_ma30"] = aqi_ts["aqi"].rolling(30, min_periods=1).mean()

    # Günlük fark
    aqi_ts["delta_aqi_ma30"] = aqi_ts["aqi_ma30"].diff()

    print("[DEBUG] AQI zaman serisi (MA30) örnek:")
    print(aqi_ts.head(40))

    # Panele merge et
    df = df.merge(
        aqi_ts[["date", "aqi_ma30", "delta_aqi_ma30"]],
        on="date",
        how="left",
    )

    print("[DEBUG] Panelde AQI MA30 örnek:")
    print(
        df[["date", "ticker", "aqi", "aqi_ma30", "delta_aqi_ma30"]]
        .sort_values("date")
        .head(10)
    )

    return df


def run_models_ma30(df: pd.DataFrame):
    """
    MODEL 5 ve MODEL 6:
      - excess_rf ~ excess_mkt + delta_aqi_ma30
      - excess_rf ~ excess_mkt + delta_aqi_ma30 + delta_aqi_ma30×BROWN
    """

    # Hedef değişken: excess_rf (yoksa yarat)
    if "excess_rf" not in df.columns:
        df["excess_rf"] = df["ri"] - df["rf"]
    if "excess_mkt" not in df.columns:
        df["excess_mkt"] = df["rm"]

    # Sadece delta_aqi_ma30 dolu olan gözlemler
    df_model = df.dropna(subset=["delta_aqi_ma30", "excess_rf", "excess_mkt"]).copy()
    print(f"[INFO] MODEL MA30 için kullanılan gözlem sayısı: {len(df_model)}")

    # MODEL 5
    formula5 = "excess_rf ~ excess_mkt + delta_aqi_ma30"
    model5 = smf.ols(formula5, data=df_model).fit()
    print("\n=== MODEL 5: excess_rf ~ excess_mkt + delta_aqi_ma30 ===")
    print(model5.summary())

    # MODEL 6 (interaction)
    df_model["aqi_ma30_interaction"] = df_model["delta_aqi_ma30"] * df_model["is_brown"]

    formula6 = (
        "excess_rf ~ excess_mkt + delta_aqi_ma30 + aqi_ma30_interaction"
    )
    model6 = smf.ols(formula6, data=df_model).fit()
    print(
        "\n=== MODEL 6: excess_rf ~ excess_mkt + "
        "delta_aqi_ma30 + delta_aqi_ma30×BROWN ==="
    )
    print(model6.summary())

    return df_model, model5, model6


def visualize_ma30_relationship(df_model: pd.DataFrame):
    """
    Görsel 1:
      excess_rf ~ delta_aqi_ma30
      GREEN vs BROWN scatter + trendline
    """
    plot_df = df_model.dropna(subset=["delta_aqi_ma30", "excess_rf"]).copy()

    fig = px.scatter(
        plot_df,
        x="delta_aqi_ma30",
        y="excess_rf",
        color="category",
        trendline="ols",
        title="excess_rf ~ delta_aqi_ma30 (GREEN vs BROWN)",
        labels={
            "delta_aqi_ma30": "AQI Değişimi (30 Gün MA, Δ)",
            "excess_rf": "Fazla Getiri (ri - rf)",
            "category": "Kategori",
        },
        template="plotly_white",
        opacity=0.4,
    )
    fig.show()


def visualize_model6_coefs(model6):
    """
    Görsel 2:
      MODEL 6 katsayılarını bar chart ile gösterir.
      Özellikle 'delta_aqi_ma30' ve 'aqi_ma30_interaction' önemli.
    """
    coefs = model6.params
    coef_df = coefs.reset_index()
    coef_df.columns = ["param", "value"]

    fig = px.bar(
        coef_df,
        x="param",
        y="value",
        title="MODEL 6 Katsayıları (MA30 + Interaction)",
        labels={"param": "Parametre", "value": "Değer"},
        template="plotly_white",
    )
    fig.show()


def main():
    # 1) Paneli yükle
    df = load_panel()

    # 2) AQI MA30 ve delta_aqi_ma30 ekle
    df = add_aqi_ma30(df)

    # 3) MODELLERİ ÇALIŞTIR
    df_model, model5, model6 = run_models_ma30(df)

    # 4) GÖRSELLER
    visualize_ma30_relationship(df_model)
    visualize_model6_coefs(model6)


if __name__ == "__main__":
    print("==== AQI MA30 REGRESYON ANALİZİ BAŞLADI ====")
    main()
    print("==== AQI MA30 REGRESYON ANALİZİ BİTTİ ====")

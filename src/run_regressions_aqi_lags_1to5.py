import pandas as pd
import statsmodels.api as sm

PANEL_PATH = "data/returns_panel_with_aqi.csv"

def run_lagged_models():
    print("==== AQI LAG 1–5 REGRESSIONS BAŞLADI ====\n")

    df = pd.read_csv(PANEL_PATH, parse_dates=["date"])
    print(f"[INFO] Loaded: {PANEL_PATH}")
    print(f"[DEBUG] Panel shape: {df.shape}")

    # Temizle
    df = df.dropna(subset=["excess_rf", "excess_mkt", "aqi"])
    df = df.sort_values("date").reset_index(drop=True)
    print(f"[INFO] Cleaned observations: {len(df)}")

    # LAG değişkenleri oluştur
    print("[STEP] Creating lags (1–5 days)...")
    for lag in range(1, 6):
        df[f"aqi_lag{lag}"] = df["aqi"].shift(lag)
        df[f"delta_aqi_lag{lag}"] = df[f"aqi_lag{lag}"] - df["aqi"]

    # İlk 10 satır örnek
    print(df[["date", "ticker", "aqi", "aqi_lag1", "aqi_lag2", "aqi_lag3", "aqi_lag4", "aqi_lag5"]].head(15))

    # Her lag için regresyon çalıştır
    results = {}

    for lag in range(1, 6):
        print(f"\n=== MODEL: T+{lag} etkisi (lag {lag} gün) ===")

        df_model = df.dropna(subset=[f"delta_aqi_lag{lag}"])
        X = df_model[["excess_mkt", f"delta_aqi_lag{lag}"]]
        X = sm.add_constant(X)
        y = df_model["excess_rf"]

        model = sm.OLS(y, X).fit()

        print(model.summary())

        # Özet için katsayı kaydet
        results[lag] = {
            "coef": model.params[f"delta_aqi_lag{lag}"],
            "pval": model.pvalues[f"delta_aqi_lag{lag}"],
            "N": len(df_model)
        }

    print("\n==== KATSAYI ÖZET TABLOSU ====")
    for lag, v in results.items():
        signif = "✔" if v["pval"] < 0.05 else "✘"
        print(f"T+{lag}: coef={v['coef']:.6g}, p={v['pval']:.4f}, N={v['N']} ({signif})")

    print("\n==== AQI LAG 1–5 REGRESSIONS COMPLETE ====\n")


if __name__ == "__main__":
    run_lagged_models()

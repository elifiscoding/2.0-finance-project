# src/lagged_aqi_deep_analysis.py

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# --------------------------------------------------
# 0) Ayarlar
# --------------------------------------------------
DATA_PATH = "data/returns_panel_with_aqi.csv"
FIG_DIR = "figures"

os.makedirs(FIG_DIR, exist_ok=True)


# --------------------------------------------------
# 1) Yardımcı fonksiyonlar
# --------------------------------------------------
def load_panel(path=DATA_PATH):
    print("[INFO] Loading panel:", path)
    df = pd.read_csv(path, parse_dates=["date"])
    print("[DEBUG] Panel shape:", df.shape)
    print("[DEBUG] Columns:", df.columns.tolist())
    return df


def add_lagged_aqi(df):
    """
    Her hisse için:
      aqi_lag1, aqi_lag2, ..., aqi_lag5
      delta_aqi_lagk = aqi - aqi_lagk
    ekler.
    """
    df = df.sort_values(["ticker", "date"]).copy()

    for lag in [1, 2, 3, 4, 5]:
        col = f"aqi_lag{lag}"
        df[col] = df.groupby("ticker")["aqi"].shift(lag)

        dcol = f"delta_aqi_lag{lag}"
        df[dcol] = df["aqi"] - df[col]

    # Temel T-1 için örnek
    print("[DEBUG] Lag örnek satırlar:")
    print(
        df[["date", "ticker", "aqi", "aqi_lag1", "delta_aqi_lag1"]]
        .sort_values(["ticker", "date"])
        .head(15)
    )
    return df


def clean_for_regression(df, needed_cols):
    """
    Regresyon öncesi NA temizliği.
    """
    print("[INFO] Cleaning data for regression with columns:", needed_cols)
    before = len(df)
    df_clean = df.dropna(subset=needed_cols).copy()
    after = len(df_clean)
    print(f"[INFO] Cleaned observations: {after} (dropped {before - after})")
    return df_clean


def run_ols(formula, data, label=None):
    """
    Basit OLS wrapper'ı.
    """
    if label:
        print("\n" + "=" * 10, label, "=" * 10)
    print(f"[INFO] Running OLS with formula: {formula}")
    model = smf.ols(formula=formula, data=data)
    res = model.fit()
    print(res.summary())
    return res


# --------------------------------------------------
# 2) GREEN vs BROWN için T−1 AQI etkisi
# --------------------------------------------------
def analyze_lag1_green_brown(df):
    """
    excess_rf ~ excess_mkt + delta_aqi_lag1
    hem GREEN hem BROWN için ayrı ayrı
    ve interaction'lı model.
    """
    print("\n" + "#" * 60)
    print("## 2) GREEN vs BROWN — T−1 AQI etkisi")
    print("#" * 60)

    needed = ["excess_rf", "excess_mkt", "delta_aqi_lag1", "category"]
    df_clean = clean_for_regression(df, needed)

    # GREEN vs BROWN ayrı modeller
    for cat in ["GREEN", "BROWN"]:
        sub = df_clean[df_clean["category"] == cat].copy()
        print(f"\n--- {cat} şirketler için T−1 modeli ---")
        print("[INFO] Observations:", len(sub))
        run_ols(
            "excess_rf ~ excess_mkt + delta_aqi_lag1",
            data=sub,
            label=f"{cat} T−1 model",
        )

    # Interaction modeli (tek regresyon)
    df_clean["is_brown"] = (df_clean["category"] == "BROWN").astype(int)
    df_clean["aqi_lag1_interaction"] = df_clean["delta_aqi_lag1"] * df_clean["is_brown"]

    print("\n--- Interaction modeli: AQI T−1 × BROWN ---")
    run_ols(
        "excess_rf ~ excess_mkt + delta_aqi_lag1 + aqi_lag1_interaction",
        data=df_clean,
        label="Interaction T−1 model",
    )


# --------------------------------------------------
# 3) T−1 için non-linear modeller
# --------------------------------------------------
def analyze_lag1_nonlinear(df):
    """
    T−1 için:
      - threshold (aqi_lag1 > 100)
      - quadratic (delta_aqi_lag1 ve karesi)
      - regime (good / moderate / unhealthy / very unhealthy)
    """
    print("\n" + "#" * 60)
    print("## 3) T−1 için non-linear AQI etkileri")
    print("#" * 60)

    base_cols = ["excess_rf", "excess_mkt", "delta_aqi_lag1", "aqi_lag1"]
    df_clean = clean_for_regression(df, base_cols)

    # 3.1 Threshold: aqi_lag1 > 100
    df_clean["high_aqi_lag1"] = (df_clean["aqi_lag1"] > 100).astype(int)
    df_clean["delta_aqi_lag1_high"] = df_clean["delta_aqi_lag1"] * df_clean["high_aqi_lag1"]

    run_ols(
        "excess_rf ~ excess_mkt + delta_aqi_lag1 + delta_aqi_lag1_high",
        data=df_clean,
        label="NL1: Threshold (AQI_lag1>100)",
    )

    # 3.2 Quadratic: delta_aqi_lag1 ve karesi
    df_clean["delta_aqi_lag1_sq"] = df_clean["delta_aqi_lag1"] ** 2

    run_ols(
        "excess_rf ~ excess_mkt + delta_aqi_lag1 + delta_aqi_lag1_sq",
        data=df_clean,
        label="NL2: Quadratic in delta_aqi_lag1",
    )

    # 3.3 Regime: good / moderate / unhealthy / very unhealthy (lagged)
    # AQI standard threshold'ları
    # 0–50: good, 50–100: moderate, 100–150: unhealthy, >150: very unhealthy
    def regime(row):
        a = row["aqi_lag1"]
        if pd.isna(a):
            return "NA"
        if a <= 50:
            return "good"
        if a <= 100:
            return "moderate"
        if a <= 150:
            return "unhealthy"
        return "very_unhealthy"

    df_clean["aqi_regime_lag1"] = df_clean.apply(regime, axis=1)

    # Parçalı eğim: delta_aqi_lag1 * 1_regime
    for reg in ["good", "moderate", "unhealthy", "very_unhealthy"]:
        df_clean[f"delta_{reg}"] = np.where(
            df_clean["aqi_regime_lag1"] == reg, df_clean["delta_aqi_lag1"], 0.0
        )

    # 'good' rejimini temel alalım gibi düşünmek yerine hepsini birlikte koyuyoruz:
    # ama zaten delta_good + delta_mod + delta_unh + delta_vunh = delta_aqi_lag1 olduğu için
    # multicollinearity olabilir. Bu yüzden birini drop edelim: örneğin 'good'.
    formula = (
        "excess_rf ~ excess_mkt "
        "+ delta_moderate + delta_unhealthy + delta_very_unhealthy"
    )
    # Kolon isimleri:
    df_clean = df_clean.rename(
        columns={
            "delta_moderate": "delta_mod",
            "delta_unhealthy": "delta_unh",
            "delta_very_unhealthy": "delta_vunh",
        }
    )

    run_ols(
        "excess_rf ~ excess_mkt + delta_mod + delta_unh + delta_vunh",
        data=df_clean,
        label="NL3: Regime (good base)",
    )


# --------------------------------------------------
# 4) Rolling window ile zaman içinde T−1 AQI betası
# --------------------------------------------------
def rolling_beta_aqi(df, window_days=120):
    """
    Tarih bazlı 120 günlük (yaklaşık 6 ay) rolling pencerede
    excess_rf ~ excess_mkt + delta_aqi_lag1
    regresyonunu koşturup, her pencere için beta_aqi_lag1 saklar.
    """
    print("\n" + "#" * 60)
    print("## 4) Rolling window T−1 AQI betası")
    print("#" * 60)

    needed = ["date", "excess_rf", "excess_mkt", "delta_aqi_lag1"]
    df_clean = clean_for_regression(df, needed)

    df_clean = df_clean.sort_values("date")
    unique_dates = np.sort(df_clean["date"].unique())

    records = []
    print(f"[INFO] Rolling window (days): {window_days}")
    print(f"[INFO] Unique dates: {len(unique_dates)}")

    for i in range(window_days - 1, len(unique_dates)):
        end_date = unique_dates[i]
        start_date = unique_dates[i - window_days + 1]

        mask = (df_clean["date"] >= start_date) & (df_clean["date"] <= end_date)
        win = df_clean.loc[mask]

        if len(win) < 200:  # çok az gözlem varsa es geç
            continue

        X = win[["excess_mkt", "delta_aqi_lag1"]]
        X = sm.add_constant(X)
        y = win["excess_rf"]

        try:
            res = sm.OLS(y, X).fit()
            beta_mkt = res.params.get("excess_mkt", np.nan)
            beta_aqi = res.params.get("delta_aqi_lag1", np.nan)
            records.append(
                {
                    "date": end_date,
                    "beta_mkt": beta_mkt,
                    "beta_aqi_lag1": beta_aqi,
                    "n_obs": len(win),
                }
            )
        except Exception as e:
            print(f"[WARN] Rolling regression failed for {end_date}: {e}")

    roll_df = pd.DataFrame(records)
    print("[INFO] Rolling beta dataframe head:")
    print(roll_df.head())

    out_path = os.path.join(FIG_DIR, "rolling_beta_aqi_lag1.csv")
    roll_df.to_csv(out_path, index=False)
    print("[OK] Rolling beta saved to:", out_path)

    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(roll_df["date"], roll_df["beta_aqi_lag1"])
    plt.axhline(0, color="black", linewidth=1)
    plt.title("Rolling 120-day beta of AQI (lag 1) on excess returns")
    plt.xlabel("Date")
    plt.ylabel("Beta_AQI_lag1")
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "rolling_beta_aqi_lag1.png")
    plt.savefig(fig_path, dpi=200)
    print("[OK] Rolling beta plot saved to:", fig_path)


# --------------------------------------------------
# 5) 1–5 gün gecikmeli AQI etkisi için 'IRF benzeri' grafik
# --------------------------------------------------
def impulse_response_lags(df, max_lag=5):
    """
    1–5 gün gecikmeli delta_aqi_lagK için tek tek regresyon:
      excess_rf ~ excess_mkt + delta_aqi_lagK

    ve beta_aqi_lagK'yi horizon üzerinde plot ediyoruz.
    """
    print("\n" + "#" * 60)
    print("## 5) AQI lag 1–5 'impulse-response' grafiği")
    print("#" * 60)

    betas = []
    lower = []
    upper = []
    horizons = []

    for lag in range(1, max_lag + 1):
        dcol = f"delta_aqi_lag{lag}"
        needed = ["excess_rf", "excess_mkt", dcol]
        df_clean = clean_for_regression(df, needed)

        formula = f"excess_rf ~ excess_mkt + {dcol}"
        res = smf.ols(formula=formula, data=df_clean).fit()
        coef = res.params[dcol]
        conf = res.conf_int().loc[dcol].values

        betas.append(coef)
        lower.append(conf[0])
        upper.append(conf[1])
        horizons.append(lag)

        print(
            f"T+{lag}: coef={coef:.4e}, "
            f"CI=({conf[0]:.4e}, {conf[1]:.4e}), "
            f"p={res.pvalues[dcol]:.4f}"
        )

    # Plot IRF-like
    betas = np.array(betas)
    lower = np.array(lower)
    upper = np.array(upper)

    plt.figure(figsize=(8, 5))
    plt.axhline(0, color="black", linewidth=1)
    plt.plot(horizons, betas, marker="o", label="Beta (delta_aqi_lagK)")
    plt.fill_between(
        horizons,
        lower,
        upper,
        alpha=0.3,
        label="95% CI"
    )
    plt.xticks(horizons)
    plt.xlabel("Horizon (days, K in delta_aqi_lagK)")
    plt.ylabel("Estimated beta on AQI shock")
    plt.title("Impulse-response style: effect of AQI shocks at lags 1–5")
    plt.legend()
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "aqi_irf_lags1_5.png")
    plt.savefig(fig_path, dpi=200)
    print("[OK] IRF-like plot saved to:", fig_path)


# --------------------------------------------------
# main
# --------------------------------------------------
def main():
    df = load_panel()
    df = add_lagged_aqi(df)

    # 2) GREEN vs BROWN
    analyze_lag1_green_brown(df)

    # 3) Non-linear T−1
    analyze_lag1_nonlinear(df)

    # 4) Rolling beta
    rolling_beta_aqi(df, window_days=120)

    # 5) IRF benzeri (1–5 lag)
    impulse_response_lags(df, max_lag=5)

    print("\n==== LAGGED AQI DEEP ANALYSIS COMPLETE ====")


if __name__ == "__main__":
    main()

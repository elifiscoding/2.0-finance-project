# ============================================================
# return_changes_vs_aqi.py
# Green vs Brown günlük getiri değişimleri ve AQI ilişkisi
# ============================================================

import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns

PANEL_PATH = "data/returns_panel_with_aqi.csv"

def load_and_prepare():
    print("[INFO] Loading panel:", PANEL_PATH)
    df = pd.read_csv(PANEL_PATH, parse_dates=["date"])

    df = df.sort_values(["date", "ticker"])
    
    # günlük ortalama getiri (excess_rf)
    grouped = df.groupby(["date", "category"])["excess_rf"].mean().unstack()

    grouped.columns = ["BROWN", "GREEN"]  # ensure correct order
    grouped["spread"] = grouped["GREEN"] - grouped["BROWN"]

    # günlük değişimler
    grouped["dGREEN"] = grouped["GREEN"].diff()
    grouped["dBROWN"] = grouped["BROWN"].diff()
    grouped["dSPREAD"] = grouped["spread"].diff()

    # AQI değişimi
    aqi = df.groupby("date")["aqi"].mean()
    grouped["aqi"] = aqi
    grouped["dAQI"] = grouped["aqi"].diff()

    # market return
    rm = df.groupby("date")["excess_mkt"].mean()
    grouped["rm"] = rm
    grouped["dRM"] = grouped["rm"].diff()

    # temizle
    grouped = grouped.dropna()

    print("[INFO] Final dataset shape:", grouped.shape)
    print(grouped.head())
    return grouped


def run_regression(y, X):
    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()
    return model


def main():
    data = load_and_prepare()

    # =========================
    # MODEL A — ΔGreen
    # =========================
    print("\n=== MODEL A — ΔGreen_t ~ ΔAQI_t + ΔRM_t ===")
    mA = run_regression(
        data["dGREEN"],
        data[["dAQI", "dRM"]]
    )
    print(mA.summary())

    # =========================
    # MODEL B — ΔBrown
    # =========================
    print("\n=== MODEL B — ΔBrown_t ~ ΔAQI_t + ΔRM_t ===")
    mB = run_regression(
        data["dBROWN"],
        data[["dAQI", "dRM"]]
    )
    print(mB.summary())

    # =========================
    # MODEL C — ΔSpread (Green - Brown)
    # =========================
    print("\n=== MODEL C — ΔSpread_t ~ ΔAQI_t === (market-neutral) ===")
    mC = run_regression(
        data["dSPREAD"],
        data[["dAQI"]]      # market etkisini by-pass eden gerçek test
    )
    print(mC.summary())

    # ========================= PLOTS =========================
    sns.set_theme(style="whitegrid", palette="Set2")

    fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

    axs[0].plot(data.index, data["dGREEN"], color="green", label="ΔGREEN")
    axs[0].set_title("Green Daily Return Change")

    axs[1].plot(data.index, data["dBROWN"], color="brown", label="ΔBROWN")
    axs[1].set_title("Brown Daily Return Change")

    axs[2].plot(data.index, data["dSPREAD"], color="purple", label="Δ(Green – Brown)")
    axs[2].set_title("Spread Change")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

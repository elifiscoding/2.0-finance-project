import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS

PANEL_PATH = "data/returns_panel_with_aqi.csv"

def run_reg(y, X, label):
    X = sm.add_constant(X)
    model = OLS(y, X, missing="drop").fit()
    print(f"\n=== {label} ===")
    print(model.summary())
    return model


def main():
    print("==== NON-LINEAR AQI REGRESSIONS ====")

    df = pd.read_csv(PANEL_PATH, parse_dates=["date"])
    print(f"[INFO] Panel loaded: {df.shape}")

    # Y = risk-free excess return
    y = df["excess_rf"]
    rm = df["excess_mkt"]
    aqi = df["aqi"]
    daqi = df["delta_aqi"]

    # ==================================================
    # MODEL NL1 — THRESHOLD MODEL
    # ==================================================
    df["AQI_HIGH"] = (df["aqi"] > 100).astype(int)
    df["DAQI_HIGH"] = df["delta_aqi"] * df["AQI_HIGH"]

    X = pd.DataFrame({
        "excess_mkt": rm,
        "delta_aqi": daqi,
        "delta_aqi_high": df["DAQI_HIGH"]
    })

    run_reg(y, X, "MODEL NL1 — Threshold (AQI>100)")

    # ==================================================
    # MODEL NL2 — QUADRATIC
    # ==================================================
    df["AQI_SQ"] = df["aqi"] ** 2

    X2 = pd.DataFrame({
        "excess_mkt": rm,
        "aqi": df["aqi"],
        "aqi_sq": df["AQI_SQ"]
    })

    run_reg(y, X2, "MODEL NL2 — Quadratic (AQI + AQI^2)")

    # ==================================================
    # MODEL NL3 — PIECEWISE MODEL
    # ==================================================
    df["AQI_good"] = ((df["aqi"] <= 50) * df["delta_aqi"]).astype(float)
    df["AQI_mod"]  = ((df["aqi"] > 50) & (df["aqi"] <= 100)) * df["delta_aqi"]
    df["AQI_unh"]  = ((df["aqi"] > 100) & (df["aqi"] <= 150)) * df["delta_aqi"]
    df["AQI_vunh"] = (df["aqi"] > 150) * df["delta_aqi"]

    X3 = pd.DataFrame({
        "excess_mkt": rm,
        "AQI_good": df["AQI_good"],
        "AQI_mod": df["AQI_mod"],
        "AQI_unh": df["AQI_unh"],
        "AQI_vunh": df["AQI_vunh"]
    })

    run_reg(y, X3, "MODEL NL3 — Piecewise AQI Regimes (good/mod/unhealthy/very)")

    print("\n==== NON-LINEAR AQI REGRESSIONS DONE ====")

if __name__ == "__main__":
    main()

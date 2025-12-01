import pandas as pd
import statsmodels.api as sm

PANEL_PATH = "data/returns_panel_with_aqi.csv"

def load_panel():
    print("[INFO] Loading:", PANEL_PATH)
    df = pd.read_csv(PANEL_PATH, parse_dates=["date"])
    print("[DEBUG] Panel shape:", df.shape)

    # Clean NA rows
    df = df.dropna(subset=["excess_rf", "excess_mkt", "aqi"])
    print("[INFO] Cleaned observations:", len(df))
    return df


def add_lags(df):
    print("[STEP] Creating lagged AQI variables...")

    df = df.sort_values(["ticker", "date"])

    # Lag 1 day
    df["aqi_lag1"] = df.groupby("ticker")["aqi"].shift(1)
    df["delta_aqi_lag1"] = df["aqi_lag1"] - df.groupby("ticker")["aqi"].shift(2)

    # Lag 5 days (1 week)
    df["aqi_lag5"] = df.groupby("ticker")["aqi"].shift(5)
    df["delta_aqi_lag5"] = df["aqi_lag5"] - df.groupby("ticker")["aqi"].shift(6)

    # Lag 15 days (3 weeks)
    df["aqi_lag15"] = df.groupby("ticker")["aqi"].shift(15)
    df["delta_aqi_lag15"] = df["aqi_lag15"] - df.groupby("ticker")["aqi"].shift(16)

    print(df[["date", "ticker", "aqi", "aqi_lag1", "aqi_lag5", "aqi_lag15"]].head(20))

    return df


def run_reg(df, y_col, x_cols, model_name):
    print(f"\n=== {model_name} ===")
    print("[INFO] Running OLS with:", x_cols)

    df_clean = df.dropna(subset=[y_col] + x_cols)

    X = df_clean[x_cols]
    X = sm.add_constant(X)
    y = df_clean[y_col]

    model = sm.OLS(y, X).fit()
    print(model.summary())
    return model


def main():
    df = load_panel()
    df = add_lags(df)

    # ----------------------------
    # MODEL A: Return_t ~ AQI_(t-1)
    # ----------------------------
    run_reg(
        df,
        y_col="excess_rf",
        x_cols=["excess_mkt", "delta_aqi_lag1"],
        model_name="MODEL A: T+1 etkisi (lag 1 gün)"
    )

    # ----------------------------
    # MODEL B: Return_t ~ AQI_(t-5)
    # ----------------------------
    run_reg(
        df,
        y_col="excess_rf",
        x_cols=["excess_mkt", "delta_aqi_lag5"],
        model_name="MODEL B: T+5 etkisi (lag 1 hafta)"
    )

    # ----------------------------
    # MODEL C: Return_t ~ AQI_(t-15)
    # ----------------------------
    run_reg(
        df,
        y_col="excess_rf",
        x_cols=["excess_mkt", "delta_aqi_lag15"],
        model_name="MODEL C: T+15 etkisi (lag 3 hafta)"
    )

    print("\n==== LAGGED AQI REGRESSIONS COMPLETE ====\n")


if __name__ == "__main__":
    main()

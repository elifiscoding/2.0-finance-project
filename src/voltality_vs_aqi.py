
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# ============================================================
# 1) Load & prepare data
# ============================================================
panel = pd.read_csv("data/returns_panel_with_aqi.csv", parse_dates=["date"])
panel = panel.sort_values("date")

# Keep necessary columns
panel = panel[["date", "category", "excess_rf", "aqi", "delta_aqi"]].dropna()

# ============================================================
# 2) Compute daily average returns for GREEN & BROWN
# ============================================================
grouped = panel.groupby(["date", "category"])["excess_rf"].mean().unstack()

grouped = grouped.rename(columns={"GREEN":"green_ret", "BROWN":"brown_ret"})
grouped["spread_ret"] = grouped["green_ret"] - grouped["brown_ret"]

# Merge AQI variables
aqi_series = panel.drop_duplicates("date")[["date","aqi","delta_aqi"]]
combined = grouped.merge(aqi_series, on="date", how="left").dropna()

# ============================================================
# 3) Compute rolling volatility (21-day window)
# ============================================================
combined["vol_green"] = combined["green_ret"].rolling(21).std()
combined["vol_brown"] = combined["brown_ret"].rolling(21).std()
combined["vol_spread"] = combined["spread_ret"].rolling(21).std()

combined = combined.dropna()

# ============================================================
# 4) Regression function
# ============================================================
def run_reg(y, xvars, name):
    df = combined.dropna()
    X = df[xvars]
    X = sm.add_constant(X)
    y_ = df[y]
    model = sm.OLS(y_, X).fit()
    print("\n==========", name, "==========")
    print(model.summary())
    return model

# ============================================================
# 5) Run regressions
# ============================================================
m1 = run_reg("vol_green", ["aqi", "delta_aqi"], "VOL GREEN ~ AQI")
m2 = run_reg("vol_brown", ["aqi", "delta_aqi"], "VOL BROWN ~ AQI")
m3 = run_reg("vol_spread", ["aqi", "delta_aqi"], "VOL SPREAD ~ AQI")

# ============================================================
# 6) Plot volatilities vs AQI
# ============================================================
plt.figure(figsize=(15,6))
plt.plot(combined["date"], combined["vol_green"], label="Green Vol")
plt.plot(combined["date"], combined["vol_brown"], label="Brown Vol")
plt.plot(combined["date"], combined["aqi"]/combined["aqi"].max()*combined["vol_green"].max(),
         label="AQI (scaled)", alpha=0.5)

plt.legend()
plt.title("Green vs Brown Volatility vs AQI")
plt.grid()
plt.tight_layout()
plt.savefig("figures/volatility_vs_aqi.png")
plt.show()

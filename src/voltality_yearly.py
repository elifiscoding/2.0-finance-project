import pandas as pd
import numpy as np
import statsmodels.api as sm

# =============================================
# LOAD PANEL
# =============================================
panel = pd.read_csv("data/returns_panel_with_aqi.csv", parse_dates=["date"])
panel = panel.sort_values("date")

panel = panel[["date","category","excess_rf","aqi","delta_aqi"]].dropna()

# =============================================
# DAILY GREEN / BROWN returns
# =============================================
grouped = panel.groupby(["date","category"])["excess_rf"].mean().unstack()
grouped = grouped.rename(columns={"GREEN":"green_ret","BROWN":"brown_ret"})
grouped["spread_ret"] = grouped["green_ret"] - grouped["brown_ret"]

# merge AQI
aqi_df = panel.drop_duplicates("date")[["date","aqi","delta_aqi"]]
df = grouped.merge(aqi_df, on="date", how="left").dropna()

# =============================================
# ROLLING VOL (21)
# =============================================
df["vol_green"] = df["green_ret"].rolling(21).std()
df["vol_brown"] = df["brown_ret"].rolling(21).std()
df["vol_spread"] = df["spread_ret"].rolling(21).std()

df = df.dropna()

# Year column
df["year"] = df["date"].dt.year
df["period"] = np.where(df["year"] <= 2021, "2020-2021", "2022-2025")

# =============================================
# Regression function
# =============================================
def run_reg(sub, y, xvars, label):
    sub = sub.dropna()
    X = sub[xvars]
    X = sm.add_constant(X)
    y_ = sub[y]
    m = sm.OLS(y_, X).fit()
    print("\n========", label, "========")
    print("Obs:", len(sub))
    print(m.summary())
    return m.params

# =============================================
# RUN FOR BOTH PERIODS
# =============================================
periods = ["2020-2021", "2022-2025"]
results = []

for p in periods:
    sub = df[df["period"] == p]

    print("\n\n####################################################")
    print("############ PERIOD:", p, "########################")
    print("####################################################")

    r1 = run_reg(sub, "vol_green", ["aqi", "delta_aqi"], f"{p} — VOL GREEN ~ AQI")
    r2 = run_reg(sub, "vol_brown", ["aqi", "delta_aqi"], f"{p} — VOL BROWN ~ AQI")
    r3 = run_reg(sub, "vol_spread", ["aqi", "delta_aqi"], f"{p} — VOL SPREAD ~ AQI")

    results.append({
        "period": p,
        "beta_green_aqi": r1["aqi"],
        "beta_brown_aqi": r2["aqi"],
        "beta_spread_aqi": r3["aqi"],
    })

# =============================================
# PRINT COMPARISON TABLE
# =============================================
print("\n\n================== PERIOD COMPARISON ==================")
comp = pd.DataFrame(results)
print(comp)
comp.to_csv("figures/volatility_aqi_period_comparison.csv", index=False)
print("Saved comparison to figures/volatility_aqi_period_comparison.csv")

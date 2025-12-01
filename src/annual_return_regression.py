import pandas as pd
import numpy as np
import statsmodels.api as sm

# ========================
# 1) Paneli yükle
# ========================
print("[INFO] Loading panel...")
panel = pd.read_csv("data/returns_panel_with_aqi.csv", parse_dates=["date"])

# Sadece gerekli kolonlar
needed_cols = ["date", "ticker", "category", "excess_rf", "excess_mkt", "delta_aqi"]
missing = [c for c in needed_cols if c not in panel.columns]
if missing:
    raise ValueError(f"[ERROR] Panelde eksik kolon(lar) var: {missing}")

panel = panel[needed_cols].dropna()
panel = panel.sort_values("date")
print("[INFO] Panel shape:", panel.shape)
print("[DEBUG] Panel head:\n", panel.head())

# ========================
# 2) Günlük GREEN / BROWN ortalama getirileri hesapla
# ========================
# Günlük kategori bazlı ortalama excess_rf
daily_ret = (
    panel
    .groupby(["date", "category"])["excess_rf"]
    .mean()
    .unstack()
    .rename(columns={"GREEN": "green_ret", "BROWN": "brown_ret"})
)

# Spread: Green - Brown (market-neutral fark)
daily_ret["spread_ret"] = daily_ret["green_ret"] - daily_ret["brown_ret"]

# ========================
# 3) Günlük market excess ve AQI değişimi serisini ekle
# (her gün için tek satır olacak şekilde uniq)
# ========================
mkt_aqi = (
    panel
    .drop_duplicates("date")[["date", "excess_mkt", "delta_aqi"]]
    .set_index("date")
)

# Merge: getiriler + market + AQI
df = daily_ret.join(mkt_aqi, how="inner").dropna()
df = df.reset_index()   # date sütunu olarak
df["year"] = df["date"].dt.year

print("[INFO] Final df for yearly regression:", df.shape)
print("[DEBUG] df head:\n", df.head())

# ========================
# 4) Yardımcı OLS fonksiyonu
# ========================
def run_ols(sub, y, xvars, label):
    sub = sub.dropna(subset=[y] + xvars)
    if len(sub) < 40:
        print(f"[WARN] Too few observations for {label} (N={len(sub)}). Skipping...")
        return None

    X = sub[xvars]
    X = sm.add_constant(X)
    y_ = sub[y]

    model = sm.OLS(y_, X).fit()
    print("\n=== ", label, " ===")
    print(model.summary())
    return model.params, model.pvalues

# ========================
# 5) Yıllık regresyonları çalıştır
# ========================
years = sorted(df["year"].unique())
results = []

for yr in years:
    print("\n\n####################################################")
    print(f"############ YEAR: {yr} ########################")
    print("####################################################")

    sub = df[df["year"] == yr].copy()
    print(f"[INFO] Year {yr} observations: {len(sub)}")

    # --- Model A: GREEN ---
    rA = run_ols(
        sub,
        y="green_ret",
        xvars=["excess_mkt", "delta_aqi"],
        label=f"{yr} — GREEN returns ~ excess_mkt + delta_aqi",
    )

    # --- Model B: BROWN ---
    rB = run_ols(
        sub,
        y="brown_ret",
        xvars=["excess_mkt", "delta_aqi"],
        label=f"{yr} — BROWN returns ~ excess_mkt + delta_aqi",
    )

    # --- Model C: SPREAD (GREEN - BROWN), market-neutral ---
    rC = run_ols(
        sub,
        y="spread_ret",
        xvars=["delta_aqi"],
        label=f"{yr} — SPREAD (green-brown) ~ delta_aqi",
    )

    results.append({
        "year": yr,

        "beta_green_aqi": rA[0]["delta_aqi"] if rA else np.nan,
        "p_green_aqi":    rA[1]["delta_aqi"] if rA else np.nan,

        "beta_brown_aqi": rB[0]["delta_aqi"] if rB else np.nan,
        "p_brown_aqi":    rB[1]["delta_aqi"] if rB else np.nan,

        "beta_spread_aqi": rC[0]["delta_aqi"] if rC else np.nan,
        "p_spread_aqi":    rC[1]["delta_aqi"] if rC else np.nan,
    })

# ========================
# 6) Sonuç tablosu
# ========================
results_df = pd.DataFrame(results)
print("\n================ YEARLY RESULT TABLE ================")
print(results_df)

results_df.to_csv("figures/annual_return_regression_results.csv", index=False)
print("[OK] Results saved to figures/annual_return_regression_results.csv")

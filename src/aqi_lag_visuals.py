import pandas as pd
import matplotlib.pyplot as plt

# Katsayılar ve p-değerleri
lags = [1, 5, 15]
coef = [1.999e-05, -1.079e-05, 3.194e-06]
pvals = [0.004, 0.122, 0.644]

# Renk: anlamlı ise yeşil, değilse gri
colors = ["green" if p < 0.05 else "gray" for p in pvals]

plt.figure(figsize=(10,6))
plt.scatter(lags, coef, s=120, color=colors)

# çizgi
plt.plot(lags, coef, color="black", alpha=0.4)

# p-değerlerini yaz
for x, y, p in zip(lags, coef, pvals):
    plt.text(x, y, f" p={p:.3f}", fontsize=12, ha='left', va='bottom')

plt.axhline(0, color='black', linewidth=1)

plt.title("Lagged AQI Effect on Excess Returns (Impulse-like)", fontsize=16)
plt.xlabel("Lag (days)", fontsize=14)
plt.ylabel("Coefficient on ΔAQI_lag", fontsize=14)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

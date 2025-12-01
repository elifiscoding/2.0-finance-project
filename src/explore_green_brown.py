# src/explore_bist_green_brown.py

import numpy as np
import pandas as pd
import plotly.express as px
from config import DATA_DIR


def load_panel() -> pd.DataFrame:
    path = DATA_DIR / "returns_panel.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"[INFO] Loaded returns panel from: {path}")
    return df


def build_cumulative_index_from_log_returns(
    dates: pd.Series,
    log_returns: pd.Series,
    name: str,
    base: float = 100.0,
) -> pd.DataFrame:
    """
    log return serisinden (ri veya rm) kümülatif endeks üretir.
    endeks_t = base * exp( cumsum(log_return_t) )
    """
    sr = pd.DataFrame({"date": dates, "log_ret": log_returns}).sort_values("date")
    sr["cum_log_ret"] = sr["log_ret"].cumsum()
    sr["value"] = base * np.exp(sr["cum_log_ret"])
    sr["series"] = name
    return sr[["date", "series", "value"]]


def build_bist_green_brown_indices(panel: pd.DataFrame) -> pd.DataFrame:
    """
    BIST100, GREEN portföy ve BROWN portföy için
    kümülatif endeks serilerini (base=100) döndürür.
    """

    # --- 1) Market (BIST100) ---
    mkt = panel[["date", "rm"]].drop_duplicates().dropna(subset=["rm"])
    mkt_idx = build_cumulative_index_from_log_returns(
        mkt["date"], mkt["rm"], name="BIST100"
    )

    # --- 2) GREEN & BROWN ortalama hisse getirisi ---
    # Her gün için kategori bazlı ortalama ri
    gb = (
        panel.dropna(subset=["ri"])
        .groupby(["date", "category"])["ri"]
        .mean()
        .reset_index()
    )

    green = gb[gb["category"] == "GREEN"]
    brown = gb[gb["category"] == "BROWN"]

    green_idx = build_cumulative_index_from_log_returns(
        green["date"], green["ri"], name="GREEN (avg)"
    )
    brown_idx = build_cumulative_index_from_log_returns(
        brown["date"], brown["ri"], name="BROWN (avg)"
    )

    # --- 3) Hepsini birleştir ---
    all_idx = pd.concat([mkt_idx, green_idx, brown_idx], ignore_index=True)
    return all_idx

def plot_bist_green_brown(all_idx: pd.DataFrame):
    """
    BIST100, GREEN ve BROWN endekslerini aynı grafikte çizer.
    GREEN = green
    BROWN = brown
    BIST100 = blue
    """

    # Özel renk haritası
    color_map = {
        "BIST100": "#1f77b4",       # mavi
        "GREEN (avg)": "green",     # yeşil
        "BROWN (avg)": "brown",     # kahverengi
    }

    fig = px.line(
        all_idx,
        x="date",
        y="value",
        color="series",
        title="BIST100 vs GREEN vs BROWN — Birikimli Getiri Endeksi (Base = 100)",
        labels={"date": "Tarih", "value": "Endeks Değeri", "series": "Seri"},
        template="plotly_white",
        color_discrete_map=color_map,
    )

    fig.update_layout(
        hovermode="x unified",
        legend=dict(
            title="Seri",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    fig.show()

def plot_avg_daily_returns(panel):
    import plotly.express as px

    avg_df = (
        panel.groupby(["date", "category"])["ri"]
        .mean()
        .reset_index()
        .pivot(index="date", columns="category", values="ri")
        .reset_index()
    )

    fig = px.line(
        avg_df,
        x="date",
        y=["GREEN", "BROWN"],
        title="GREEN vs BROWN – Ortalama Günlük Getiri (ri)",
        labels={"value": "Ortalama Getiri", "date": "Tarih"},
        template="plotly_white",
        color_discrete_map={"GREEN": "green", "BROWN": "brown"},
    )

    fig.update_layout(hovermode="x unified")
    fig.show()

def plot_volatility(panel, window=30):

    vol = (
        panel.groupby(["date", "category"])["ri"]
        .mean()
        .reset_index()
        .pivot(index="date", columns="category", values="ri")
        .rolling(window)
        .std()
        .dropna()
        .reset_index()
    )

    fig = px.line(
        vol,
        x="date",
        y=["GREEN", "BROWN"],
        title=f"GREEN vs BROWN – {window} Günlük Volatilite",
        labels={"value": "Volatilite (Std)", "date": "Tarih"},
        template="plotly_white",
        color_discrete_map={"GREEN": "green", "BROWN": "brown"},
    )

    fig.update_layout(hovermode="x unified")
    fig.show()

def plot_rolling_beta(panel, window=90):
    import pandas as pd
    import plotly.express as px

    df = panel.copy()
    df = df.sort_values("date")

    betas = []
    for cat in ["GREEN", "BROWN"]:
        sub = df[df["category"] == cat]
        merged = sub[["date", "ri"]].merge(
            df[["date", "rm"]].drop_duplicates(), on="date"
        )

        roll = merged.rolling(window).apply(
            lambda x: pd.Series(x[:, 0]).cov(pd.Series(x[:, 1])) /
                      pd.Series(x[:, 1]).var(),
            raw=True
        )

        roll["category"] = cat
        betas.append(roll)

    betas = pd.concat(betas).reset_index()
    betas.columns = ["date", "beta", "category"]

    fig = px.line(
        betas,
        x="date",
        y="beta",
        color="category",
        title=f"GREEN vs BROWN – {window} Günlük Rolling BETA",
        labels={"beta": "Beta", "date": "Tarih"},
        color_discrete_map={"GREEN": "green", "BROWN": "brown"},
    )

    fig.update_layout(hovermode="x unified")
    fig.show()


def plot_capm_scatter(panel):
    import plotly.express as px

    fig = px.scatter(
        panel,
        x="excess_mkt",
        y="excess_rf",
        color="category",
        trendline="ols",
        title="CAPM Scatter: Excess Return (ri - rf) vs Excess Market (rm - rf)",
        labels={
            "excess_mkt": "rm - rf",
            "excess_rf": "ri - rf",
            "category": "Kategori"
        },
        color_discrete_map={"GREEN": "green", "BROWN": "brown"},
        template="plotly_white",
        opacity=0.6,
    )

    fig.show()

def plot_index_green_brown(panel):
    import pandas as pd
    import plotly.express as px

    idx = (
        panel.groupby(["date", "category"])["ri"]
        .mean()
        .reset_index()
        .pivot(index="date", columns="category", values="ri")
        .fillna(0)
        .cumsum()
    )

    idx = (100 * (1 + idx)).reset_index()

    fig = px.line(
        idx,
        x="date",
        y=["GREEN", "BROWN"],
        title="GREEN vs BROWN – Kümülatif Endeks (Base = 100)",
        color_discrete_map={"GREEN": "green", "BROWN": "brown"},
        labels={"value": "Endeks", "date": "Tarih"},
        template="plotly_white"
    )

    fig.update_layout(hovermode="x unified")
    fig.show()


def main():
    panel = load_panel()
    all_idx = build_bist_green_brown_indices(panel)
    plot_bist_green_brown(all_idx)
    plot_avg_daily_returns(panel)
    plot_volatility(panel, window=30)
    plot_volatility(panel, window=90)
    plot_rolling_beta(panel, window=90)
    plot_index_green_brown(panel)
    plot_rolling_beta(panel)
    plot_capm_scatter(panel)


if __name__ == "__main__":
    main()

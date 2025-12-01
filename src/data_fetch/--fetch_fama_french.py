import pandas as pd
from src.config import DATA_DIR, START_DATE, END_DATE, FF_DATA_URL
from .utils import ensure_data_dir

def fetch_fama_french_factors() -> pd.DataFrame:
    """
    Fama-French faktör verilerini indir.
    Ken French'in sitesinde genelde zip/csv halinde oluyor.
    Türkiye için doğrudan olmayabilir; global veya kendi hesapladığını kullanırsın.
    TODO: gerçek download & parse logic eklenecek.
    Kolonlar: ['date','mkt_rf','smb','hml','rmw','cma','rf']
    """
    dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "mkt_rf": 0.001,
        "smb": 0.0005,
        "hml": 0.0003,
        "rmw": 0.0002,
        "cma": 0.0001,
        "rf": 0.0001,
    })
    return df

def fetch_and_save_fama_french():
    ensure_data_dir()
    df = fetch_fama_french_factors()
    df.to_csv(DATA_DIR / "fama_french_raw.csv", index=False)
    print(f"Saved to {DATA_DIR / 'fama_french_raw.csv'}")
    return df

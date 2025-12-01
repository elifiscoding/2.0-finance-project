# src/data_fetch/utils.py
from config import START_DATE, END_DATE
from config import DATA_DIR  # şimdilik kullanmıyoruz ama dursun
import pandas as pd

def clip_to_project_dates(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """
    Verilen dataframe'i START_DATE ve END_DATE aralığına kırpar.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    mask = (df[date_col] >= START_DATE) & (df[date_col] <= END_DATE)
    return df.loc[mask].sort_values(date_col)

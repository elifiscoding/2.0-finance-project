# src/energy_companies.py
import pandas as pd
from config import DATA_DIR   # DİKKAT: src.config DEĞİL, sade 'config'

ROWS = [
    ("Akfen Yenilenebilir Enerji","AKFYE","BROWN"),
    ("Alfa Solar Enerji","ALFAS","BROWN"),
    ("Aydem Yenilenebilir Enerji","AYDEM","GREEN"),
    ("Ayen Enerji","AYEN","BROWN"),
    ("Biotrend Yatırım","BIOEN","GREEN"),
    ("Consus Enerji","CONSE","GREEN"),
    ("CW Enerji","CWENE","BROWN"),
    ("Esenboğa Elektrik","ESEN","GREEN"),
    ("Galata Wind Enerji","GWIND","GREEN"),
    ("Hun Yenilenebilir Enerji","HUNER","BROWN"),
    ("Lydia Yeşil Enerji","LYDYE","BROWN"),
    ("Margün Enerji","MAGEN","GREEN"),
    ("Mogan Enerji","MOGAN","BROWN"),
    ("Naturel Yenilenebilir Enerji","NATEN","GREEN"),
    ("Pamukova Yenilenebilir Elektrik","PAMEL","BROWN"),
    ("Smart Güneş Enerjisi","SMRTG","GREEN"),
    ("Tatlıpınar Enerji","TATEN","BROWN"),
    ("Zedur Enerji","ZEDUR","BROWN"),
    ("A1 Yenilenebilir Enerji","A1YEN","BROWN"),
    ("Birleşim Grup Enerji","BIGEN","BROWN"),
    ("Enda Enerji Holding","ENDAE","BROWN"),
    ("Kalyon Güneş Teknolojileri","KLYPV","BROWN"),
    ("Akenerji","AKENR","GREEN"),
    ("Aksa Enerji","AKSEN","GREEN"),
    ("Aksu Enerji","AKSUE","BROWN"),
    ("Zorlu Enerji","ZOREN","GREEN"),
    ("ODAŞ Elektrik","ODAS","BROWN"),
    ("Doğu Aras Enerji","ARASE","BROWN"),
    ("Enerya Enerji","ENERY","BROWN"),
    ("Ahlatcı Doğal Gaz","AHGAZ","BROWN"),
    ("Naturelgaz","NTGAZ","BROWN"),
    ("Çan2 Termik","CANTE","BROWN"),
    ("Çates Elektrik","CATES","BROWN"),
    ("İzdemir Enerji","IZENR","BROWN"),
    ("IC Enterra Yenilenebilir Enerji","ENTRA","BROWN")
]

def create_energy_companies_csv() -> pd.DataFrame:
    df = pd.DataFrame(ROWS, columns=["company_name", "ticker", "category"])
    df["yfin_ticker"] = df["ticker"].astype(str) + ".IS"
    out_path = DATA_DIR / "energy_companies.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] Şirket listesi kaydedildi: {out_path}")
    return df

def load_energy_companies() -> pd.DataFrame:
    path = DATA_DIR / "energy_companies.csv"
    df = pd.read_csv(path)
    return df

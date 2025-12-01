# src/config.py
from pathlib import Path

# Proje tarih aralığı
START_DATE = "2020-01-01"
END_DATE   = "2025-10-29"

# Bu dosyanın bulunduğu klasörü proje kökü kabul ediyoruz (src değil, bir üstü)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# data/ klasörü
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

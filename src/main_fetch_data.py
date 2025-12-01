# src/main_fetch_data.py

from energy_companies import create_energy_companies_csv
from data_fetch.fetch_stocks import fetch_all_energy_stock_prices
from data_fetch.fetch_bist100 import fetch_and_save_bist100
from data_fetch.fetch_risk_free import build_daily_risk_free_from_cpi


def main():
    print("==== RAW VERİ TOPLAMA BAŞLADI ====")

    # 1) Şirket listesi
    create_energy_companies_csv()

    # 2) Enerji şirketleri hisse fiyatları
    fetch_all_energy_stock_prices()

    # 3) BIST100 (piyasa) verisi
    fetch_and_save_bist100()

    # 4) TÜİK CPI -> risk-free + inflation_raw
    build_daily_risk_free_from_cpi()

    print("==== RAW VERİ TOPLAMA TAMAMLANDI. data/ klasörünü kontrol et. ====")


if __name__ == "__main__":
    main()

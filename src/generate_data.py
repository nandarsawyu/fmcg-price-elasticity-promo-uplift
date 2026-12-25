"""
Generate a realistic, SIMULATED weekly FMCG confectionery sales dataset.

The data is synthetic (no real company data is used). It is built so that each
product has a known "true" price elasticity, which lets the analysis show how
well a log-log regression recovers it.
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

PRODUCTS = [
    # sku, name, category, base_price, unit_cost, base_units, true_elasticity
    ("P01", "Hazelnut Chocolate Spread 400g", "Spreads",      3.75, 1.60, 900, -1.10),
    ("P02", "Hazelnut Chocolate Spread 750g", "Spreads",      5.95, 2.70, 420, -1.45),
    ("P03", "Milk Chocolate Bar 4-Pack",      "Bars",         2.25, 0.85, 1500, -1.90),
    ("P04", "Chocolate Wafer Bar 6-Pack",     "Bars",         2.50, 1.00, 1100, -2.20),
    ("P05", "Chocolate Surprise Egg 3-Pack",  "Seasonal",     4.00, 1.70, 650, -1.30),
    ("P06", "Praline Gift Box 16pc",          "Gifting",      7.50, 3.10, 380, -0.85),
    ("P07", "Chocolate Biscuit Bites 160g",   "Biscuits",     2.00, 0.80, 1300, -2.50),
    ("P08", "Hazelnut Crunch Bar 5-Pack",     "Bars",         2.80, 1.15, 950, -1.65),
]
RETAILERS = [
    ("R1", "Retailer A", "Grocery",     1.00),
    ("R2", "Retailer B", "Grocery",     0.80),
    ("R3", "Retailer C", "Discounter",  0.65),
    ("R4", "Retailer D", "Convenience", 0.35),
    ("R5", "Retailer E", "Online",      0.30),
]

def season_index(week_start: pd.Timestamp, category: str) -> float:
    """Weekly seasonality: Christmas and Easter peaks, stronger for gifting/seasonal."""
    woy = week_start.isocalendar().week
    idx = 1.0 + 0.06 * np.sin(2 * np.pi * woy / 52)
    xmas = 1.0 if woy >= 47 else 0.0            # late Nov - Dec build-up
    easter_weeks = {2024: range(11, 14), 2025: range(14, 17)}
    easter = 1.0 if woy in easter_weeks.get(week_start.year, []) else 0.0
    xmas_lift = {"Gifting": 1.6, "Seasonal": 0.5, "Spreads": 0.15}.get(category, 0.25)
    easter_lift = {"Seasonal": 1.8, "Gifting": 0.3}.get(category, 0.1)
    return idx * (1 + xmas_lift * xmas) * (1 + easter_lift * easter)

def main(out_path: Path) -> pd.DataFrame:
    weeks = pd.date_range("2024-01-01", periods=104, freq="W-MON")
    rows = []
    for sku, name, cat, base_price, cost, base_units, elast in PRODUCTS:
        for rid, rname, channel, size in RETAILERS:
            # Promotions: roughly 1 week in 6, more often in grocery/discounter
            promo_rate = {"Grocery": 0.20, "Discounter": 0.15, "Convenience": 0.10, "Online": 0.18}[channel]
            for w in weeks:
                promo = rng.random() < promo_rate
                depth = rng.choice([0.10, 0.20, 0.25, 0.33]) if promo else 0.0
                feature = bool(promo and rng.random() < 0.5)       # feature/display support
                price = round(base_price * (1 - depth) * rng.normal(1, 0.01), 2)
                expected = (base_units * size
                            * (price / base_price) ** elast
                            * season_index(w, cat)
                            * (1.25 if feature else 1.0))
                units = int(max(0, rng.poisson(expected * rng.lognormal(0, 0.08))))
                rows.append({
                    "week_start": w.date(), "sku": sku, "product": name, "category": cat,
                    "retailer_id": rid, "retailer": rname, "channel": channel,
                    "base_price": base_price, "price": price, "discount_pct": round(depth * 100),
                    "on_promo": int(promo), "feature_display": int(feature),
                    "units": units, "revenue": round(units * price, 2),
                    "unit_cost": cost, "gross_profit": round(units * (price - cost), 2),
                })
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    truth = pd.DataFrame(PRODUCTS, columns=["sku", "product", "category", "base_price",
                                            "unit_cost", "base_units", "true_elasticity"])
    truth.to_csv(out_path.parent / "true_elasticities.csv", index=False)
    return df

if __name__ == "__main__":
    here = Path(__file__).resolve().parents[1]
    df = main(here / "data" / "fmcg_weekly_sales.csv")
    print(f"Saved {len(df):,} rows")

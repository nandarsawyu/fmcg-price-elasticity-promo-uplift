"""
Price elasticity & promotional uplift analysis (simulated FMCG data).

Steps
1. Estimate own-price elasticity per product with a log-log regression:
   ln(units) = a + e*ln(price) + b*feature_display + retailer effects + week-of-year seasonality
2. Use the fitted model to build a "no-promotion" baseline for every promo week.
3. Measure incremental units, revenue, gross profit and promotion ROI.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "fmcg_weekly_sales.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def ols(X: np.ndarray, y: np.ndarray):
    """Ordinary least squares with standard errors and R-squared (numpy only)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    sigma2 = resid @ resid / (n - k)
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, r2

def design(d: pd.DataFrame, price_col: str, feature_col: str):
    """Build the regression matrix: intercept, ln(price), feature, retailer and seasonality dummies."""
    X = pd.DataFrame({"const": 1.0,
                      "ln_price": np.log(d[price_col]),
                      "feature": d[feature_col].astype(float)})
    X = X.join(pd.get_dummies(d["retailer_id"], prefix="ret", drop_first=True, dtype=float))
    woy = pd.to_datetime(d["week_start"]).dt.isocalendar().week.astype(int)
    season = pd.cut(woy, bins=[0, 10, 13, 16, 46, 53],
                    labels=["early", "spring", "easter", "mid", "xmas"])
    X = X.join(pd.get_dummies(season, prefix="season", drop_first=True, dtype=float))
    return X

def main():
    df = pd.read_csv(DATA)
    df = df[df["units"] > 0].copy()
    truth = pd.read_csv(ROOT / "data" / "true_elasticities.csv").set_index("sku")

    results, promo_rows = [], []
    for sku, d in df.groupby("sku"):
        X = design(d, "price", "feature_display")
        y = np.log(d["units"].values)
        beta, se, r2 = ols(X.values, y)
        cols = list(X.columns)
        e, e_se = beta[cols.index("ln_price")], se[cols.index("ln_price")]
        feat = beta[cols.index("feature")]
        results.append({"sku": sku, "product": d["product"].iloc[0],
                        "category": d["category"].iloc[0],
                        "estimated_elasticity": round(e, 2),
                        "ci_low_95": round(e - 1.96 * e_se, 2),
                        "ci_high_95": round(e + 1.96 * e_se, 2),
                        "true_elasticity": truth.loc[sku, "true_elasticity"],
                        "feature_display_lift_pct": round((np.exp(feat) - 1) * 100, 1),
                        "r_squared": round(r2, 2), "n_weeks": len(d)})

        # Baseline for promo weeks: same week, but at base price and no feature/display
        p = d[d["on_promo"] == 1].copy()
        if len(p):
            p["base_price_col"] = p["base_price"]
            p["no_feature"] = 0
            Xb = design(p, "base_price_col", "no_feature").reindex(columns=cols, fill_value=0.0)
            smear = np.mean(np.exp(y - X.values @ beta))           # Duan smearing correction
            p["baseline_units"] = np.exp(Xb.values @ beta) * smear
            promo_rows.append(p)

    elast = pd.DataFrame(results).sort_values("estimated_elasticity")
    elast.to_csv(OUT / "elasticity_by_product.csv", index=False)

    promos = pd.concat(promo_rows)
    promos["incremental_units"] = promos["units"] - promos["baseline_units"]
    promos["baseline_profit"] = promos["baseline_units"] * (promos["base_price"] - promos["unit_cost"])
    promos["incremental_profit"] = promos["gross_profit"] - promos["baseline_profit"]
    promos["promo_investment"] = (promos["base_price"] - promos["price"]) * promos["units"]
    promos["incremental_revenue"] = promos["revenue"] - promos["baseline_units"] * promos["base_price"]

    by_depth = (promos.groupby("discount_pct")
                .agg(promo_weeks=("units", "size"),
                     avg_uplift_pct=("incremental_units", lambda s: 0),
                     units=("units", "sum"), baseline=("baseline_units", "sum"),
                     incr_profit=("incremental_profit", "sum"),
                     investment=("promo_investment", "sum")).reset_index())
    by_depth["avg_uplift_pct"] = ((by_depth["units"] / by_depth["baseline"] - 1) * 100).round(1)
    by_depth["roi_pct"] = (by_depth["incr_profit"] / by_depth["investment"] * 100).round(1)
    by_depth = by_depth.drop(columns=["units", "baseline"]).round(0)
    by_depth.to_csv(OUT / "promo_uplift_by_discount.csv", index=False)

    by_prod = (promos.groupby(["sku", "product"])
               .agg(promo_weeks=("units", "size"), units=("units", "sum"),
                    baseline=("baseline_units", "sum"),
                    incremental_revenue=("incremental_revenue", "sum"),
                    incremental_profit=("incremental_profit", "sum"),
                    investment=("promo_investment", "sum")).reset_index())
    by_prod["uplift_pct"] = ((by_prod["units"] / by_prod["baseline"] - 1) * 100).round(1)
    by_prod["roi_pct"] = (by_prod["incremental_profit"] / by_prod["investment"] * 100).round(1)
    by_prod = by_prod.drop(columns=["units", "baseline"]).round(0).sort_values("roi_pct", ascending=False)
    by_prod.to_csv(OUT / "promo_roi_by_product.csv", index=False)

    # ---------- Charts ----------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    yv = np.arange(len(elast))
    ax.errorbar(elast["estimated_elasticity"], yv,
                xerr=[elast["estimated_elasticity"] - elast["ci_low_95"],
                      elast["ci_high_95"] - elast["estimated_elasticity"]],
                fmt="o", color="#2a6f97", capsize=3, label="Estimated (95% CI)")
    ax.scatter(elast["true_elasticity"], yv, marker="x", color="#c1121f", label="True (simulated)")
    ax.set_yticks(yv, elast["product"])
    ax.axvline(-1, ls="--", color="grey", lw=1)
    ax.set_xlabel("Own-price elasticity  (−1 = unit elastic)")
    ax.set_title("Price elasticity by product")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "elasticity_by_product.png", dpi=150); plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.bar(by_depth["discount_pct"].astype(int).astype(str) + "%", by_depth["avg_uplift_pct"], color="#2a6f97")
    ax1.set_ylabel("Volume uplift vs baseline (%)"); ax1.set_xlabel("Discount depth")
    ax2 = ax1.twinx(); ax2.plot(by_depth["discount_pct"].astype(int).astype(str) + "%", by_depth["roi_pct"],
                                 "o-", color="#c1121f"); ax2.set_ylabel("Promotion ROI (%)", color="#c1121f")
    ax2.axhline(0, color="#c1121f", lw=0.8, ls=":")
    ax1.set_title("Deeper discounts lift volume but erode ROI")
    fig.tight_layout(); fig.savefig(OUT / "uplift_vs_roi_by_discount.png", dpi=150); plt.close(fig)

    # ---------- Summary for README ----------
    mae = (elast["estimated_elasticity"] - elast["true_elasticity"]).abs().mean()
    best = by_prod.iloc[0]; worst = by_prod.iloc[-1]
    summary = {
        "products": len(elast), "rows": len(df), "promo_weeks": len(promos),
        "elasticity_mae": round(mae, 2),
        "most_elastic": elast.iloc[0]["product"], "most_elastic_e": elast.iloc[0]["estimated_elasticity"],
        "least_elastic": elast.iloc[-1]["product"], "least_elastic_e": elast.iloc[-1]["estimated_elasticity"],
        "avg_uplift_pct": round((promos["units"].sum() / promos["baseline_units"].sum() - 1) * 100, 1),
        "best_roi_product": best["product"], "best_roi": best["roi_pct"],
        "worst_roi_product": worst["product"], "worst_roi": worst["roi_pct"],
        "feature_lift_avg": round(elast["feature_display_lift_pct"].mean(), 1),
    }
    pd.Series(summary).to_csv(OUT / "summary.csv", header=["value"])
    print(elast.to_string(index=False)); print(); print(by_depth.to_string(index=False)); print()
    print(by_prod.to_string(index=False)); print(); print(pd.Series(summary).to_string())

if __name__ == "__main__":
    main()

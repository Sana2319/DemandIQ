"""
insights.py - the decision layer on top of the forecast.

1. Reliability label for every historical month: can a planner trust this number?
2. Reason codes for every forecast series: why does the forecast look like this?
3. Exception list: which series need a planner's attention, and what to do.
4. Macro lead/lag: which indicator moves with which family's demand, at what lag.

Every statement is computed from pipeline outputs. Nothing is typed in by hand.
Reason codes describe what the data and the forecast show; they are not proof of cause.
"""
import numpy as np
import pandas as pd

from src import config
from src.forecast import intermittency_class

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------------------------------------------------------------- 1. reliability
def reliability_labels(clean, register):
    """One label per Date-SKU-Region. Order matters: the first rule that applies wins."""
    unit_fixes = register[register["Anomaly_Type"].str.startswith("Unit scale", na=False)]
    fixed_keys = set(zip(unit_fixes["Date"], unit_fixes["SKU_ID"], unit_fixes["Region"]))
    keys = list(zip(clean["Date"], clean["SKU_ID"], clean["Region"]))
    units_fixed = pd.Series([k in fixed_keys for k in keys], index=clean.index)

    kind = clean["Anomaly_Type"].fillna("")
    label = pd.Series("Reliable", index=clean.index)
    reason = pd.Series("No issue found", index=clean.index)

    label[units_fixed] = "Corrected error"
    reason[units_fixed] = "Units were 10x/100x what revenue / price implies; corrected"
    explained = kind.isin(["Known business event", "Pre-buying before price rise"])
    label[explained] = "Unusual but explained"
    reason[explained] = kind[explained]
    review = kind.str.contains("nexplained")
    label[review] = "Needs review"
    reason[review] = kind[review]
    label[clean["Stockout"]] = "Supply-constrained"
    reason[clean["Stockout"]] = "Stockout: " + clean.loc[clean["Stockout"], "Reason"].astype(str) + \
        "; demand restored from Requested_Units"

    out = clean[config.KEYS + ["Product_Family", "Units_Sold", "Demand"]].copy()
    out["Reliability"] = label
    out["Reliability_Reason"] = reason
    return out


# ---------------------------------------------------------------- 2. reason codes
def series_history_stats(clean):
    """Per-series facts from history that reason codes can quote."""
    clean = clean.copy()
    clean["Month"] = clean["Date"].str[5:].astype(int)
    last12 = clean[clean["Date"] > "2025-10"].groupby(["SKU_ID", "Region"])["Demand"].sum().rename("Last_12m")
    recent = clean[clean["Date"] > "2024-10"]
    stockout_months = recent.groupby(["SKU_ID", "Region"])["Stockout"].sum().rename("Stockouts_24m")

    # Seasonality: average share of yearly demand in each calendar month (full years only).
    full = clean[clean["Date"].between("2023-01", "2025-12")]
    by_month = full.groupby(["SKU_ID", "Region", "Month"])["Demand"].mean().unstack()
    month_mean = by_month.mean(axis=1)
    peak_ratio = (by_month.max(axis=1) / month_mean).rename("Peak_Ratio")
    peak_month = by_month.idxmax(axis=1).rename("Peak_Month")

    # Intermittency from the last 24 months.
    wide = clean.pivot_table(index=["SKU_ID", "Region"], columns="Date", values="Demand")
    last24 = wide.loc[:, [c for c in wide.columns if c > "2024-10"]].to_numpy(dtype=float)
    interm = pd.Series(intermittency_class(last24), index=wide.index, name="Interm_Class")
    return pd.concat([last12, stockout_months, peak_ratio, peak_month, interm], axis=1).reset_index()


def reason_codes(fc, clean, sku_master):
    stats = series_history_stats(clean)
    master = sku_master.set_index("SKU_ID")
    successor = sku_master.dropna(subset=["Replaces_SKU"]).set_index("Replaces_SKU")["SKU_ID"]

    nxt = fc[fc["Date"] <= "2027-10"].groupby(["SKU_ID", "Region"])[["P10", "P50", "P90"]].sum()
    nxt.columns = ["Next12_P10", "Next12_P50", "Next12_P90"]
    dec = fc[fc["Date"].isin(["2026-11", "2026-12", "2027-01"])].pivot_table(
        index=["SKU_ID", "Region"], columns="Date", values="P50")
    info = fc.groupby(["SKU_ID", "Region"]).agg(
        Product_Family=("Product_Family", "first"), Customer_Name=("Customer_Name", "first"),
        Sales_Channel=("Sales_Channel", "first"), Adjustments=("Adjustment", lambda s: "; ".join(
            sorted(set(a.split(":")[0] for a in s.fillna("") if a)))))
    df = info.join(nxt).join(dec).reset_index().merge(stats, on=["SKU_ID", "Region"], how="left")

    rows = []
    for _, r in df.iterrows():
        reasons, actions = [], []
        sku = r["SKU_ID"]
        change = 100 * (r["Next12_P50"] / r["Last_12m"] - 1) if r["Last_12m"] and r["Last_12m"] > 0 else np.nan
        width = (r["Next12_P90"] - r["Next12_P10"]) / max(r["Next12_P50"], 1)
        eol = master.at[sku, "EOL_Date"] if sku in master.index else np.nan
        status = master.at[sku, "Lifecycle_Status"] if sku in master.index else ""

        if status == "Planned Launch":
            reasons.append(f"New product launching {master.at[sku, 'Launch_Date']}, replacing "
                           f"{master.at[sku, 'Replaces_SKU']}; forecast follows the predecessor with a launch ramp-up")
            actions.append("Plan launch stock from P90; confirm launch date with the customer")
        elif isinstance(eol, str):
            succ = successor.get(sku)
            reasons.append(f"End of life {eol}: forecast is 0 afterwards" +
                           (f"; demand moves to {succ}" if succ else ""))
            actions.append("Plan a last-time buy and run down stock before EOL")
        launch = master.at[sku, "Launch_Date"] if sku in master.index else ""
        recent_launch = isinstance(launch, str) and launch > "2025-10" and status != "Planned Launch"
        if recent_launch:
            reasons.append(f"Launched {launch}: under 12 months of history, so growth vs last year "
                           "reflects ramp-up, not a trend")
            actions.append("Track monthly actuals against the forecast while the product ramps up")
        elif not np.isnan(change) and status != "Planned Launch":
            if change >= 20:
                reasons.append(f"Next 12 months {change:+.0f}% vs last 12 months")
                actions.append("Check capacity and raw-material supply for higher volume")
            elif change <= -20 and not isinstance(eol, str):
                reasons.append(f"Next 12 months {change:+.0f}% vs last 12 months")
                actions.append("Lower safety stock to avoid excess inventory")
        if r["Peak_Ratio"] >= 1.3 and not np.isnan(r["Peak_Month"]):
            reasons.append(f"Recurring peak in {MONTH_NAMES[int(r['Peak_Month']) - 1]} "
                           f"({r['Peak_Ratio']:.1f}x an average month, 2023-2025)")
        nov, dec_v, jan = r.get("2026-11"), r.get("2026-12"), r.get("2027-01")
        if dec_v and nov and jan and dec_v > 1.15 * (nov + jan) / 2:
            reasons.append("December 2026 above Nov/Jan: pre-buying ahead of the 4.5% price rise on 1 Jan 2027")
            actions.append("Expect a January dip after the December pull-forward")
        if "Orion shutdown" in r["Adjustments"]:
            reasons.append("Orion Driveline North America retooling shutdown Jul-Aug 2027 lowers those months")
        if r["Stockouts_24m"] and r["Stockouts_24m"] >= 3:
            reasons.append(f"Stockouts in {int(r['Stockouts_24m'])} of the last 24 months; "
                           "history restored to requested units, so the forecast is above past shipments")
            actions.append("Review supply for this item: demand has outrun supply before")
        if width >= 1.5:
            pattern = r["Interm_Class"] if isinstance(r["Interm_Class"], str) else "no ordering history"
            reasons.append(f"Wide P10-P90 range ({pattern})")
            actions.append("Use P90 for safety stock; confirm order timing with the customer")
        if not reasons:
            reasons.append("Stable: forecast continues recent level and seasonality")

        rows.append({
            "SKU_ID": sku, "Region": r["Region"], "Product_Family": r["Product_Family"],
            "Customer_Name": r["Customer_Name"], "Sales_Channel": r["Sales_Channel"],
            "Last_12m_Demand": r["Last_12m"], "Next_12m_P50": r["Next12_P50"],
            "Next_12m_P10": r["Next12_P10"], "Next_12m_P90": r["Next12_P90"],
            "Change_%": change, "Range_Width": width, "Interm_Class": r["Interm_Class"],
            "Reasons": " | ".join(reasons), "Actions": " | ".join(dict.fromkeys(actions)),
            "Needs_Attention": bool(actions),
        })
    out = pd.DataFrame(rows)
    # Priority: how many units are at stake. Big series with big changes or wide ranges first.
    volume = out[["Last_12m_Demand", "Next_12m_P50"]].max(axis=1).fillna(0)
    out["Priority_Score"] = (volume * ((out["Change_%"].abs().fillna(100) / 100).clip(upper=3) + out["Range_Width"].clip(upper=3) / 3)).round(0)
    return out.sort_values("Priority_Score", ascending=False)


# ---------------------------------------------------------------- 4. macro lead/lag
def macro_lead_lag(clean, macro, max_lag=6):
    """Correlation between each family's year-over-year demand growth and each
    indicator, with the indicator shifted 0..6 months earlier. Uses 2021+ to avoid
    the base effect of the 2020 lockdowns dominating every number."""
    fam = clean.groupby(["Date", "Product_Family"])["Demand"].sum().unstack().sort_index()
    growth = fam.pct_change(12) * 100
    macro = macro.set_index("Date").sort_index()
    indicators = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "New_Vehicle_Orders_Index",
                  "Vehicle_Inventory_Days", "Industrial_Util_Rate_Pct", "EV_Adoption_Index", "Fuel_Price_Index"]
    rows = []
    for family in growth.columns:
        g = growth[family]
        g = g[g.index >= "2021-01"]
        for ind in indicators:
            for lag in range(max_lag + 1):
                x = macro[ind].shift(lag).reindex(g.index)
                ok = g.notna() & x.notna()
                if ok.sum() > 24:
                    rows.append({"Product_Family": family, "Indicator": ind, "Lag_Months": lag,
                                 "Correlation": np.corrcoef(g[ok], x[ok])[0, 1]})
    table = pd.DataFrame(rows)
    best = table.loc[table.groupby(["Product_Family", "Indicator"])["Correlation"].apply(lambda s: s.abs().idxmax())]
    return table, best


# ---------------------------------------------------------------- main
def run():
    print("Insights...")
    clean = pd.read_csv(config.PROCESSED_DIR / "clean_train.csv")
    macro = pd.read_csv(config.PROCESSED_DIR / "clean_macro.csv")
    register = pd.read_csv(config.REPORTS_DIR / "anomaly_register.csv")
    fc = pd.read_csv(config.FORECAST_DIR / "forecast_detailed.csv")
    sku_master = pd.read_csv(config.RAW_DIR / config.RAW_FILES["sku_master"])

    rel = reliability_labels(clean, register)
    rel.to_csv(config.REPORTS_DIR / "demand_reliability.csv", index=False)
    print("  reliability:", rel["Reliability"].value_counts().to_dict())

    codes = reason_codes(fc, clean, sku_master)
    codes.to_csv(config.REPORTS_DIR / "forecast_explanations.csv", index=False)
    print(f"  explanations: {len(codes):,} series, {codes['Needs_Attention'].sum():,} need attention")

    table, best = macro_lead_lag(clean, macro)
    table.to_csv(config.REPORTS_DIR / "macro_lead_lag.csv", index=False)
    top = best.reindex(best["Correlation"].abs().sort_values(ascending=False).index).head(5)
    print("  strongest macro links:\n" + top.round(2).to_string(index=False))


if __name__ == "__main__":
    run()

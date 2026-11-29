"""
clean.py - Stage 1 + 2: turn the raw ERP extract into one clean row per Date-SKU-Region.

Principle: every change is logged in an audit list, so each correction can be
traced back to evidence. Real business events are NOT removed here.
"""
import json

import numpy as np
import pandas as pd

from src import config

# ---------------------------------------------------------------- label maps
# Built from the actual raw spellings (after strip + lowercase).
REGION_MAP = {
    "india": "India",
    "europe": "Europe", "eu": "Europe",
    "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
    "latin america": "Latin America", "latam": "Latin America", "latin-america": "Latin America",
    "north america": "North America", "n. america": "North America", "na": "North America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}
CHANNEL_MAP = {
    "direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "after-market": "Aftermarket",
    "export": "Export",
}
DATE_FORMATS = ["%Y-%m", "%Y/%m", "%Y-%m-%d", "%b %Y", "%b-%Y", "%m-%Y", "%m/%Y"]


def load_raw(name):
    """Read as text so pandas cannot silently change values ('NA' -> blank, '4,400' -> NaN)."""
    path = config.RAW_DIR / config.RAW_FILES[name]
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def log(audit, issue, file, rows, action, example=""):
    audit.append({"Issue_Type": issue, "File": file, "Rows_Affected": int(rows),
                  "Action": action, "Example": str(example)})


def parse_one_date(text):
    """Try each known format; return 'YYYY-MM' or None."""
    if pd.isna(text):
        return None
    text = text.strip()
    for fmt in DATE_FORMATS:
        try:
            return pd.to_datetime(text, format=fmt).strftime("%Y-%m")
        except ValueError:
            continue
    return None


def normalise_sku(raw):
    """'thm-007' -> 'THM-007', 'BSS032' -> 'BSS-032', 'PMP_023' -> 'PMP-023', 'CSS-31' -> 'CSS-031'."""
    s = raw.str.strip().str.upper().str.replace("_", "-", regex=False)
    return s.str.replace(r"^([A-Z]{3})-?(\d+)$",
                         lambda m: m.group(1) + "-" + m.group(2).zfill(3), regex=True)


# ---------------------------------------------------------------- train cleaning
def surcharge_factor(dates, events):
    """Surcharges from the events calendar (e.g. 6% Jul-Dec 2022) -> price multiplier per row."""
    factor = pd.Series(1.0, index=dates.index)
    rows = events[events["Description"].str.contains("surcharge", case=False, na=False)]
    for _, e in rows.iterrows():
        pct = float(pd.Series(e["Description"]).str.extract(r"(\d+(?:\.\d+)?)%")[0].iloc[0])
        inside = (dates >= e["Start_Date"][:7]) & (dates <= str(e["End_Date"])[:7])
        factor[inside] = 1 + pct / 100
    return factor


def clean_train(train, sku_master, events, audit, record_log):
    df = train.copy()
    n_raw = len(df)

    # 1. Duplicates: same Record_ID loaded twice -> keep the latest load.
    df = df.sort_values("Load_Timestamp")
    dup = df["Record_ID"].duplicated(keep="last")
    log(audit, "Duplicate Record_ID", "train", dup.sum(),
        "Kept row with latest Load_Timestamp (business rule 2)")
    df = df[~dup].copy()

    # 2. Dates: parse every format; Date is authoritative.
    df["Date_raw"] = df["Date"]
    df["Date"] = df["Date_raw"].map(parse_one_date)
    odd = df["Date_raw"] != df["Date"]
    log(audit, "Non-standard date format", "train", odd.sum(), "Parsed to YYYY-MM",
        df.loc[odd, "Date_raw"].head(3).tolist())
    # 2062 dates: Year column says 2026 and Load_Timestamp is 2026 -> digit swap.
    typo = df["Date"].str.startswith("2062", na=False) & (df["Year"] == "2026")
    df.loc[typo, "Date"] = "2026" + df.loc[typo, "Date"].str[4:]
    log(audit, "Year typo 2062", "train", typo.sum(),
        "Changed to 2026: Year column and Load_Timestamp both show 2026")
    bad_date = df["Date"].isna() | (df["Date"] > config.HISTORY_END) | (df["Date"] < config.HISTORY_START)
    log(audit, "Unparseable / out-of-range date", "train", bad_date.sum(), "Row removed")
    df = df[~bad_date].copy()
    ym_wrong = (df["Year"] != df["Date"].str[:4]) | (df["Month"].astype(int) != df["Date"].str[5:].astype(int))
    log(audit, "Year/Month disagree with Date", "train", ym_wrong.sum(),
        "Year and Month rebuilt from Date (business rule 1)")
    df["Year"] = df["Date"].str[:4].astype(int)
    df["Month"] = df["Date"].str[5:].astype(int)

    # 3. Labels.
    df["SKU_raw"] = df["SKU_ID"]
    df["SKU_ID"] = normalise_sku(df["SKU_ID"])
    changed = df["SKU_raw"] != df["SKU_ID"]
    log(audit, "SKU_ID alias", "train", changed.sum(),
        "Normalised case, separator and zero-padding; all map to sku_master",
        df.loc[changed, "SKU_raw"].head(3).tolist())
    unknown = ~df["SKU_ID"].isin(sku_master["SKU_ID"])
    log(audit, "SKU not in master", "train", unknown.sum(), "Row removed")
    df = df[~unknown].copy()

    region_key = df["Region"].str.strip().str.lower()
    changed = df["Region"].notna() & (df["Region"] != region_key.map(REGION_MAP))
    log(audit, "Region label variant", "train", changed.sum(), "Mapped to 6 standard regions ('NA' = North America)")
    df["Region"] = region_key.map(REGION_MAP)

    channel_key = df["Sales_Channel"].str.strip().str.lower()
    changed = df["Sales_Channel"] != channel_key.map(CHANNEL_MAP)
    log(audit, "Sales_Channel label variant", "train", changed.sum(), "Mapped to 4 standard channels")
    df["Sales_Channel"] = channel_key.map(CHANNEL_MAP)
    df["Customer_Name"] = df["Customer_Name"].str.strip()

    # Missing Region: recover only when SKU + Customer + Channel point to exactly one region.
    known = df[df["Region"].notna()]
    lookup = known.groupby(["SKU_ID", "Customer_Name", "Sales_Channel"])["Region"].agg(
        lambda s: s.iloc[0] if s.nunique() == 1 else None)
    miss = df["Region"].isna()
    keys = list(zip(df.loc[miss, "SKU_ID"], df.loc[miss, "Customer_Name"], df.loc[miss, "Sales_Channel"]))
    df.loc[miss, "Region"] = [lookup.get(k) for k in keys]
    still = df["Region"].isna()
    log(audit, "Missing Region", "train", miss.sum(),
        f"{miss.sum() - still.sum()} recovered from unique SKU+Customer+Channel; {still.sum()} removed (no evidence)")
    df = df[~still].copy()

    # Family / BU / description come from sku_master (the reference table).
    master = sku_master.set_index("SKU_ID")
    fam_master = df["SKU_ID"].map(master["Product_Family"])
    conflict = df["Product_Family"].notna() & (df["Product_Family"] != fam_master)
    log(audit, "Missing Product_Family", "train", df["Product_Family"].isna().sum(), "Filled from sku_master")
    log(audit, "Family contradicts sku_master", "train", conflict.sum(), "sku_master value used")
    df["Product_Family"] = fam_master
    df["Business_Unit"] = df["SKU_ID"].map(master["Business_Unit"])
    df["SKU_Description"] = df["SKU_ID"].map(master["SKU_Description"])

    # 4. Units, price, revenue.
    units_text = df["Units_Sold"].str.replace(",", "", regex=False).str.strip()
    df["Units_raw"] = df["Units_Sold"]
    price = pd.to_numeric(df["Unit_Price_USD"], errors="coerce")
    revenue = pd.to_numeric(df["Revenue_USD"], errors="coerce")
    units = pd.to_numeric(units_text, errors="coerce")
    log(audit, "Units with thousands separator", "train", df["Units_Sold"].str.contains(",", na=False).sum(),
        "Comma removed")

    dash = units_text == "-"
    units[dash] = 0
    log(audit, "Units '-' (dash)", "train", dash.sum(), "Set to 0: revenue is 0 on every dash row")

    neg = units < 0
    units[neg] = units[neg].abs()
    revenue[revenue < 0] = revenue[revenue < 0].abs()
    log(audit, "Negative units", "train", neg.sum(),
        "Sign flipped: sizes match normal orders (median ratio ~1.1x), not returns")

    # Reference price: prices are per SKU, same in every region, change on 1 January.
    # Built only from real sales (price > 0); a 0 price on a no-order row is not an error.
    surcharge = surcharge_factor(df["Date"], events)
    df["_price"] = (price / surcharge).where(price > 0)          # remove surcharge first
    ref_price = df.groupby(["SKU_ID", "Year"])["_price"].transform("median") * surcharge
    no_order_zero = (price == 0) & (units == 0)
    ratio = price / ref_price
    bad_price = ((ratio < 0.95) | (ratio > 1.1) | price.isna()) & ~no_order_zero & ref_price.notna()
    kind = pd.Series("Price error", index=df.index)
    kind[price == 0] = "Missing price (0 on a sale)"
    kind[ratio.between(0.83, 0.92) & (df["Region"] == "Europe")] = "Currency error (EUR entered as USD)"
    kind[ratio.round(1).between(9.5, 10.5)] = "Price scale error (x10)"
    kind[ratio > 50] = "Price scale error (x100, cents as dollars)"
    record_log.append(pd.DataFrame({
        "Record_ID": df.loc[bad_price, "Record_ID"], "Field": "Unit_Price_USD",
        "Anomaly_Type": kind[bad_price],
        "Original_Value": price[bad_price], "Final_Value": ref_price[bad_price],
        "Evidence": "Price / SKU-year price = " + ratio[bad_price].round(2).astype(str),
    }))
    for k, n in kind[bad_price].value_counts().items():
        log(audit, k, "train", n, "Replaced by SKU-year median USD price (rule 4: same price in every region)")
    price = price.where(~(bad_price | no_order_zero), ref_price)

    blank = units.isna()
    implied = (revenue / price).round()
    units[blank] = implied[blank]
    still_blank = units.isna()
    log(audit, "Blank units", "train", blank.sum(),
        f"{blank.sum() - still_blank.sum()} recovered as Revenue / Price; {still_blank.sum()} removed")

    # Unit-scale errors: units are exactly 10x/100x/1000x what revenue implies.
    scale = units / implied
    unit_err = implied.gt(0) & scale.round(2).isin([10.0, 100.0, 1000.0])
    record_log.append(pd.DataFrame({
        "Record_ID": df.loc[unit_err, "Record_ID"], "Field": "Units_Sold",
        "Anomaly_Type": "Unit scale error (x" + scale[unit_err].round().astype(int).astype(str) + ")",
        "Original_Value": units[unit_err], "Final_Value": implied[unit_err],
        "Evidence": "Units x Price is " + scale[unit_err].round().astype(int).astype(str) + "x Revenue",
    }))
    log(audit, "Unit scale error", "train", unit_err.sum(), "Units set to Revenue / Price")
    units[unit_err] = implied[unit_err]

    rev_new = units * price
    rev_bad = revenue.isna() | ((revenue - rev_new).abs() > 1)
    log(audit, "Revenue does not reconcile", "train", rev_bad.sum(), "Revenue recomputed as Units x Price")

    df["Units_Sold"] = units
    df["Unit_Price_USD"] = price
    df["Revenue_USD"] = rev_new
    df = df[df["Units_Sold"].notna()].copy()

    # 5. One row per Date-SKU-Region. Extra lines (e.g. two customers) are summed;
    #    Customer and Channel = the line with most units.
    df = df.sort_values("Units_Sold", ascending=False)
    grouped = df.groupby(config.KEYS, as_index=False).agg(
        Units_Sold=("Units_Sold", "sum"), Revenue_USD=("Revenue_USD", "sum"),
        Unit_Price_USD=("Unit_Price_USD", "median"), Customer_Name=("Customer_Name", "first"),
        Sales_Channel=("Sales_Channel", "first"), Product_Family=("Product_Family", "first"),
        Business_Unit=("Business_Unit", "first"), SKU_Description=("SKU_Description", "first"),
        Lines=("Record_ID", "count"))
    log(audit, "Several lines per Date-SKU-Region", "train", (grouped["Lines"] > 1).sum(),
        "Units and revenue summed into one row")
    print(f"  train: {n_raw:,} raw rows -> {len(grouped):,} clean Date-SKU-Region rows")
    return grouped


# ---------------------------------------------------------------- stockouts
def add_unconstrained_demand(clean, stockouts, audit):
    """In stockout months Units_Sold = shipped, which is below true demand.
    Demand = Requested_Units there; everywhere else Demand = Units_Sold."""
    st = stockouts.copy()
    for col in ["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units", "Carried_In_Units"]:
        st[col] = pd.to_numeric(st[col])
    st["Region"] = st["Region"].str.strip().str.lower().map(REGION_MAP)
    st["SKU_ID"] = normalise_sku(st["SKU_ID"])
    out = clean.merge(st[config.KEYS + ["Requested_Units", "Shipped_Units", "Lost_Units", "Reason"]],
                      on=config.KEYS, how="left")
    out["Stockout"] = out["Requested_Units"].notna()
    out["Demand"] = np.where(out["Stockout"], out["Requested_Units"], out["Units_Sold"])
    matched = out["Stockout"].sum()
    agree = (out.loc[out["Stockout"], "Units_Sold"] == out.loc[out["Stockout"], "Shipped_Units"]).mean()
    log(audit, "Known stockout month", "inventory_stockouts", matched,
        f"Demand = Requested_Units (unconstrained). Shipped matches Units_Sold in {agree:.0%} of rows")
    print(f"  stockouts: {matched:,} months corrected, +{(out['Demand'] - out['Units_Sold']).sum():,.0f} units of hidden demand")
    return out


# ---------------------------------------------------------------- macro
def clean_macro(macro, audit):
    m = macro.copy()
    num_cols = [c for c in m.columns if c not in ["Date", "Year", "Month"]]
    for c in num_cols:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    dups = m["Date"].duplicated().sum()
    m = m.groupby("Date", as_index=False)[num_cols].mean()
    log(audit, "Duplicate month", "macro_indicators", dups, "Two conflicting 2022-06 rows averaged")
    low_pmi = m["ISM_Manufacturing_PMI"] < 20
    m.loc[low_pmi, "ISM_Manufacturing_PMI"] *= 10
    log(audit, "PMI decimal shift", "macro_indicators", low_pmi.sum(), "Multiplied by 10 (4.79 -> 47.9)")
    frac = m["Auto_Production_YoY_Pct"].abs().between(0.0001, 0.1)
    m.loc[frac, "Auto_Production_YoY_Pct"] *= 100
    log(audit, "Auto production as fraction, not percent", "macro_indicators", frac.sum(),
        "Multiplied by 100 (-0.015 -> -1.5)")
    missing = m[num_cols].isna().sum().sum()
    m[num_cols] = m[num_cols].interpolate(limit_direction="both")
    log(audit, "Missing indicator values", "macro_indicators", missing, "Linear interpolation between months")
    m["Year"] = m["Date"].str[:4].astype(int)
    m["Month"] = m["Date"].str[5:].astype(int)
    return m


# ---------------------------------------------------------------- anomalies
def build_events(events):
    ev = events.copy()
    ev["Start"] = ev["Start_Date"].str[:7]
    ev["End"] = ev["End_Date"].fillna("2099-12").str[:7]
    return ev


def explain_point(row, ev):
    """Return the events that cover this Date-SKU-Region (by scope)."""
    hits = []
    for _, e in ev.iterrows():
        if not (e["Start"] <= row["Date"] <= e["End"]):
            continue
        scope, value = e["Scope_Type"], e["Scope_Value"]
        match = (scope == "Global"
                 or (scope == "Region" and value == row["Region"])
                 or (scope == "Product_Family" and value == row["Product_Family"])
                 or (scope == "Channel" and value == row["Sales_Channel"])
                 or (scope == "Customer" and value == f"{row['Customer_Name']} | {row['Region']}"))
        if match and e["Event_Type"] not in ["Holiday", "Price Change", "Announcement"]:
            hits.append(e["Description"])
    return "; ".join(hits)


def detect_anomalies(clean, events):
    """Flag statistical outliers per series (median/MAD, never one global threshold),
    then classify each as a real event or an unexplained point."""
    df = clean.copy()
    # Use non-zero months only: customers order monthly, bi-monthly or quarterly,
    # so a quarterly order is normal, not a spike.
    nonzero = df["Demand"].where(df["Demand"] > 0)
    grp = nonzero.groupby([df["SKU_ID"], df["Region"]])
    med = grp.transform("median").fillna(0)
    mad = grp.transform(lambda s: (s - s.median()).abs().median()).fillna(0)
    robust_sd = 1.4826 * mad.clip(lower=1)
    df["Robust_Z"] = (df["Demand"] - med) / robust_sd
    spike = (df["Robust_Z"] > 8) & (df["Demand"] > 4 * med.clip(lower=1))
    drop = (df["Demand"] > 0) & (df["Robust_Z"] < -4) & (df["Demand"] < 0.25 * med) & (med >= 20)
    flagged = df[spike | drop].copy()
    flagged["Direction"] = np.where(spike[spike | drop], "Spike", "Drop")

    ev = build_events(events)
    price_rise_years = set(ev.loc[ev["Event_Type"] == "Price Change", "Start"].str[:4]
                           [ev["Description"].str.contains("Annual", na=False)].astype(int))
    reasons, types, actions = [], [], []
    for _, r in flagged.iterrows():
        explained = explain_point(r, ev)
        prebuy = r["Direction"] == "Spike" and r["Date"].endswith("-12") and (int(r["Date"][:4]) + 1) in price_rise_years
        if r["Stockout"] and r["Direction"] == "Drop":
            types.append("Stockout"); reasons.append(f"Supply shortage: {r['Reason']}")
            actions.append("Kept; demand restored from Requested_Units")
        elif prebuy:
            types.append("Pre-buying before price rise"); reasons.append("December order ahead of 1 January price increase")
            actions.append("Kept as real demand; modelled with a pre-buy feature")
        elif explained:
            types.append("Known business event"); reasons.append(explained)
            actions.append("Kept as real demand")
        elif r["Direction"] == "Spike":
            types.append("One-off order (unexplained)"); reasons.append("Large isolated order with no matching event")
            actions.append("Kept in history; capped for model training")
        else:
            types.append("Unexplained drop"); reasons.append("No matching event or stockout record")
            actions.append("Kept; flagged for planner review")
    flagged["Anomaly_Type"], flagged["Reason"], flagged["Action_Taken"] = types, reasons, actions

    # Training target: cap only the unexplained one-off spikes so one bulk order
    # does not teach the model to expect bulk orders every year.
    df["Demand_Model"] = df["Demand"]
    cap_idx = flagged.index[flagged["Anomaly_Type"] == "One-off order (unexplained)"]
    df.loc[cap_idx, "Demand_Model"] = (med + 8 * robust_sd)[cap_idx].round()
    df["Anomaly_Type"] = ""
    df.loc[flagged.index, "Anomaly_Type"] = flagged["Anomaly_Type"]

    register = pd.DataFrame({
        "Record_ID": "", "SKU_ID": flagged["SKU_ID"], "Date": flagged["Date"], "Region": flagged["Region"],
        "Anomaly_Type": flagged["Anomaly_Type"], "Original_Value": flagged["Demand"],
        "Observed_Evidence": "Robust z = " + flagged["Robust_Z"].round(1).astype(str),
        "Reason": flagged["Reason"], "Action_Taken": flagged["Action_Taken"],
        "Final_Value": df.loc[flagged.index, "Demand_Model"],
        "Review_Status": np.where(flagged["Anomaly_Type"].str.contains("Unexplained|unexplained"),
                                  "Needs review", "Explained"),
        "Category": "Real event / uncertain",
    })
    return df, register


def gaps_report(clean, sku_master, audit):
    """Missing months inside a series' active period: a missing row is NOT a zero (rule 3)."""
    months = pd.period_range(config.HISTORY_START, config.HISTORY_END, freq="M").astype(str)
    first = clean.groupby(["SKU_ID", "Region"])["Date"].min()
    expected = sum(int((months >= f).sum()) for f in first.values)
    eol = sku_master.set_index("SKU_ID")["EOL_Date"]
    log(audit, "Missing rows inside active series", "train", expected - len(clean),
        "Left missing (not zero); LatAm ERP migration 2023-03..05 and EOL explain part of them")
    _ = eol


# ---------------------------------------------------------------- main
def run():
    config.make_dirs()
    print("Cleaning...")
    audit, record_log = [], []
    raw = {name: load_raw(name) for name in config.RAW_FILES}
    sku_master = raw["sku_master"]

    clean = clean_train(raw["train"], sku_master, raw["events"], audit, record_log)
    clean = add_unconstrained_demand(clean, raw["stockouts"], audit)
    clean, event_register = detect_anomalies(clean, raw["events"])
    gaps_report(clean, sku_master, audit)
    macro = clean_macro(raw["macro"], audit)

    # Master data vs transactions: sales after EOL.
    eol = clean["SKU_ID"].map(sku_master.set_index("SKU_ID")["EOL_Date"])
    after_eol = eol.notna() & (clean["Date"] > eol) & (clean["Demand"] > 0)
    log(audit, "Sales after EOL_Date", "train vs sku_master", after_eol.sum(),
        "Flagged; master data contradicts transactions")

    # Anomaly register = record-level fixes (errors) + series-level points (events/uncertain).
    errors = pd.concat(record_log, ignore_index=True)
    errors = errors.rename(columns={"Evidence": "Observed_Evidence"})
    errors["Reason"] = "Data entry error"
    errors["Action_Taken"] = "Corrected"
    errors["Review_Status"] = "Fixed"
    errors["Category"] = "Data error"
    rec_info = raw["train"].drop_duplicates("Record_ID", keep="last").set_index("Record_ID")
    errors["SKU_ID"] = normalise_sku(errors["Record_ID"].map(rec_info["SKU_ID"]))
    errors["Date"] = errors["Record_ID"].map(rec_info["Date"]).map(parse_one_date)
    errors["Region"] = errors["Record_ID"].map(rec_info["Region"]).str.strip().str.lower().map(REGION_MAP)
    register = pd.concat([errors.drop(columns="Field"), event_register], ignore_index=True)

    clean.to_csv(config.PROCESSED_DIR / "clean_train.csv", index=False)
    macro.to_csv(config.PROCESSED_DIR / "clean_macro.csv", index=False)
    register.to_csv(config.REPORTS_DIR / "anomaly_register.csv", index=False)
    report = pd.DataFrame(audit)
    report.to_csv(config.REPORTS_DIR / "data_quality_report.csv", index=False)
    summary = {
        "raw_train_rows": len(raw["train"]), "clean_rows": len(clean),
        "series": int(clean.groupby(["SKU_ID", "Region"]).ngroups),
        "stockout_months_corrected": int(clean["Stockout"].sum()),
        "anomalies_flagged": int(len(register)),
        "before_after": {
            "Region spellings": [int(raw["train"]["Region"].nunique()), int(clean["Region"].nunique())],
            "Channel spellings": [int(raw["train"]["Sales_Channel"].nunique()), int(clean["Sales_Channel"].nunique())],
            "SKU_ID spellings": [int(raw["train"]["SKU_ID"].nunique()), int(clean["SKU_ID"].nunique())],
            "Rows": [len(raw["train"]), len(clean)],
            "Blank Units_Sold": [int(raw["train"]["Units_Sold"].isna().sum()), 0],
        },
        "issues": report.to_dict(orient="records"),
    }
    with open(config.REPORTS_DIR / "data_quality_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    validate(clean)
    print(f"  anomaly register: {len(register):,} rows")
    return clean, macro


def validate(clean):
    """Stop the pipeline loudly if the clean table breaks a rule."""
    assert not clean.duplicated(config.KEYS).any(), "Duplicate Date-SKU-Region rows"
    assert clean["Region"].nunique() == 6, "Expected 6 regions"
    assert clean["Sales_Channel"].nunique() == 4, "Expected 4 channels"
    assert (clean["Demand"] >= 0).all(), "Negative demand"
    assert clean["Date"].between(config.HISTORY_START, config.HISTORY_END).all(), "Date out of range"


if __name__ == "__main__":
    run()

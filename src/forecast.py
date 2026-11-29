"""
forecast.py - features, 2 baselines, global LightGBM, rolling-origin backtest,
business rules and the final submission.

Approach in one sentence: stand at a month (the "origin"), describe each series
using ONLY data up to that month, and ask the model for demand h = 1..19 months
ahead. Training repeats this from many past origins; the final forecast stands
at 2026-10. Because features never look past the origin, there is no leakage.
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean of empty slices

MONTHS = pd.period_range(config.HISTORY_START, config.FORECAST_END, freq="M").astype(str).tolist()
IDX = {m: i for i, m in enumerate(MONTHS)}
LAST_HIST = IDX[config.HISTORY_END]
CAT_COLS = ["Product_Family", "Region", "Sales_Channel", "Powertrain_Application", "Size_Class", "Interm_Class"]
MACRO_COLS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "New_Vehicle_Orders_Index",
              "Vehicle_Inventory_Days", "EV_Adoption_Index"]
MACRO_LAG = 2  # orders are booked 2-3 months before the requested delivery month


# ---------------------------------------------------------------- panel
def build_panel(clean, test, sku_master):
    """One row per series (SKU-Region), one column per month. Missing month = NaN, not 0."""
    hist_series = clean[["SKU_ID", "Region"]].drop_duplicates()
    test_series = test[["SKU_ID", "Region"]].drop_duplicates()
    series = pd.concat([hist_series, test_series]).drop_duplicates().reset_index(drop=True)

    def to_matrix(col):
        wide = clean.pivot_table(index=["SKU_ID", "Region"], columns="Date", values=col, aggfunc="sum")
        wide = wide.reindex(columns=MONTHS)
        wide = series.merge(wide.reset_index(), on=["SKU_ID", "Region"], how="left")
        return wide[MONTHS].to_numpy(dtype=float)

    y_model = to_matrix("Demand_Model")   # target for training (one-off spikes capped)
    y_true = to_matrix("Demand")          # unconstrained demand, for evaluation

    # Static attributes: test file first (it is clean), else latest history row.
    last = clean.sort_values("Date").groupby(["SKU_ID", "Region"]).last().reset_index()
    attrs = pd.concat([test.drop_duplicates(["SKU_ID", "Region"]), last]).drop_duplicates(["SKU_ID", "Region"])
    series = series.merge(attrs[["SKU_ID", "Region", "Sales_Channel", "Customer_Name"]], on=["SKU_ID", "Region"], how="left")
    series = series.merge(sku_master, on="SKU_ID", how="left")
    series["launch_idx"] = series["Launch_Date"].map(lambda d: IDX.get(d, -1 if d < MONTHS[0] else 999))
    series["eol_idx"] = series["EOL_Date"].map(lambda d: IDX.get(d, np.nan) if isinstance(d, str) else np.nan)
    for c in CAT_COLS[:-1]:
        series[c] = series[c].astype("category")
    return series, y_model, y_true


# ---------------------------------------------------------------- features
def intermittency_class(window):
    """Syntetos-Boylan classes from the last 24 months:
    ADI = avg months between orders, CV2 = variability of order sizes."""
    nonzero = np.where(window > 0, window, np.nan)
    n_orders = np.sum(window > 0, axis=1)
    adi = np.where(n_orders > 0, np.sum(~np.isnan(window), axis=1) / np.maximum(n_orders, 1), 99)
    cv2 = (np.nanstd(nonzero, axis=1) / np.nanmean(nonzero, axis=1)) ** 2
    cls = np.where(adi < 1.32, np.where(cv2 < 0.49, "Smooth", "Erratic"),
                   np.where(cv2 < 0.49, "Intermittent", "Lumpy"))
    return np.where(n_orders == 0, "No demand", cls)


def make_features(origin, series, Y, macro, price_rise):
    """All features for every series at one origin, for horizons 1..19."""
    o = origin
    win = lambda k: Y[:, max(0, o - k + 1):o + 1]
    last1 = Y[:, o]
    m3, m6, m12 = np.nanmean(win(3), 1), np.nanmean(win(6), 1), np.nanmean(win(12), 1)
    m12_prev = np.nanmean(Y[:, max(0, o - 23):max(1, o - 11)], 1)
    s12 = np.nanstd(win(12), 1)
    obs12 = np.sum(~np.isnan(win(12)), 1)
    zero12 = np.nansum(win(12) == 0, 1) / np.maximum(obs12, 1)
    interm = intermittency_class(win(24))

    frames = []
    for h in range(1, config.HORIZON + 1):
        t = o + h
        if t >= len(MONTHS):
            break
        month = int(MONTHS[t][5:])
        ly = t - 12 if t - 12 <= o else t - 24        # same month last year, never past the origin
        ly2 = ly - 12
        f = pd.DataFrame({
            "row": np.arange(len(series)), "origin": o, "t": t, "h": h, "month": month,
            "last1": last1, "mean3": m3, "mean6": m6, "mean12": m12, "std12": s12,
            "zero_share12": zero12, "yoy_growth": m12 / (m12_prev + 1),
            "same_month_ly": Y[:, ly], "same_month_ly2": Y[:, ly2] if ly2 >= 0 else np.nan,
            "age_months": t - series["launch_idx"].to_numpy(),
            "months_to_eol": series["eol_idx"].to_numpy() - t,
            "prebuy_pct": price_rise.get(int(MONTHS[t][:4]) + 1, 0) if month == 12 else 0.0,
            "jan_price_pct": price_rise.get(int(MONTHS[t][:4]), 0) if month == 1 else 0.0,
            "Interm_Class": interm,
        })
        macro_t = macro.iloc[max(0, t - MACRO_LAG)]
        for c in MACRO_COLS:
            f[c] = macro_t[c]
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    for c in CAT_COLS[:-1]:
        feats[c] = pd.Categorical(series[c].to_numpy()[feats["row"]], categories=series[c].cat.categories)
    feats["Interm_Class"] = pd.Categorical(feats["Interm_Class"],
                                           categories=["Smooth", "Erratic", "Intermittent", "Lumpy", "No demand"])
    return feats


FEATURES = ["h", "month", "last1", "mean3", "mean6", "mean12", "std12", "zero_share12", "yoy_growth",
            "same_month_ly", "same_month_ly2", "age_months", "months_to_eol", "prebuy_pct",
            "jan_price_pct"] + MACRO_COLS + CAT_COLS


def training_set(series, Y, macro, price_rise, cutoff, step=3):
    """Stack features from many past origins; keep only targets known by `cutoff`."""
    frames = []
    for o in range(IDX["2019-12"], cutoff, step):
        f = make_features(o, series, Y, macro, price_rise)
        f = f[f["t"] <= cutoff]
        f["y"] = Y[f["row"], f["t"]]
        frames.append(f[f["y"].notna() & f["mean12"].notna()])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- models
def fit(train, objective, alpha=None):
    params = dict(objective=objective, n_estimators=400, learning_rate=0.05, num_leaves=63,
                  min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  random_state=config.RANDOM_SEED, verbose=-1)
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.2
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(train[FEATURES], train["y"])
    return model


def baselines(f):
    """Baseline 1: seasonal naive (same month last year). Baseline 2: 12-month moving average."""
    sn = f["same_month_ly"].fillna(f["mean12"])
    ma = f["mean12"]
    return sn.fillna(0).clip(lower=0), ma.fillna(0).clip(lower=0)


def metrics(actual, pred):
    err = pred - actual
    total = actual.sum()
    return {"WAPE_%": 100 * err.abs().sum() / total, "Bias_%": 100 * err.sum() / total,
            "MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()), "Rows": len(actual)}


# ---------------------------------------------------------------- backtest
def backtest(series, y_model, y_true, macro, price_rise):
    """Rolling origin: pretend today is 2023-10 and 2024-10, forecast 19 months, score vs actuals."""
    all_rows = []
    for origin_month in config.BACKTEST_ORIGINS:
        o = IDX[origin_month]
        print(f"  backtest origin {origin_month} ...")
        train = training_set(series, y_model, macro, price_rise, cutoff=o)
        test = make_features(o, series, y_model, macro, price_rise)
        test = test[test["t"] <= LAST_HIST].copy()
        test["actual"] = y_true[test["row"], test["t"]]
        test = test[test["actual"].notna() & test["mean12"].notna()].copy()
        test["Seasonal_Naive"], test["Moving_Avg_12"] = baselines(test)
        test["LightGBM_Tweedie"] = fit(train, "tweedie").predict(test[FEATURES]).clip(0)
        test["LightGBM_Median"] = fit(train, "quantile", 0.5).predict(test[FEATURES]).clip(0)
        test["Origin"] = origin_month
        all_rows.append(test)
    bt = pd.concat(all_rows, ignore_index=True)
    bt["Product_Family"] = series["Product_Family"].to_numpy()[bt["row"]]
    bt["Region"] = series["Region"].to_numpy()[bt["row"]]
    bt["SKU_ID"] = series["SKU_ID"].to_numpy()[bt["row"]]
    bt["Date"] = [MONTHS[t] for t in bt["t"]]
    return bt


def score_backtest(bt):
    models = ["Seasonal_Naive", "Moving_Avg_12", "LightGBM_Tweedie", "LightGBM_Median"]
    overall = pd.DataFrame([{"Model": m, **metrics(bt["actual"], bt[m])} for m in models])
    # Best WAPE wins; if two models are within 0.5 points, prefer the less biased one
    # (a planner cares about systematic under-forecasting, not just average error).
    top = overall["WAPE_%"].min()
    close = overall[overall["WAPE_%"] <= top + 0.5].copy()
    close["abs_bias"] = close["Bias_%"].abs()
    best = close.sort_values("abs_bias").iloc[0]["Model"]
    by = []
    for dim in ["Product_Family", "Region", "h", "Interm_Class"]:
        for key, g in bt.groupby(dim, observed=True):
            for m in models:
                by.append({"Dimension": dim, "Value": str(key), "Model": m, **metrics(g["actual"], g[m])})
    return overall, pd.DataFrame(by), best


# ---------------------------------------------------------------- business rules
def ramp_up_curve(clean, sku_master):
    """Evidence for new-SKU ramp-up: SKUs launched inside our history.
    Ratio of month-k demand to their months 7-12 average."""
    launched = sku_master[(sku_master["Launch_Date"] > "2019-03") & (sku_master["Launch_Date"] < "2025-06")]
    ratios = {k: [] for k in range(1, 7)}
    for _, s in launched.iterrows():
        d = clean[clean["SKU_ID"] == s["SKU_ID"]].groupby("Date")["Demand"].sum()
        months = pd.period_range(s["Launch_Date"], periods=12, freq="M").astype(str)
        d = d.reindex(months)
        mature = d.iloc[6:12].mean()
        if mature and mature > 0:
            for k in range(1, 7):
                if not np.isnan(d.iloc[k - 1]):
                    ratios[k].append(d.iloc[k - 1] / mature)
    curve = {k: float(np.clip(np.median(v), 0, 1)) for k, v in ratios.items() if len(v) >= 3}
    return curve, len(launched)


def customer_event_factor(clean):
    """Evidence for the Orion July-Aug 2027 shutdown: the closest past analogue is the
    Nexon Motor Group Europe plant stoppage (Oct-Nov 2023). Factor = demand during it
    vs the same series' average of the 6 months before."""
    nexon = clean[(clean["Customer_Name"] == "Nexon Motor Group") & (clean["Region"] == "Europe")]
    monthly = nexon.groupby("Date")["Demand"].sum()
    during = monthly.reindex(["2023-10", "2023-11"]).mean()
    before = monthly.reindex(pd.period_range("2023-04", "2023-09", freq="M").astype(str)).mean()
    return float(during / before) if before else 1.0


def apply_business_rules(fc, series_info, clean, sku_master):
    fc = fc.copy()
    fc["Adjustment"] = ""
    master = sku_master.set_index("SKU_ID")

    # 1. No sales after EOL (rule 5).
    eol = fc["SKU_ID"].map(master["EOL_Date"])
    after = eol.notna() & (fc["Date"] > eol)
    for c in ["P10", "P50", "P90"]:
        fc.loc[after, c] = 0
    fc.loc[after, "Adjustment"] = "Zero after EOL " + eol[after]

    # 2. New SKUs: no history -> take the predecessor's model forecast (demand migrates
    #    from old part to new part), shaped by the ramp-up curve seen in past launches.
    curve, n_launch = ramp_up_curve(clean, sku_master)
    new_skus = master[master["Lifecycle_Status"] == "Planned Launch"]
    for sku, info in new_skus.iterrows():
        pred = info["Replaces_SKU"]
        for region in fc.loc[fc["SKU_ID"] == sku, "Region"].unique():
            mask = (fc["SKU_ID"] == sku) & (fc["Region"] == region)
            src = fc[(fc["SKU_ID"] == pred) & (fc["Region"] == region)].set_index("Date")
            if src.empty:
                src = fc[fc["SKU_ID"] == pred].groupby("Date")[["Raw_P10", "Raw_P50", "Raw_P90"]].mean()
            for i in fc.index[mask]:
                d = fc.at[i, "Date"]
                k = IDX[d] - IDX[info["Launch_Date"]] + 1
                if k < 1:
                    fc.loc[i, ["P10", "P50", "P90"]] = 0
                    fc.at[i, "Adjustment"] = "Zero before launch"
                    continue
                ramp = curve.get(k, 1.0)
                for c in ["P10", "P50", "P90"]:
                    fc.at[i, c] = src.at[d, "Raw_" + c] * ramp if d in src.index else 0
                fc.at[i, "Adjustment"] = f"New SKU: predecessor {pred} forecast x ramp {ramp:.2f} (month {k})"

    # 3. Orion Driveline North America shutdown Jul-Aug 2027 (events calendar).
    factor = customer_event_factor(clean)
    orion = (fc["Customer_Name"] == "Orion Driveline") & (fc["Region"] == "North America") & \
            fc["Date"].isin(["2027-07", "2027-08"])
    for c in ["P10", "P50", "P90"]:
        fc.loc[orion, c] = fc.loc[orion, c] * factor
    fc.loc[orion, "Adjustment"] = f"Orion shutdown: x{factor:.2f} (from Nexon 2023 stoppage)"

    # 4. Keep the interval ordered and non-negative.
    vals = np.sort(fc[["P10", "P50", "P90"]].clip(lower=0).to_numpy(), axis=1)
    fc[["P10", "P50", "P90"]] = vals
    return fc, {"ramp_curve": curve, "launches_used": n_launch, "orion_factor": factor,
                "orion_rows": int(orion.sum()), "eol_rows_zeroed": int(after.sum())}


# ---------------------------------------------------------------- main
def run():
    config.make_dirs()
    print("Forecasting...")
    clean = pd.read_csv(config.PROCESSED_DIR / "clean_train.csv")
    macro = pd.read_csv(config.PROCESSED_DIR / "clean_macro.csv").set_index("Date").reindex(MONTHS).reset_index()
    test = pd.read_csv(config.RAW_DIR / config.RAW_FILES["test"])
    sku_master = pd.read_csv(config.RAW_DIR / config.RAW_FILES["sku_master"])
    events = pd.read_csv(config.RAW_DIR / config.RAW_FILES["events"])
    price_rise = {}
    for _, e in events[events["Description"].str.contains("Annual list-price", na=False)].iterrows():
        price_rise[int(e["Start_Date"][:4])] = float(pd.Series(e["Description"]).str.extract(r"(\d+(?:\.\d+)?)%")[0].iloc[0])

    series, y_model, y_true = build_panel(clean, test, sku_master)

    # ---- backtest
    bt = backtest(series, y_model, y_true, macro, price_rise)
    overall, by_dim, best = score_backtest(bt)
    print(overall.round(2).to_string(index=False))
    print(f"  best model on backtest WAPE: {best}")
    overall.to_csv(config.REPORTS_DIR / "backtest_overall.csv", index=False)
    by_dim.to_csv(config.REPORTS_DIR / "backtest_by_dimension.csv", index=False)
    bt[["Origin", "Date", "SKU_ID", "Region", "Product_Family", "h", "actual", "Seasonal_Naive",
        "Moving_Avg_12", "LightGBM_Tweedie", "LightGBM_Median"]].to_csv(
        config.REPORTS_DIR / "backtest_predictions.csv", index=False)

    # ---- final models on all history, standing at 2026-10
    print("  training final models ...")
    train = training_set(series, y_model, macro, price_rise, cutoff=LAST_HIST)
    point_obj = ("quantile", 0.5) if best == "LightGBM_Median" else ("tweedie", None)
    m_point = fit(train, *point_obj)
    m_p10 = fit(train, "quantile", 0.1)
    m_p90 = fit(train, "quantile", 0.9)
    imp = pd.DataFrame({"Feature": FEATURES, "Importance": m_point.booster_.feature_importance("gain")})
    imp.sort_values("Importance", ascending=False).to_csv(config.REPORTS_DIR / "feature_importance.csv", index=False)

    f = make_features(LAST_HIST, series, y_model, macro, price_rise)
    f["Raw_P50"] = m_point.predict(f[FEATURES]).clip(0)
    f["Raw_P10"] = m_p10.predict(f[FEATURES]).clip(0)
    f["Raw_P90"] = m_p90.predict(f[FEATURES]).clip(0)
    pmi_scenarios(f, m_point, series)  # before Region is overwritten with plain text below
    f["Seasonal_Naive"], f["Moving_Avg_12"] = baselines(f)
    f["Date"] = [MONTHS[t] for t in f["t"]]
    for c in ["SKU_ID", "Region", "Customer_Name"]:
        f[c] = series[c].to_numpy()[f["row"]]
    keep = ["Date", "SKU_ID", "Region", "h", "Raw_P10", "Raw_P50", "Raw_P90", "Seasonal_Naive", "Moving_Avg_12"]

    fc = test.merge(f[keep], on=config.KEYS, how="left")
    for c in ["P10", "P50", "P90"]:
        fc[c] = fc["Raw_" + c].fillna(0)
    fc["Model"] = best
    fc, rule_info = apply_business_rules(fc, series, clean, sku_master)
    print(f"  business rules: {rule_info}")

    fc.to_csv(config.FORECAST_DIR / "forecast_detailed.csv", index=False)
    sub = fc[config.KEYS].copy()
    sub["Units_Sold_Forecast"] = fc["P50"].round().astype(int)
    validate_submission(sub, test)
    sub.to_csv(config.SUBMISSION_DIR / "submission.csv", index=False)
    print(f"  submission saved: {len(sub):,} rows -> {config.SUBMISSION_DIR / 'submission.csv'}")


def pmi_scenarios(f, model, series, shifts=(-5, -3, -1, 1, 3)):
    """What-if: move manufacturing PMI by a few points in the forecast window and
    re-run the SAME trained model. Only months whose (lagged) PMI lies in the future
    are shifted; PMI already observed (Sep/Oct 2026) stays as it was.
    Output is a model-based estimate, not a prediction of what PMI will do."""
    base = f[["t", "Raw_P50"]].copy()
    base["Product_Family"] = series["Product_Family"].astype(str).to_numpy()[f["row"]]
    base["Region"] = series["Region"].to_numpy()[f["row"]]
    future = (f["t"] - MACRO_LAG) > LAST_HIST
    rows = []
    for shift in shifts:
        shifted = f.copy()
        shifted.loc[future, "ISM_Manufacturing_PMI"] += shift
        base["Scenario"] = model.predict(shifted[FEATURES]).clip(0)
        g = base.groupby(["Product_Family", "Region", "t"])[["Raw_P50", "Scenario"]].sum().reset_index()
        g["PMI_Shift"] = shift
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    out["Date"] = [MONTHS[t] for t in out["t"]]
    out = out.rename(columns={"Raw_P50": "Base_P50", "Scenario": "Scenario_P50"}).drop(columns="t")
    out.to_csv(config.FORECAST_DIR / "scenario_pmi.csv", index=False)
    total = out.groupby("PMI_Shift")[["Base_P50", "Scenario_P50"]].sum()
    print("  PMI what-if, total change %:", (100 * (total["Scenario_P50"] / total["Base_P50"] - 1)).round(2).to_dict())


def validate_submission(sub, test):
    """Fail loudly instead of submitting a broken file."""
    assert len(sub) == len(test), "Row count differs from test.csv"
    assert not sub.duplicated(config.KEYS).any(), "Duplicate keys"
    assert sub["Units_Sold_Forecast"].notna().all(), "Blank forecasts"
    assert (sub["Units_Sold_Forecast"] >= 0).all(), "Negative forecasts"
    assert sub.merge(test[config.KEYS], on=config.KEYS).shape[0] == len(test), "Keys do not match test.csv"
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"], "Wrong columns"


if __name__ == "__main__":
    run()

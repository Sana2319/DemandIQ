"""
DemandIQ - Planning Control Tower (Streamlit).
Reads ONLY pipeline outputs (no typed-in numbers). Run:  streamlit run dashboard/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

st.set_page_config(page_title="DemandIQ Control Tower", page_icon="📦", layout="wide")
HIST_COLOR, FC_COLOR, BAND = "#1f4e79", "#e07b00", "rgba(224,123,0,0.18)"


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    hist = pd.read_csv(config.PROCESSED_DIR / "clean_train.csv")
    fc = pd.read_csv(config.FORECAST_DIR / "forecast_detailed.csv")
    master = pd.read_csv(config.RAW_DIR / config.RAW_FILES["sku_master"])
    reg = pd.read_csv(config.REPORTS_DIR / "anomaly_register.csv")
    dq = pd.read_csv(config.REPORTS_DIR / "data_quality_report.csv")
    bt_all = pd.read_csv(config.REPORTS_DIR / "backtest_overall.csv")
    bt_dim = pd.read_csv(config.REPORTS_DIR / "backtest_by_dimension.csv")
    imp = pd.read_csv(config.REPORTS_DIR / "feature_importance.csv")
    rel = pd.read_csv(config.REPORTS_DIR / "demand_reliability.csv")
    expl = pd.read_csv(config.REPORTS_DIR / "forecast_explanations.csv")
    scen = pd.read_csv(config.FORECAST_DIR / "scenario_pmi.csv")
    leadlag = pd.read_csv(config.REPORTS_DIR / "macro_lead_lag.csv")
    with open(config.REPORTS_DIR / "data_quality_summary.json") as f:
        summary = json.load(f)

    # Forecast revenue = units x latest 2026 USD price x announced Jan price rises (events calendar).
    price26 = hist[hist["Date"] >= "2026-01"].groupby("SKU_ID")["Unit_Price_USD"].median()
    rise = {"2026": 1.0, "2027": 1.045, "2028": 1.045 * 1.04}
    fc["Unit_Price_USD"] = fc["SKU_ID"].map(price26).fillna(fc["SKU_ID"].map(
        hist.groupby("SKU_ID")["Unit_Price_USD"].median())) * fc["Date"].str[:4].map(rise)
    fc["Revenue_P50"] = fc["P50"] * fc["Unit_Price_USD"]

    # Attach business attributes to the anomaly register so the shared filters work on it.
    attrs = hist[config.KEYS + ["Product_Family", "Sales_Channel", "Customer_Name"]]
    reg = reg.drop(columns=[c for c in ["Product_Family"] if c in reg.columns]).merge(attrs, on=config.KEYS, how="left")
    rel = rel.merge(hist[config.KEYS + ["Sales_Channel", "Customer_Name"]], on=config.KEYS, how="left")
    return hist, fc, master, reg, dq, bt_all, bt_dim, imp, summary, rel, expl, scen, leadlag


try:
    hist, fc, master, reg, dq, bt_all, bt_dim, imp, summary, rel, expl, scen, leadlag = load()
except FileNotFoundError:
    st.error("Pipeline outputs not found. Run `python run_pipeline.py` first.")
    st.stop()


# ---------------------------------------------------------------- shared filters
st.sidebar.title("📦 DemandIQ")
st.sidebar.caption("Celeris Automobili Industrial · Planning Control Tower")


def pick(label, options):
    return st.sidebar.multiselect(label, sorted(options), placeholder="All")


f_family = pick("Product family", hist["Product_Family"].unique())
sku_pool = fc if not f_family else fc[fc["Product_Family"].isin(f_family)]
f_sku = pick("SKU", sku_pool["SKU_ID"].unique())
f_region = pick("Region", hist["Region"].unique())
f_channel = pick("Sales channel", hist["Sales_Channel"].unique())
f_customer = pick("Customer", hist["Customer_Name"].dropna().unique())


def apply_filters(df):
    for col, chosen in [("Product_Family", f_family), ("SKU_ID", f_sku), ("Region", f_region),
                        ("Sales_Channel", f_channel), ("Customer_Name", f_customer)]:
        if chosen and col in df.columns:
            df = df[df[col].isin(chosen)]
    return df


H, F, R = apply_filters(hist), apply_filters(fc), apply_filters(reg)
REL, EXPL = apply_filters(rel), apply_filters(expl)
SCEN = scen
for col, chosen in [("Product_Family", f_family), ("Region", f_region)]:
    if chosen:
        SCEN = SCEN[SCEN[col].isin(chosen)]
st.sidebar.markdown(f"**{H.groupby(['SKU_ID', 'Region']).ngroups:,}** series selected")


def timeline(h_col, f_cols, title, y_label):
    """History and forecast on ONE continuous timeline, forecast clearly marked."""
    hm = H.groupby("Date")[h_col].sum().reset_index()
    fm = F.groupby("Date")[f_cols].sum().reset_index()
    fig = go.Figure()
    if len(f_cols) == 3:
        fig.add_trace(go.Scatter(x=fm["Date"], y=fm[f_cols[2]], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fm["Date"], y=fm[f_cols[0]], fill="tonexty", fillcolor=BAND,
                                 line=dict(width=0), name="P10–P90 range"))
    fig.add_trace(go.Scatter(x=hm["Date"], y=hm[h_col], name="History", line=dict(color=HIST_COLOR, width=2)))
    mid = f_cols[1] if len(f_cols) == 3 else f_cols[0]
    fig.add_trace(go.Scatter(x=fm["Date"], y=fm[mid], name="Forecast (P50)", line=dict(color=FC_COLOR, width=2, dash="dash")))
    fig.add_vline(x=config.FORECAST_START, line_dash="dot", line_color="grey")
    fig.add_annotation(x=config.FORECAST_START, y=1, yref="paper", text="Forecast →", showarrow=False, xanchor="left")
    fig.update_layout(title=title, yaxis_title=y_label, height=380, hovermode="x unified",
                      margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.15))
    return fig


tabs = st.tabs(["Executive overview", "Data health", "Demand explorer", "Anomaly monitor",
                "Forecast & accuracy", "Why this forecast? (exceptions)", "What-if & macro drivers",
                "Lifecycle", "Stockouts & lost sales"])

# ---------------------------------------------------------------- 1. Executive overview
with tabs[0]:
    st.header("Executive overview")
    last12 = H[H["Date"] > "2025-10"]["Demand"].sum()
    prev19 = H[H["Date"] >= "2025-04"]["Demand"].sum()
    fc19 = F["P50"].sum()
    best = bt_all.sort_values("WAPE_%").iloc[0]
    c = st.columns(4)
    c[0].metric("Demand, last 12 months", f"{last12:,.0f} units")
    c[1].metric("Forecast, next 19 months (P50)", f"{fc19:,.0f} units",
                f"{100 * (fc19 / prev19 - 1):+.1f}% vs last 19 months" if prev19 else None)
    c[2].metric("Forecast revenue, 19 months", f"${F['Revenue_P50'].sum() / 1e6:,.1f} M")
    c[3].metric("Backtest WAPE (best model)", f"{best['WAPE_%']:.1f}%", f"bias {best['Bias_%']:+.1f}%", delta_color="off")
    a, b = st.columns(2)
    a.plotly_chart(timeline("Demand", ["P10", "P50", "P90"], "Units: history → forecast", "Units"), use_container_width=True)
    b.plotly_chart(timeline("Revenue_USD", ["Revenue_P50"], "Revenue (USD): history → forecast", "USD"), use_container_width=True)
    st.subheader("Forecast mix (19 months)")
    m = st.columns(3)
    for col, dim in zip(m, ["Product_Family", "Region", "Sales_Channel"]):
        mix = F.groupby(dim)["P50"].sum().reset_index()
        col.plotly_chart(px.pie(mix, names=dim, values="P50", hole=0.5, title=dim.replace("_", " ")).update_layout(
            height=320, margin=dict(t=40, b=0), showlegend=True, legend=dict(font=dict(size=10))), use_container_width=True)

# ---------------------------------------------------------------- 2. Data health
with tabs[1]:
    st.header("Data health")
    ba = pd.DataFrame(summary["before_after"], index=["Before", "After"]).T
    st.subheader("Before vs after cleaning")
    st.dataframe(ba, use_container_width=True)
    shown = dq[dq["Rows_Affected"] > 0]
    fig = px.bar(shown.sort_values("Rows_Affected"), x="Rows_Affected", y="Issue_Type", color="File",
                 orientation="h", log_x=True, title="Issues found, by type and file (log scale)")
    st.plotly_chart(fig.update_layout(height=650), use_container_width=True)
    st.dataframe(dq, use_container_width=True, hide_index=True)

    st.subheader("Can we trust each month of demand?")
    st.caption("Every Date-SKU-Region row gets one reliability label. Only 'Reliable' rows are used as-is; "
               "the others were corrected, restored or flagged.")
    REL_COLORS = {"Reliable": "#2e7d32", "Supply-constrained": "#e07b00", "Corrected error": "#1f4e79",
                  "Unusual but explained": "#7b1fa2", "Needs review": "#c62828"}
    counts = REL["Reliability"].value_counts()
    cols = st.columns(len(REL_COLORS))
    for col, label in zip(cols, REL_COLORS):
        col.metric(label, f"{counts.get(label, 0):,}")
    flagged = REL[REL["Reliability"] != "Reliable"].groupby(["Date", "Reliability"]).size().reset_index(name="Rows")
    st.plotly_chart(px.bar(flagged, x="Date", y="Rows", color="Reliability", color_discrete_map=REL_COLORS,
                           title="Months that are not plain 'Reliable', over time"), use_container_width=True)
    st.dataframe(REL[REL["Reliability"] != "Reliable"].sort_values("Date")[
        ["Date", "SKU_ID", "Region", "Units_Sold", "Demand", "Reliability", "Reliability_Reason"]],
        use_container_width=True, hide_index=True, height=300)

# ---------------------------------------------------------------- 3. Demand explorer
with tabs[2]:
    st.header("Demand explorer")
    st.caption("Drill down with the sidebar: family → SKU → region → customer.")
    monthly = H.groupby("Date")[["Units_Sold", "Demand"]].sum().reset_index()
    fig = go.Figure([go.Scatter(x=monthly["Date"], y=monthly["Units_Sold"], name="Shipped (Units_Sold)", line=dict(color="#9aa5b1")),
                     go.Scatter(x=monthly["Date"], y=monthly["Demand"], name="Unconstrained demand", line=dict(color=HIST_COLOR))])
    st.plotly_chart(fig.update_layout(title="Shipped vs unconstrained demand", height=360, hovermode="x unified"),
                    use_container_width=True)
    a, b = st.columns(2)
    season = H.assign(Month=H["Date"].str[5:].astype(int)).groupby(["Date", "Month"])["Demand"].sum().reset_index()
    season = season.groupby("Month")["Demand"].mean().reset_index()
    a.plotly_chart(px.bar(season, x="Month", y="Demand", title="Seasonality: average demand by month"), use_container_width=True)
    zeros = H.groupby("Date").apply(lambda g: 100 * (g["Demand"] == 0).mean(), include_groups=False).reset_index(name="Zero %")
    b.plotly_chart(px.line(zeros, x="Date", y="Zero %", title="Share of series with a zero (no-order) month"), use_container_width=True)
    top = H.groupby(["Product_Family", "SKU_ID", "Region", "Customer_Name"])["Demand"].sum().reset_index()
    st.plotly_chart(px.treemap(top, path=["Product_Family", "SKU_ID", "Region", "Customer_Name"], values="Demand",
                               title="Where demand comes from (click to drill down)").update_layout(height=500),
                    use_container_width=True)
    life = master[master["SKU_ID"].isin(H["SKU_ID"].unique()) | master["SKU_ID"].isin(F["SKU_ID"].unique())]
    st.subheader("Lifecycle of selected SKUs")
    st.dataframe(life[["SKU_ID", "SKU_Description", "Powertrain_Application", "Launch_Date", "EOL_Date",
                       "Replaces_SKU", "Lifecycle_Status"]], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- 4. Anomaly monitor
with tabs[3]:
    st.header("Anomaly monitor")
    kinds = st.multiselect("Anomaly types", sorted(R["Anomaly_Type"].unique()), default=sorted(R["Anomaly_Type"].unique()))
    RR = R[R["Anomaly_Type"].isin(kinds)]
    c = st.columns(3)
    c[0].metric("Data errors fixed", f"{(RR['Category'] == 'Data error').sum():,}")
    c[1].metric("Real events kept", f"{((RR['Category'] != 'Data error') & (RR['Review_Status'] == 'Explained')).sum():,}")
    c[2].metric("Need planner review", f"{(RR['Review_Status'] == 'Needs review').sum():,}")
    monthly = H.groupby("Date")["Demand"].sum().reset_index()
    pts = RR[RR["Category"] != "Data error"].groupby(["Date", "Anomaly_Type"]).size().reset_index(name="Points")
    pts = pts.merge(monthly, on="Date")
    fig = go.Figure(go.Scatter(x=monthly["Date"], y=monthly["Demand"], name="Demand", line=dict(color=HIST_COLOR)))
    for kind, g in pts.groupby("Anomaly_Type"):
        fig.add_trace(go.Scatter(x=g["Date"], y=g["Demand"], mode="markers", name=kind,
                                 marker=dict(size=6 + 2 * g["Points"].clip(upper=8)), text=g["Points"].astype(str) + " series"))
    st.plotly_chart(fig.update_layout(title="Flagged demand points on the time series", height=400), use_container_width=True)
    st.dataframe(RR[["Date", "SKU_ID", "Region", "Customer_Name", "Category", "Anomaly_Type", "Original_Value",
                     "Final_Value", "Observed_Evidence", "Reason", "Action_Taken", "Review_Status"]]
                 .sort_values("Date"), use_container_width=True, hide_index=True, height=400)

# ---------------------------------------------------------------- 5. Forecast & accuracy
with tabs[4]:
    st.header("Forecast & accuracy")
    st.plotly_chart(timeline("Demand", ["P10", "P50", "P90"], "History and 19-month forecast with P10–P90 range", "Units"),
                    use_container_width=True)
    st.subheader("Backtest (rolling origin: 2023-10 and 2024-10, 19-month horizon)")
    st.dataframe(bt_all.round(2), use_container_width=True, hide_index=True)
    models = st.multiselect("Models", bt_all["Model"].tolist(), default=bt_all["Model"].tolist())
    for dim, label in [("Product_Family", "family"), ("Region", "region"), ("h", "horizon (months ahead)")]:
        d = bt_dim[(bt_dim["Dimension"] == dim) & bt_dim["Model"].isin(models)].copy()
        a, b = st.columns(2)
        if dim == "h":
            d["Value"] = d["Value"].astype(int)
            a.plotly_chart(px.line(d.sort_values("Value"), x="Value", y="WAPE_%", color="Model", title=f"WAPE by {label}"), use_container_width=True)
            b.plotly_chart(px.line(d.sort_values("Value"), x="Value", y="Bias_%", color="Model", title=f"Bias by {label}"), use_container_width=True)
        else:
            a.plotly_chart(px.bar(d, x="Value", y="WAPE_%", color="Model", barmode="group", title=f"WAPE by {label}"), use_container_width=True)
            b.plotly_chart(px.bar(d, x="Value", y="Bias_%", color="Model", barmode="group", title=f"Bias by {label}"), use_container_width=True)
    st.plotly_chart(px.bar(imp.head(15).iloc[::-1], x="Importance", y="Feature", orientation="h",
                           title="What drives the forecast (LightGBM feature importance)"), use_container_width=True)

# ---------------------------------------------------------------- Why this forecast? (exceptions)
with tabs[5]:
    st.header("Why this forecast? Exceptions for planners")
    st.caption("Reasons are computed from history, the forecast and business rules. They describe what the "
               "data shows; they do not prove cause.")
    if len(EXPL) == 1 or (f_sku and len(f_sku) == 1 and f_region and len(f_region) == 1):
        r = EXPL.iloc[0]
        st.subheader(f"{r['SKU_ID']} · {r['Region']} · {r['Customer_Name']}")
        c = st.columns(3)
        c[0].metric("Last 12 months", f"{r['Last_12m_Demand']:,.0f}" if pd.notna(r["Last_12m_Demand"]) else "–")
        c[1].metric("Next 12 months (P50)", f"{r['Next_12m_P50']:,.0f}")
        c[2].metric("P10 – P90", f"{r['Next_12m_P10']:,.0f} – {r['Next_12m_P90']:,.0f}")
        st.markdown("**Why:**\n" + "\n".join(f"- {x}" for x in r["Reasons"].split(" | ")))
        if isinstance(r["Actions"], str) and r["Actions"]:
            st.markdown("**Suggested actions:**\n" + "\n".join(f"- {x}" for x in r["Actions"].split(" | ")))
    else:
        st.info("Tip: pick one SKU and one region in the sidebar to see a single series explained.")
    only = st.toggle("Show only series that need attention", value=True)
    view = EXPL[EXPL["Needs_Attention"]] if only else EXPL
    st.metric("Series in this list", f"{len(view):,} of {len(EXPL):,}")
    st.dataframe(view[["SKU_ID", "Region", "Product_Family", "Customer_Name", "Last_12m_Demand", "Next_12m_P50",
                       "Change_%", "Reasons", "Actions", "Priority_Score"]].round(0),
                 use_container_width=True, hide_index=True, height=450)
    st.download_button("Download this list (CSV)", view.to_csv(index=False), "planner_exceptions.csv")
    st.download_button("Download full forecast (CSV)", F.to_csv(index=False), "forecast.csv")

# ---------------------------------------------------------------- What-if & macro drivers
with tabs[6]:
    st.header("What-if: manufacturing PMI")
    st.caption("Model-based scenario: PMI is moved in the forecast window and the same trained model is re-run. "
               "This is an estimate of sensitivity, not a prediction of what PMI will do.")
    shift = st.select_slider("Change in PMI (points)", options=sorted(scen["PMI_Shift"].unique()), value=-3)
    sc = SCEN[SCEN["PMI_Shift"] == shift]
    tot = sc.groupby("Date")[["Base_P50", "Scenario_P50"]].sum().reset_index()
    base_sum, scen_sum = tot["Base_P50"].sum(), tot["Scenario_P50"].sum()
    st.metric("19-month demand under this scenario", f"{scen_sum:,.0f} units",
              f"{100 * (scen_sum / base_sum - 1):+.1f}% vs base model forecast")
    fig = go.Figure([go.Scatter(x=tot["Date"], y=tot["Base_P50"], name="Base model forecast", line=dict(color=FC_COLOR)),
                     go.Scatter(x=tot["Date"], y=tot["Scenario_P50"], name=f"PMI {shift:+d} scenario",
                                line=dict(color="#c62828", dash="dash"))])
    st.plotly_chart(fig.update_layout(height=340, hovermode="x unified"), use_container_width=True)
    by_fam = sc.groupby("Product_Family")[["Base_P50", "Scenario_P50"]].sum()
    by_fam["Change_%"] = 100 * (by_fam["Scenario_P50"] / by_fam["Base_P50"] - 1)
    st.plotly_chart(px.bar(by_fam.reset_index().sort_values("Change_%"), x="Change_%", y="Product_Family",
                           orientation="h", title="Which families are most sensitive"), use_container_width=True)

    st.header("Macro lead/lag: which indicator moves with which family")
    st.caption("Correlation of each family's year-over-year demand growth with each indicator, shifted 0-6 months "
               "earlier (2021 onwards). Correlation is not causation.")
    best = leadlag.loc[leadlag.groupby(["Product_Family", "Indicator"])["Correlation"].apply(lambda s: s.abs().idxmax())]
    heat = best.pivot(index="Product_Family", columns="Indicator", values="Correlation")
    lags = best.pivot(index="Product_Family", columns="Indicator", values="Lag_Months")
    text = heat.round(2).astype(str) + "<br>lag " + lags.astype(int).astype(str)
    fig = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index, text=text.values, texttemplate="%{text}",
                               colorscale="RdBu", zmid=0, zmin=-1, zmax=1))
    st.plotly_chart(fig.update_layout(height=420, margin=dict(l=10, r=10)), use_container_width=True)

# ---------------------------------------------------------------- optional: Lifecycle
with tabs[7]:
    st.header("Lifecycle: EOL and new launches")
    pairs = master[master["Lifecycle_Status"] == "Planned Launch"][["SKU_ID", "Replaces_SKU", "Launch_Date"]]
    for _, p in pairs.iterrows():
        both = fc[fc["SKU_ID"].isin([p["SKU_ID"], p["Replaces_SKU"]])].groupby(["Date", "SKU_ID"])["P50"].sum().reset_index()
        st.plotly_chart(px.line(both, x="Date", y="P50", color="SKU_ID",
                                title=f"{p['Replaces_SKU']} (EOL) → {p['SKU_ID']} (launch {p['Launch_Date']})").update_layout(height=300),
                        use_container_width=True)
    adj = F[F["Adjustment"].fillna("") != ""]
    st.subheader("Business-rule adjustments applied")
    st.dataframe(adj[["Date", "SKU_ID", "Region", "Raw_P50", "P50", "Adjustment"]], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- optional: Stockouts
with tabs[8]:
    st.header("Stockouts & lost sales")
    so = H[H["Stockout"]]
    c = st.columns(3)
    c[0].metric("Stockout months", f"{len(so):,}")
    c[1].metric("Hidden demand restored", f"{(so['Demand'] - so['Units_Sold']).sum():,.0f} units")
    c[2].metric("Lost units (never shipped)", f"{so['Lost_Units'].sum():,.0f}")
    by = so.groupby(["Date", "Reason"])["Lost_Units"].sum().reset_index()
    st.plotly_chart(px.bar(by, x="Date", y="Lost_Units", color="Reason", title="Lost units by cause"), use_container_width=True)


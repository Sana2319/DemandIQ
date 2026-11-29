# Decision log

Each entry: problem → choice → why → alternatives → limitation → evidence.

### 1. Read raw files as text
- **Problem:** pandas silently turns `"NA"` (North America) into a blank and `"4,400"` into NaN.
- **Choice:** load everything with `dtype=str`, convert deliberately.
- **Evidence:** 207 Region values of `"NA"` would otherwise be lost.

### 2. Price errors: evidence by pattern, not one threshold
- **Problem:** ~2,200 prices disagree with the SKU's normal price.
- **Choice:** reference price = SKU-year median (rule 4), after removing the 6% Jul–Dec 2022 surcharge. Each error is named by its ratio.
- **Why:** the ratios cluster: ~100× (cents as dollars), 0.86–0.89× only in Europe (EUR as USD), exactly 10× only in India, 0 on a sale.
- **Alternative:** flag anything >10% off. Rejected: it flagged 37,000 rows, mostly zero-price no-order months and the real surcharge.

### 3. Units: trust revenue ÷ price when units are an exact multiple
- **Evidence:** 368 rows where units × price is exactly 10× or 100× revenue. Dashes all have revenue 0. Negatives are the size of normal orders (median 1.1×), so sign errors, not returns.
- **Limitation:** a real order that happens to be exactly 10× is impossible to tell apart; none looked plausible.

### 4. Unconstrained demand from the stockout file
- **Choice:** Demand = Requested_Units in the 5,799 known stockout months.
- **Evidence:** Shipped_Units equals Units_Sold in 99% of them, confirming the join. +95k units restored.
- **Limitation:** the file is incomplete, so some shortages (e.g. 2021–22 chips) remain uncorrected.

### 5. Anomalies: per-series robust z-score on non-zero months
- **Why:** customers order monthly, bi-monthly or quarterly, so a quarterly order looks like a spike against a median that includes zeros.
- **Alternative:** global IQR. Rejected: one threshold cannot fit series from 5 to 500 units.
- **Choice for unexplained spikes:** keep in history, cap only in the training target.

### 6. Direct multi-horizon global LightGBM
- **Why direct:** a recursive model feeds its own errors back for 19 steps; direct asks "what is demand h months after the origin" using only origin-time data, so leakage is impossible by construction.
- **Why global:** 3,068 short series; one model shares seasonality and price-rise behaviour across them.
- **Evidence:** backtest WAPE 29.6% vs 36.9% (seasonal naive) and 49.8% (moving average).

### 7. Tweedie over median loss
- **Evidence:** same WAPE (29.6 vs 29.6) but bias −3.4% vs −8.4%. Systematic under-forecasting causes stockouts, so lower bias wins a near-tie.

### 8. New SKUs: predecessor × measured ramp-up
- **Evidence:** 132 launches inside the history give the ramp (month 1 ≈ 16% of mature demand, month 6 ≈ 79%).
- **Limitation:** assumes the successor inherits the predecessor's customers.

### 9. Orion shutdown factor from an analogue
- **Choice:** ×0.24 in Jul–Aug 2027, from the Nexon Europe plant stoppage (Oct–Nov 2023).
- **Limitation:** one analogue event; a strike and a retooling are similar (plant not buying) but not identical.

### 10. Explanations are rule-based, not SHAP
- **Why:** every reason quotes a number a planner can check (growth vs last year, peak month, EOL date, stockout count). SHAP shows model contributions but is hard to explain and does not prove cause either.
- **Found while testing:** +647% "growth" on SKUs launched in 2026 was a ramp-up artefact (3–7 months of history). Those now get a launch-specific reason instead.

### 11. PMI what-if by re-running the model
- **Choice:** shift PMI in the forecast window, keep everything else, re-predict.
- **Evidence:** −3 points → about −4.4% total demand; effect is monotonic.
- **Limitation:** moves PMI alone, while in reality orders and production indices move with it.

### 12. Macro lead/lag by correlation of YoY growth
- **Evidence:** Hydraulic Systems vs PMI 0.78; Brake & Safety vs auto production 0.71.
- **Limitation:** correlation, 2021+ only (to avoid the 2020 lockdown base effect dominating).

# DashMetrics

> A production-grade DoorDash analytics simulation — A/B testing, causal inference, SQL analytics, OKR reporting, and AI-assisted workflows.

---

## Project structure

```
dashmetrics/
├── pipelines/
│   └── generate_data.py       # Module 1 — synthetic data generator
├── sql/                       # Module 2 — analytics queries
├── notebooks/                 # Modules 3 & 4 — A/B testing, causal inference
├── data/                      # Generated parquet files (gitignored)
├── dashmetrics.duckdb         # Local analytical database (gitignored)
├── app.py                     # Module 5 — Streamlit dashboard
└── requirements.txt
```

## Data model

| Table | Rows (approx) | Description |
|---|---|---|
| `dim_markets` | 13 | US city markets with lat/lon, timezone, radius |
| `dim_restaurants` | 8,000 | Restaurants with tier, cuisine, ratings, prep times |
| `dim_customers` | 200,000 | Customers with segment, LTV band, DashPass status |
| `dim_dashers` | 25,000 | Dashers with performance tier, vehicle, acceptance rate |
| `fact_orders` | ~1,000,000 | Orders with financials, timing, weather, experiment group |
| `fact_support_tickets` | ~100,000 | Tickets with category, CSAT, resolution time, AI flag |

## Realism features

- **Time patterns** — lunch & dinner demand peaks, weekend lift, Q4 holiday ramp
- **Weather** — per-market seasonal conditions affecting delivery times & cancellations
- **Geography** — real US city centroids, haversine distance, delivery zone sampling
- **Restaurant tiers** — QSR / fast casual / casual dining / ghost kitchen / premium
- **Dasher behavior** — performance tiers driving acceptance rate, completion, ratings
- **Customer segments** — new / growing / loyal / at-risk / churned with LTV bands
- **Support tickets** — 8 categories, resolution flows, CSAT, recontact rate
- **Data quality** — nulls, duplicates (~0.3%), clock skew on timestamps

## A/B experiment

An experiment (`ai_suggested_response_v1`) is baked into the data, starting 2 weeks into the simulation window. Treatment group receives AI-assisted support responses — 28% faster resolution, higher CSAT, lower recontact rate. Used in Module 3.

## Quickstart

```bash
pip install -r requirements.txt
python pipelines/generate_data.py
```

Takes ~10–15 minutes for 1M orders. Outputs parquet files + `dashmetrics.duckdb`.

## Modules

| Module | Topic | Status |
|---|---|---|
| 1 | Synthetic data generation | Done |
| 2 | SQL analytics & OKR reporting | Up next |
| 3 | A/B testing & experimentation | Pending |
| 4 | Causal inference | Pending |
| 5 | AI in the workflow | Pending |

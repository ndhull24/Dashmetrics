"""
DashMetrics — OKR Report
========================
Prints a formatted weekly OKR snapshot directly from dashmetrics.duckdb.
Run from the dashmetrics/ root:

    python pipelines/okr_report.py
    python pipelines/okr_report.py --week 2024-12-16
"""

import argparse
import os
import duckdb

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashmetrics.duckdb")


def run(con, sql, params=None):
    return con.execute(sql, params or []).df()


def section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


def fmt(val, fmt_str):
    try:
        return format(val, fmt_str)
    except Exception:
        return str(val)


def print_okr(con, week: str):

    # ── Resolve week ──────────────────────────────────────────────────────
    if week == "latest":
        row = con.execute("""
            SELECT max(date_trunc('week', placed_at))::DATE FROM fact_orders
        """).fetchone()
        week_start = str(row[0])
    else:
        week_start = week

    print(f"\n{'='*60}")
    print(f"  DASHMETRICS — WEEKLY OKR SNAPSHOT")
    print(f"  Week of {week_start}")
    print(f"{'='*60}")

    # ── Orders KPIs ───────────────────────────────────────────────────────
    section("Orders & GMV")
    o = run(con, f"""
        SELECT
            count(*)                                                       AS total_orders,
            count(*) FILTER (WHERE status = 'delivered')                   AS delivered,
            count(*) FILTER (WHERE status = 'cancelled')                   AS cancelled,
            round(count(*) FILTER (WHERE status='cancelled')*100.0
                  /count(*), 1)                                            AS cancel_rate,
            round(sum(total_usd) FILTER (WHERE status='delivered'), 0)     AS gmv,
            round(avg(total_usd) FILTER (WHERE status='delivered'), 2)     AS aov,
            count(DISTINCT customer_id) FILTER (WHERE status='delivered')  AS wac
        FROM fact_orders
        WHERE date_trunc('week', placed_at)::DATE = '{week_start}'
    """)
    if o.empty or o["total_orders"][0] == 0:
        print(f"  No order data found for week {week_start}.")
        return

    r = o.iloc[0]
    print(f"  Total orders       : {int(r.total_orders):>10,}")
    print(f"  Delivered          : {int(r.delivered):>10,}")
    print(f"  Cancelled          : {int(r.cancelled):>10,}  ({r.cancel_rate}%)")
    print(f"  GMV                : ${int(r.gmv):>10,}")
    print(f"  Avg order value    : ${r.aov:>10.2f}")
    print(f"  Weekly active cust : {int(r.wac):>10,}")

    # ── Delivery quality ──────────────────────────────────────────────────
    section("Delivery Quality")
    d = run(con, f"""
        SELECT
            round(avg(total_delivery_min), 1)                              AS avg_delivery_min,
            round(count(*) FILTER (WHERE total_delivery_min <= 45)*100.0
                  /count(*), 1)                                            AS on_time_pct,
            round(avg(customer_rating), 2)                                 AS avg_cust_rating,
            round(avg(distance_mi), 2)                                     AS avg_distance_mi
        FROM fact_orders
        WHERE status = 'delivered'
          AND date_trunc('week', placed_at)::DATE = '{week_start}'
    """)
    r = d.iloc[0]
    on_time_flag = "✓" if r.on_time_pct >= 85 else "✗"
    print(f"  Avg delivery time  : {r.avg_delivery_min:>9.1f} min")
    print(f"  On-time rate (≤45m): {r.on_time_pct:>9.1f}%  {on_time_flag}  [target: 85%]")
    print(f"  Avg customer rating: {r.avg_cust_rating:>9.2f} / 5.0")
    print(f"  Avg distance       : {r.avg_distance_mi:>9.2f} mi")

    # ── Support & CSAT ────────────────────────────────────────────────────
    section("Support & CSAT")
    s = run(con, f"""
        SELECT
            count(*)                                                       AS tickets,
            round(avg(csat_score), 2)                                      AS avg_csat,
            round(count(*) FILTER (WHERE csat_score >= 4)*100.0
                  /count(*) FILTER (WHERE csat_score IS NOT NULL), 1)     AS csat_4plus_pct,
            round(avg(resolution_hrs), 2)                                  AS avg_resolution_hrs,
            round(count(*) FILTER (WHERE recontact)*100.0/count(*), 1)    AS recontact_pct,
            round(count(*) FILTER (WHERE is_escalated)*100.0/count(*),1)  AS escalation_pct
        FROM fact_support_tickets
        WHERE date_trunc('week', created_at)::DATE = '{week_start}'
    """)
    r = s.iloc[0]
    csat_flag    = "✓" if r.avg_csat >= 4.0 else "✗"
    recon_flag   = "✓" if r.recontact_pct < 10 else "✗"
    print(f"  Support tickets    : {int(r.tickets):>10,}")
    print(f"  Avg CSAT           : {r.avg_csat:>9.2f} / 5.0  {csat_flag}  [target: 4.0]")
    print(f"  CSAT ≥ 4 rate      : {r.csat_4plus_pct:>9.1f}%")
    print(f"  Avg resolution time: {r.avg_resolution_hrs:>9.2f} hrs")
    print(f"  Recontact rate     : {r.recontact_pct:>9.1f}%  {recon_flag}  [target: <10%]")
    print(f"  Escalation rate    : {r.escalation_pct:>9.1f}%")

    # ── Dasher health ─────────────────────────────────────────────────────
    section("Dasher Health")
    dsh = run(con, f"""
        WITH dw AS (
            SELECT dasher_id, count(*) AS deliveries
            FROM fact_orders
            WHERE status = 'delivered'
              AND date_trunc('week', placed_at)::DATE = '{week_start}'
            GROUP BY 1
        )
        SELECT
            count(*)                                            AS active_dashers,
            count(*) FILTER (WHERE deliveries >= 5)            AS productive_dashers,
            round(count(*) FILTER (WHERE deliveries >= 5)*100.0
                  /count(*), 1)                                AS productive_pct,
            round(avg(deliveries), 1)                          AS avg_deliveries
        FROM dw
    """)
    r = dsh.iloc[0]
    prod_flag = "✓" if r.productive_pct >= 70 else "✗"
    print(f"  Active dashers     : {int(r.active_dashers):>10,}")
    print(f"  Productive (≥5/wk) : {int(r.productive_dashers):>10,}  ({r.productive_pct}%)  {prod_flag}  [target: 70%]")
    print(f"  Avg deliveries/wk  : {r.avg_deliveries:>9.1f}")

    # ── Market breakdown ──────────────────────────────────────────────────
    section("Market Breakdown")
    mkts = run(con, f"""
        SELECT
            market,
            count(*)                                                      AS orders,
            round(sum(total_usd) FILTER (WHERE status='delivered'), 0)   AS gmv,
            round(avg(total_delivery_min) FILTER (WHERE status='delivered'),1) AS avg_del_min,
            round(avg(customer_rating), 2)                                AS avg_rating
        FROM fact_orders
        WHERE date_trunc('week', placed_at)::DATE = '{week_start}'
        GROUP BY 1
        ORDER BY gmv DESC
    """)
    print(f"  {'Market':<18} {'Orders':>8}  {'GMV':>10}  {'Avg Del':>8}  {'Rating':>7}")
    print(f"  {'─'*18} {'─'*8}  {'─'*10}  {'─'*8}  {'─'*7}")
    for _, row in mkts.iterrows():
        print(f"  {row['market']:<18} {int(row['orders']):>8,}  "
              f"${int(row['gmv'] or 0):>9,}  "
              f"{row['avg_del_min'] or 0:>7.1f}m  "
              f"{row['avg_rating'] or 0:>7.2f}")

    # ── Experiment status ─────────────────────────────────────────────────
    section("A/B Experiment: ai_suggested_response_v1")
    exp = run(con, f"""
        SELECT
            experiment_group,
            count(*)                             AS tickets,
            round(avg(resolution_hrs), 2)        AS avg_resolution_hrs,
            round(avg(csat_score), 2)            AS avg_csat,
            round(avg(CASE WHEN recontact THEN 1.0 ELSE 0.0 END)*100,1) AS recontact_pct
        FROM fact_support_tickets
        WHERE experiment_group IS NOT NULL
          AND date_trunc('week', created_at)::DATE = '{week_start}'
        GROUP BY 1
        ORDER BY 1
    """)
    if exp.empty:
        print("  No experiment data for this week.")
    else:
        print(f"  {'Group':<12} {'Tickets':>8}  {'Res Hrs':>8}  {'CSAT':>6}  {'Recontact':>10}")
        print(f"  {'─'*12} {'─'*8}  {'─'*8}  {'─'*6}  {'─'*10}")
        for _, row in exp.iterrows():
            print(f"  {str(row['experiment_group']):<12} {int(row['tickets']):>8,}  "
                  f"{row['avg_resolution_hrs']:>8.2f}  "
                  f"{row['avg_csat'] or 0:>6.2f}  "
                  f"{row['recontact_pct']:>9.1f}%")

    print(f"\n{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="DashMetrics OKR Report")
    parser.add_argument("--week", default="latest",
                        help="Week start date YYYY-MM-DD, or 'latest' (default)")
    args = parser.parse_args()

    con = duckdb.connect(DB_PATH)
    try:
        print_okr(con, args.week)
    finally:
        con.close()


if __name__ == "__main__":
    main()

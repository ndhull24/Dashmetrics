import duckdb

con = duckdb.connect('dashmetrics.duckdb')
tables = ['dim_markets','dim_restaurants','dim_customers','dim_dashers','fact_orders','fact_support_tickets']
for t in tables:
    n = con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]
    print(f'{t:<30} {n:>10,} rows')
con.close()

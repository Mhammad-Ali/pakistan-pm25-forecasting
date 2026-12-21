"""Read hourly observations from the dbt warehouse's fact table."""
from __future__ import annotations

import os

import pandas as pd
import psycopg2
from dotenv import load_dotenv

from src.config import DATA_DIR, ROOT

# Rawalpindi is excluded: it shares an air quality grid cell with Islamabad,
# so its PM2.5 series is an exact copy and would double-count that area.
QUERY = """
select
    c.city,
    f.observed_at,
    f.pm2_5_ugm3       as pm25,
    f.temperature_c,
    f.humidity_pct,
    f.precipitation_mm,
    f.wind_speed_kmh
from analytics_marts.fact_hourly_observation f
join analytics_marts.dim_city c using (city_key)
where c.city <> 'Rawalpindi'
order by c.city, f.observed_at
"""


def load_hourly(refresh: bool = False) -> pd.DataFrame:
    """Load from the warehouse, caching a CSV copy in data/ for faster reruns."""
    cache = DATA_DIR / "hourly.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, parse_dates=["observed_at"])

    load_dotenv(ROOT / ".env")
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        dbname=os.environ["POSTGRES_DB"],
    )
    try:
        with conn.cursor() as cur:
            cur.execute(QUERY)
            cols = [d[0] for d in cur.description]
            df = pd.DataFrame(cur.fetchall(), columns=cols)
    finally:
        conn.close()

    num = ["pm25", *[c for c in df.columns if c not in ("city", "observed_at", "pm25")]]
    df[num] = df[num].astype(float)
    df["observed_at"] = pd.to_datetime(df["observed_at"])
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(cache, index=False)
    return df

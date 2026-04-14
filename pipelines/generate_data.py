"""
DashMetrics — Synthetic Data Generator
=======================================
Generates ~1M orders across all major US markets over a 3-month window.
Designed to mirror real DoorDash corporate data patterns:
  - Time-of-day & day-of-week demand curves
  - Weather impact on delivery time and cancellations
  - Real US city geographies with delivery zones
  - Restaurant tiers (QSR, casual, premium, ghost kitchen)
  - Dasher performance variance (acceptance rate, completion, ratings)
  - Customer segments (new, growing, loyal, at-risk, churned)
  - Support ticket lifecycle with realistic resolution flows
  - Intentional data quality issues: nulls, dupes, late events, clock skew

Output: /data/*.parquet + dashmetrics.duckdb
"""

import os
import random
import hashlib
import math
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from faker import Faker

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)
fake = Faker("en_US")
Faker.seed(42)

# ── Output paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ── Simulation window ────────────────────────────────────────────────────────
SIM_START = datetime(2024, 10, 1, tzinfo=timezone.utc)   # Q4 start — captures holiday ramp
SIM_END   = datetime(2024, 12, 31, 23, 59, tzinfo=timezone.utc)
SIM_DAYS  = (SIM_END - SIM_START).days + 1

# ── Scale config ─────────────────────────────────────────────────────────────
TARGET_ORDERS       = 1_000_000
N_CUSTOMERS         = 200_000
N_DASHERS           = 25_000
N_RESTAURANTS       = 8_000

# ── A/B experiment config (powers Module 3) ───────────────────────────────
EXPERIMENT_NAME     = "ai_suggested_response_v1"
EXPERIMENT_START    = SIM_START + timedelta(days=14)   # rolls out 2 weeks in
EXPERIMENT_FRACTION = 0.50                              # 50/50 split

# ── Markets: real US cities with lat/lon centroids and delivery zone radii ──
MARKETS = [
    {"market": "San Francisco",  "state": "CA", "lat": 37.7749, "lon": -122.4194, "radius_mi": 12, "weight": 0.09},
    {"market": "Los Angeles",    "state": "CA", "lat": 34.0522, "lon": -118.2437, "radius_mi": 22, "weight": 0.12},
    {"market": "New York",       "state": "NY", "lat": 40.7128, "lon":  -74.0060, "radius_mi": 18, "weight": 0.14},
    {"market": "Chicago",        "state": "IL", "lat": 41.8781, "lon":  -87.6298, "radius_mi": 16, "weight": 0.09},
    {"market": "Austin",         "state": "TX", "lat": 30.2672, "lon":  -97.7431, "radius_mi": 14, "weight": 0.06},
    {"market": "Seattle",        "state": "WA", "lat": 47.6062, "lon": -122.3321, "radius_mi": 14, "weight": 0.06},
    {"market": "Miami",          "state": "FL", "lat": 25.7617, "lon":  -80.1918, "radius_mi": 15, "weight": 0.07},
    {"market": "Dallas",         "state": "TX", "lat": 32.7767, "lon":  -96.7970, "radius_mi": 18, "weight": 0.08},
    {"market": "Atlanta",        "state": "GA", "lat": 33.7490, "lon":  -84.3880, "radius_mi": 15, "weight": 0.06},
    {"market": "Denver",         "state": "CO", "lat": 39.7392, "lon": -104.9903, "radius_mi": 13, "weight": 0.05},
    {"market": "Boston",         "state": "MA", "lat": 42.3601, "lon":  -71.0589, "radius_mi": 11, "weight": 0.06},
    {"market": "Phoenix",        "state": "AZ", "lat": 33.4484, "lon": -112.0740, "radius_mi": 20, "weight": 0.06},
    {"market": "Houston",        "state": "TX", "lat": 29.7604, "lon":  -95.3698, "radius_mi": 20, "weight": 0.06},
]
MARKET_WEIGHTS = [m["weight"] for m in MARKETS]
MARKET_NAMES   = [m["market"] for m in MARKETS]

# ── Restaurant tiers ─────────────────────────────────────────────────────────
RESTAURANT_TIERS = [
    {"tier": "QSR",           "label": "Quick Service",      "weight": 0.38, "avg_ticket": 14, "avg_prep_min": 8,  "avg_rating": 4.1},
    {"tier": "fast_casual",   "label": "Fast Casual",        "weight": 0.30, "avg_ticket": 21, "avg_prep_min": 13, "avg_rating": 4.3},
    {"tier": "casual_dining", "label": "Casual Dining",      "weight": 0.16, "avg_ticket": 38, "avg_prep_min": 22, "avg_rating": 4.4},
    {"tier": "ghost_kitchen", "label": "Ghost Kitchen",      "weight": 0.10, "avg_ticket": 17, "avg_prep_min": 10, "avg_rating": 3.9},
    {"tier": "premium",       "label": "Premium / Fine",     "weight": 0.06, "avg_ticket": 72, "avg_prep_min": 35, "avg_rating": 4.6},
]

CUISINES = [
    "American", "Mexican", "Chinese", "Italian", "Japanese", "Indian",
    "Thai", "Mediterranean", "Korean", "Pizza", "Burgers", "Sushi",
    "Vietnamese", "Greek", "BBQ", "Sandwiches", "Salads", "Breakfast",
    "Desserts", "Wings", "Ramen", "Tacos", "Poke", "Caribbean",
]

# ── Customer segments ─────────────────────────────────────────────────────────
CUSTOMER_SEGMENTS = [
    {"segment": "new",       "weight": 0.20, "orders_per_month": (1, 2),   "ltv_band": "low"},
    {"segment": "growing",   "weight": 0.25, "orders_per_month": (3, 6),   "ltv_band": "medium"},
    {"segment": "loyal",     "weight": 0.30, "orders_per_month": (7, 15),  "ltv_band": "high"},
    {"segment": "at_risk",   "weight": 0.15, "orders_per_month": (1, 3),   "ltv_band": "medium"},
    {"segment": "churned",   "weight": 0.10, "orders_per_month": (0, 1),   "ltv_band": "low"},
]

# ── Support ticket categories ─────────────────────────────────────────────────
TICKET_CATEGORIES = [
    {"category": "missing_item",        "weight": 0.28, "avg_resolution_hrs": 0.5,  "escalation_rate": 0.08},
    {"category": "wrong_order",         "weight": 0.18, "avg_resolution_hrs": 0.8,  "escalation_rate": 0.12},
    {"category": "late_delivery",       "weight": 0.22, "avg_resolution_hrs": 0.4,  "escalation_rate": 0.10},
    {"category": "payment_issue",       "weight": 0.10, "avg_resolution_hrs": 2.5,  "escalation_rate": 0.25},
    {"category": "dasher_issue",        "weight": 0.09, "avg_resolution_hrs": 1.2,  "escalation_rate": 0.20},
    {"category": "app_technical",       "weight": 0.07, "avg_resolution_hrs": 3.0,  "escalation_rate": 0.15},
    {"category": "account_access",      "weight": 0.04, "avg_resolution_hrs": 1.8,  "escalation_rate": 0.18},
    {"category": "subscription_issue",  "weight": 0.02, "avg_resolution_hrs": 1.0,  "escalation_rate": 0.10},
]

TICKET_CHANNELS   = ["in_app", "in_app", "in_app", "chat", "chat", "phone", "email"]
TICKET_STATUSES   = ["resolved", "resolved", "resolved", "escalated", "closed_no_resolution"]
RESOLUTION_CODES  = [
    "full_refund", "partial_refund", "redelivery", "credit_issued",
    "no_action", "escalated_to_tier2", "closed_by_customer",
]


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def rand_point_in_circle(lat_center, lon_center, radius_mi):
    """Sample a random (lat, lon) uniformly within a circle."""
    r = radius_mi / 69.0  # degrees per mile (approx)
    angle = random.uniform(0, 2 * math.pi)
    dist  = r * math.sqrt(random.random())
    lat   = lat_center + dist * math.cos(angle)
    lon   = lon_center + dist * math.sin(angle) / math.cos(math.radians(lat_center))
    return round(lat, 6), round(lon, 6)


def haversine_miles(lat1, lon1, lat2, lon2):
    """Distance between two lat/lon points in miles."""
    R = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))


def demand_multiplier(dt: datetime) -> float:
    """
    Returns a demand multiplier for a given UTC timestamp.
    Captures:
      - Hour-of-day curve (lunch 11-13, dinner 17-21 peaks)
      - Day-of-week (weekends ~40% higher)
      - Seasonal ramp (holiday season Oct→Dec)
    """
    hour = dt.hour
    dow  = dt.weekday()  # 0=Mon

    # Hourly demand curve (index 0-23)
    hourly = [
        0.08, 0.04, 0.03, 0.02, 0.02, 0.04,   # 00-05 late night / early morning
        0.10, 0.18, 0.25, 0.30, 0.55, 0.90,   # 06-11 morning ramp + pre-lunch
        1.00, 0.92, 0.75, 0.60, 0.70, 0.95,   # 12-17 lunch peak + afternoon
        1.00, 0.98, 0.90, 0.75, 0.50, 0.25,   # 18-23 dinner peak + wind-down
    ]
    h_mult = hourly[hour]

    # Weekend boost
    dow_mult = 1.40 if dow >= 5 else 1.0
    if dow == 4:  # Friday evening lift
        dow_mult = 1.20

    # Holiday season ramp: flat in Oct, +10% in Nov, +25% in Dec
    month = dt.month
    if month == 11:
        season_mult = 1.10
    elif month == 12:
        season_mult = 1.25 + 0.005 * min(dt.day, 22)  # ramp through Dec 22, drops after
        if dt.day > 25:
            season_mult = 0.85  # post-Christmas dip
    else:
        season_mult = 1.00

    return h_mult * dow_mult * season_mult


def weather_conditions(market: str, dt: datetime):
    """
    Assign weather conditions per market + month.
    Returns (condition, temp_f, precip_inches).
    Northern/cold cities more likely to have bad weather in Q4.
    """
    cold_markets = {"Chicago", "New York", "Boston", "Seattle", "Denver"}
    warm_markets  = {"Miami", "Phoenix", "Houston", "Los Angeles"}

    month = dt.month
    is_cold = market in cold_markets
    is_warm  = market in warm_markets

    if is_cold and month == 12:
        cond_weights = [0.30, 0.25, 0.20, 0.15, 0.10]  # clear→snow
    elif is_cold and month == 11:
        cond_weights = [0.40, 0.25, 0.20, 0.10, 0.05]
    elif is_warm:
        cond_weights = [0.65, 0.20, 0.12, 0.03, 0.00]
    else:
        cond_weights = [0.50, 0.25, 0.15, 0.08, 0.02]

    conditions = ["clear", "cloudy", "rain", "heavy_rain", "snow"]
    condition  = random.choices(conditions, weights=cond_weights)[0]

    base_temps = {
        "San Francisco": 56, "Los Angeles": 68, "New York": 42,
        "Chicago": 32, "Austin": 58, "Seattle": 46, "Miami": 74,
        "Dallas": 52, "Atlanta": 50, "Denver": 38, "Boston": 38,
        "Phoenix": 68, "Houston": 60,
    }
    base_temp = base_temps.get(market, 50)
    temp_f    = base_temp + np.random.normal(0, 8)

    precip = {"clear": 0.0, "cloudy": 0.0, "rain": round(random.uniform(0.05, 0.5), 2),
              "heavy_rain": round(random.uniform(0.5, 2.0), 2), "snow": round(random.uniform(0.1, 1.0), 2)}

    return condition, round(temp_f, 1), precip[condition]


def weather_delivery_penalty(condition: str) -> float:
    """Extra minutes added to delivery time based on weather."""
    return {"clear": 0, "cloudy": 1, "rain": 5, "heavy_rain": 12, "snow": 18}.get(condition, 0)


def introduce_nulls(df: pd.DataFrame, null_map: dict) -> pd.DataFrame:
    """Randomly null out fields to simulate production data quality issues."""
    for col, rate in null_map.items():
        if col in df.columns:
            mask = np.random.random(len(df)) < rate
            df.loc[mask, col] = None
    return df


def introduce_duplicates(df: pd.DataFrame, rate: float = 0.003) -> pd.DataFrame:
    """Duplicate a small fraction of rows (simulates double-writes, ETL bugs)."""
    n_dupes = int(len(df) * rate)
    if n_dupes == 0:
        return df
    dupes = df.sample(n=n_dupes, replace=True, random_state=99)
    return pd.concat([df, dupes], ignore_index=True)


def clock_skew(ts, max_skew_seconds: int = 120):
    """Apply small random timestamp skew (simulates distributed clock drift)."""
    skew = random.randint(-max_skew_seconds, max_skew_seconds)
    return ts + timedelta(seconds=skew)


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE GENERATORS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_markets_dim() -> pd.DataFrame:
    print("  [1/7] markets dimension...")
    rows = []
    for m in MARKETS:
        rows.append({
            "market_id":   f"mkt_{m['market'].lower().replace(' ','_')}",
            "market_name": m["market"],
            "state":       m["state"],
            "lat_center":  m["lat"],
            "lon_center":  m["lon"],
            "radius_mi":   m["radius_mi"],
            "timezone":    _market_tz(m["market"]),
            "is_active":   True,
        })
    return pd.DataFrame(rows)


def _market_tz(market):
    tz_map = {
        "San Francisco": "America/Los_Angeles", "Los Angeles": "America/Los_Angeles",
        "Seattle": "America/Los_Angeles", "Phoenix": "America/Phoenix",
        "Denver": "America/Denver", "Dallas": "America/Chicago",
        "Chicago": "America/Chicago", "Houston": "America/Chicago",
        "Austin": "America/Chicago", "Atlanta": "America/New_York",
        "Miami": "America/New_York", "New York": "America/New_York",
        "Boston": "America/New_York",
    }
    return tz_map.get(market, "America/Chicago")


def generate_restaurants(n=N_RESTAURANTS) -> pd.DataFrame:
    print(f"  [2/7] restaurants ({n:,})...")
    rows = []
    tier_weights = [t["weight"] for t in RESTAURANT_TIERS]

    for i in range(n):
        mkt    = random.choices(MARKETS, weights=MARKET_WEIGHTS)[0]
        tier   = random.choices(RESTAURANT_TIERS, weights=tier_weights)[0]
        lat, lon = rand_point_in_circle(mkt["lat"], mkt["lon"], mkt["radius_mi"])
        cuisine  = random.choice(CUISINES)

        # Rating: tier-influenced with some variance
        rating   = round(min(5.0, max(1.0, np.random.normal(tier["avg_rating"], 0.3))), 1)
        # Total ratings count: older restaurants have more
        days_on_platform = random.randint(30, 900)
        avg_daily_orders = random.uniform(5, 80)

        rows.append({
            "restaurant_id":         f"rst_{i+1:06d}",
            "name":                   _restaurant_name(cuisine, tier["tier"]),
            "cuisine":                cuisine,
            "tier":                   tier["tier"],
            "tier_label":             tier["label"],
            "market":                 mkt["market"],
            "market_id":              f"mkt_{mkt['market'].lower().replace(' ','_')}",
            "lat":                    lat,
            "lon":                    lon,
            "avg_prep_time_min":      max(3, int(np.random.normal(tier["avg_prep_min"], 4))),
            "avg_ticket_usd":         round(max(5, np.random.normal(tier["avg_ticket"], tier["avg_ticket"] * 0.25)), 2),
            "rating":                 rating,
            "total_ratings":          int(avg_daily_orders * days_on_platform * 0.15),
            "days_on_platform":       days_on_platform,
            "is_dashpass_eligible":   random.random() < 0.60,
            "has_alcohol":            random.random() < 0.18,
            "is_active":              random.random() < 0.93,
            "commission_rate":        round(random.choice([0.15, 0.20, 0.25, 0.30]), 2),
            "created_at":             SIM_START - timedelta(days=days_on_platform),
        })

    return pd.DataFrame(rows)


def _restaurant_name(cuisine, tier):
    """Generate a plausible restaurant name."""
    adjectives = ["Golden", "Blue", "Urban", "Old Town", "Fresh", "Classic",
                  "The Original", "Little", "Big", "Modern", "Neighborhood"]
    nouns = {
        "Pizza": ["Pizzeria", "Pizza Co.", "Pie House"],
        "Burgers": ["Burger Bar", "Grill", "Smash Co."],
        "Sushi": ["Sushi Bar", "Japanese Kitchen", "Roll House"],
        "American": ["Kitchen", "Diner", "Grill", "Tavern"],
        "Mexican": ["Taqueria", "Cantina", "Cocina"],
        "Chinese": ["Kitchen", "Garden", "Express"],
        "Italian": ["Trattoria", "Osteria", "Cucina"],
        "Indian": ["Palace", "Kitchen", "Spice"],
    }
    suffix_list = nouns.get(cuisine, ["Kitchen", "Eatery", "House", "Spot", "Cafe"])
    if tier == "premium":
        return f"{fake.last_name()}'s {random.choice(suffix_list)}"
    elif tier == "ghost_kitchen":
        return f"{cuisine} {random.choice(['Cloud', 'Virtual', 'Express', 'Go'])}"
    return f"{random.choice(adjectives)} {cuisine} {random.choice(suffix_list)}"


def generate_customers(n=N_CUSTOMERS) -> pd.DataFrame:
    print(f"  [3/7] customers ({n:,})...")
    rows = []
    seg_weights = [s["weight"] for s in CUSTOMER_SEGMENTS]

    for i in range(n):
        mkt     = random.choices(MARKETS, weights=MARKET_WEIGHTS)[0]
        segment = random.choices(CUSTOMER_SEGMENTS, weights=seg_weights)[0]
        lat, lon = rand_point_in_circle(mkt["lat"], mkt["lon"], mkt["radius_mi"])

        # Account age: churned / at-risk customers older
        if segment["segment"] in ("churned", "at_risk"):
            acct_days = random.randint(180, 1200)
        elif segment["segment"] == "loyal":
            acct_days = random.randint(90, 900)
        else:
            acct_days = random.randint(1, 180)

        joined_at = SIM_START - timedelta(days=acct_days)

        rows.append({
            "customer_id":            f"cst_{i+1:08d}",
            "first_name":             fake.first_name(),
            "last_name":              fake.last_name(),
            "email":                  fake.email() if random.random() > 0.02 else None,  # 2% missing
            "phone":                  fake.phone_number() if random.random() > 0.05 else None,
            "market":                 mkt["market"],
            "market_id":              f"mkt_{mkt['market'].lower().replace(' ','_')}",
            "lat":                    lat,
            "lon":                    lon,
            "segment":                segment["segment"],
            "ltv_band":               segment["ltv_band"],
            "is_dashpass":            segment["segment"] == "loyal" and random.random() < 0.72
                                      or segment["segment"] == "growing" and random.random() < 0.30
                                      or random.random() < 0.08,
            "preferred_cuisine":      random.choice(CUISINES),
            "lifetime_orders":        int(np.random.exponential(
                                          {"new":3,"growing":15,"loyal":60,"at_risk":20,"churned":8}
                                          [segment["segment"]])),
            "lifetime_spend_usd":     None,  # computed after order gen
            "joined_at":              joined_at,
            "last_order_at":          None,  # computed after order gen
        })

    return pd.DataFrame(rows)


def generate_dashers(n=N_DASHERS) -> pd.DataFrame:
    print(f"  [4/7] dashers ({n:,})...")
    rows = []

    for i in range(n):
        mkt = random.choices(MARKETS, weights=MARKET_WEIGHTS)[0]

        # Performance tier drives downstream metrics
        perf_tier = random.choices(
            ["elite", "good", "average", "struggling"],
            weights=[0.15, 0.40, 0.35, 0.10]
        )[0]

        acceptance_rate_mu = {"elite": 0.92, "good": 0.80, "average": 0.65, "struggling": 0.45}[perf_tier]
        completion_rate_mu = {"elite": 0.98, "good": 0.95, "average": 0.90, "struggling": 0.78}[perf_tier]
        rating_mu          = {"elite": 4.85, "good": 4.70, "average": 4.50, "struggling": 4.20}[perf_tier]

        weeks_active = random.randint(1, 150)
        vehicle = random.choices(
            ["car", "car", "car", "car", "bicycle", "scooter", "motorcycle"],
            weights=[55, 55, 55, 55, 10, 12, 8]
        )[0]

        rows.append({
            "dasher_id":              f"dsh_{i+1:06d}",
            "first_name":             fake.first_name(),
            "last_name":              fake.last_name(),
            "market":                 mkt["market"],
            "market_id":              f"mkt_{mkt['market'].lower().replace(' ','_')}",
            "performance_tier":       perf_tier,
            "vehicle_type":           vehicle,
            "acceptance_rate":        round(min(1.0, max(0.1, np.random.normal(acceptance_rate_mu, 0.08))), 3),
            "completion_rate":        round(min(1.0, max(0.5, np.random.normal(completion_rate_mu, 0.04))), 3),
            "avg_customer_rating":    round(min(5.0, max(1.0, np.random.normal(rating_mu, 0.15))), 2),
            "total_deliveries":       int(np.random.exponential(weeks_active * 25)),
            "weeks_active":           weeks_active,
            "is_full_time":           random.random() < 0.30,
            "avg_deliveries_per_hr":  round(np.random.normal(
                                          {"elite": 2.0, "good": 1.7, "average": 1.4, "struggling": 1.1}[perf_tier], 0.3
                                      ), 2),
            "joined_at":              SIM_START - timedelta(weeks=weeks_active),
            "is_active":              random.random() < {"elite": 0.98, "good": 0.93, "average": 0.85, "struggling": 0.65}[perf_tier],
        })

    return pd.DataFrame(rows)


def generate_orders(restaurants: pd.DataFrame, customers: pd.DataFrame,
                    dashers: pd.DataFrame) -> pd.DataFrame:
    print(f"  [5/7] orders (~{TARGET_ORDERS:,}) — this takes a few minutes...")

    rst_by_market  = restaurants[restaurants["is_active"]].groupby("market")
    dsh_by_market  = dashers[dashers["is_active"]].groupby("market")
    cst_by_market  = customers.groupby("market")

    # Pre-index for fast lookup
    rst_idx = {mkt: grp.to_dict("records") for mkt, grp in rst_by_market}
    dsh_idx = {mkt: grp["dasher_id"].tolist() for mkt, grp in dsh_by_market}
    cst_idx = {mkt: grp["customer_id"].tolist() for mkt, grp in cst_by_market}

    # Build order volume schedule: distribute TARGET_ORDERS across SIM_DAYS
    # weighted by a base daily demand curve with noise
    total_seconds = int((SIM_END - SIM_START).total_seconds())

    rows = []
    order_num = 0
    batch_size = 50_000

    # We sample timestamps uniformly then weight-accept them via demand_multiplier
    # This is more efficient than looping second-by-second
    print("    Sampling timestamps...")
    raw_times = [SIM_START + timedelta(seconds=random.randint(0, total_seconds))
                 for _ in range(int(TARGET_ORDERS * 2.5))]  # oversample, then filter

    accepted = []
    max_mult = 1.00 * 1.40 * 1.25  # dinner * weekend * December peak
    for ts in raw_times:
        if len(accepted) >= TARGET_ORDERS:
            break
        mult = demand_multiplier(ts)
        if random.random() < (mult / max_mult):
            accepted.append(ts)

    order_timestamps = sorted(accepted[:TARGET_ORDERS])
    print(f"    Accepted {len(order_timestamps):,} timestamps. Building rows...")

    # Cache weather by (market, date) to avoid recomputing per order
    weather_cache = {}

    for idx, placed_at in enumerate(order_timestamps):
        if idx % 100_000 == 0 and idx > 0:
            print(f"    {idx:,} / {TARGET_ORDERS:,} orders generated...")

        # Market
        mkt_info = random.choices(MARKETS, weights=MARKET_WEIGHTS)[0]
        market   = mkt_info["market"]

        if market not in rst_idx or not rst_idx[market]:
            continue

        # Weather (cached per market+date)
        wkey = (market, placed_at.date())
        if wkey not in weather_cache:
            weather_cache[wkey] = weather_conditions(market, placed_at)
        w_cond, w_temp, w_precip = weather_cache[wkey]

        # Restaurant
        rst = random.choice(rst_idx[market])

        # Customer
        cst_list = cst_idx.get(market, [])
        customer_id = random.choice(cst_list) if cst_list else None

        # Dasher
        dsh_list = dsh_idx.get(market, [])
        dasher_id = random.choice(dsh_list) if dsh_list else None

        # Order financials
        subtotal   = round(max(4.0, np.random.normal(rst["avg_ticket_usd"], rst["avg_ticket_usd"] * 0.35)), 2)
        is_dashpass = customer_id and customers.loc[
            customers["customer_id"] == customer_id, "is_dashpass"].any() if random.random() < 0.01 else random.random() < 0.38
        delivery_fee = 0.0 if is_dashpass else round(random.choice([1.99, 2.99, 3.99, 4.99, 5.99]), 2)
        service_fee  = round(subtotal * 0.15, 2)
        tip          = round(random.choices(
                           [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, subtotal * 0.15, subtotal * 0.20],
                           weights=[20, 5, 8, 12, 10, 10, 20, 15]
                       )[0], 2)
        total        = round(subtotal + delivery_fee + service_fee + tip, 2)

        # Delivery geometry
        rst_lat, rst_lon = rst["lat"], rst["lon"]
        drop_lat, drop_lon = rand_point_in_circle(mkt_info["lat"], mkt_info["lon"], mkt_info["radius_mi"])
        distance_mi = round(haversine_miles(rst_lat, rst_lon, drop_lat, drop_lon), 2)

        # Timing
        prep_min     = max(2, int(np.random.normal(rst["avg_prep_time_min"], 4)))
        travel_min   = max(3, int(distance_mi * random.uniform(3.5, 5.5) + weather_delivery_penalty(w_cond)))
        dasher_wait  = max(0, int(np.random.normal(3, 2)))  # wait at restaurant
        total_delivery_min = prep_min + travel_min + dasher_wait

        ready_at     = placed_at + timedelta(minutes=prep_min)
        picked_up_at = ready_at + timedelta(minutes=dasher_wait)
        delivered_at = picked_up_at + timedelta(minutes=travel_min)

        # Order status
        cancel_prob  = 0.03 + (0.05 if w_cond in ("heavy_rain", "snow") else 0)
        if random.random() < cancel_prob:
            status = "cancelled"
            delivered_at = None
            picked_up_at = None
        elif random.random() < 0.005:
            status = "undeliverable"
            delivered_at = None
        else:
            status = "delivered"

        # Ratings (only for delivered orders, ~60% leave a rating)
        customer_rating = None
        dasher_rating   = None
        if status == "delivered" and random.random() < 0.60:
            # Ratings skew high but correlated with delivery time
            time_penalty = max(0, (total_delivery_min - 35) / 35)
            base_rating  = max(1, min(5, np.random.normal(4.4 - time_penalty, 0.6)))
            customer_rating = round(base_rating)
            dasher_rating   = round(min(5, max(1, np.random.normal(4.5, 0.4))))

        # A/B experiment assignment (deterministic on customer_id)
        in_experiment = placed_at >= EXPERIMENT_START and customer_id is not None
        if in_experiment:
            hash_val   = int(hashlib.md5(customer_id.encode()).hexdigest(), 16)
            experiment_group = "treatment" if (hash_val % 100) < 50 else "control"
        else:
            experiment_group = None

        order_id = f"ord_{order_num+1:09d}"
        order_num += 1

        rows.append({
            "order_id":               order_id,
            "customer_id":            customer_id,
            "dasher_id":              dasher_id,
            "restaurant_id":          rst["restaurant_id"],
            "market":                 market,
            "market_id":              f"mkt_{market.lower().replace(' ','_')}",
            "status":                 status,
            "placed_at":              placed_at,
            "ready_at":               clock_skew(ready_at) if status != "cancelled" else None,
            "picked_up_at":           clock_skew(picked_up_at) if picked_up_at else None,
            "delivered_at":           clock_skew(delivered_at) if delivered_at else None,
            "subtotal_usd":           subtotal,
            "delivery_fee_usd":       delivery_fee,
            "service_fee_usd":        service_fee,
            "tip_usd":                tip,
            "total_usd":              total,
            "is_dashpass":            is_dashpass,
            "restaurant_cuisine":     rst["cuisine"],
            "restaurant_tier":        rst["tier"],
            "distance_mi":            distance_mi,
            "prep_time_min":          prep_min,
            "travel_time_min":        travel_min if status == "delivered" else None,
            "total_delivery_min":     total_delivery_min if status == "delivered" else None,
            "weather_condition":      w_cond,
            "weather_temp_f":         w_temp,
            "weather_precip_in":      w_precip,
            "customer_rating":        customer_rating,
            "dasher_rating":          dasher_rating,
            "experiment_name":        EXPERIMENT_NAME if in_experiment else None,
            "experiment_group":       experiment_group,
            "rst_lat":                rst_lat,
            "rst_lon":                rst_lon,
            "drop_lat":               drop_lat,
            "drop_lon":               drop_lon,
        })

        # Flush in batches to manage memory
        if len(rows) >= batch_size:
            yield rows
            rows = []

    if rows:
        yield rows


def generate_support_tickets(orders: pd.DataFrame) -> pd.DataFrame:
    print("  [6/7] support tickets...")

    # ~8% of delivered orders generate a ticket; cancelled orders 18%
    delivered_orders  = orders[orders["status"] == "delivered"].sample(frac=0.08, random_state=7)
    cancelled_orders  = orders[orders["status"] == "cancelled"].sample(frac=0.18, random_state=8)
    ticket_orders     = pd.concat([delivered_orders, cancelled_orders])

    cat_weights = [c["weight"] for c in TICKET_CATEGORIES]
    rows = []

    for _, order in ticket_orders.iterrows():
        cat    = random.choices(TICKET_CATEGORIES, weights=cat_weights)[0]
        placed = order["placed_at"]
        if pd.isna(placed):
            continue

        # Ticket created shortly after order placed/delivered
        offset_hours = random.uniform(0.1, 6.0)
        created_at   = placed + timedelta(hours=offset_hours)
        if created_at > SIM_END:
            continue

        # Resolution timing: experiment treatment group gets faster resolution
        base_hrs     = cat["avg_resolution_hrs"]
        in_treatment = order.get("experiment_group") == "treatment"
        if in_treatment:
            resolution_hrs = max(0.1, np.random.normal(base_hrs * 0.72, base_hrs * 0.2))  # 28% faster
        else:
            resolution_hrs = max(0.1, np.random.normal(base_hrs, base_hrs * 0.4))

        resolved_at  = created_at + timedelta(hours=resolution_hrs)

        is_escalated = random.random() < cat["escalation_rate"]
        status       = "escalated" if is_escalated else random.choices(
            ["resolved", "closed_no_resolution"], weights=[0.90, 0.10]
        )[0]

        # CSAT: resolved tickets score higher; treatment group higher still
        if status == "resolved":
            csat_base = 4.0 if not in_treatment else 4.3
        else:
            csat_base = 2.8
        csat = round(min(5, max(1, np.random.normal(csat_base, 0.6))))

        rows.append({
            "ticket_id":          f"tkt_{len(rows)+1:08d}",
            "order_id":           order["order_id"],
            "customer_id":        order["customer_id"],
            "market":             order["market"],
            "category":           cat["category"],
            "channel":            random.choice(TICKET_CHANNELS),
            "status":             status,
            "is_escalated":       is_escalated,
            "resolution_code":    random.choice(RESOLUTION_CODES) if status == "resolved" else "escalated_to_tier2",
            "created_at":         created_at,
            "resolved_at":        resolved_at if status != "escalated" else None,
            "resolution_hrs":     round(resolution_hrs, 3),
            "csat_score":         csat,
            "experiment_group":   order.get("experiment_group"),
            "agent_id":           f"agt_{random.randint(1, 500):04d}",
            "ai_assisted":        in_treatment,   # treatment = AI-assisted response
            "recontact":          random.random() < (0.12 if not in_treatment else 0.07),
        })

    df = pd.DataFrame(rows)

    # Introduce nulls
    df = introduce_nulls(df, {
        "csat_score":      0.30,   # 30% don't rate
        "resolved_at":     0.05,
        "resolution_code": 0.03,
    })

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("  DashMetrics Data Generator")
    print(f"  Window : {SIM_START.date()} → {SIM_END.date()}")
    print(f"  Target : ~{TARGET_ORDERS:,} orders")
    print("="*60 + "\n")

    # ── Dimension tables ────────────────────────────────────────────────────
    markets_df     = generate_markets_dim()
    restaurants_df = generate_restaurants()
    customers_df   = generate_customers()
    dashers_df     = generate_dashers()

    # ── Orders (streamed in batches) ────────────────────────────────────────
    order_batches = []
    for batch in generate_orders(restaurants_df, customers_df, dashers_df):
        order_batches.append(pd.DataFrame(batch))
    orders_df = pd.concat(order_batches, ignore_index=True)

    # Introduce data quality issues on orders
    orders_df = introduce_nulls(orders_df, {
        "customer_rating":  0.40,   # many don't rate
        "dasher_rating":    0.45,
        "tip_usd":          0.02,
        "drop_lat":         0.01,
        "drop_lon":         0.01,
        "weather_temp_f":   0.005,
        "experiment_group": 0.0,    # intentionally kept clean for A/B module
    })
    orders_df = introduce_duplicates(orders_df, rate=0.003)

    # ── Support tickets ─────────────────────────────────────────────────────
    tickets_df = generate_support_tickets(orders_df)

    # ── Back-fill customer lifetime stats ───────────────────────────────────
    print("  Updating customer lifetime stats...")
    cst_stats = orders_df[orders_df["status"] == "delivered"].groupby("customer_id").agg(
        lifetime_spend_usd=("total_usd", "sum"),
        last_order_at=("placed_at", "max"),
    ).reset_index()
    customers_df = customers_df.merge(cst_stats, on="customer_id", how="left", suffixes=("_old", ""))
    customers_df["lifetime_spend_usd"] = customers_df.get("lifetime_spend_usd", customers_df.get("lifetime_spend_usd_old"))
    customers_df["last_order_at"]      = customers_df.get("last_order_at",      customers_df.get("last_order_at_old"))
    customers_df = customers_df[[c for c in customers_df.columns if not c.endswith("_old")]]

    # ── Save to Parquet ─────────────────────────────────────────────────────
    print("\n  Saving parquet files...")
    markets_df.to_parquet(    f"{DATA_DIR}/dim_markets.parquet",     index=False)
    restaurants_df.to_parquet(f"{DATA_DIR}/dim_restaurants.parquet", index=False)
    customers_df.to_parquet(  f"{DATA_DIR}/dim_customers.parquet",   index=False)
    dashers_df.to_parquet(    f"{DATA_DIR}/dim_dashers.parquet",     index=False)
    orders_df.to_parquet(     f"{DATA_DIR}/fact_orders.parquet",     index=False)
    tickets_df.to_parquet(    f"{DATA_DIR}/fact_support_tickets.parquet", index=False)

    # ── Load into DuckDB ────────────────────────────────────────────────────
    print("  Loading into DuckDB...")
    import duckdb
    db_path = f"{DATA_DIR}/../dashmetrics.duckdb"
    con = duckdb.connect(db_path)
    con.execute("CREATE OR REPLACE TABLE dim_markets     AS SELECT * FROM read_parquet(?)", [f"{DATA_DIR}/dim_markets.parquet"])
    con.execute("CREATE OR REPLACE TABLE dim_restaurants AS SELECT * FROM read_parquet(?)", [f"{DATA_DIR}/dim_restaurants.parquet"])
    con.execute("CREATE OR REPLACE TABLE dim_customers   AS SELECT * FROM read_parquet(?)", [f"{DATA_DIR}/dim_customers.parquet"])
    con.execute("CREATE OR REPLACE TABLE dim_dashers     AS SELECT * FROM read_parquet(?)", [f"{DATA_DIR}/dim_dashers.parquet"])
    con.execute("CREATE OR REPLACE TABLE fact_orders     AS SELECT * FROM read_parquet(?)", [f"{DATA_DIR}/fact_orders.parquet"])
    con.execute("CREATE OR REPLACE TABLE fact_support_tickets AS SELECT * FROM read_parquet(?)", [f"{DATA_DIR}/fact_support_tickets.parquet"])
    con.close()

    # ── Summary ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  GENERATION COMPLETE")
    print("="*60)
    print(f"  Markets       : {len(markets_df):>10,}")
    print(f"  Restaurants   : {len(restaurants_df):>10,}")
    print(f"  Customers     : {len(customers_df):>10,}")
    print(f"  Dashers       : {len(dashers_df):>10,}")
    print(f"  Orders        : {len(orders_df):>10,}  (incl. {orders_df.duplicated(subset=['order_id']).sum():,} dupes)")
    print(f"  Support tickets: {len(tickets_df):>9,}")
    print(f"\n  Files → {DATA_DIR}/")
    print(f"  DB    → dashmetrics.duckdb")

    delivered = orders_df[orders_df["status"]=="delivered"]
    cancelled = orders_df[orders_df["status"]=="cancelled"]
    print(f"\n  Delivery rate  : {len(delivered)/len(orders_df)*100:.1f}%")
    print(f"  Cancellation   : {len(cancelled)/len(orders_df)*100:.1f}%")
    print(f"  Avg order value: ${orders_df['total_usd'].mean():.2f}")
    print(f"  Avg delivery t : {delivered['total_delivery_min'].mean():.1f} min")
    exp = orders_df[orders_df["experiment_group"].notna()]
    print(f"  Experiment rows: {len(exp):,}  ({exp['experiment_group'].value_counts().to_dict()})")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

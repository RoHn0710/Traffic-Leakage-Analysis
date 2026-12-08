"""Configuration for the live traffic collector.

Choose the city with the TRAFFIC_CITY environment variable
(chennai = default, or bangalore).

The coordinates are approximate points on major roads. TomTom snaps each
point to the nearest road segment, so run `python collector.py --verify`
once: it prints where each point actually landed (distance and road class)
so you can fix any point that snapped to the wrong road.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CITY = os.environ.get("TRAFFIC_CITY", "chennai").lower()
DB_PATH = Path(os.environ.get("TRAFFIC_DB", BASE_DIR / "data" / f"traffic_live_{CITY}.db"))
LOG_PATH = BASE_DIR / "data" / "collector.log"

TOMTOM_API_KEY = os.environ.get("TOMTOM_API_KEY", "")

# Free-tier monthly allowances as read from TomTom's pricing page. Plans change,
# so confirm in your own TomTom dashboard and adjust these two numbers.
MONTHLY_FLOW_BUDGET = 20_000       # Flow Segment Data requests / month
MONTHLY_INCIDENT_BUDGET = 2_500    # Incident Details requests / month
BUDGET_SAFETY_MARGIN = 0.90        # never plan to use more than 90% of the budget

SNAP_WARN_KM = 0.30                # warn if TomTom snapped a point further than this

# (point_id, area, road, lat, lon): 8 areas x 2 roads = 16 points, the same
# shape as the Bangalore dataset (8 areas, 16 roads).
CITIES = {
    "chennai": {
        "tz": "Asia/Kolkata",
        "bbox": (80.10, 12.86, 80.32, 13.17),   # minLon, minLat, maxLon, maxLat
        "points": [
            ("TNG_1", "T. Nagar",      "Usman Road",              13.0405, 80.2335),
            ("TNG_2", "T. Nagar",      "G.N. Chetty Road",        13.0455, 80.2370),
            ("ADY_1", "Adyar",         "Sardar Patel Road",       13.0105, 80.2400),
            ("ADY_2", "Adyar",         "Lattice Bridge Road",     13.0033, 80.2583),
            ("VEL_1", "Velachery",     "Velachery Main Road",     12.9815, 80.2209),
            ("VEL_2", "Velachery",     "Velachery Bypass Road",   12.9770, 80.2190),
            ("ANN_1", "Anna Nagar",    "2nd Avenue",              13.0850, 80.2100),
            ("ANN_2", "Anna Nagar",    "Thirumangalam Road",      13.0880, 80.2020),
            ("OMR_1", "OMR",           "OMR (Perungudi)",         12.9650, 80.2460),
            ("OMR_2", "OMR",           "OMR (Sholinganallur)",    12.9010, 80.2279),
            ("GUI_1", "Guindy",        "GST Road (Guindy)",       13.0100, 80.2210),
            ("GUI_2", "Guindy",        "Kathipara Junction",      13.0067, 80.2000),
            ("MYL_1", "Mylapore",      "Dr. Radhakrishnan Salai", 13.0420, 80.2650),
            ("MYL_2", "Mylapore",      "Luz Church Road",         13.0340, 80.2590),
            ("EGM_1", "Egmore",        "Pantheon Road",           13.0720, 80.2600),
            ("EGM_2", "Egmore",        "Poonamallee High Road",   13.0830, 80.2560),
        ],
    },
    "bangalore": {
        "tz": "Asia/Kolkata",
        "bbox": (77.50, 12.80, 77.78, 13.07),
        "points": [
            ("IND_1", "Indiranagar",     "100 Feet Road",           12.9719, 77.6412),
            ("IND_2", "Indiranagar",     "CMH Road",                12.9783, 77.6408),
            ("KOR_1", "Koramangala",     "80 Feet Road",            12.9352, 77.6150),
            ("KOR_2", "Koramangala",     "Sarjapur Road",           12.9279, 77.6271),
            ("WHF_1", "Whitefield",      "ITPL Main Road",          12.9850, 77.7280),
            ("WHF_2", "Whitefield",      "Whitefield Main Road",    12.9698, 77.7500),
            ("ELC_1", "Electronic City", "Hosur Road",              12.8456, 77.6603),
            ("ELC_2", "Electronic City", "Electronic City Flyover", 12.8399, 77.6770),
            ("HEB_1", "Hebbal",          "Bellary Road",            13.0358, 77.5970),
            ("HEB_2", "Hebbal",          "Outer Ring Road (Hebbal)", 13.0450, 77.5900),
            ("JAY_1", "Jayanagar",       "4th Block Main Road",     12.9250, 77.5938),
            ("JAY_2", "Jayanagar",       "South End Road",          12.9360, 77.5800),
            ("MGR_1", "M.G. Road",       "M.G. Road",               12.9756, 77.6068),
            ("MGR_2", "M.G. Road",       "Brigade Road",            12.9716, 77.6070),
            ("YES_1", "Yeshwanthpur",    "Tumkur Road",             13.0285, 77.5409),
            ("YES_2", "Yeshwanthpur",    "Yeshwanthpur Circle",     13.0230, 77.5500),
        ],
    },
}

if CITY not in CITIES:
    raise SystemExit(f"TRAFFIC_CITY must be one of {list(CITIES)}, got {CITY!r}")

POINTS = CITIES[CITY]["points"]
CITY_BBOX = CITIES[CITY]["bbox"]       # one incident call per cycle covers the city
TIMEZONE = CITIES[CITY]["tz"]

REQUEST_TIMEOUT_S = 15
MAX_RETRIES = 3

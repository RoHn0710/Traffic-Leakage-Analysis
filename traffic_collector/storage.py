"""SQLite storage. Append-only, crash-safe (WAL), resumable."""
import sqlite3
from datetime import datetime, timezone

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS flow (
  ts_utc TEXT, point_id TEXT, area TEXT, road TEXT, lat REAL, lon REAL,
  current_speed REAL, free_flow_speed REAL,
  current_travel_time REAL, free_flow_travel_time REAL,
  confidence REAL, road_closure INTEGER,
  travel_time_index REAL, speed_ratio REAL,
  frc TEXT, snap_km REAL);
CREATE TABLE IF NOT EXISTS incidents (
  ts_utc TEXT, area TEXT,
  incident_count INTEGER,   -- accidents, hazards etc. (excludes jams and roadworks)
  roadworks_count INTEGER,  -- TomTom category 9
  jam_count INTEGER,        -- TomTom category 6: describes congestion itself, NOT a feature
  max_magnitude INTEGER, total_delay_s REAL);
CREATE TABLE IF NOT EXISTS weather (
  ts_utc TEXT, area TEXT, temp_c REAL, precip_mm REAL, weather_code INTEGER,
  weather TEXT, wind_kmh REAL, visibility_m REAL);
CREATE TABLE IF NOT EXISTS api_usage (
  month TEXT, provider TEXT, calls INTEGER, PRIMARY KEY (month, provider));
CREATE INDEX IF NOT EXISTS ix_flow_ts ON flow(ts_utc);
"""


def connect(path=None):
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def now_utc():
    # millisecond precision keeps each cycle's timestamp unique for the export join
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def month_key():
    return datetime.now(timezone.utc).strftime("%Y-%m")


def add_usage(con, provider, n):
    con.execute("INSERT INTO api_usage(month,provider,calls) VALUES(?,?,?) "
                "ON CONFLICT(month,provider) DO UPDATE SET calls=calls+?",
                (month_key(), provider, n, n))


def usage(con, provider):
    r = con.execute("SELECT calls FROM api_usage WHERE month=? AND provider=?",
                    (month_key(), provider)).fetchone()
    return r[0] if r else 0

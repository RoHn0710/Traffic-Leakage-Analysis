"""Export collected data as a CSV that uses the project's column names.

  python export.py --out ../Chennai_traffic_live.csv

Column names match Banglore_traffic_Dataset.csv / common.py exactly. Columns
the APIs cannot supply are written empty (see README):
  Traffic Volume, Road Capacity Utilization, Environmental Impact,
  Public Transport Usage, Traffic Signal Compliance, Parking Usage,
  Pedestrian and Cyclist Count
Because of that, the existing scripts that need those columns (common.load_data,
the Model A vs B analysis) will not run on this file. Use ../live_analysis.py, which
analyzes the features that live data does provide.
"""
import argparse
import sqlite3

import pandas as pd

import config

SQL = """
SELECT f.ts_utc, f.area, f.road, f.current_speed, f.free_flow_speed,
       f.travel_time_index, f.speed_ratio, f.confidence, f.road_closure,
       f.frc, f.snap_km,
       i.incident_count, i.roadworks_count, i.jam_count,
       i.max_magnitude, i.total_delay_s,
       w.weather, w.temp_c, w.precip_mm, w.wind_kmh, w.visibility_m
FROM flow f
LEFT JOIN incidents i ON i.ts_utc = f.ts_utc AND i.area = f.area
LEFT JOIN weather   w ON w.ts_utc = f.ts_utc AND w.area = f.area
ORDER BY f.ts_utc, f.area, f.road
"""

UNAVAILABLE = ["Traffic Volume", "Road Capacity Utilization", "Environmental Impact",
               "Public Transport Usage", "Traffic Signal Compliance",
               "Parking Usage", "Pedestrian and Cyclist Count"]


def build(df):
    ts = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert(config.TIMEZONE)
    hour = ts.dt.hour
    out = pd.DataFrame({
        # --- same names as the Bangalore dataset ---------------------------
        "Date": ts.dt.strftime("%Y-%m-%d"),
        "Area Name": df["area"],
        "Road/Intersection Name": df["road"],
        "Average Speed": df["current_speed"],
        "Travel Time Index": df["travel_time_index"],
        # DERIVED from speed: there is no native congestion label (see README).
        "Congestion Level": ((1 - df["speed_ratio"]).clip(0, 1) * 100).round(1),
        "Incident Reports": df["incident_count"],
        "Weather Conditions": df["weather"],
        # Yes when TomTom reports an active road-works incident in the area.
        "Roadwork and Construction Activity":
            (df["roadworks_count"].fillna(0) > 0).map({True: "Yes", False: "No"}),
    })
    for col in UNAVAILABLE:
        out[col] = pd.NA
    # --- extra columns (ignored by the older scripts, used by live_analysis.py) --
    out["Timestamp"] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    out["Hour"] = hour
    out["Weekday"] = ts.dt.dayofweek                       # 0 = Monday
    out["Is Weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    out["Is Peak Hour"] = (hour.between(7, 10) | hour.between(17, 20)).astype(int)
    out["Free Flow Speed"] = df["free_flow_speed"]
    out["Temperature C"] = df["temp_c"]
    out["Precipitation mm"] = df["precip_mm"]
    out["Wind km/h"] = df["wind_kmh"]
    out["Visibility m"] = df["visibility_m"]
    out["Jam Incidents (not a feature)"] = df["jam_count"]   # describes congestion itself
    out["Road Closure"] = df["road_closure"]
    out["Road Class"] = df["frc"]
    out["Snap km"] = df["snap_km"]
    out["Confidence"] = df["confidence"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(config.DB_PATH))
    ap.add_argument("--out", default=f"{config.CITY.capitalize()}_traffic_live.csv")
    ap.add_argument("--min-confidence", type=float, default=0.0,
                    help="drop readings below this TomTom confidence (0-1)")
    args = ap.parse_args()

    df = pd.read_sql_query(SQL, sqlite3.connect(args.db))
    if df.empty:
        raise SystemExit("no data collected yet")
    df = df[df["confidence"].fillna(0) >= args.min_confidence]
    out = build(df)
    out.to_csv(args.out, index=False)
    days = out["Date"].nunique()
    print(f"wrote {len(out)} rows ({days} day(s), {out['Road/Intersection Name'].nunique()} roads) to {args.out}")


if __name__ == "__main__":
    main()
